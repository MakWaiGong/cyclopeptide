"""Synthetic assembly-training contracts, not chemical or performance evidence.

The IDs are caller declarations, not authenticated provenance. Callbacks and
features below are deterministic synthetic examples, not chemistry validators.
"""
import copy
import math
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from cyclopeptide.chemistry.subgraph import Endpoint, Unit
    from cyclopeptide.proposal.assembly_proposal import STOP, AssemblyProposalCallbacks
    from cyclopeptide.proposal.backbone_assembly import (
        AppendResidue, CloseMacrocycle, apply_assembly_action, start_assembly,
    )
    from cyclopeptide.proposal.torch_graph_transformer import TorchGraphTransformerProposal
    from cyclopeptide.proposal.torch_assembly_scorer import TorchAssemblyActionScorer
    from cyclopeptide.proposal.torch_assembly_trajectory import AssemblyTrajectory
    from cyclopeptide.proposal.torch_assembly_training import (
        AssemblyTrajectoryRecord, AssemblyTrajectoryTrainingResult, train_assembly_trajectory,
    )
    import cyclopeptide.proposal.torch_assembly_training as training


@unittest.skipIf(torch is None, "PyTorch is not installed")
class AssemblyTrainingContractTests(unittest.TestCase):
    def setUp(self):
        self.ports = ("in", "out", "link", "extra")
        self.initial = start_assembly(self.unit("a"))
        self.initial = apply_assembly_action(self.initial, self.append("a", "b"))
        self.initial = apply_assembly_action(self.initial, self.append("b", "c"))
        self.head = CloseMacrocycle(Endpoint("a", "link"), Endpoint("c", "link"),
                                    "r", "head_to_tail")
        self.bridge = CloseMacrocycle(Endpoint("a", "link"), Endpoint("c", "link"),
                                      "r", "disulfide_bridge")

    def unit(self, name):
        return Unit(name, "A", "L", self.ports)

    def append(self, previous, name):
        return AppendResidue(self.unit(name), Endpoint(previous, "out"),
                             Endpoint(name, "in"), "r")

    def model(self):
        encoder = TorchGraphTransformerProposal(
            1, 2, 2, 2, 4, 8, rules=("r",), edge_order_semantics="undirected",
            template_ports={"A": self.ports}, template_type_ids={"A": 0},
            num_layers=1, num_heads=2).cpu()
        scorer = TorchAssemblyActionScorer(
            encoder, stereovariant_ids={("A", "L"): 0},
            closure_policies={("r", "head_to_tail"): "ordered",
                              ("r", "disulfide_bridge"): "ordered"},
            head_hidden_dim=4).cpu()
        # The first hidden unit sees only the action's closure role one-hot.
        # Thus the initial logits are +tanh(1) and -tanh(1), respectively.
        role_base = 4 * 8 + 2 * 4 + 1 + 3
        with torch.no_grad():
            scorer.head[0].weight.zero_()
            scorer.head[0].bias.zero_()
            scorer.head[0].weight[0, role_base + 1] = 1
            scorer.head[0].weight[0, role_base + 2] = -1
            scorer.head[2].weight.zero_()
            scorer.head[2].weight[0, 0] = 1
            scorer.head[2].bias.zero_()
        return encoder, scorer

    def callbacks(self):
        def candidates(state, protein, region):
            if state == self.initial:
                return (self.head, self.bridge)
            return (STOP,)
        def forbidden_logits(*args):
            raise AssertionError("the scalar logits callback must not be used")
        return AssemblyProposalCallbacks(
            candidates=candidates, equivalence_key=lambda s, a, p, r: a,
            legal=lambda s, a, p, r: True, logits=forbidden_logits,
            edge_semantics=lambda *args: True, graph_semantics=lambda *args: True,
            backbone_direction=lambda *args: True)

    def features(self, state, protein, region):
        n = len(state.graph.units)
        return torch.zeros(n, dtype=torch.long), torch.zeros(n, 2), torch.zeros(2)

    def record(self, parent="train-parent", source="train-source", target=None,
               region="region"):
        if target is None:
            target = self.head
        return AssemblyTrajectoryRecord(parent, source,
            AssemblyTrajectory(self.initial, (target, STOP), "protein", region))

    def run_training(self, model, train=None, val=None, features=None, **kwargs):
        if train is None:
            train = [self.record()]
        if val is None:
            val = [self.record("val-parent", "val-source", self.bridge)]
        if features is None:
            features = self.features
        options = dict(learning_rate=0.05, epochs=2, seed=17)
        options.update(kwargs)
        return train_assembly_trajectory(model, train, val, self.callbacks(), features, **options)

    def snapshot(self, model):
        return (copy.deepcopy(model.state_dict()), tuple(m.training for m in model.modules()),
                tuple((p.requires_grad, None if p.grad is None else p.grad.clone())
                      for p in model.parameters()))

    def assert_snapshot(self, model, saved):
        state, flags, grads = saved
        current = model.state_dict()
        self.assertEqual(set(state), set(current))
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                self.assertTrue(torch.equal(value, current[key]), key)
            else:
                self.assertEqual(value, current[key], key)
        self.assertEqual(flags, tuple(m.training for m in model.modules()))
        for (required, grad), parameter in zip(grads, model.parameters()):
            self.assertEqual(required, parameter.requires_grad)
            self.assertEqual(grad is None, parameter.grad is None)
            if grad is not None:
                self.assertTrue(torch.equal(grad, parameter.grad))

    def test_epoch_zero_manual_logits_best_copy_and_shared_encoder_untouched(self):
        encoder, model = self.model()
        self.assertIs(model.encoder, encoder)
        model.eval()
        encoder.layers[0].train()
        first = next(model.parameters())
        first.grad = torch.full_like(first, 0.125)
        model_before, encoder_before = self.snapshot(model), self.snapshot(encoder)
        rng = torch.get_rng_state().clone()
        train, val = [self.record()], [self.record("v", "w", self.bridge)]
        original = copy.deepcopy((train, val))
        result = self.run_training(model, train, val, epochs=0)
        self.assertIsInstance(result, AssemblyTrajectoryTrainingResult)
        self.assertEqual(result.best_epoch, 0)
        self.assertEqual(len(result.train_losses), 1)
        self.assertEqual(len(result.val_losses), 1)
        a = math.tanh(1.0)
        # One binary closure decision plus a certain STOP; loss averages steps.
        self.assertAlmostEqual(result.train_losses[0], math.log1p(math.exp(-2*a))/2, places=6)
        self.assertAlmostEqual(result.val_losses[0], math.log1p(math.exp(2*a))/2, places=6)
        self.assertIsNot(result.best_model, model)
        self.assertIsNot(result.best_model.encoder, encoder)
        for p, q in zip(model.parameters(), result.best_model.parameters()):
            self.assertIsNot(p, q)
            self.assertNotEqual(p.untyped_storage().data_ptr(), q.untyped_storage().data_ptr())
        self.assertEqual((train, val), original)
        self.assert_snapshot(model, model_before)
        self.assert_snapshot(encoder, encoder_before)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        with torch.no_grad():
            next(result.best_model.parameters()).add_(1)
        self.assert_snapshot(model, model_before)
        self.assert_snapshot(encoder, encoder_before)

    def test_multi_epoch_validation_selection_and_replay(self):
        encoder, model = self.model()
        saved = self.snapshot(model)
        rng = torch.get_rng_state().clone()
        result = self.run_training(model, epochs=3)
        again = self.run_training(model, epochs=3)
        self.assertEqual(result.train_losses, again.train_losses)
        self.assertEqual(result.val_losses, again.val_losses)
        self.assertEqual(len(result.train_losses), 4)
        self.assertEqual(len(result.val_losses), 4)
        self.assertEqual(result.best_epoch, result.val_losses.index(min(result.val_losses)))
        self.assertLess(result.train_losses[-1], result.train_losses[0])
        self.assertGreater(result.val_losses[-1], result.val_losses[0])
        self.assertEqual(result.best_epoch, 0)
        self.assertIsNot(result.best_model.encoder, encoder)
        self.assert_snapshot(result.best_model, saved)
        self.assert_snapshot(model, saved)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_validation_labels_do_not_change_train_updates(self):
        _, model = self.model()
        # Compare every optimizer step, not just the validation-selected model.
        observed = []
        gradients = []
        original_step = torch.optim.SGD.step
        def capture(optimizer, *args, **kwargs):
            gradients.append(tuple(p.grad.detach().clone() for group in optimizer.param_groups
                                   for p in group["params"] if p.grad is not None))
            result = original_step(optimizer, *args, **kwargs)
            observed.append(tuple(p.detach().clone() for group in optimizer.param_groups
                                  for p in group["params"]))
            return result
        with patch.object(torch.optim.SGD, "step", capture):
            same = self.run_training(model, val=[self.record("v", "s", self.head)])
            first = observed[:]
            observed.clear()
            opposite = self.run_training(model, val=[self.record("v", "s", self.bridge)])
        self.assertEqual(len(first), 2)
        self.assertEqual(len(observed), 2)
        self.assertEqual(len(gradients), 4)
        for step_gradients in gradients:
            self.assertTrue(all(torch.isfinite(g).all().item() for g in step_gradients))
            self.assertTrue(any(torch.count_nonzero(g).item() for g in step_gradients))
        for left, right in zip(first, observed):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.assertTrue(torch.equal(a, b))
        self.assertNotEqual(same.val_losses, opposite.val_losses)

    def test_improving_validation_selects_later_captured_checkpoint(self):
        _, model = self.model()
        saved = self.snapshot(model)
        snapshots = []
        original_step = torch.optim.SGD.step
        def capture(optimizer, *args, **kwargs):
            result = original_step(optimizer, *args, **kwargs)
            snapshots.append(tuple(p.detach().clone() for group in optimizer.param_groups
                                   for p in group["params"]))
            return result
        validation = [self.record("v", "s", self.head)]
        with patch.object(torch.optim.SGD, "step", capture):
            result = self.run_training(model, val=validation, epochs=3)
        self.assertEqual(len(snapshots), 3)
        self.assertTrue(all(b < a for a, b in zip(result.val_losses, result.val_losses[1:])))
        self.assertEqual(result.best_epoch, 3)
        selected = tuple(result.best_model.parameters())
        self.assertEqual(len(selected), len(snapshots[result.best_epoch - 1]))
        for parameter, expected in zip(selected, snapshots[result.best_epoch - 1]):
            torch.testing.assert_close(parameter.detach(), expected, atol=0, rtol=0)
        self.assert_snapshot(model, saved)

    def test_declared_parent_and_source_overlap_and_invalid_inputs(self):
        _, model = self.model()
        for val, field in (([self.record("train-parent", "other", self.bridge)], "parent_id"),
                           ([self.record("other", "train-source", self.bridge)], "source_id")):
            with self.subTest(val=val), self.assertRaisesRegex(ValueError, field):
                self.run_training(model, val=val)
        for train, val, message in (([], [self.record("v", "s")], "train must be"),
                                    ([self.record()], [], "val must be"),
                                    ([self.record(parent="")], [self.record("v", "s")], "invalid train record"),
                                    ([self.record(source="")], [self.record("v", "s")], "invalid train record")):
            with self.subTest(train=train, val=val), self.assertRaisesRegex(ValueError, message):
                self.run_training(model, train=train, val=val)
        bad_options = (dict(epochs=-1), dict(epochs=True), dict(epochs=1.5),
                       dict(learning_rate=0), dict(learning_rate=10**1000), dict(learning_rate=float("inf")),
                       dict(learning_rate=float("nan")), dict(seed=True),
                       dict(patience=0), dict(patience=True), dict(patience=1.5))
        for options in bad_options:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, next(iter(options))):
                self.run_training(model, **options)
        with torch.no_grad(), self.assertRaisesRegex(ValueError, "autograd must be enabled"):
            self.run_training(model)

    def test_callback_exception_and_connected_features_restore_rng_and_input(self):
        _, model = self.model()
        model.eval()
        next(model.parameters()).grad = torch.ones_like(next(model.parameters()))
        saved = self.snapshot(model)
        rng = torch.get_rng_state().clone()
        def fail(*args):
            torch.rand(1)
            raise RuntimeError("synthetic failure")
        with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
            self.run_training(model, features=fail)
        self.assert_snapshot(model, saved)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for feature_index in (1, 2):
            external = torch.nn.Parameter(torch.tensor([0.5, 0.75]))
            external.grad = torch.tensor([2., 3.])
            def connected(state, protein, region):
                types, nodes, condition = self.features(state, protein, region)
                if feature_index == 1:
                    nodes = (external * 2).expand(len(state.graph.units), 2)
                else:
                    condition = external * 2
                return types, nodes, condition
            with self.subTest(feature=feature_index), self.assertRaisesRegex(ValueError, "autograd graph"):
                self.run_training(model, features=connected)
            torch.testing.assert_close(external.grad, torch.tensor([2., 3.]))
            torch.testing.assert_close(external.detach(), torch.tensor([0.5, 0.75]))
            self.assert_snapshot(model, saved)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_only_disconnected_encoder_score_trainable_is_rejected(self):
        _, model = self.model()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in model.encoder.score.parameters():
            parameter.requires_grad_(True)
        saved = self.snapshot(model)
        rng = torch.get_rng_state().clone()
        with self.assertRaisesRegex(ValueError, "loss has no gradient"):
            self.run_training(model)
        self.assert_snapshot(model, saved)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_connected_zero_gradient_is_allowed_and_ties_keep_first(self):
        _, model = self.model()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        # A shared additive output bias is connected to each score, but
        # cancels from every softmax. Zero is not a missing gradient.
        model.head[2].bias.requires_grad_(True)
        # The separately audited encoder requires a trainable parameter;
        # its legacy score head is not used by assembly scoring.
        model.encoder.score[2].bias.requires_grad_(True)
        saved = self.snapshot(model)
        gradients = []
        original_step = torch.optim.SGD.step
        def capture(optimizer, *args, **kwargs):
            gradients.append(tuple(None if p.grad is None else p.grad.detach().clone()
                                   for group in optimizer.param_groups for p in group["params"]))
            return original_step(optimizer, *args, **kwargs)
        with patch.object(torch.optim.SGD, "step", capture):
            result = self.run_training(model, epochs=4, patience=1)
        self.assertEqual(len(gradients), 1)
        connected = [g for g in gradients[0] if g is not None]
        self.assertEqual(len(connected), 1)
        self.assertTrue(torch.isfinite(connected[0]).all().item())
        torch.testing.assert_close(connected[0], torch.zeros_like(connected[0]), atol=1e-7, rtol=0)
        self.assertEqual(result.best_epoch, 0)
        self.assertEqual(len(result.val_losses), 2)
        self.assertAlmostEqual(result.val_losses[0], result.val_losses[1], places=7)
        self.assert_snapshot(model, saved)

    def test_cross_tree_parameter_identity_and_storage_aliases_rejected(self):
        # Same-shaped encoder and sidecar embeddings make cross-tree aliases
        # possible without otherwise changing the declared module structure.
        for kind in ("identity", "storage", "overlapping_views"):
            with self.subTest(kind=kind):
                _, model = self.model()
                if kind == "overlapping_views":
                    base = torch.arange(9, dtype=model.encoder.type_embedding.weight.dtype)
                    model.encoder.type_embedding.weight = torch.nn.Parameter(base[:8].view(1, 8))
                    model.variant_embedding.weight = torch.nn.Parameter(base[1:].view(1, 8))
                source = model.encoder.type_embedding.weight
                if kind == "storage":
                    model.variant_embedding.weight = torch.nn.Parameter(source.detach())
                    self.assertIsNot(model.variant_embedding.weight, source)
                elif kind == "identity":
                    model.variant_embedding.weight = source
                self.assertEqual(model.variant_embedding.weight.untyped_storage().data_ptr(),
                                 source.untyped_storage().data_ptr())
                rng = torch.get_rng_state().clone()
                with self.assertRaisesRegex(ValueError, "scorer must have standard unaliased"):
                    self.run_training(model)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_internally_overlapping_and_noncontiguous_parameters_rejected(self):
        for layout in ("expanded_overlap", "transpose_no_overlap"):
            with self.subTest(layout=layout):
                _, model = self.model()
                width, inputs = model.head[0].weight.shape
                dtype = model.head[0].weight.dtype
                if layout == "expanded_overlap":
                    base_row = torch.arange(inputs, dtype=dtype).reshape(1, inputs)
                    weight = torch.nn.Parameter(base_row.expand(width, inputs))
                    self.assertEqual(weight.stride()[0], 0)
                else:
                    # A transposed, densely populated matrix has no repeated
                    # elements, but is rejected by the conservative contiguous
                    # parameter requirement, not because it aliases itself.
                    base = torch.arange(width * inputs, dtype=dtype).reshape(inputs, width)
                    weight = torch.nn.Parameter(base.t())
                    self.assertEqual(weight.stride(), (1, width))
                    self.assertEqual(torch.unique(weight.detach()).numel(), width * inputs)
                self.assertFalse(weight.is_contiguous())
                model.head[0].weight = weight
                model.eval()
                weight.grad = torch.ones_like(weight)
                saved = self.snapshot(model)
                rng = torch.get_rng_state().clone()
                before_stride = weight.stride()
                def forbidden_features(*args):
                    raise AssertionError("invalid layout must fail before scoring")
                with patch.object(torch.optim.SGD, "step") as step:
                    with self.assertRaisesRegex(ValueError, "scorer must have standard unaliased"):
                        self.run_training(model, features=forbidden_features)
                step.assert_not_called()
                self.assertIs(model.head[0].weight, weight)
                self.assertEqual(weight.stride(), before_stride)
                self.assert_snapshot(model, saved)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_validation_only_connected_features_rejected_before_updates(self):
        _, model = self.model()
        saved = self.snapshot(model)
        rng = torch.get_rng_state().clone()
        external = torch.nn.Parameter(torch.tensor([0.5, 0.75]))
        external.grad = torch.tensor([2., 3.])
        def features(state, protein, region):
            types, nodes, condition = self.features(state, protein, region)
            if region == "validation":
                condition = external * 2
            return types, nodes, condition
        validation = [self.record("v", "s", self.bridge, region="validation")]
        with patch.object(torch.optim.SGD, "step") as step:
            with self.assertRaisesRegex(ValueError, "autograd graph"):
                self.run_training(model, val=validation, features=features)
        step.assert_not_called()
        torch.testing.assert_close(external.grad, torch.tensor([2., 3.]))
        self.assert_snapshot(model, saved)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_registered_hooks_are_rejected_without_invocation(self):
        for where in ("scorer", "encoder", "parameter", "global"):
            _, model = self.model()
            saved = self.snapshot(model)
            rng = torch.get_rng_state().clone()
            calls = []
            def hook(*args):
                calls.append(args)
            if where == "scorer":
                handle = model.head[0].register_forward_hook(hook)
            elif where == "encoder":
                handle = model.encoder.layers[0].register_forward_pre_hook(hook)
            elif where == "parameter":
                handle = next(model.parameters()).register_hook(hook)
            else:
                handle = torch.nn.modules.module.register_module_forward_hook(hook)
            try:
                message = {"scorer": "scorer must have standard unaliased",
                           "encoder": "Transformer must have standard deterministic",
                           "parameter": "Transformer must have standard deterministic",
                           "global": "global module hooks"}[where]
                with self.subTest(where=where), self.assertRaisesRegex(ValueError, message):
                    self.run_training(model)
                self.assertEqual(calls, [])
                self.assert_snapshot(model, saved)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            finally:
                handle.remove()

    def test_nonfinite_loss_and_gradient_rejected(self):
        _, model = self.model()
        saved = self.snapshot(model)
        rng = torch.get_rng_state().clone()
        real = training.assembly_trajectory_loss
        # Failure injection is confined to the exceptional-path tests; normal
        # training uses the unmodified scorer and trajectory loss.
        with patch.object(training, "assembly_trajectory_loss",
                          side_effect=lambda *args: real(*args) * float("nan")):
            with self.assertRaisesRegex(ValueError, "non-finite loss"):
                self.run_training(model)
        backward_calls = []
        class NonfiniteGradient(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value):
                return value.clone()
            @staticmethod
            def backward(ctx, grad):
                backward_calls.append(True)
                return grad * float("nan")
        def bad_grad(*args):
            return NonfiniteGradient.apply(real(*args))
        with patch.object(training, "assembly_trajectory_loss", side_effect=bad_grad):
            with self.assertRaisesRegex(ValueError, "non-finite gradient"):
                self.run_training(model)
        self.assertEqual(backward_calls, [True])
        self.assert_snapshot(model, saved)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
