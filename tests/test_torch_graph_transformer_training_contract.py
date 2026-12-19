"""Static contract tests for trajectory training of the graph Transformer.

The tiny graphs below are synthetic structural fixtures, not chemical examples
or evidence of model quality. No assertion assumes that loss decreases.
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

from cyclopeptide.chemistry.subgraph import Edge, Endpoint, Unit, UnitGraph
from cyclopeptide.proposal.graph import ProposalCallbacks

if torch is not None:
    from cyclopeptide.proposal.torch_graph_transformer import TorchGraphTransformerProposal
    from cyclopeptide.proposal.torch_proposal import Action
    from cyclopeptide.proposal.torch_trajectory import Trajectory, trajectory_loss
    from cyclopeptide.proposal.torch_trajectory_training import TrajectoryRecord, train_trajectory
    import cyclopeptide.proposal.torch_trajectory_training as training

    STOP, ADD, ALT = Action(0), Action(1), Action(2)

GRAPH = UnitGraph(
    (Unit("a", "t", "", ("p",)), Unit("b", "t", "", ("p",))),
    (Edge(Endpoint("a", "p"), Endpoint("b", "p"), "bond"),),
)


def make_model():
    return TorchGraphTransformerProposal(
        1, 3, 1, 1, 1, hidden_dim=4, rules=("bond",),
        edge_order_semantics="ordered", template_ports={"t": ("p",)},
        template_type_ids={"t": 0}, num_layers=1, num_heads=2,
    )


def features(graph, protein, region):
    assert (protein, region) == ("protein", "region")
    n = len(graph.units)
    return (torch.zeros(n, dtype=torch.long), torch.full((n, 1), 0.25),
            torch.tensor([0.5]))


def transition(graph, action):
    return UnitGraph(graph.units + (Unit("added", "t", "", ("p",)),), graph.edges)


def callbacks():
    return ProposalCallbacks(lambda g, p, r: (ADD, ALT, STOP),
                             lambda g, a, p, r: a != STOP or len(g.units) >= 3,
                             transition, lambda *args: None,
                             lambda g: len(g.units) >= 3, STOP)


def record(parent, source, action):
    return TrajectoryRecord(parent, source, Trajectory(GRAPH, (action, STOP),
                                                        "protein", "region"))


def run(model, train=None, val=None, **kwargs):
    if train is None:
        train = [record("train-parent", "train-source", ADD)]
    if val is None:
        val = [record("val-parent", "val-source", ALT)]
    config = dict(learning_rate=0.05, epochs=2, seed=17)
    config.update(kwargs)
    return train_trajectory(model, train, val, callbacks(), features, **config)


def snapshot(model):
    return (copy.deepcopy(model.state_dict()), [m.training for m in model.modules()],
            [None if p.grad is None else p.grad.clone() for p in model.parameters()])


def assert_snapshot(test, model, saved):
    state, flags, grads = saved
    current = model.state_dict()
    test.assertEqual(set(state), set(current))
    for key, value in state.items():
        if isinstance(value, torch.Tensor):
            test.assertTrue(torch.equal(value, current[key]), key)
        else:
            test.assertEqual(value, current[key], key)
    test.assertEqual(flags, [m.training for m in model.modules()])
    parameters = list(model.parameters())
    test.assertEqual(len(grads), len(parameters))
    for grad, param in zip(grads, parameters):
        test.assertTrue((grad is None and param.grad is None) or
                        (grad is not None and param.grad is not None and
                         torch.equal(grad, param.grad)))


def measure(model, records):
    # trajectory_loss uses training mode and restores each module's flags.
    return float(trajectory_loss(copy.deepcopy(model),
                                 [r.trajectory for r in records],
                                 callbacks(), features).detach())


@unittest.skipIf(torch is None, "torch is not installed")
class TestGraphTransformerTrainingContract(unittest.TestCase):
    def setUp(self):
        rng_state = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng_state)

    def test_real_history_selection_and_independent_model(self):
        torch.manual_seed(3)
        model = make_model()
        model.eval()
        model.layers[0].train()
        next(model.parameters()).grad = torch.ones_like(next(model.parameters()))
        saved = snapshot(model)
        train = [record("train-parent", "train-source", ADD)]
        val = [record("val-parent", "val-source", ALT)]
        original_records = copy.deepcopy((train, val))
        rng = torch.get_rng_state().clone()

        result = run(model, train, val)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        assert_snapshot(self, model, saved)
        self.assertEqual((train, val), original_records)
        self.assertIs(type(result.best_model), TorchGraphTransformerProposal)
        self.assertIsNot(result.best_model, model)
        for original, best in zip(model.parameters(), result.best_model.parameters()):
            self.assertIsNot(original, best)
            self.assertNotEqual(original.untyped_storage().data_ptr(),
                                best.untyped_storage().data_ptr())

        # Independently reconstruct each epoch from the actual inputs and SGD,
        # instead of encoding expected trajectory losses or presuming progress.
        replay = copy.deepcopy(model)
        optimizer = torch.optim.SGD((p for p in replay.parameters() if p.requires_grad),
                                    lr=0.05)
        train_history, val_history = [], []
        for epoch in range(3):
            train_history.append(measure(replay, train))
            val_history.append(measure(replay, val))
            if epoch != 2:
                optimizer.zero_grad(set_to_none=True)
                trajectory_loss(replay, [r.trajectory for r in train],
                                callbacks(), features).backward()
                optimizer.step()
        self.assertEqual(len(result.train_losses), 3)
        self.assertEqual(len(result.val_losses), 3)
        for actual, expected in zip(result.train_losses, train_history):
            self.assertTrue(math.isfinite(actual))
            self.assertAlmostEqual(actual, expected, places=6)
        for actual, expected in zip(result.val_losses, val_history):
            self.assertTrue(math.isfinite(actual))
            self.assertAlmostEqual(actual, expected, places=6)
        self.assertEqual(result.best_epoch, result.val_losses.index(min(result.val_losses)))
        self.assertAlmostEqual(measure(result.best_model, val),
                               result.val_losses[result.best_epoch], places=6)
        with torch.no_grad():
            next(result.best_model.parameters()).add_(1)
        assert_snapshot(self, model, saved)

    def test_exact_ties_keep_earliest_computed_validation(self):
        model = make_model()
        # Zero projections and scores make candidate outputs equal initially;
        # the test checks the observed tie rather than assuming a loss decrease.
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
        rng = torch.get_rng_state().clone()
        result = run(model, epochs=3)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(len(result.train_losses), 4)
        self.assertEqual(len(result.val_losses), 4)
        self.assertEqual(len(set(result.val_losses)), 1)
        self.assertEqual(result.best_epoch, 0)
        self.assertAlmostEqual(measure(result.best_model,
                                       [record("v", "w", ALT)]),
                               result.val_losses[0], places=6)

    def test_parent_and_source_overlap_are_rejected(self):
        model = make_model()
        saved = snapshot(model)
        rng = torch.get_rng_state().clone()
        for val, field in ((record("train-parent", "other-source", ALT), "parent_id"),
                           (record("other-parent", "train-source", ALT), "source_id")):
            with self.subTest(field=field):
                with patch.object(training, "trajectory_loss") as loss:
                    with self.assertRaisesRegex(ValueError, field):
                        run(model, val=[val])
                    loss.assert_not_called()
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                assert_snapshot(self, model, saved)

    def test_nonstandard_submodules_overrides_hooks_and_aliases_rejected(self):
        def wrong_type(model):
            model.layers[0].feed_forward[1] = torch.nn.ReLU()

        def root_forward(model):
            model.forward = lambda *args: None

        def root_encode_graph(model):
            model.encode_graph = lambda *args: None

        def root_validate_graph_inputs(model):
            model._validate_graph_inputs = lambda *args: None

        def submodule_forward(model):
            model.layers[0].query.forward = lambda *args: None

        def module_alias(model):
            model.layers[0].norm_ff = model.layers[0].norm_attention

        def parameter_alias(model):
            model.layers[0].norm_ff.weight = model.layers[0].norm_attention.weight

        def shared_storage(model):
            model.layers[0].norm_ff.weight = torch.nn.Parameter(
                model.layers[0].norm_attention.weight.detach())

        def extra_buffer(model):
            model.layers[0].register_buffer("extra", torch.zeros(1))

        cases = (wrong_type, root_forward, root_encode_graph, root_validate_graph_inputs,
                 submodule_forward, module_alias, parameter_alias, shared_storage, extra_buffer)
        for mutate in cases:
            with self.subTest(mutation=mutate.__name__):
                model = make_model()
                mutate(model)
                rng = torch.get_rng_state().clone()
                with patch.object(training, "trajectory_loss") as loss:
                    with self.assertRaisesRegex(ValueError, "Transformer"):
                        run(model)
                    loss.assert_not_called()
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))

        for hook_kind in ("forward", "pre_forward", "parameter"):
            with self.subTest(hook=hook_kind):
                model = make_model()
                if hook_kind == "forward":
                    handle = model.layers[0].register_forward_hook(lambda *args: None)
                elif hook_kind == "pre_forward":
                    handle = model.layers[0].query.register_forward_pre_hook(lambda *args: None)
                else:
                    handle = model.layers[0].query.weight.register_hook(lambda grad: grad)
                try:
                    rng = torch.get_rng_state().clone()
                    with patch.object(training, "trajectory_loss") as loss:
                        with self.assertRaisesRegex(ValueError, "Transformer"):
                            run(model)
                        loss.assert_not_called()
                    self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                finally:
                    handle.remove()

    def test_global_forward_hook_rejected_and_left_registered(self):
        model = make_model()
        saved = snapshot(model)
        rng = torch.get_rng_state().clone()
        called = []
        def hook(*args):
            called.append(True)
        module = torch.nn.modules.module
        handle = module.register_module_forward_hook(hook)
        try:
            with patch.object(training, "trajectory_loss") as loss:
                with self.assertRaisesRegex(ValueError, "global module hooks"):
                    run(model)
                loss.assert_not_called()
            self.assertEqual(called, [])
            self.assertIs(module._global_forward_hooks[handle.id], hook)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            assert_snapshot(self, model, saved)
        finally:
            handle.remove()


if __name__ == "__main__":
    unittest.main()
