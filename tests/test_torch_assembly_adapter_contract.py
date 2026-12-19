"""Synthetic adapter contracts; these do not validate chemistry or provenance."""

import unittest
from random import Random
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from cyclopeptide.chemistry.single_macrocycle import EdgeRole
    from cyclopeptide.chemistry.subgraph import Edge, Endpoint, Unit, UnitGraph
    from cyclopeptide.proposal.assembly_proposal import (
        AssemblyProposalCallbacks, AssemblyProposalStatus,
        assembly_masked_distribution, propose_assembly,
    )
    from cyclopeptide.proposal.backbone_assembly import (
        AppendResidue, AssemblyState, CloseMacrocycle,
    )
    from cyclopeptide.proposal.torch_assembly_adapter import TorchAssemblyLogits
    from cyclopeptide.proposal.torch_assembly_scorer import TorchAssemblyActionScorer
    from cyclopeptide.proposal.torch_graph_transformer import TorchGraphTransformerProposal


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TorchAssemblyAdapterContractTests(unittest.TestCase):
    def setUp(self):
        # Model construction consumes random values; preserve the caller's CPU RNG.
        rng = torch.random.fork_rng(devices=[])
        rng.__enter__()
        self.addCleanup(rng.__exit__, None, None, None)
        torch.random.default_generator.manual_seed(9472)
        ports = ("p0", "p1", "p2", "p3")
        units = tuple(Unit(name, "A", "L", ports) for name in ("a", "b", "c"))
        edges = (Edge(Endpoint("a", "p0"), Endpoint("b", "p0"), "r"),
                 Edge(Endpoint("b", "p1"), Endpoint("c", "p0"), "r"))
        self.state = AssemblyState(
            UnitGraph(units, edges), ("a", "b", "c"),
            tuple(EdgeRole(edge.first, edge.second, "backbone") for edge in edges),
        )
        self.close = CloseMacrocycle(Endpoint("a", "p1"), Endpoint("c", "p1"),
                                     "r", "head_to_tail")
        self.append = AppendResidue(Unit("d", "A", "L", ports),
                                    Endpoint("c", "p1"), Endpoint("d", "p0"), "r")
        self.denied = AppendResidue(Unit("e", "A", "L", ports),
                                    Endpoint("c", "p1"), Endpoint("e", "p0"), "r")
        encoder = TorchGraphTransformerProposal(
            1, 2, 2, 2, 4, 8, rules=("r",), edge_order_semantics="undirected",
            template_ports={"A": ports}, template_type_ids={"A": 0},
            num_layers=1, num_heads=2,
        )
        self.model = TorchAssemblyActionScorer(
            encoder, stereovariant_ids={("A", "L"): 0},
            closure_policies={("r", "head_to_tail"): "ordered"}, head_hidden_dim=4,
        )
        self.types = torch.tensor([0, 0, 0], dtype=torch.long)
        self.nodes = torch.tensor([[0.2, -0.4], [0.7, 0.3], [-0.6, 0.8]],
                                  requires_grad=True)
        self.condition = torch.tensor([0.1, -0.2])
        self.protein, self.region = object(), object()

    def feature_values(self, state, protein, region):
        return self.types, self.nodes, self.condition

    def mixed_modes(self):
        self.model.train()
        self.model.encoder.eval()
        self.model.encoder.type_embedding.train()
        return tuple((module, module.training) for module in self.model.modules())

    def assert_modes(self, flags):
        for module, flag in flags:
            self.assertIs(module.training, flag)

    def test_identity_order_mask_no_grad_and_restoration(self):
        flags = self.mixed_modes()
        seen_features, seen_model = [], []
        actions = [self.append, self.close]

        def features(state, protein, region):
            seen_features.append((state, protein, region, torch.is_grad_enabled(),
                                  tuple(module.training for module, _ in flags)))
            return self.feature_values(state, protein, region)

        def observe(_module, args):
            seen_model.append((args, torch.is_grad_enabled(),
                               tuple(module.training for module, _ in flags)))

        handle = self.model.register_forward_pre_hook(observe)
        self.addCleanup(handle.remove)
        adapter = TorchAssemblyLogits(self.model, features)
        with torch.enable_grad():
            values = adapter(self.state, actions, self.protein, self.region)
        self.assertEqual(len(seen_features), 1)
        state, protein, region, grad, modes = seen_features[0]
        self.assertIs(state, self.state)
        self.assertIs(state.graph, self.state.graph)
        self.assertEqual(state.n_to_c_unit_ids, ("a", "b", "c"))
        self.assertEqual(state.roles, self.state.roles)
        self.assertIs(protein, self.protein)
        self.assertIs(region, self.region)
        self.assertFalse(grad)
        self.assertFalse(any(modes))
        self.assertEqual(len(seen_model), 1)
        args, grad, modes = seen_model[0]
        self.assertIs(args[0], self.state)
        self.assertIs(args[1], self.types)
        self.assertIs(args[2], self.nodes)
        self.assertIs(args[3], self.condition)
        self.assertIs(args[4], actions)
        self.assertEqual(args[4], [self.append, self.close])
        self.assertEqual(args[5].dtype, torch.bool)
        self.assertEqual(args[5].device, self.model.encoder.type_embedding.weight.device)
        self.assertEqual(args[5].tolist(), [True, True])
        self.assertFalse(grad)
        self.assertFalse(any(modes))
        self.assertEqual(len(values), 2)
        self.assertTrue(all(type(value) is float for value in values))
        self.assertIsNone(self.nodes.grad)
        self.assertIsNone(self.condition.grad)
        self.assert_modes(flags)

    def test_restore_mixed_modes_after_feature_or_scorer_exception(self):
        for phase in ("features", "scorer"):
            with self.subTest(phase=phase):
                flags = self.mixed_modes()

                def features(state, protein, region):
                    self.assertFalse(torch.is_grad_enabled())
                    self.assertFalse(any(module.training for module, _ in flags))
                    if phase == "features":
                        raise RuntimeError("feature failure")
                    return self.feature_values(state, protein, region)

                def fail(*args):
                    self.assertFalse(torch.is_grad_enabled())
                    self.assertFalse(any(module.training for module, _ in flags))
                    raise RuntimeError("scorer failure")

                message = "feature failure" if phase == "features" else "scorer failure"
                with patch.object(self.model, "forward", side_effect=fail):
                    with self.assertRaisesRegex(RuntimeError, message):
                        TorchAssemblyLogits(self.model, features)(
                            self.state, [self.close], self.protein, self.region)
                self.assert_modes(flags)

    def test_output_preserves_scorer_order_without_softmax(self):
        output = torch.tensor([2.0, -3.0], requires_grad=True)
        with patch.object(self.model, "forward", return_value=output):
            values = TorchAssemblyLogits(self.model, self.feature_values)(
                self.state, [self.append, self.close], self.protein, self.region)
        self.assertEqual(values, (2.0, -3.0))
        self.assertTrue(all(type(value) is float for value in values))
        self.assertIsNone(output.grad)

    def test_grad_condition_rejected_and_modes_restored(self):
        flags = self.mixed_modes()
        self.condition.requires_grad_()
        adapter = TorchAssemblyLogits(self.model, self.feature_values)
        with self.assertRaisesRegex(ValueError, "condition must be a detached external descriptor"):
            adapter(self.state, [self.close], self.protein, self.region)
        self.assertTrue(self.condition.requires_grad)
        self.assertIsNone(self.condition.grad)
        self.assert_modes(flags)

    def test_rejects_invalid_outputs_and_restores_modes(self):
        invalid = (
            [1.0, 2.0],
            torch.tensor([1, 2]),
            torch.tensor([True, False]),
            torch.tensor([1 + 2j, 0j]),
            torch.tensor(1.0),
            torch.tensor([1.0]),
            torch.tensor([[1.0, 2.0]]),
            torch.tensor([float("nan"), 0.0]),
            torch.tensor([float("inf"), 0.0]),
            torch.tensor([float("-inf"), 0.0]),
        )
        for output in invalid:
            with self.subTest(output=output):
                flags = self.mixed_modes()
                with patch.object(self.model, "forward", return_value=output):
                    with self.assertRaisesRegex(ValueError, "finite floating Tensor"):
                        TorchAssemblyLogits(self.model, self.feature_values)(
                            self.state, (self.close, self.append), self.protein, self.region)
                self.assert_modes(flags)

    def test_rejects_invalid_direct_candidates_and_replaced_train(self):
        adapter = TorchAssemblyLogits(self.model, self.feature_values)
        for actions in ((), [], None, iter((self.close,))):
            with self.subTest(actions=actions), self.assertRaisesRegex(ValueError, "legal_actions"):
                adapter(self.state, actions, self.protein, self.region)
        flags = self.mixed_modes()
        with patch.object(self.model.encoder, "train", lambda mode=True: self.model.encoder):
            with self.assertRaisesRegex(ValueError, "override or replace train"):
                adapter(self.state, [self.close], self.protein, self.region)
        self.assert_modes(flags)

    def test_sampler_passes_filtered_order_to_real_scorer(self):
        calls = []

        def features(state, protein, region):
            calls.append((state, protein, region))
            return self.feature_values(state, protein, region)

        seen_actions = []
        handle = self.model.register_forward_pre_hook(
            lambda _module, args: seen_actions.append(args[4]))
        self.addCleanup(handle.remove)
        # Equal logits make the expected distribution independent of initialization.
        with torch.no_grad():
            self.model.head[2].weight.zero_()
            self.model.head[2].bias.zero_()
        callbacks = AssemblyProposalCallbacks(
            candidates=lambda state, protein, region: (self.denied, self.append, self.close),
            equivalence_key=lambda state, action, protein, region: action,
            legal=lambda state, action, protein, region: action != self.denied,
            logits=TorchAssemblyLogits(self.model, features),
            edge_semantics=lambda *args: True,
            graph_semantics=lambda *args: True,
            backbone_direction=lambda *args: True,
        )
        actions, probabilities = assembly_masked_distribution(
            self.state, self.protein, self.region, callbacks)
        self.assertEqual(actions, (self.append, self.close))
        self.assertEqual(probabilities, (0.5, 0.5))
        result = propose_assembly(self.state, self.protein, self.region,
                                  callbacks, Random(0), max_steps=1)
        self.assertEqual(result.status, AssemblyProposalStatus.MAX_STEPS)
        self.assertEqual(result.steps[0].actions, (self.append, self.close))
        self.assertEqual(result.steps[0].probabilities, (0.5, 0.5))
        self.assertIn(result.steps[0].selected, actions)
        self.assertEqual(seen_actions, [actions, actions])
        self.assertEqual(len(calls), 2)
        for state, protein, region in calls:
            self.assertIs(state, self.state)
            self.assertIs(protein, self.protein)
            self.assertIs(region, self.region)


if __name__ == "__main__":
    unittest.main()
