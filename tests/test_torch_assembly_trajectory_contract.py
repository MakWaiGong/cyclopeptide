"""Synthetic teacher-forcing contracts; no claim of chemical validity.

The fake ports, rules, permissive semantic callbacks and controlled scorer
logits test bookkeeping and differentiation, not real molecular chemistry.
"""

import math
import unittest
from dataclasses import FrozenInstanceError
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from cyclopeptide.chemistry.subgraph import Endpoint, Unit
    from cyclopeptide.proposal.assembly_proposal import STOP, AssemblyProposalCallbacks
    from cyclopeptide.proposal.backbone_assembly import (
        AppendResidue, CloseMacrocycle, apply_assembly_action, start_assembly,
    )
    from cyclopeptide.proposal.torch_assembly_scorer import TorchAssemblyActionScorer
    from cyclopeptide.proposal.torch_assembly_trajectory import (
        AssemblyTrajectory, assembly_trajectory_loss,
    )
    from cyclopeptide.proposal.torch_graph_transformer import TorchGraphTransformerProposal


@unittest.skipIf(torch is None, "PyTorch is not installed")
class AssemblyTrajectoryContractTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.random.fork_rng(devices=[])
        self.rng.__enter__()
        self.addCleanup(self.rng.__exit__, None, None, None)
        torch.random.default_generator.manual_seed(817)
        self.ports = ("in", "out", "link", "extra")
        self.protein, self.region = object(), object()
        self.initial = start_assembly(self.unit("a"))
        self.initial = apply_assembly_action(self.initial, self.append("a", "b"))
        self.chosen = self.append("b", "c")
        self.other = self.append("b", "d")
        self.illegal = self.append("a", "e")
        self.prefix = apply_assembly_action(self.initial, self.chosen)
        self.bridge = CloseMacrocycle(Endpoint("a", "link"), Endpoint("c", "link"),
                                      "r", "disulfide_bridge")
        self.head = CloseMacrocycle(Endpoint("a", "link"), Endpoint("c", "link"),
                                    "r", "head_to_tail")
        self.closed = apply_assembly_action(self.prefix, self.bridge)
        self.head_closed = apply_assembly_action(self.prefix, self.head)
        self.extend = self.append("c", "d")
        self.weight_index = {self.other: 0, self.chosen: 1, self.bridge: 2,
                             self.head: 3, self.extend: 0, STOP: 1}

    def unit(self, name):
        return Unit(name, "A", "L", self.ports)

    def append(self, previous, name):
        return AppendResidue(self.unit(name), Endpoint(previous, "out"),
                             Endpoint(name, "in"), "r")

    def model(self):
        encoder = TorchGraphTransformerProposal(
            1, 2, 2, 2, 4, 8, rules=("r",), edge_order_semantics="undirected",
            template_ports={"A": self.ports},
            template_type_ids={"A": 0}, num_layers=1, num_heads=2)
        model = TorchAssemblyActionScorer(
            encoder, stereovariant_ids={("A", "L"): 0},
            closure_policies={("r", "head_to_tail"): "ordered",
                              ("r", "disulfide_bridge"): "ordered"},
            head_hidden_dim=4)
        with torch.no_grad():
            model.head[2].weight[0].copy_(torch.tensor([0., math.log(2), math.log(3), math.log(4)]))
        return model

    def candidates(self, state, protein, region):
        self.assertIs(protein, self.protein)
        self.assertIs(region, self.region)
        if state == self.initial:
            return (self.illegal, self.other, STOP, self.chosen)
        if state == self.prefix:
            return (self.bridge, self.head, STOP)
        if state == self.closed:
            return (self.extend, STOP)
        if state == self.head_closed:
            return (self.extend, STOP)  # head-to-tail masks the append
        return ()

    def callbacks(self, **overrides):
        def forbidden_logits(*args):
            raise AssertionError("teacher forcing must not call scalar callback logits")
        values = dict(candidates=self.candidates,
                      equivalence_key=lambda s, a, p, r: a,
                      legal=lambda s, a, p, r: True,
                      logits=forbidden_logits,
                      edge_semantics=lambda *args: True,
                      graph_semantics=lambda *args: True,
                      backbone_direction=lambda *args: True)
        values.update(overrides)
        return AssemblyProposalCallbacks(**values)

    def features(self, state, protein, region):
        self.assertIs(protein, self.protein)
        self.assertIs(region, self.region)
        # Each row corresponds only to a node already present in this state.
        n = len(state.graph.units)
        return (torch.zeros(n, dtype=torch.long), torch.zeros(n, 2), torch.zeros(2))

    def trajectory(self, initial=None, actions=None):
        return AssemblyTrajectory(self.initial if initial is None else initial,
                                  (self.chosen, self.bridge, STOP) if actions is None else actions,
                                  self.protein, self.region)

    def controlled_forward(self, calls):
        indices = self.weight_index
        def forward(model, state, type_ids, node_features, condition, actions, mask):
            calls.append((state, tuple(actions), mask.detach().clone(),
                          tuple(type_ids.shape), tuple(node_features.shape),
                          tuple(module.training for module in model.modules())))
            return torch.stack([model.head[2].weight[0, indices[a]] for a in actions])
        return forward

    def test_exact_step_average_order_replay_stop_and_backward(self):
        model, calls, feature_states = self.model(), [], []
        before = tuple(m.training for m in model.modules())
        def features(state, protein, region):
            feature_states.append(state)
            return self.features(state, protein, region)
        trajectories = (self.trajectory(), self.trajectory(self.head_closed, (STOP,)))
        with patch.object(TorchAssemblyActionScorer, "forward", self.controlled_forward(calls)):
            loss = assembly_trajectory_loss(model, trajectories, self.callbacks(), features)
        # Independent probabilities: 2/(1+2), 3/(3+4), 2/(1+2), 1.
        # Four decisions, not a mean of two trajectory means. STOP is a decision.
        expected = (-math.log(2 / 3) - math.log(3 / 7) - math.log(2 / 3)) / 4
        self.assertEqual(loss.ndim, 0)
        self.assertAlmostEqual(loss.item(), expected, places=6)
        self.assertEqual([c[0] for c in calls],
                         [self.initial, self.prefix, self.closed, self.head_closed])
        self.assertEqual([c[1] for c in calls],
                         [(self.other, self.chosen), (self.bridge, self.head),
                          (self.extend, STOP), (STOP,)])
        self.assertEqual(feature_states, [self.initial, self.prefix, self.closed, self.head_closed])
        self.assertEqual([c[3] for c in calls], [(2,), (3,), (3,), (3,)])
        self.assertEqual([c[4] for c in calls], [(2, 2), (3, 2), (3, 2), (3, 2)])
        for call in calls:
            self.assertEqual(call[2].dtype, torch.bool)
            self.assertTrue(call[2].all().item())
            self.assertTrue(all(call[5]))
        self.assertEqual(tuple(m.training for m in model.modules()), before)
        self.assertTrue(loss.requires_grad)
        loss.backward()
        grad = model.head[2].weight.grad[0]
        # Independent analytic gradient of the four-decision mean.
        expected_grad = torch.tensor([1/6, -1/6, -1/7, 1/7])
        torch.testing.assert_close(grad, expected_grad, atol=1e-6, rtol=1e-6)
        self.assertEqual(self.initial.n_to_c_unit_ids, ("a", "b"))

    def test_future_target_not_exposed_to_features(self):
        # Two different valid futures share the exact prefix; features get only
        # the current state and the same external conditioning, never a target.
        observed = []
        def features(state, protein, region):
            observed.append((state, protein, region))
            return self.features(state, protein, region)
        cb = self.callbacks()
        for closing in (self.bridge, self.head):
            with patch.object(TorchAssemblyActionScorer, "forward", self.controlled_forward([])):
                assembly_trajectory_loss(self.model(), (self.trajectory(actions=(self.chosen, closing, STOP)),), cb, features)
        self.assertEqual(observed[0], observed[3])
        self.assertEqual(observed[1], observed[4])
        self.assertEqual(observed[0][0].n_to_c_unit_ids, ("a", "b"))
        self.assertEqual(observed[1][0].n_to_c_unit_ids, ("a", "b", "c"))
        self.assertIs(observed[0][1], self.protein)
        self.assertIs(observed[0][2], self.region)

    def test_rejects_missing_premature_illegal_and_unknown_targets(self):
        unknown = self.append("b", "z")
        for actions in ((), (self.chosen, self.bridge), (STOP,),
                        (self.chosen, STOP, self.bridge), (self.illegal, STOP),
                        (unknown, STOP)):
            with self.subTest(actions=actions):
                with patch.object(TorchAssemblyActionScorer, "forward", self.controlled_forward([])):
                    with self.assertRaises(ValueError):
                        assembly_trajectory_loss(self.model(), (self.trajectory(actions=actions),),
                                                 self.callbacks(), self.features)
        # Candidate present but denied by policy must not become a target.
        with patch.object(TorchAssemblyActionScorer, "forward", self.controlled_forward([])):
            with self.assertRaises(ValueError):
                assembly_trajectory_loss(self.model(), (self.trajectory(),),
                    self.callbacks(legal=lambda s, a, p, r: a != self.chosen), self.features)

    def test_equal_but_forged_nested_values_do_not_match_target(self):
        class Text(str):
            pass
        # Python equality treats str subclasses and bool/int alike; neither is
        # an exact structural target. Mutating a frozen synthetic value here is
        # deliberate adversarial input, not a normal object construction.
        forged_text = AppendResidue(self.chosen.unit, self.chosen.c_endpoint,
                                    self.chosen.new_endpoint, Text("r"))
        forged_unit = self.unit("c")
        object.__setattr__(forged_unit, "is_residue", 1)
        forged_bool = AppendResidue(forged_unit, self.chosen.c_endpoint,
                                    self.chosen.new_endpoint, "r")
        for forged in (forged_text, forged_bool):
            self.assertEqual(forged, self.chosen)
            with self.subTest(forged=forged):
                with patch.object(TorchAssemblyActionScorer, "forward", self.controlled_forward([])):
                    with self.assertRaises(ValueError):
                        assembly_trajectory_loss(self.model(),
                            (self.trajectory(actions=(forged, self.bridge, STOP)),),
                            self.callbacks(), self.features)

    def test_equivalence_key_cannot_substitute_for_exact_target(self):
        # An absent target may share the caller's declared key with a candidate;
        # a key is not an authorization to rewrite the supervised label.
        cb = self.callbacks(equivalence_key=lambda s, a, p, r: "same",
                            candidates=lambda s, p, r: (self.other,))
        with patch.object(TorchAssemblyActionScorer, "forward", self.controlled_forward([])):
            with self.assertRaises(ValueError):
                assembly_trajectory_loss(self.model(), (self.trajectory(),), cb, self.features)

        # Nor may two candidates collapse under a forged equivalence key.
        cb = self.callbacks(equivalence_key=lambda s, a, p, r: "same",
                            candidates=lambda s, p, r: (self.other, self.chosen))
        with patch.object(TorchAssemblyActionScorer, "forward", self.controlled_forward([])):
            with self.assertRaises(ValueError):
                assembly_trajectory_loss(self.model(), (self.trajectory(),), cb, self.features)

    def test_real_scorer_and_node_feature_gradient_path(self):
        # Connectivity and finite gradients only: these zero-valued synthetic
        # features do not establish a nonzero or useful learning signal.
        model = self.model()
        feature_leaves = []
        def features(state, protein, region):
            types, nodes, condition = self.features(state, protein, region)
            nodes.requires_grad_()
            feature_leaves.append(nodes)
            return types, nodes, condition
        loss = assembly_trajectory_loss(model, (self.trajectory(),), self.callbacks(), features)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(loss.requires_grad)
        loss.backward()
        self.assertIsNotNone(model.encoder.node_encoder.weight.grad)
        self.assertTrue(torch.isfinite(model.encoder.node_encoder.weight.grad).all().item())
        self.assertEqual(len(feature_leaves), 3)
        for leaf in feature_leaves:
            self.assertIsNotNone(leaf.grad)
            self.assertTrue(torch.isfinite(leaf.grad).all().item())

    def test_distinct_new_unit_ids_have_no_scorer_preference(self):
        # The two legal actions differ only in the new unit ID and its matching
        # new endpoint. Caller equivalence keys keep them distinct; this does
        # not imply equivalent successors or permission to merge candidates.
        model = self.model()
        model.eval()
        types, features, condition = self.features(self.initial, self.protein, self.region)
        mask = torch.tensor([True, True])
        logits = model(self.initial, types, features, condition,
                       (self.other, self.chosen), mask)
        torch.testing.assert_close(logits[0], logits[1], rtol=0, atol=0)
        # Supervision prefers the second ID, but identical scored features make
        # that preference's two-way CE have zero parameter gradient.
        loss = torch.nn.functional.cross_entropy(logits.unsqueeze(0), torch.tensor([1]))
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        gradients = torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)
        self.assertTrue(any(g is not None for g in gradients))
        for grad in gradients:
            if grad is not None:
                self.assertTrue(torch.isfinite(grad).all().item())
                torch.testing.assert_close(grad, torch.zeros_like(grad), rtol=0, atol=1e-7)

    def test_stop_is_rechecked_and_rejection_propagates(self):
        seen = []
        def graph(state, protein, region):
            # Stateful probe solely to distinguish admission from fresh recheck;
            # production callbacks must be pure and deterministic.
            seen.append(state)
            return len(seen) == 1
        model = self.model()
        with patch.object(TorchAssemblyActionScorer, "forward", self.controlled_forward([])):
            with self.assertRaises(ValueError):
                assembly_trajectory_loss(model, (self.trajectory(self.head_closed, (STOP,)),),
                    self.callbacks(graph_semantics=graph), self.features)
        self.assertEqual(seen, [self.head_closed, self.head_closed])
        self.assertTrue(all(s is self.head_closed for s in seen))

    def test_training_flags_restored_on_success_and_callback_exception(self):
        for fail in (False, True):
            model = self.model()
            model.eval()
            model.encoder.layers[0].train()
            before = tuple(m.training for m in model.modules())
            calls = []
            def features(state, protein, region):
                if fail:
                    raise RuntimeError("synthetic feature failure")
                return self.features(state, protein, region)
            with self.subTest(fail=fail), patch.object(
                    TorchAssemblyActionScorer, "forward", self.controlled_forward(calls)):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "synthetic feature failure"):
                        assembly_trajectory_loss(model, (self.trajectory(),), self.callbacks(), features)
                else:
                    assembly_trajectory_loss(model, (self.trajectory(),), self.callbacks(), features)
                    self.assertTrue(all(all(call[5]) for call in calls))
            self.assertEqual(tuple(m.training for m in model.modules()), before)

    def test_training_flags_restored_when_scorer_raises_after_first_step(self):
        model = self.model()
        model.eval()
        model.encoder.layers[0].train()
        before = tuple(m.training for m in model.modules())
        calls = []
        controlled = self.controlled_forward(calls)
        def forward(*args):
            if calls:
                raise RuntimeError("synthetic scorer failure")
            return controlled(*args)
        with patch.object(TorchAssemblyActionScorer, "forward", forward):
            with self.assertRaisesRegex(RuntimeError, "synthetic scorer failure"):
                assembly_trajectory_loss(model, (self.trajectory(),), self.callbacks(), self.features)
        self.assertEqual(len(calls), 1)
        self.assertTrue(all(calls[0][5]))
        self.assertEqual(tuple(m.training for m in model.modules()), before)

    def test_grad_mode_frozen_model_and_exact_type_are_rejected(self):
        model = self.model()
        before = tuple(m.training for m in model.modules())
        with torch.no_grad(), self.assertRaises(ValueError):
            assembly_trajectory_loss(model, (self.trajectory(),), self.callbacks(), self.features)
        self.assertEqual(tuple(m.training for m in model.modules()), before)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        with self.assertRaises(ValueError):
            assembly_trajectory_loss(model, (self.trajectory(),), self.callbacks(), self.features)
        self.assertEqual(tuple(m.training for m in model.modules()), before)
        with self.assertRaises(ValueError):
            assembly_trajectory_loss(torch.nn.Linear(1, 1), (self.trajectory(),),
                                     self.callbacks(), self.features)

    def test_trajectory_is_frozen(self):
        trajectory = self.trajectory()
        with self.assertRaises(FrozenInstanceError):
            trajectory.initial = self.head_closed


if __name__ == "__main__":
    unittest.main()
