import copy
import math
import unittest
from dataclasses import replace

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

from cyclopeptide.chemistry.subgraph import Unit, UnitGraph
from cyclopeptide.proposal.graph import ProposalCallbacks, supervised_cross_entropy

if torch is not None:
    from cyclopeptide.proposal.torch_proposal import Action, TorchGraphProposal
    from cyclopeptide.proposal.torch_edge_proposal import TorchEdgeGraphProposal
    from cyclopeptide.proposal.torch_bound_proposal import TorchBoundGraphProposal
    from cyclopeptide.proposal.torch_trajectory import Trajectory, trajectory_loss
    STOP, ADD, ALT, BLOCKED = (Action(0), Action(1), Action(2), Action(3))
else:
    STOP = ADD = ALT = BLOCKED = None
EMPTY = UnitGraph((), ())


def model_for(version):
    args = (1, 4, 1, 1, 1)
    if version == 1:
        return TorchGraphProposal(*args)
    kwargs = dict(rules=("bond",), edge_order_semantics="ordered")
    if version == 2:
        return TorchEdgeGraphProposal(*args, **kwargs)
    return TorchBoundGraphProposal(*args, **kwargs, template_ports={"t": ()},
                                   template_type_ids={"t": 0})


def features(graph, protein, region):
    assert protein == "protein" and region == "region"
    n = len(graph.units)
    return torch.zeros(n, dtype=torch.long), torch.full((n, 1), 0.25), torch.tensor([0.5])


def candidates(graph, protein, region):
    assert protein == "protein" and region == "region"
    return (BLOCKED, STOP, ALT, ADD) if len(graph.units) % 2 else (ADD, BLOCKED, STOP, ALT)


def transition(graph, action):
    assert action in (ADD, ALT)
    unit = Unit(str(len(graph.units)), "t", "", ())
    return UnitGraph(graph.units + (unit,), graph.edges)


def unused_logits(*args):
    raise AssertionError("unused logits")


def callbacks():
    return ProposalCallbacks(candidates, lambda g, a, p, r: a != BLOCKED,
                             transition, unused_logits, lambda g: len(g.units) >= 2, STOP)


def trajectory(targets=None, initial=EMPTY):
    if targets is None:
        targets = (ADD, ALT, STOP)
    return Trajectory(initial, targets, "protein", "region")


@unittest.skipIf(torch is None, "torch is not installed")
class TestTorchTrajectory(unittest.TestCase):
    def test_loss_matches_scalar_and_has_gradients_and_restores_flags(self):
        for version in (1, 2, 3):
            with self.subTest(version=version):
                torch.manual_seed(24)
                model = model_for(version)
                model.eval()
                model.score.train()
                flags = [module.training for module in model.modules()]
                cb = callbacks()
                t1, t2 = trajectory(), trajectory((ALT, ADD, STOP))
                before = copy.deepcopy((t1, t2))
                seen = []
                handle = model.register_forward_pre_hook(lambda m, a: seen.append(
                    (all(x.training for x in m.modules()), a[0], a[4], a[5].clone())))
                loss = trajectory_loss(model, [t1, t2], cb, features)
                handle.remove()
                self.assertEqual([m.training for m in model.modules()], flags)
                self.assertEqual((t1, t2), before)
                self.assertTrue(all(flag and mask.all() for flag, graph, actions, mask in seen))
                self.assertEqual([len(g.units) for _, g, _, _ in seen], [0, 1, 2, 0, 1, 2])
                self.assertEqual([x[2] for x in seen[:3]], [(ADD, ALT), (ALT, ADD), (ADD, STOP, ALT)])
                self.assertTrue(all(BLOCKED not in item[2] for item in seen))
                loss.backward()
                self.assertTrue(any(p.grad is not None and bool((p.grad != 0).any()) for p in model.parameters()))
                self.assertTrue(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()))

                def scalar_logits(graph, actions, protein, region):
                    with torch.no_grad():
                        return tuple(model(graph, *features(graph, protein, region), actions,
                                           torch.ones(len(actions), dtype=torch.bool)).tolist())
                scalar_cb = replace(cb, logits=scalar_logits)
                expected = sum(supervised_cross_entropy(t.initial, t.target_actions, t.protein, t.region, scalar_cb)
                               for t in (t1, t2)) / 6
                self.assertTrue(math.isclose(loss.item(), expected, rel_tol=1e-6, abs_tol=1e-6))

    def test_common_prefix_and_variable_batch_normalization(self):
        model = model_for(1)
        records = []
        h = model.register_forward_hook(lambda m, a, o: records.append((a[0], a[4], o.detach().clone())))
        trajectory_loss(model, [trajectory((ADD, ADD, STOP))], callbacks(), features)
        first = records[0]
        records.clear()
        trajectory_loss(model, [trajectory((ADD, ALT, STOP))], callbacks(), features)
        h.remove()
        self.assertEqual(first[:2], records[0][:2])
        self.assertTrue(torch.equal(first[2], records[0][2]))
        ts = [trajectory(), trajectory((ALT, STOP), transition(EMPTY, ADD))]
        loss = trajectory_loss(model, ts, callbacks(), features)
        def scalar(graph, actions, protein, region):
            with torch.no_grad():
                return tuple(model(graph, *features(graph, protein, region), actions,
                                   torch.ones(len(actions), dtype=torch.bool)).tolist())
        cb = replace(callbacks(), logits=scalar)
        expected = sum(supervised_cross_entropy(t.initial, t.target_actions, t.protein, t.region, cb) for t in ts) / 5
        self.assertTrue(math.isclose(loss.item(), expected, rel_tol=1e-6, abs_tol=1e-6))

    def test_stop_and_invalid_trajectory(self):
        for targets in ((), (ADD,), (STOP, ADD, STOP), (STOP, STOP), (ADD, STOP)):
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                trajectory_loss(model_for(1), [trajectory(targets)], callbacks(), features)
        cb = callbacks()
        cases = [(replace(cb, candidates=lambda *args: (ADD, ADD, STOP)), trajectory(), "unique"),
                 (cb, trajectory((BLOCKED, ADD, STOP)), "not legal"),
                 (cb, trajectory((Action(1, 0), STOP)), "not legal"),
                 (replace(cb, transition=lambda *args: object()), trajectory(), "UnitGraph")]
        for bad, item, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                trajectory_loss(model_for(1), [item], bad, features)

    def test_batch_failure_and_restoration(self):
        model = model_for(1)
        model.eval()
        model.score.train()
        flags = [m.training for m in model.modules()]
        seen = []
        def counted(graph, protein, region):
            seen.append(len(graph.units))
            return features(graph, protein, region)
        with self.assertRaisesRegex(ValueError, "not legal"):
            trajectory_loss(model, [trajectory(), trajectory((ADD, STOP))], callbacks(), counted)
        self.assertEqual(seen, [0, 1, 2, 0])
        self.assertEqual([m.training for m in model.modules()], flags)
        def fail(*args):
            raise RuntimeError("feature error")
        with self.assertRaisesRegex(RuntimeError, "feature error"):
            trajectory_loss(model, [trajectory()], callbacks(), fail)
        self.assertEqual([m.training for m in model.modules()], flags)
        model.score.train = lambda mode=True: model.score
        with self.assertRaisesRegex(ValueError, "override"):
            trajectory_loss(model, [trajectory()], callbacks(), features)

    def test_guards(self):
        model = model_for(1)
        cb = callbacks()
        cases = [(replace(cb, stop_action=ADD), trajectory(), "stop_action"),
                 (replace(cb, stop_action=Action(False)), trajectory(), "stop_action"),
                 (cb, trajectory((Action(True), ADD, STOP)), "target must be an Action"),
                 (replace(cb, legal=lambda *args: 1), trajectory(), "bool"),
                 (replace(cb, validate_complete=lambda g: False), trajectory(), "not legal")]
        for bad, item, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                trajectory_loss(model, [item], bad, features)
        with torch.no_grad(), self.assertRaisesRegex(ValueError, "autograd"):
            trajectory_loss(model, [trajectory()], cb, features)
        with self.assertRaisesRegex(ValueError, "nonempty"):
            trajectory_loss(model, [], cb, features)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        def grad_features(graph, protein, region):
            ids, nodes, condition = features(graph, protein, region)
            return ids, nodes.requires_grad_(), condition
        with self.assertRaisesRegex(ValueError, "trainable parameter"):
            trajectory_loss(model, [trajectory()], cb, grad_features)

    def test_rejects_spoofed_action_targets_and_legal_candidates(self):
        class SpoofAction(Action):
            def __eq__(self, other):
                return other == ADD

            def __hash__(self):
                return hash(ADD)

        spoof = SpoofAction(3)
        self.assertTrue(spoof == ADD)
        cb = callbacks()
        with self.assertRaisesRegex(ValueError, "target must be an Action"):
            trajectory_loss(model_for(1), [trajectory((spoof, ADD, STOP))], cb, features)
        for candidate in (spoof, Action(True), Action(1, True)):
            bad = replace(cb, candidates=lambda *args: (candidate, ALT, STOP))
            with self.subTest(candidate=candidate), self.assertRaisesRegex(ValueError, "legal candidates must be exact Action"):
                trajectory_loss(model_for(1), [trajectory()], bad, features)

    def test_extreme_mean_and_gradients(self):
        class FixedLogits(TorchGraphProposal):
            def __init__(self, magnitude, dtype):
                super().__init__(1, 4, 1, 1, 1)
                self.double() if dtype == torch.float64 else self.float()
                self.magnitude = torch.nn.Parameter(torch.tensor(magnitude, dtype=dtype))
            def forward(self, graph, ids, nodes, condition, actions, mask):
                values = [-self.magnitude if (action == ADD if not graph.units else action == STOP)
                          else self.magnitude * 0 for action in actions]
                return torch.stack(values)
        cb = replace(callbacks(), candidates=lambda *args: (ADD, STOP),
                     validate_complete=lambda g: True)
        for dtype, magnitude in ((torch.float32, 2e38), (torch.float64, 1e308)):
            with self.subTest(dtype=dtype):
                model = FixedLogits(magnitude, dtype)
                loss = trajectory_loss(model, [trajectory((ADD, STOP))], cb, features)
                self.assertEqual(loss.dtype, dtype)
                self.assertTrue(torch.isfinite(loss).item())
                self.assertTrue(math.isclose(loss.item(), magnitude, rel_tol=1e-6))
                loss.backward()
                self.assertTrue(torch.isfinite(model.magnitude.grad).item())
                self.assertTrue(math.isclose(model.magnitude.grad.item(), 1.0, rel_tol=1e-6))
        class Overflow(FixedLogits):
            def forward(self, graph, ids, nodes, condition, actions, mask):
                return torch.stack([-self.magnitude, self.magnitude])
        with self.assertRaisesRegex(ValueError, "finite range"):
            trajectory_loss(Overflow(3e38, torch.float32), [trajectory((ADD, STOP))], cb, features)
