import math
import random
import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cyclopeptide.chemistry.subgraph import Unit, UnitGraph
from cyclopeptide.proposal import (ProposalCallbacks, ProposalStatus, legal_actions,
                                  masked_distribution, propose_graph, supervised_cross_entropy)


EMPTY = UnitGraph((), ())


def callbacks():
    def transition(graph, action):
        return UnitGraph(graph.units + (Unit(str(len(graph.units)), action, "", ()),), ())

    return ProposalCallbacks(
        candidates=lambda graph, p, r: ("A", "B", "illegal", "stop"),
        legal=lambda graph, action, p, r: action != "illegal" and (action == "stop" or len(graph.units) < 3),
        transition=transition,
        logits=lambda graph, actions, p, r: tuple({"A": p, "B": r, "stop": 0}[a] for a in actions),
        validate_complete=lambda graph: len(graph.units) >= 1,
        stop_action="stop",
    )


class GraphProposalTests(unittest.TestCase):
    def test_mask_and_conditioned_softmax(self):
        cb = callbacks()
        actions, probs = masked_distribution(EMPTY, math.log(3), 0, cb)
        self.assertEqual(actions, ("A", "B"))
        self.assertAlmostEqual(probs[0], 0.75)
        self.assertAlmostEqual(probs[1], 0.25)
        self.assertEqual(legal_actions(EMPTY, 0, 0, cb), ("A", "B"))
        graph = cb.transition(EMPTY, "A")
        self.assertEqual(legal_actions(graph, 0, 0, cb), ("A", "B", "stop"))

    def test_reproducible_and_never_illegal(self):
        cb = callbacks()
        first, second = random.Random(123), random.Random(123)
        left = [propose_graph(EMPTY, 0, 0, cb, first, 4) for _ in range(100)]
        right = [propose_graph(EMPTY, 0, 0, cb, second, 4) for _ in range(100)]
        self.assertEqual(left, right)
        for result in left:
            self.assertEqual(result.status, ProposalStatus.SUCCESS)
            self.assertNotIn("illegal", result.actions)
            self.assertEqual(result.actions[-1], "stop")
            self.assertTrue(result.complete_graph_valid)

    def test_empty_mask_and_budget_call_complete_validation(self):
        calls = []
        cb = replace(callbacks(), candidates=lambda g, p, r: (),
                     validate_complete=lambda g: calls.append(g) or False,
                     logits=lambda *args: self.fail("logits called for empty mask"))
        result = propose_graph(EMPTY, 0, 0, cb, random.Random(1), 5)
        self.assertEqual(result.status, ProposalStatus.NO_LEGAL_ACTIONS)
        self.assertFalse(result.complete_graph_valid)
        self.assertEqual(calls, [EMPTY])
        calls.clear()
        result = propose_graph(EMPTY, 0, 0, cb, random.Random(1), 0)
        self.assertEqual(result.status, ProposalStatus.MAX_STEPS)
        self.assertEqual(calls, [EMPTY])

    def test_complete_validation_rechecked_at_stop(self):
        checks = iter([True, False])
        cb = replace(callbacks(), candidates=lambda *args: ("stop",),
                     validate_complete=lambda graph: next(checks))
        result = propose_graph(EMPTY, 0, 0, cb, random.Random(1), 1)
        self.assertEqual(result.status, ProposalStatus.INVALID_COMPLETE_GRAPH)
        self.assertFalse(result.complete_graph_valid)

    def test_nonterminal_budget_and_valid_dead_end_are_not_success(self):
        cb = replace(callbacks(), candidates=lambda *args: ("A",),
                     validate_complete=lambda graph: bool(graph.units))
        result = propose_graph(EMPTY, 0, 0, cb, random.Random(2), 1)
        self.assertEqual(result.status, ProposalStatus.MAX_STEPS)
        self.assertEqual(result.actions, ("A",))
        self.assertTrue(result.complete_graph_valid)
        dead_end = replace(cb, candidates=lambda *args: ())
        result = propose_graph(result.graph, 0, 0, dead_end, random.Random(2), 1)
        self.assertEqual(result.status, ProposalStatus.NO_LEGAL_ACTIONS)
        self.assertTrue(result.complete_graph_valid)

    def test_cross_entropy_sums_teacher_forced_decisions(self):
        cb = callbacks()
        loss = supervised_cross_entropy(EMPTY, ("A", "stop"), 0, 0, cb)
        self.assertAlmostEqual(loss, math.log(2) + math.log(3))
        loss2 = supervised_cross_entropy(EMPTY, ("B", "stop"), math.log(3), 0, cb)
        self.assertAlmostEqual(loss2, math.log(4) + math.log(5))
        for actions in ((), ("stop",), ("illegal", "stop"), ("A",), ("A", "stop", "stop")):
            with self.subTest(actions=actions), self.assertRaises(ValueError):
                supervised_cross_entropy(EMPTY, actions, 0, 0, cb)

    def test_extreme_logits_and_tiny_loss(self):
        cb = replace(callbacks(), candidates=lambda *args: ("A", "B", "stop"),
                     validate_complete=lambda g: True,
                     logits=lambda g, acts, p, r: tuple({"A": 1000, "B": -1000, "stop": 0}[a] for a in acts))
        self.assertAlmostEqual(supervised_cross_entropy(EMPTY, ("B", "stop"), 0, 0, cb), 3000)
        probs = masked_distribution(EMPTY, 0, 0, cb)[1]
        self.assertEqual(probs, (1.0, 0.0, 0.0))
        tiny = replace(cb, candidates=lambda *args: ("stop", "B"),
                       logits=lambda *args: (0.0, -40.0))
        self.assertGreater(supervised_cross_entropy(EMPTY, ("stop",), 0, 0, tiny), 0)

    def test_strict_validation(self):
        cb = callbacks()
        bad_callbacks = [
            replace(cb, candidates=lambda *args: ("A", "A")),
            replace(cb, candidates=lambda *args: (["A"],)),
            replace(cb, legal=lambda *args: 1),
            replace(cb, logits=lambda *args: (float("nan"), 1)),
            replace(cb, logits=lambda *args: (float("inf"), 1)),
            replace(cb, logits=lambda *args: (True, 1)),
            replace(cb, logits=lambda *args: (1,)),
            replace(cb, validate_complete=lambda *args: 1),
        ]
        for bad in bad_callbacks:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                masked_distribution(EMPTY, 0, 0, bad)
        for steps in (-1, True, 0.5):
            with self.assertRaises(ValueError):
                propose_graph(EMPTY, 0, 0, cb, random.Random(0), steps)
        with self.assertRaises(ValueError):
            propose_graph(EMPTY, 0, 0, cb, None, 1)
        with self.assertRaises(ValueError):
            propose_graph(EMPTY, 0, 0, replace(cb, transition=lambda *args: None), random.Random(0), 1)


if __name__ == "__main__":
    unittest.main()
