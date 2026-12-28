"""Synthetic structural and sampling contracts, not chemical validation.

All templates, ports and rules are fictional.  Permissive callback decisions
are caller declarations and cannot establish chemistry, valence or 3-D closure.
"""

import math
import unittest
from dataclasses import replace
from random import Random

from ringweave.chemistry.subgraph import Endpoint, Unit
from ringweave.proposal.assembly_proposal import (
    STOP,
    AssemblyProposalCallbacks,
    AssemblyProposalStatus,
    assembly_masked_distribution,
    propose_assembly,
)
from ringweave.proposal.backbone_assembly import (
    AppendResidue,
    CloseMacrocycle,
    apply_assembly_action,
    start_assembly,
)


def unit(name):
    return Unit(name, "fictional-template", "unverified", ("in", "out", "link"), True)


def ep(name, port):
    return Endpoint(name, port)


def append_action(previous, name):
    return AppendResidue(unit(name), ep(previous, "out"), ep(name, "in"), "fictional-backbone")


def close_action(first="c", second="a"):
    return CloseMacrocycle(ep(first, "link"), ep(second, "link"),
                           "fictional-closure", "head_to_tail")


def prefix(*names):
    state = start_assembly(unit(names[0]))
    for previous, name in zip(names, names[1:]):
        state = apply_assembly_action(state, append_action(previous, name))
    return state


def closed():
    return apply_assembly_action(prefix("a", "b", "c"), close_action())


def callbacks(default_candidates, **overrides):
    defaults = dict(
        candidates=lambda state, protein, region: default_candidates,
        equivalence_key=lambda state, action, protein, region: action,
        legal=lambda state, action, protein, region: True,
        logits=lambda state, actions, protein, region: [0.0] * len(actions),
        edge_semantics=lambda *args: True,
        graph_semantics=lambda *args: True,
        backbone_direction=lambda *args: True,
    )
    defaults.update(overrides)
    return AssemblyProposalCallbacks(**defaults)


class FixedRandom(Random):
    """Deterministic draws, with no dependence on Python's RNG sequence."""

    def __new__(cls, draws):
        # Python 3.10 Random.__new__ treats positional arguments as seeds.
        # These are scripted draws, not a seed; __init__ fixes the seed below.
        return super().__new__(cls)

    def __init__(self, draws):
        super().__init__(0)
        self.draws = iter(draws)
        self.count = 0

    def random(self):
        self.count += 1
        return next(self.draws)


class AssemblyProposalContractTests(unittest.TestCase):
    def test_structural_preflight_and_policy_mask_before_scoring(self):
        state = prefix("a", "b", "c")
        valid = append_action("c", "d")
        denied = append_action("c", "e")
        wrong_terminal = append_action("a", "f")
        used_port = CloseMacrocycle(ep("a", "out"), ep("c", "link"),
                                    "bad", "head_to_tail")
        seen_legal, seen_scoring = [], []
        protein, region = object(), object()

        def legal(s, action, p, r):
            self.assertIs(s, state)
            self.assertIs(p, protein)
            self.assertIs(r, region)
            seen_legal.append(action)
            return action != denied

        def logits(s, actions, p, r):
            self.assertIs(s, state)
            self.assertIs(p, protein)
            self.assertIs(r, region)
            seen_scoring.append(actions)
            return [3.0]

        cb = callbacks((wrong_terminal, valid, STOP, denied, used_port),
                       legal=legal, logits=logits)
        actions, probabilities = assembly_masked_distribution(state, protein, region, cb)
        self.assertEqual(seen_legal, [valid, denied])
        self.assertEqual(seen_scoring, [(valid,)])
        self.assertEqual((actions, probabilities), ((valid,), (1.0,)))
        self.assertEqual(state.n_to_c_unit_ids, ("a", "b", "c"))
        self.assertEqual(len(state.graph.edges), 2)

    def test_duplicate_candidate_and_declared_equivalence_are_rejected_before_legality(self):
        state = prefix("a", "b", "c")
        first, reverse = close_action("c", "a"), close_action("a", "c")
        seen = []

        def legal(*args):
            seen.append(args)
            return True

        with self.assertRaisesRegex(ValueError, "candidate actions must be unique"):
            assembly_masked_distribution(state, None, None, callbacks((first, first), legal=legal))
        self.assertEqual(seen, [])

        # Symmetry belongs to the caller's rule declaration, not the sampler.
        def undirected_key(s, action, p, r):
            return action.rule, action.role, frozenset((action.first, action.second))

        with self.assertRaisesRegex(ValueError, "equivalence keys must be unique"):
            assembly_masked_distribution(state, None, None, callbacks(
                (first, reverse), equivalence_key=undirected_key, legal=legal))
        self.assertEqual(seen, [])
        actions, probabilities = assembly_masked_distribution(
            state, None, None, callbacks((first, reverse)))
        self.assertEqual(actions, (first, reverse))
        self.assertEqual(probabilities, (0.5, 0.5))

    def test_stop_is_masked_on_prefix_without_terminal_or_legal_callbacks(self):
        calls = []

        def observe(*args):
            calls.append(args)
            return True

        state = prefix("a", "b", "c")
        cb = callbacks((STOP,), legal=observe, edge_semantics=observe,
                       graph_semantics=observe, backbone_direction=observe)
        self.assertEqual(assembly_masked_distribution(state, None, None, cb), ((), ()))
        result = propose_assembly(state, None, None, cb, Random(1), 1)
        self.assertEqual(result.status, AssemblyProposalStatus.NO_LEGAL_ACTIONS)
        self.assertIs(result.state, state)
        self.assertIsNone(result.terminal_check)
        self.assertEqual((result.actions, result.steps, calls), ((), (), []))

    def test_closed_stop_rechecks_full_exact_state_and_records_it(self):
        state = closed()
        protein, region = object(), object()
        events = []

        def edge(s, u1, p1, u2, p2, rule, role, p, r):
            events.append(("edge", s, u1, p1, u2, p2, rule, role, p, r))
            return True

        def graph(s, p, r):
            events.append(("graph", s, p, r))
            return True

        def direction(s, p, r):
            events.append(("direction", s, p, r))
            return True

        cb = callbacks((STOP,), edge_semantics=edge, graph_semantics=graph,
                       backbone_direction=direction)
        rng = FixedRandom([0.7])
        result = propose_assembly(state, protein, region, cb, rng, 1)
        self.assertEqual(result.status, AssemblyProposalStatus.SUCCESS)
        self.assertIs(result.state, state)
        self.assertIs(result.terminal_check.state, state)
        self.assertEqual((result.terminal_check.policy.status, result.terminal_check.policy.reason),
                         ("accepted", "conditional_acceptance"))
        self.assertEqual(result.actions, (STOP,))
        self.assertEqual(len(result.steps), 1)
        self.assertIs(result.steps[0].state, state)
        self.assertEqual((result.steps[0].actions, result.steps[0].probabilities,
                          result.steps[0].selected), ((STOP,), (1.0,), STOP))
        self.assertEqual(rng.count, 1)
        self.assertEqual([e[0] for e in events],
                         ["edge"] * 3 + ["graph", "direction"] +
                         ["edge"] * 3 + ["graph", "direction"])
        for event in events:
            self.assertIs(event[1], state)
            self.assertIs(event[-2], protein)
            self.assertIs(event[-1], region)
            self.assertEqual(event[1].n_to_c_unit_ids, ("a", "b", "c"))
            self.assertEqual(len(event[1].graph.edges), 3)
            self.assertEqual([role.role for role in event[1].roles],
                             ["backbone", "backbone", "head_to_tail"])
        self.assertEqual(events[2][2:8], (state.graph.units[2], "link", state.graph.units[0],
                                         "link", "fictional-closure", "head_to_tail"))
        # Acceptance is conditional on these fictional declarations, not chemistry.
        self.assertEqual(state.graph.units[0].template, "fictional-template")

    def test_stop_revalidation_failure_is_not_success(self):
        state = closed()
        calls = []

        def graph(s, p, r):
            # Intentionally stateful probe: distinguish fresh recheck from a cache.
            # Production callbacks are required to be pure and deterministic.
            calls.append(s)
            return len(calls) == 1

        result = propose_assembly(state, None, None,
                                  callbacks((STOP,), graph_semantics=graph),
                                  FixedRandom([0.1]), 1)
        self.assertEqual(result.status, AssemblyProposalStatus.STOP_REVALIDATION_FAILED)
        self.assertIs(result.terminal_check.state, state)
        self.assertEqual((result.terminal_check.policy.status, result.terminal_check.policy.reason),
                         ("rejected", "graph_semantics_not_confirmed"))
        self.assertIsNone(result.terminal_check.policy.accounting)
        self.assertEqual(calls, [state, state])
        self.assertTrue(all(s is state for s in calls))
        self.assertIs(result.state, state)
        self.assertEqual(result.actions, (STOP,))
        self.assertEqual(result.steps[0].selected, STOP)

    def test_exhaustion_and_no_legal_actions_do_not_imply_success(self):
        state = prefix("a", "b", "c")
        closure = close_action()
        rng = FixedRandom([0.25])
        cb = callbacks((closure,))
        zero = propose_assembly(state, None, None, cb, rng, 0)
        self.assertEqual(zero.status, AssemblyProposalStatus.MAX_STEPS)
        self.assertIs(zero.state, state)
        self.assertIsNone(zero.terminal_check)
        self.assertEqual((zero.actions, zero.steps, rng.count), ((), (), 0))
        result = propose_assembly(state, None, None, cb, rng, 1)
        self.assertEqual(result.status, AssemblyProposalStatus.MAX_STEPS)
        self.assertIsNone(result.terminal_check)
        self.assertEqual(result.actions, (closure,))
        self.assertEqual(result.state.roles[-1].role, "head_to_tail")
        self.assertEqual(rng.count, 1)
        empty_rng = FixedRandom([])
        empty = propose_assembly(state, None, None, callbacks(()), empty_rng, 2)
        self.assertEqual(empty.status, AssemblyProposalStatus.NO_LEGAL_ACTIONS)
        self.assertIs(empty.state, state)
        self.assertIsNone(empty.terminal_check)
        self.assertEqual((empty.actions, empty.steps, empty_rng.count), ((), (), 0))

    def test_softmax_has_independently_computed_ordered_probabilities(self):
        state = prefix("a", "b")
        actions_in = (append_action("b", "c"), append_action("b", "d"),
                      append_action("b", "e"))
        seen = []

        def logits(s, actions, p, r):
            seen.append(actions)
            return (math.log(1), math.log(2), math.log(3))

        actions, probabilities = assembly_masked_distribution(
            state, None, None, callbacks(actions_in, logits=logits))
        self.assertEqual(actions, actions_in)
        self.assertEqual(seen, [actions_in])
        for actual, expected in zip(probabilities, (1 / 6, 2 / 6, 3 / 6)):
            self.assertAlmostEqual(actual, expected, places=14)
        self.assertAlmostEqual(sum(probabilities), 1.0, places=14)

    def test_unrepresentable_integer_logit_raises_value_error_before_rng(self):
        state = prefix("a", "b")
        action = append_action("b", "c")
        cb = callbacks((action,), logits=lambda s, actions, p, r: (10**1000,))
        with self.assertRaises(ValueError):
            assembly_masked_distribution(state, None, None, cb)
        rng = FixedRandom([0.5])
        with self.assertRaises(ValueError):
            propose_assembly(state, None, None, cb, rng, 1)
        self.assertEqual(rng.count, 0)

    def test_explicit_rng_history_and_step_state_distribution_alignment(self):
        initial = prefix("a", "b")
        first, alternative = append_action("b", "c"), append_action("b", "d")
        closure = close_action()
        protein, region = object(), object()
        observed = []

        def candidates(state, p, r):
            self.assertIs(p, protein)
            self.assertIs(r, region)
            observed.append(state)
            if len(state.n_to_c_unit_ids) == 2:
                return (alternative, first)
            if len(state.roles) == 2:
                return (closure, STOP)  # prefix STOP must be filtered
            return (STOP,)

        cb = replace(callbacks(()), candidates=candidates)
        rng = FixedRandom([0.75, 0.2, 0.3])
        result = propose_assembly(initial, protein, region, cb, rng, 3)
        self.assertEqual(result.status, AssemblyProposalStatus.SUCCESS)
        self.assertEqual(result.actions, (first, closure, STOP))
        self.assertEqual(rng.count, 3)
        self.assertEqual(len(result.steps), 3)
        for step, expected_state, action in zip(result.steps, observed, result.actions):
            self.assertIs(step.state, expected_state)
            self.assertEqual(step.selected, action)
            self.assertIn(action, step.actions)
            self.assertEqual(len(step.actions), len(step.probabilities))
        self.assertIs(result.steps[0].state, initial)
        self.assertEqual(result.steps[0].actions, (alternative, first))
        self.assertEqual(result.steps[0].probabilities, (0.5, 0.5))
        self.assertEqual(result.steps[1].actions, (closure,))
        self.assertEqual(result.steps[1].probabilities, (1.0,))
        self.assertEqual(result.steps[2].actions, (STOP,))
        self.assertEqual(result.steps[2].probabilities, (1.0,))
        self.assertIs(result.state, result.steps[2].state)
        self.assertIs(result.terminal_check.state, result.state)
        self.assertEqual(result.terminal_check.policy.status, "accepted")
        self.assertEqual(result.state.n_to_c_unit_ids, ("a", "b", "c"))
        with self.assertRaisesRegex(ValueError, "explicit random.Random"):
            propose_assembly(initial, protein, region, cb, None, 1)

    def test_callback_errors_propagate_and_boolean_contracts_are_enforced(self):
        state = closed()

        class CallbackFailure(RuntimeError):
            pass

        def fail(*args):
            raise CallbackFailure("callback failure")

        for name in ("candidates", "equivalence_key", "legal", "logits",
                     "edge_semantics", "graph_semantics", "backbone_direction"):
            with self.subTest(callback=name):
                cb = callbacks((STOP,), **{name: fail})
                with self.assertRaisesRegex(CallbackFailure, "callback failure"):
                    assembly_masked_distribution(state, None, None, cb)

        for answer in (1, None, "yes"):
            with self.subTest(legal_answer=answer):
                cb = callbacks((STOP,), legal=lambda *args: answer)
                with self.assertRaisesRegex(ValueError, "legal must return bool"):
                    assembly_masked_distribution(state, None, None, cb)

        for name in ("edge_semantics", "graph_semantics", "backbone_direction"):
            for answer in (False, 1, None):
                with self.subTest(callback=name, answer=answer):
                    cb = callbacks((STOP,), **{name: lambda *args: answer})
                    self.assertEqual(assembly_masked_distribution(state, None, None, cb),
                                     ((), ()))
                    result = propose_assembly(state, None, None, cb, FixedRandom([]), 1)
                    self.assertEqual(result.status, AssemblyProposalStatus.NO_LEGAL_ACTIONS)
                    self.assertIsNone(result.terminal_check)
                    self.assertEqual(result.actions, ())


if __name__ == "__main__":
    unittest.main()
