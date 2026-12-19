"""Synthetic unit-graph contracts only; these fixtures are not chemistry.

The made-up templates, ports, rules and permissive callbacks deliberately do
not establish molecular validity, valence, stereochemistry or 3-D closure.
"""

import unittest
from dataclasses import FrozenInstanceError

from cyclopeptide.chemistry.single_macrocycle import EdgeRole
from cyclopeptide.chemistry.subgraph import Edge, Endpoint, Unit, UnitGraph
from cyclopeptide.proposal.backbone_assembly import (
    AppendResidue,
    AssemblyActionError,
    AssemblyState,
    AssemblyStateError,
    CloseMacrocycle,
    apply_assembly_action,
    check_assembly_terminal,
    start_assembly,
)


def unit(name, *, residue=True):
    return Unit(name, "fictional-template", "unverified", ("in", "out", "link"), residue)


def endpoint(name, port):
    return Endpoint(name, port)


def append(state, name):
    return apply_assembly_action(
        state,
        AppendResidue(unit(name), endpoint(state.n_to_c_unit_ids[-1], "out"),
                      endpoint(name, "in"), "fictional-backbone"),
    )


def prefix(*names):
    state = start_assembly(unit(names[0]))
    for name in names[1:]:
        state = append(state, name)
    return state


def close(state, left, right, role):
    return apply_assembly_action(
        state,
        CloseMacrocycle(endpoint(left, "link"), endpoint(right, "link"),
                        "fictional-closure", role),
    )


def accept_edge(*args):
    return True


def accept_graph(*args):
    return True


def accept_direction(*args):
    return True


def terminal(state, edge=accept_edge, graph=accept_graph, direction=accept_direction):
    return check_assembly_terminal(state, edge_semantics=edge, graph_semantics=graph,
                                   backbone_direction=direction)


class BackboneAssemblyContractTests(unittest.TestCase):
    def test_prefix_uses_explicit_order_and_complete_endpoint_roles(self):
        state = prefix("z", "a", "m")
        self.assertEqual(state.n_to_c_unit_ids, ("z", "a", "m"))
        self.assertEqual(state.graph.edges, (
            Edge(endpoint("z", "out"), endpoint("a", "in"), "fictional-backbone"),
            Edge(endpoint("a", "out"), endpoint("m", "in"), "fictional-backbone"),
        ))
        self.assertEqual(state.roles, (
            EdgeRole(endpoint("z", "out"), endpoint("a", "in"), "backbone"),
            EdgeRole(endpoint("a", "out"), endpoint("m", "in"), "backbone"),
        ))
        # Unit tuple, edge tuple and endpoint order are not direction declarations.
        graph = UnitGraph(tuple(reversed(state.graph.units)), tuple(reversed(state.graph.edges)))
        roles = tuple(EdgeRole(r.second, r.first, r.role) for r in reversed(state.roles))
        self.assertEqual(AssemblyState(graph, ("z", "a", "m"), roles).roles, roles)
        with self.assertRaises(AssemblyStateError):
            AssemblyState(graph, ("z", "m", "a"), roles)
        with self.assertRaises(AssemblyStateError):
            AssemblyState(graph, ("z", "a", "m"), roles[:1])

    def test_head_to_tail_action_and_terminal_counts(self):
        before = prefix("a", "b", "c")
        state = close(before, "c", "a", "head_to_tail")
        self.assertEqual(state.n_to_c_unit_ids, ("a", "b", "c"))
        self.assertEqual(state.roles[-1], EdgeRole(endpoint("c", "link"),
                                                  endpoint("a", "link"), "head_to_tail"))
        result = terminal(state)
        self.assertIs(result.state, state)
        self.assertEqual((result.policy.status, result.policy.reason),
                         ("accepted", "conditional_acceptance"))
        accounting = result.policy.accounting
        self.assertEqual(accounting.closure_role, "head_to_tail")
        self.assertIsNone(accounting.closure_positions)
        self.assertEqual(accounting.ring_unit_ids, ("a", "b", "c"))
        self.assertEqual((accounting.ring_length, accounting.n_tail_length,
                          accounting.c_tail_length), (3, 0, 0))
        self.assertEqual((accounting.n_tail_unit_ids, accounting.c_tail_unit_ids), ((), ()))

    def test_disulfide_closure_then_c_append_accounts_for_both_tails(self):
        # The N-tail must already exist before closure; only C append is offered.
        before = prefix("a", "b", "c", "d")
        closed = close(before, "d", "b", "disulfide_bridge")
        state = append(append(closed, "e"), "f")
        self.assertEqual(closed.n_to_c_unit_ids, ("a", "b", "c", "d"))
        self.assertEqual(state.n_to_c_unit_ids, ("a", "b", "c", "d", "e", "f"))
        self.assertEqual(state.roles[3], EdgeRole(endpoint("d", "link"),
                                                 endpoint("b", "link"), "disulfide_bridge"))
        self.assertEqual([r.role for r in state.roles],
                         ["backbone", "backbone", "backbone", "disulfide_bridge",
                          "backbone", "backbone"])
        result = terminal(state)
        self.assertEqual(result.policy.status, "accepted")
        counts = result.policy.accounting
        self.assertEqual(counts.closure_role, "disulfide_bridge")
        self.assertEqual(counts.closure_positions, (2, 4))
        self.assertEqual(counts.ring_unit_ids, ("b", "c", "d"))
        self.assertEqual(counts.n_tail_unit_ids, ("a",))
        self.assertEqual(counts.c_tail_unit_ids, ("e", "f"))
        self.assertEqual((counts.ring_length, counts.n_tail_length, counts.c_tail_length),
                         (3, 1, 2))

    def test_two_unit_parallel_edges_have_distinct_endpoint_pairs(self):
        state = close(prefix("a", "b"), "b", "a", "head_to_tail")
        self.assertEqual(len(state.graph.edges), 2)
        self.assertEqual({frozenset((e.first.unit, e.second.unit)) for e in state.graph.edges},
                         {frozenset(("a", "b"))})
        self.assertEqual(len({frozenset((e.first, e.second)) for e in state.graph.edges}), 2)
        result = terminal(state)
        self.assertEqual(result.policy.status, "accepted")
        self.assertEqual(result.policy.accounting.ring_length, 2)

    def test_illegal_actions_and_invalid_initial_or_supplied_state(self):
        with self.assertRaises(ValueError):
            start_assembly("not-a-unit")
        with self.assertRaises(AssemblyStateError):
            start_assembly(unit("x", residue=False))
        with self.assertRaises(AssemblyStateError):
            AssemblyState(UnitGraph((unit("x"),), ()), (), ())
        with self.assertRaises(AssemblyStateError):
            apply_assembly_action("not-a-state", object())

        state = prefix("a", "b", "c")
        illegal = (
            # Existing endpoint a/out is already used.
            CloseMacrocycle(endpoint("a", "out"), endpoint("c", "link"), "r", "head_to_tail"),
            AppendResidue(unit("d"), endpoint("a", "link"), endpoint("d", "in"), "r"),
            AppendResidue(unit("d"), endpoint("c", "out"), endpoint("d", "missing"), "r"),
            AppendResidue(unit("d", residue=False), endpoint("c", "out"), endpoint("d", "in"), "r"),
            CloseMacrocycle(endpoint("a", "link"), endpoint("b", "link"), "r", "head_to_tail"),
            CloseMacrocycle(endpoint("a", "link"), endpoint("b", "link"), "r", "other"),
            object(),
        )
        for action in illegal:
            with self.subTest(action=action), self.assertRaises(AssemblyActionError):
                apply_assembly_action(state, action)

        for role in ("head_to_tail", "disulfide_bridge"):
            with self.subTest(self_edge_role=role), self.assertRaises(AssemblyActionError):
                apply_assembly_action(prefix("a"), CloseMacrocycle(
                    endpoint("a", "in"), endpoint("a", "link"), "r", role))
            closed = close(state, "a", "c", role)
            with self.subTest(second_closure_role=role), self.assertRaises(AssemblyActionError):
                apply_assembly_action(closed, CloseMacrocycle(
                    endpoint("a", "in"), endpoint("c", "out"), "r", role))
        with self.assertRaises(AssemblyActionError):
            append(close(state, "a", "c", "head_to_tail"), "d")

    def test_callbacks_receive_exact_objects_and_literal_true_is_conditional(self):
        state = close(prefix("a", "b", "c"), "c", "a", "head_to_tail")
        calls = []

        def edge(*args):
            calls.append(("edge", args))
            return True

        def graph(*args):
            calls.append(("graph", args))
            return True

        def direction(*args):
            calls.append(("direction", args))
            return True

        result = terminal(state, edge, graph, direction)
        self.assertEqual(result.policy.status, "accepted")
        self.assertEqual([kind for kind, _ in calls], ["edge"] * 3 + ["graph", "direction"])
        self.assertEqual(calls[0][1], (state.graph.units[0], "out", state.graph.units[1],
                                      "in", "fictional-backbone", "backbone"))
        self.assertEqual(calls[2][1], (state.graph.units[2], "link", state.graph.units[0],
                                      "link", "fictional-closure", "head_to_tail"))
        self.assertIs(calls[-2][1][0], state.graph)
        self.assertIs(calls[-2][1][1], state.roles)
        self.assertIs(calls[-1][1][0], state.graph)
        self.assertIs(calls[-1][1][1], state.n_to_c_unit_ids)
        self.assertIs(calls[-1][1][2], state.roles)
        # Fictional inputs accepted by unconditional declarations are not evidence
        # of any real chemical structure, even though the policy accepts them.
        self.assertEqual(state.graph.units[0].template, "fictional-template")
        self.assertEqual(result.policy.reason, "conditional_acceptance")

    def test_rejections_require_literal_true_and_short_circuit(self):
        state = close(prefix("a", "b", "c"), "a", "c", "head_to_tail")
        for rejected_at, reason in (("edge", "edge_semantics_not_confirmed"),
                                    ("graph", "graph_semantics_not_confirmed"),
                                    ("direction", "backbone_direction_not_confirmed")):
            for answer in (False, 1, None):
                calls = []

                def callback(name):
                    def check(*args):
                        calls.append(name)
                        return answer if name == rejected_at else True
                    return check

                with self.subTest(stage=rejected_at, answer=answer):
                    result = terminal(state, callback("edge"), callback("graph"),
                                      callback("direction"))
                    self.assertEqual((result.policy.status, result.policy.reason), ("rejected", reason))
                    self.assertIsNone(result.policy.accounting)
                    expected = {"edge": ["edge"],
                                "graph": ["edge"] * 3 + ["graph"],
                                "direction": ["edge"] * 3 + ["graph", "direction"]}
                    self.assertEqual(calls, expected[rejected_at])

    def test_prefix_never_calls_terminal_callbacks_and_callback_errors_propagate(self):
        calls = []

        def callback(*args):
            calls.append(args)
            return True

        state = prefix("a", "b", "c")
        self.assertEqual(calls, [])
        with self.assertRaises(AssemblyStateError):
            terminal(state, callback, callback, callback)
        self.assertEqual(calls, [])
        closed = close(state, "a", "c", "head_to_tail")
        for index in range(3):
            callbacks = [accept_edge, accept_graph, accept_direction]
            callbacks[index] = None
            with self.subTest(non_callable=index), self.assertRaises(ValueError):
                terminal(closed, *callbacks)

        class CallbackFailure(RuntimeError):
            pass

        def fail(*args):
            raise CallbackFailure("must propagate")

        for index in range(3):
            callbacks = [accept_edge, accept_graph, accept_direction]
            callbacks[index] = fail
            with self.subTest(exception_from=index), self.assertRaisesRegex(CallbackFailure, "must propagate"):
                terminal(closed, *callbacks)

    def test_transitions_and_results_are_immutable(self):
        initial = start_assembly(unit("a"))
        first = append(initial, "b")
        closed = close(first, "a", "b", "head_to_tail")
        result = terminal(closed)
        self.assertEqual(initial.graph, UnitGraph((unit("a"),), ()))
        self.assertEqual(initial.n_to_c_unit_ids, ("a",))
        self.assertEqual(initial.roles, ())
        self.assertEqual(len(first.graph.edges), 1)
        self.assertEqual(len(closed.graph.edges), 2)
        self.assertIsNot(initial, first)
        self.assertIsNot(first, closed)
        with self.assertRaises(FrozenInstanceError):
            initial.n_to_c_unit_ids = ("changed",)
        with self.assertRaises(FrozenInstanceError):
            closed.graph.edges = ()
        with self.assertRaises(FrozenInstanceError):
            closed.graph.units[0].template = "changed"
        with self.assertRaises(FrozenInstanceError):
            result.policy.status = "changed"


if __name__ == "__main__":
    unittest.main()
