import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cyclopeptide.chemistry.mutation import (  # noqa: E402
    add_bridge, reconnect_bridge, remove_bridge, replace_unit,
)
from cyclopeptide.chemistry.subgraph import Edge, Endpoint, Unit, UnitGraph  # noqa: E402


def edge(a, ap, b, bp, rule='link'):
    return Edge(Endpoint(a, ap), Endpoint(b, bp), rule)


def parent():
    units = tuple(Unit(name, name.upper(), 'L', ('l', 'r', 'x', 'y'))
                  for name in ('a', 'b', 'c'))
    return UnitGraph(units, (edge('a', 'r', 'b', 'l'),
                             edge('b', 'r', 'c', 'l')))


def accept(*args):
    return True


class MutationTests(unittest.TestCase):
    def setUp(self):
        self.graph = parent()
        self.original = parent()
        self.validators = dict(compatibility=accept, validate_graph=accept)

    def tearDown(self):
        self.assertEqual(self.graph, self.original)

    def test_replace_unit_keeps_edges_and_provenance(self):
        replacement = Unit('b', 'new-template', 'D', ('l', 'r', 'x', 'y'))
        result = replace_unit(self.graph, replacement, **self.validators)
        self.assertEqual(result.graph.units[1], replacement)
        self.assertEqual(result.graph.edges, self.graph.edges)
        self.assertEqual(result.lineage.units[1].parent, self.graph.units[1])
        self.assertEqual(result.lineage.units[1].child, replacement)
        self.assertTrue(result.lineage.units[1].replaced)
        self.assertFalse(result.lineage.units[0].replaced)
        self.assertEqual(result.lineage.edges[0].parent, self.graph.edges[0])
        self.assertEqual(result.lineage.removed_edges, ())

    def test_add_and_remove_bridge_with_provenance(self):
        bridge = edge('a', 'x', 'c', 'x', 'bridge')
        added = add_bridge(self.graph, bridge, **self.validators)
        self.assertEqual(added.graph.edges, self.graph.edges + (bridge,))
        self.assertEqual(added.lineage.edges[-1].kind, 'added')
        self.assertIsNone(added.lineage.edges[-1].parent)
        # Reversed endpoint order refers to the same parent edge.
        removed = remove_bridge(added.graph, edge('c', 'x', 'a', 'x', 'bridge'),
                                **self.validators)
        self.assertEqual(removed.graph, self.graph)
        self.assertEqual(removed.lineage.removed_edges, (bridge,))
        self.assertTrue(all(o.parent == o.child for o in removed.lineage.edges))

    def test_reconnect_reuses_freed_endpoint_and_tracks_original(self):
        old = self.graph.edges[0]
        new = edge('a', 'r', 'c', 'x', 'bridge')
        result = reconnect_bridge(self.graph, old, new, **self.validators)
        self.assertEqual(result.graph.edges, (new, self.graph.edges[1]))
        self.assertEqual(result.lineage.edges[0].parent, old)
        self.assertEqual(result.lineage.edges[0].child, new)
        self.assertEqual(result.lineage.edges[0].kind, 'reconnected')
        self.assertEqual(result.lineage.removed_edges, (old,))
        self.assertEqual(result.lineage.edges[1].kind, 'retained')

    def test_change_rule_with_same_endpoints_is_reconnection(self):
        old = self.graph.edges[0]
        new = Edge(old.second, old.first, 'other-rule')
        result = reconnect_bridge(self.graph, old, new, **self.validators)
        self.assertEqual(result.graph.edges[0], new)

    def test_invalid_replacements(self):
        with self.assertRaisesRegex(ValueError, 'unknown unit'):
            replace_unit(self.graph, Unit('missing', 'X', '', ()), **self.validators)
        with self.assertRaisesRegex(ValueError, 'replacement must'):
            replace_unit(self.graph, 'b', **self.validators)
        with self.assertRaisesRegex(ValueError, 'unchanged'):
            replace_unit(self.graph, self.graph.units[1], **self.validators)
        with self.assertRaisesRegex(ValueError, 'unknown unit or port'):
            replace_unit(self.graph, Unit('b', 'X', 'L', ('l',)), **self.validators)

    def test_invalid_added_and_reconnected_edges(self):
        bad_edges = (edge('a', 'missing', 'c', 'x'),
                     edge('missing', 'x', 'c', 'x'),
                     edge('a', 'r', 'c', 'x'))  # occupied on parent
        for candidate in bad_edges:
            with self.subTest(candidate=candidate):
                with self.assertRaises(ValueError):
                    add_bridge(self.graph, candidate, **self.validators)
        with self.assertRaisesRegex(ValueError, 'used by multiple'):
            reconnect_bridge(self.graph, self.graph.edges[0],
                             edge('a', 'r', 'c', 'l'), **self.validators)
        with self.assertRaisesRegex(ValueError, 'unchanged'):
            reconnect_bridge(self.graph, self.graph.edges[0],
                             Edge(self.graph.edges[0].second, self.graph.edges[0].first,
                                  self.graph.edges[0].rule), **self.validators)
        with self.assertRaisesRegex(ValueError, 'edge must'):
            add_bridge(self.graph, None, **self.validators)
        with self.assertRaisesRegex(ValueError, 'new_edge must'):
            reconnect_bridge(self.graph, self.graph.edges[0], None, **self.validators)

    def test_missing_or_invalid_old_edges_rejected(self):
        absent = edge('a', 'x', 'c', 'x', 'bridge')
        for operation in (lambda: remove_bridge(self.graph, absent, **self.validators),
                          lambda: reconnect_bridge(self.graph, absent, self.graph.edges[0],
                                                   **self.validators),
                          lambda: remove_bridge(self.graph, None, **self.validators)):
            with self.subTest(operation=operation):
                with self.assertRaises(ValueError):
                    operation()

    def test_both_callbacks_are_required_for_all_operations(self):
        operations = (
            lambda **kw: replace_unit(self.graph, Unit('b', 'X', 'L', ('l', 'r')), **kw),
            lambda **kw: add_bridge(self.graph, edge('a', 'x', 'c', 'x'), **kw),
            lambda **kw: remove_bridge(self.graph, self.graph.edges[0], **kw),
            lambda **kw: reconnect_bridge(self.graph, self.graph.edges[0],
                                           edge('a', 'r', 'c', 'x'), **kw),
        )
        for op in operations:
            for validators in ({'compatibility': None, 'validate_graph': accept},
                               {'compatibility': accept, 'validate_graph': None},
                               {'compatibility': 1, 'validate_graph': accept},
                               {'compatibility': accept, 'validate_graph': 'yes'}):
                with self.subTest(op=op, validators=validators):
                    with self.assertRaisesRegex(ValueError, 'validator must be callable'):
                        op(**validators)
            with self.assertRaises(TypeError):
                op()

    def test_every_child_edge_is_checked_in_order_with_child_units(self):
        calls = []
        whole = []
        def validate_edge(u, p, v, q, rule):
            calls.append((u, p, v, q, rule))
            return True
        def validate_graph(graph):
            whole.append(graph)
            return True
        replacement = Unit('b', 'changed', 'D', ('l', 'r', 'x', 'y'))
        result = replace_unit(self.graph, replacement, compatibility=validate_edge,
                              validate_graph=validate_graph)
        self.assertEqual(len(calls), len(result.graph.edges))
        self.assertEqual(calls[0][2], replacement)
        self.assertEqual(calls[1][0], replacement)
        self.assertEqual(whole, [result.graph])
        calls.clear()
        whole.clear()
        result = add_bridge(self.graph, edge('a', 'x', 'c', 'x', 'bridge'),
                            compatibility=validate_edge, validate_graph=validate_graph)
        self.assertEqual([call[-1] for call in calls], [e.rule for e in result.graph.edges])
        self.assertEqual(whole, [result.graph])

    def test_explicit_true_required_and_validators_fail_closed(self):
        for value in (False, None, 1, 'yes'):
            with self.subTest(value=value, which='edge'):
                called = []
                with self.assertRaisesRegex(ValueError, 'compatibility'):
                    add_bridge(self.graph, edge('a', 'x', 'c', 'x'),
                               compatibility=lambda *args: value,
                               validate_graph=lambda g: called.append(g) or True)
                self.assertEqual(called, [])
            with self.subTest(value=value, which='graph'):
                with self.assertRaisesRegex(ValueError, 'whole-graph'):
                    remove_bridge(self.graph, self.graph.edges[0], compatibility=accept,
                                  validate_graph=lambda g: value)

    def test_rejection_on_retained_edge_and_on_replaced_unit(self):
        with self.assertRaisesRegex(ValueError, 'compatibility'):
            add_bridge(self.graph, edge('a', 'x', 'c', 'x', 'new'),
                       compatibility=lambda u, p, v, q, rule: rule == 'new',
                       validate_graph=accept)
        with self.assertRaisesRegex(ValueError, 'compatibility'):
            replace_unit(self.graph, Unit('b', 'forbidden', 'D', ('l', 'r')),
                         compatibility=lambda u, p, v, q, rule:
                             u.template != 'forbidden' and v.template != 'forbidden',
                         validate_graph=accept)

    def test_graph_validator_controls_disconnection_and_cycle_acceptance(self):
        # The module does not infer molecular validity: this test is only a
        # toy external graph policy which forbids removal of a required edge.
        def policy(graph):
            return self.graph.edges[0] in graph.edges
        with self.assertRaisesRegex(ValueError, 'whole-graph'):
            remove_bridge(self.graph, self.graph.edges[0], compatibility=accept,
                          validate_graph=policy)
        result = add_bridge(self.graph, edge('a', 'x', 'c', 'x', 'bridge'),
                            compatibility=accept, validate_graph=policy)
        self.assertEqual(len(result.graph.edges), 3)

    def test_callback_exceptions_propagate_and_original_survives(self):
        def fail(*args):
            raise RuntimeError('validator failure')
        with self.assertRaisesRegex(RuntimeError, 'validator failure'):
            add_bridge(self.graph, edge('a', 'x', 'c', 'x'),
                       compatibility=fail, validate_graph=accept)
        with self.assertRaisesRegex(RuntimeError, 'validator failure'):
            remove_bridge(self.graph, self.graph.edges[0],
                          compatibility=accept, validate_graph=fail)

    def test_invalid_parent_type_rejected(self):
        with self.assertRaisesRegex(ValueError, 'UnitGraph'):
            add_bridge(None, edge('a', 'x', 'c', 'x'), **self.validators)

    def test_every_operation_checks_every_child_edge_and_can_trace_parent(self):
        operations = (
            lambda **kw: replace_unit(self.graph, Unit('b', 'X', 'D', ('l', 'r')), **kw),
            lambda **kw: add_bridge(self.graph, edge('a', 'x', 'c', 'x'), **kw),
            lambda **kw: remove_bridge(self.graph, self.graph.edges[0], **kw),
            lambda **kw: reconnect_bridge(self.graph, self.graph.edges[0],
                                           edge('a', 'r', 'c', 'x'), **kw),
        )
        for op in operations:
            with self.subTest(op=op):
                seen = []
                validated = []
                def check(u, p, v, q, rule):
                    seen.append((u.id, p, v.id, q, rule))
                    return True
                def whole(graph):
                    validated.append(graph)
                    return True
                result = op(compatibility=check, validate_graph=whole)
                expected = [(e.first.unit, e.first.port, e.second.unit,
                             e.second.port, e.rule) for e in result.graph.edges]
                self.assertEqual(seen, expected)
                self.assertEqual(validated, [result.graph])
                self.assertIs(result.lineage.parent_graph, self.graph)
                self.assertEqual(result.lineage.parent_graph, self.original)
                with self.assertRaisesRegex(ValueError, 'whole-graph'):
                    op(compatibility=accept, validate_graph=lambda graph: False)

    def test_last_edge_removal_requires_both_validators(self):
        graph = UnitGraph(self.graph.units, (self.graph.edges[0],))
        edge_calls = []
        graph_calls = []
        result = remove_bridge(
            graph, graph.edges[0],
            compatibility=lambda *args: edge_calls.append(args) or True,
            validate_graph=lambda child: graph_calls.append(child) or True)
        self.assertEqual(result.graph.edges, ())
        self.assertEqual(edge_calls, [])
        self.assertEqual(graph_calls, [result.graph])
        with self.assertRaisesRegex(ValueError, 'compatibility'):
            remove_bridge(graph, graph.edges[0], compatibility=None, validate_graph=accept)


if __name__ == '__main__':
    unittest.main()
