import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cyclopeptide.chemistry.subgraph import (  # noqa: E402
    Edge, Endpoint, Seam, Unit, UnitGraph, inherit_subgraph,
)


def endpoint(unit, port):
    return Endpoint(unit, port)


def edge(a, ap, b, bp, rule='peptide'):
    return Edge(endpoint(a, ap), endpoint(b, bp), rule)


def parent(prefix, bridge_ends):
    units = tuple(Unit(f'{prefix}{i}', f'T{i}', 'L', ('left', 'right', 'bridge'),
                       is_residue=(i != 1)) for i in range(4))
    edges = [edge(f'{prefix}{i}', 'right', f'{prefix}{i+1}', 'left') for i in range(3)]
    x, y = bridge_ends
    edges.append(edge(f'{prefix}{x}', 'bridge', f'{prefix}{y}', 'bridge', 'bridge'))
    return UnitGraph(units, tuple(edges))


def selections(a, b):
    return (frozenset({f'{a}1', f'{a}2'}), frozenset({f'{b}1', f'{b}2'}),
            (Seam(endpoint(f'{a}0', 'right'), endpoint(f'{b}1', 'left'), 'new'),
             Seam(endpoint(f'{a}3', 'left'), endpoint(f'{b}2', 'right'), 'new')))


class InheritanceTests(unittest.TestCase):
    def test_cross_preserves_internal_and_retained_bridges_and_origins(self):
        a, b = parent('a', (0, 3)), parent('b', (1, 2))
        remove, take, seams = selections('a', 'b')
        result = inherit_subgraph(a, b, remove, take, seams)
        self.assertEqual(result.graph.residue_count, 3)
        self.assertEqual([o.parent_role for o in result.lineage.edges],
                         ['base', 'donor', 'donor', 'seam', 'seam'])
        self.assertEqual([e.rule for e in result.graph.edges],
                         ['bridge', 'peptide', 'bridge', 'new', 'new'])
        self.assertEqual([o.parent_unit for o in result.lineage.units],
                         ['a0', 'a3', 'b1', 'b2'])
        self.assertEqual(result.lineage.edges[0].parent_edge, a.edges[3])
        self.assertEqual(result.lineage.edges[-2].base_cut, a.edges[0])
        self.assertEqual(result.lineage.edges[-2].donor_cut, b.edges[0])
        self.assertEqual(len(a.edges), 4)
        self.assertEqual(len(b.edges), 4)
        with self.assertRaises(FrozenInstanceError):
            result.graph.units[0].id = 'mutated'

    def test_reverse_direction_uses_same_operator(self):
        # Each direction has a different bridge placement and therefore cut count.
        a, b = parent('a', (0, 3)), parent('b', (0, 3))
        reverse = inherit_subgraph(b, a, *selections('b', 'a'))
        self.assertEqual([o.parent_role for o in reverse.lineage.units],
                         ['base', 'base', 'donor', 'donor'])
        self.assertEqual([o.parent_unit for o in reverse.lineage.units],
                         ['b0', 'b3', 'a1', 'a2'])
        self.assertEqual(reverse.graph.residue_count, 3)

    def test_graph_and_lineage_are_separate(self):
        a, b = parent('a', (0, 3)), parent('b', (1, 2))
        c, d = parent('c', (0, 3)), parent('d', (1, 2))
        first = inherit_subgraph(a, b, *selections('a', 'b'))
        second = inherit_subgraph(c, d, *selections('c', 'd'))
        self.assertEqual(first.graph, second.graph)
        self.assertNotEqual(first.lineage, second.lineage)

    def test_disconnected_fragment_without_invented_edges(self):
        base = UnitGraph((Unit('a', 'A', '', ('p',)),), ())
        donor = UnitGraph((Unit('x', 'X', '', ()), Unit('y', 'Y', '', ())), ())
        result = inherit_subgraph(base, donor, frozenset(), frozenset({'x', 'y'}), ())
        self.assertEqual(len(result.graph.units), 3)
        self.assertEqual(result.graph.edges, ())

    def test_reject_incomplete_mismatched_and_reused_seams(self):
        a, b = parent('a', (0, 3)), parent('b', (1, 2))
        remove, take, seams = selections('a', 'b')
        with self.assertRaisesRegex(ValueError, 'pair every'):
            inherit_subgraph(a, b, remove, take, seams[:1])
        with self.assertRaisesRegex(ValueError, 'reused'):
            inherit_subgraph(a, b, remove, take, (seams[0], seams[0]))
        with self.assertRaisesRegex(ValueError, 'pair every'):
            inherit_subgraph(a, b, remove, take,
                             (Seam(endpoint('a0', 'left'), seams[0].donor, 'new'), seams[1]))
        with self.assertRaisesRegex(ValueError, 'unknown units'):
            inherit_subgraph(a, b, frozenset({'missing'}), take, ())

    def test_cut_bridge_cannot_disappear_silently(self):
        # Removing a1 cuts an additional bridge; donor has only two cut ports.
        a, b = parent('a', (0, 1)), parent('b', (1, 2))
        remove, take, seams = selections('a', 'b')
        with self.assertRaisesRegex(ValueError, 'pair every'):
            inherit_subgraph(a, b, remove, take, seams)

    def test_compatibility_validator_must_explicitly_accept(self):
        a, b = parent('a', (0, 3)), parent('b', (1, 2))
        with self.assertRaisesRegex(ValueError, 'rejected'):
            inherit_subgraph(a, b, *selections('a', 'b'),
                             compatibility=lambda *args: 'invalid')

    def test_crossing_bridge_requires_and_accepts_explicit_seam(self):
        a, b = parent('a', (0, 1)), parent('b', (0, 1))
        remove, take, seams = selections('a', 'b')
        seams += (Seam(endpoint('a0', 'bridge'), endpoint('b1', 'bridge'), 'bridge'),)
        result = inherit_subgraph(a, b, remove, take, seams)
        bridge = result.lineage.edges[-1]
        self.assertEqual(bridge.child.rule, 'bridge')
        self.assertEqual(bridge.base_cut, a.edges[3])
        self.assertEqual(bridge.donor_cut, b.edges[3])
        self.assertEqual(bridge.parent_role, 'seam')

    def test_graph_rejects_bad_endpoints_port_reuse_and_mutable_inputs(self):
        unit = Unit('a', 'A', '', ('p', 'q'))
        with self.assertRaisesRegex(ValueError, 'unknown unit or port'):
            UnitGraph((unit,), (edge('a', 'p', 'missing', 'p'),))
        with self.assertRaisesRegex(ValueError, 'unknown unit or port'):
            UnitGraph((unit,), (edge('a', 'p', 'a', 'missing'),))
        with self.assertRaisesRegex(ValueError, 'used by multiple'):
            UnitGraph((unit,), (edge('a', 'p', 'a', 'q'), edge('a', 'q', 'a', 'p')))
        with self.assertRaisesRegex(ValueError, 'two complete endpoints'):
            Edge(endpoint('a', 'p'), None, 'rule')
        with self.assertRaisesRegex(ValueError, 'tuple'):
            Unit('a', 'A', '', ['p'])
        with self.assertRaisesRegex(ValueError, 'duplicate port'):
            Unit('a', 'A', '', ('p', 'p'))
        with self.assertRaisesRegex(ValueError, 'duplicate unit'):
            UnitGraph((unit, unit), ())

    def test_validator_is_injected_for_all_edges_and_may_reject(self):
        a, b = parent('a', (0, 3)), parent('b', (1, 2))
        args = selections('a', 'b')
        calls = []
        def validate(u, p, v, q, rule):
            calls.append((u, p, v, q, rule))
            return rule != 'bridge'
        with self.assertRaisesRegex(ValueError, 'compatibility'):
            inherit_subgraph(a, b, *args, compatibility=validate)
        self.assertEqual(calls[0][-1], 'bridge')
        calls.clear()
        def accept(u, p, v, q, rule):
            calls.append(rule)
            return True
        result = inherit_subgraph(a, b, *args, compatibility=accept)
        self.assertEqual(calls, [e.rule for e in result.graph.edges])


if __name__ == '__main__':
    unittest.main()
