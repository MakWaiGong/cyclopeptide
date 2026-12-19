import itertools
import random
import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cyclopeptide.chemistry.subgraph import Edge, Endpoint, Unit, UnitGraph  # noqa: E402
from cyclopeptide.chemistry.topology import analyze_topology  # noqa: E402


def graph(n, links, residues=()):
    """Allocate a unique port per endpoint, including both ends of loops."""
    ports = [[] for _ in range(n)]
    edges = []
    for a, b in links:
        pa = f'p{len(ports[a])}'
        ports[a].append(pa)
        pb = f'p{len(ports[b])}'
        ports[b].append(pb)
        edges.append(Edge(Endpoint(str(a), pa), Endpoint(str(b), pb), 'link'))
    units = tuple(Unit(str(i), 'template', '', tuple(ports[i]), i in residues)
                  for i in range(n))
    return UnitGraph(units, tuple(edges))


class TopologyTests(unittest.TestCase):
    def test_empty_and_isolated_units(self):
        result = analyze_topology(graph(0, []))
        self.assertFalse(result.connected)
        self.assertFalse(result.admitted)
        self.assertEqual(result.components, ())
        self.assertEqual(result.cycle_rank, 0)
        single = analyze_topology(graph(1, [], {0}))
        self.assertTrue(single.connected)
        self.assertFalse(single.admitted)
        self.assertEqual(single.components[0].unit_ids, ('0',))
        self.assertEqual(single.components[0].cycle_rank, 0)

    def test_tree_and_two_edge_path(self):
        result = analyze_topology(graph(3, [(0, 1), (1, 2)], {1}))
        self.assertTrue(result.connected)
        self.assertFalse(result.has_peptide_cycle)
        self.assertEqual((result.cycle_rank, result.inter_unit_cycle_rank), (0, 0))
        self.assertEqual(result.components[0].edge_count, 2)

    def test_triangle_and_multi_cycle(self):
        triangle = analyze_topology(graph(3, [(0, 1), (1, 2), (2, 0)], {1}))
        self.assertTrue(triangle.admitted)
        self.assertEqual((triangle.cycle_rank, triangle.inter_unit_cycle_rank), (1, 1))
        multi = analyze_topology(graph(4, [(0, 1), (1, 2), (2, 0),
                                           (0, 3), (3, 2)], {3}))
        self.assertTrue(multi.admitted)
        self.assertEqual(multi.cycle_rank, 2)
        self.assertEqual(multi.inter_unit_cycle_rank, 2)

    def test_parallel_edges_are_a_two_edge_cycle(self):
        result = analyze_topology(graph(2, [(0, 1), (0, 1)], {0}))
        self.assertTrue(result.admitted)
        self.assertEqual(result.cycle_rank, 1)
        self.assertEqual(result.components[0].edge_count, 2)
        self.assertEqual(result.components[0].self_edge_count, 0)

    def test_bridge_connecting_two_cycles(self):
        links = [(0, 1), (1, 2), (2, 0), (2, 3),
                 (3, 4), (4, 5), (5, 3)]
        result = analyze_topology(graph(6, links, {4}))
        self.assertTrue(result.admitted)
        self.assertEqual(result.cycle_rank, 2)
        self.assertEqual(len(result.components), 1)
        # A residue strictly between the two rings lies on neither ring.
        links = [(0, 1), (1, 2), (2, 0), (2, 6), (6, 3),
                 (3, 4), (4, 5), (5, 3)]
        result = analyze_topology(graph(7, links, {6}))
        self.assertTrue(result.connected)
        self.assertEqual(result.inter_unit_cycle_rank, 2)
        self.assertFalse(result.has_peptide_cycle)
        self.assertFalse(result.admitted)

    def test_ring_without_residue_and_residue_attached_by_bridge(self):
        cycle = [(0, 1), (1, 2), (2, 0)]
        self.assertFalse(analyze_topology(graph(3, cycle)).has_peptide_cycle)
        attached = analyze_topology(graph(4, cycle + [(2, 3)], {3}))
        self.assertEqual(attached.cycle_rank, 1)
        self.assertFalse(attached.has_peptide_cycle)
        self.assertFalse(attached.admitted)

    def test_explicit_self_edge_is_not_an_inter_unit_peptide_cycle(self):
        result = analyze_topology(graph(1, [(0, 0)], {0}))
        self.assertEqual(result.components[0].self_edge_count, 1)
        self.assertEqual(result.cycle_rank, 1)
        self.assertEqual(result.inter_unit_cycle_rank, 0)
        self.assertFalse(result.has_peptide_cycle)
        self.assertFalse(result.admitted)
        mixed = analyze_topology(graph(2, [(0, 0), (0, 1), (0, 1), (1, 1)], {1}))
        self.assertEqual((mixed.cycle_rank, mixed.inter_unit_cycle_rank), (3, 1))
        self.assertEqual(mixed.components[0].self_edge_count, 2)
        self.assertTrue(mixed.admitted)

    def test_disconnected_components_are_reported_but_never_admitted(self):
        links = [(0, 2), (2, 4), (4, 0), (1, 1), (3, 5)]
        result = analyze_topology(graph(7, links, {2, 1}))
        self.assertFalse(result.connected)
        self.assertTrue(result.has_peptide_cycle)
        self.assertFalse(result.admitted)
        self.assertEqual([c.unit_ids for c in result.components],
                         [('0', '2', '4'), ('1',), ('3', '5'), ('6',)])
        self.assertEqual([c.cycle_rank for c in result.components], [1, 1, 0, 0])
        self.assertEqual([c.has_peptide_cycle for c in result.components],
                         [True, False, False, False])
        self.assertEqual((result.cycle_rank, result.inter_unit_cycle_rank), (2, 1))

    def test_invalid_input_and_existing_structure_checks(self):
        for value in (None, [], 'graph', 1):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'UnitGraph'):
                analyze_topology(value)
        u = Unit('u', 'T', '', ('a', 'b'))
        with self.assertRaisesRegex(ValueError, 'unknown unit or port'):
            UnitGraph((u,), (Edge(Endpoint('u', 'a'), Endpoint('missing', 'b'), 'x'),))
        with self.assertRaisesRegex(ValueError, 'multiple'):
            UnitGraph((u,), (Edge(Endpoint('u', 'a'), Endpoint('u', 'b'), 'x'),) * 2)
        with self.assertRaisesRegex(ValueError, 'same endpoint'):
            Edge(Endpoint('u', 'a'), Endpoint('u', 'a'), 'x')
        with self.assertRaises(FrozenInstanceError):
            analyze_topology(graph(1, [])).connected = False

    def test_iterative_traversal_handles_long_path(self):
        n = 5000
        result = analyze_topology(graph(n, [(i, i + 1) for i in range(n - 1)], {0}))
        self.assertTrue(result.connected)
        self.assertFalse(result.admitted)
        self.assertEqual(result.cycle_rank, 0)

    def test_multigraph_against_independent_edge_removal_oracle(self):
        # An inter-unit edge is cyclic iff its endpoints remain connected after
        # removing that exact edge.  This slow oracle is only for small graphs.
        rng = random.Random(1729)
        pairs = list(itertools.combinations_with_replacement(range(5), 2))
        for _ in range(300):
            links = [rng.choice(pairs) for _ in range(rng.randrange(11))]
            residues = {i for i in range(5) if rng.choice((True, False))}
            expected = False
            for edge_id, (a, b) in enumerate(links):
                if a == b or not ({a, b} & residues):
                    continue
                reachable = {a}
                pending = [a]
                while pending:
                    x = pending.pop()
                    for i, (u, v) in enumerate(links):
                        if i == edge_id or u == v:
                            continue
                        y = v if u == x else u if v == x else None
                        if y is not None and y not in reachable:
                            reachable.add(y)
                            pending.append(y)
                if b in reachable:
                    expected = True
                    break
            with self.subTest(links=links, residues=residues):
                self.assertEqual(analyze_topology(graph(5, links, residues)).has_peptide_cycle,
                                 expected)


if __name__ == '__main__':
    unittest.main()
