"""Synthetic interface check, not a molecular model or benchmark."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cyclopeptide.chemistry.subgraph import Edge, Endpoint, Seam, Unit, UnitGraph, inherit_subgraph
from cyclopeptide.evolution.selection import Candidate, retain_population
from cyclopeptide.flow import FlowCondition, integrate, repair_initial


class CoreIntegrationTest(unittest.TestCase):
    def test_cross_repair_flow_and_retention_interfaces(self):
        # One abstract coordinate row per unit is a toy convention only; real
        # molecules require independently validated unit-to-atom expansion.
        def parent(prefix):
            units = tuple(Unit(prefix + s, s, '', ('l', 'r')) for s in ('0', '1', '2'))
            edges = tuple(Edge(Endpoint(prefix + str(i), 'r'),
                               Endpoint(prefix + str(i + 1), 'l'), 'link')
                          for i in range(2))
            return UnitGraph(units, edges)

        result = inherit_subgraph(
            parent('a'), parent('b'), frozenset({'a1'}), frozenset({'b1'}),
            (Seam(Endpoint('a0', 'r'), Endpoint('b1', 'l'), 'link'),
             Seam(Endpoint('a2', 'l'), Endpoint('b1', 'r'), 'link')),
        )
        parent_coords = ((0, 0, 0), (1, 0, 0), (2, 0, 0))
        order = {u.id: i for i, u in enumerate(result.graph.units)}
        inherited = {order[o.child]: int(o.parent_unit[1:])
                     for o in result.lineage.units if o.parent_role == 'base'}
        new = set(range(len(order))) - set(inherited)
        start = repair_initial(parent_coords, len(order), inherited,
                               {i: (1, 0, 0) for i in new},
                               {i: (0, 0, 0) for i in new})
        endpoint = integrate(start, FlowCondition(result.graph),
                             lambda x, t, condition: tuple((0, 1, 0) for _ in x), 4)
        self.assertEqual(tuple(row[1] for row in endpoint), (1, 1, 1))
        self.assertEqual(result.graph.residue_count, 3)
        # These are supplied toy scores, not molecular evaluation outputs.
        locked = Candidate('old-graph', 'old-conformer', 0.5, 0.5)
        child = Candidate('new-graph', 'new-conformer', 0.7, 0.6)
        selected = retain_population([locked], [child], [locked], 2)
        self.assertEqual(selected.selected, (locked, child))
        self.assertEqual(selected.shortage, 0)


if __name__ == '__main__':
    unittest.main()
