import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
try:
    import rdkit
except ImportError:
    rdkit = None

from cyclopeptide.chemistry.admission import admit_unit_graph
from cyclopeptide.chemistry.expansion import AtomTemplate, UnitTemplate
from cyclopeptide.chemistry.subgraph import Edge, Endpoint, Unit, UnitGraph


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.template = UnitTemplate('T', (AtomTemplate('C', 'C'),), (), (('l', 'C'), ('r', 'C')), '')
        self.units = tuple(Unit(str(i), 'T', '', ('l', 'r')) for i in range(3))
        self.edges = (Edge(Endpoint('0', 'r'), Endpoint('1', 'l'), 'link'),
                      Edge(Endpoint('1', 'r'), Endpoint('2', 'l'), 'link'),
                      Edge(Endpoint('2', 'r'), Endpoint('0', 'l'), 'link'))
        self.templates = {('T', ''): self.template}

    def test_rejects_incompatible_or_acyclic_before_rdkit(self):
        graph = UnitGraph(self.units, self.edges)
        self.assertEqual(admit_unit_graph(graph, self.templates, {'link': 1},
                                         compatibility=lambda *a: False).reason, 'edge_incompatible')
        path = UnitGraph(self.units, self.edges[:-1])
        self.assertEqual(admit_unit_graph(path, self.templates, {'link': 1},
                                         compatibility=lambda *a: True).reason, 'topology_rejected')

    @unittest.skipIf(rdkit is None, 'requires optional RDKit')
    def test_cycle_with_explicit_rules_runs_through_rdkit(self):
        result = admit_unit_graph(UnitGraph(self.units, self.edges), self.templates, {'link': 1},
                                  compatibility=lambda *a: True)
        self.assertTrue(result.admitted)
        self.assertEqual((len(result.atoms.atoms), len(result.atoms.bonds)), (3, 3))
        self.assertIn('implicit_hydrogens', {w.code for w in result.chemistry.warnings})


if __name__ == '__main__':
    unittest.main()
