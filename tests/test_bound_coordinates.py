import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cyclopeptide.chemistry.coordinates import AtomCoordinate, bind_atom_coordinates
from cyclopeptide.chemistry.expansion import AtomGraph, AtomTemplate, UnitTemplate, expand_units
from cyclopeptide.chemistry.subgraph import Unit, UnitGraph


class BoundCoordinatesTests(unittest.TestCase):
    def setUp(self):
        template = UnitTemplate('R', (AtomTemplate('a', 'C'), AtomTemplate('b', 'N')), (), (), '')
        self.graph = expand_units(UnitGraph((Unit('u', 'R', '', ()),), ()), {('R', ''): template}, {})

    def test_permuted_labelled_records_are_aligned(self):
        a, b = self.graph.atoms
        bound = bind_atom_coordinates(self.graph, [AtomCoordinate(b, (2, 0, 0)), AtomCoordinate(a, (1, 0, 0))])
        self.assertEqual(bound.coordinates, ((1, 0, 0), (2, 0, 0)))
        self.assertIs(bound.graph, self.graph)

    def test_rejects_duplicates_mismatched_atom_and_missing(self):
        a, b = self.graph.atoms
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            bind_atom_coordinates(self.graph, [AtomCoordinate(a, (0, 0, 0)), AtomCoordinate(a, (1, 0, 0))])
        with self.assertRaisesRegex(ValueError, 'identity'):
            bind_atom_coordinates(self.graph, [AtomCoordinate(a, (0, 0, 0)), AtomCoordinate(replace(b, element='O'), (1, 0, 0))])
        with self.assertRaisesRegex(ValueError, 'exactly'):
            bind_atom_coordinates(self.graph, [AtomCoordinate(a, (0, 0, 0))])
        with self.assertRaisesRegex(ValueError, 'indexed'):
            bind_atom_coordinates(AtomGraph((replace(a, index=0.0), b), ()), [])


if __name__ == '__main__':
    unittest.main()
