import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cyclopeptide.chemistry.expansion import (Atom, AtomGraph, Bond, AtomTemplate,
                                             UnitTemplate, expand_units)
from cyclopeptide.chemistry.rdkit_validation import validate_atom_graph
from cyclopeptide.chemistry.subgraph import Unit, UnitGraph


def atom(index, element='C', charge=0, stereo='', unit_stereo=''):
    return Atom(index, 'u', str(index), element, charge, stereo, unit_stereo, 't')


def bond(first, second, order=1):
    return Bond(first, second, order, 'test', 'template')


def codes(issues):
    return [issue.code for issue in issues]


class InputValidationTests(unittest.TestCase):
    def test_unrepresentable_formal_charge_rejected(self):
        for charge in (128, 255, 256, -129, -256):
            with self.subTest(charge=charge):
                graph = AtomGraph((Atom(0, 'u', 'a', 'C', charge, '', '', 'T'),), ())
                result = validate_atom_graph(graph)
                self.assertFalse(result.valid)
                self.assertIn('formal_charge', [issue.code for issue in result.errors])

    def test_malformed_inputs_are_reported_without_rdkit(self):
        cases = [
            (None, 'graph_type'),
            (AtomGraph((), ()), 'empty_graph'),
            (AtomGraph([atom(0)], ()), 'graph_type'),
            (AtomGraph(('not an atom',), ()), 'atom_type'),
            (AtomGraph((atom(1),), ()), 'atom_index'),
            (AtomGraph((atom(True),), ()), 'atom_index'),
            (AtomGraph((atom(0, charge=True),), ()), 'formal_charge'),
            (AtomGraph((atom(0, element=''),), ()), 'element'),
            (AtomGraph((atom(0),), ('not a bond',)), 'bond_type'),
            (AtomGraph((atom(0),), (bond(0, 1),)), 'bond_index'),
            (AtomGraph((atom(0),), (bond(-1, 0),)), 'bond_index'),
            (AtomGraph((atom(0),), (bond(False, 0),)), 'bond_index'),
            (AtomGraph((atom(0),), (bond(0, 0),)), 'bond_index'),
            (AtomGraph((atom(0), atom(1)), (bond(0, 1), bond(1, 0))), 'duplicate_bond'),
            (AtomGraph((atom(0), atom(1)), (bond(0, 1, 1.25),)), 'bond_order'),
            (AtomGraph((atom(0), atom(1)), (bond(0, 1, True),)), 'bond_order'),
        ]
        for graph, code in cases:
            with self.subTest(code=code, graph=graph):
                result = validate_atom_graph(graph)
                self.assertFalse(result.valid)
                self.assertIsNone(result.molecule)
                self.assertIn(code, codes(result.errors))

    def test_unavailable_dependency_is_a_failure_not_import_crash(self):
        with patch('cyclopeptide.chemistry.rdkit_validation.import_module', side_effect=ImportError('missing')):
            result = validate_atom_graph(AtomGraph((atom(0),), ()))
        self.assertFalse(result.valid)
        self.assertEqual(codes(result.errors), ['rdkit_unavailable'])
        self.assertIn('implicit_hydrogens', codes(result.warnings))


@unittest.skipUnless(importlib.util.find_spec('rdkit') is not None, 'RDKit is not installed')
class RDKitValidationTests(unittest.TestCase):
    def test_expanded_template_is_validated_without_changing_input(self):
        template = UnitTemplate('water', (AtomTemplate('O', 'O'),), (), ())
        graph = expand_units(UnitGraph((Unit('w', 'water', '', ()),), ()),
                             {('water', ''): template}, {})
        result = validate_atom_graph(graph)
        self.assertTrue(result.valid, result.errors)
        self.assertEqual(result.molecule.GetAtomWithIdx(0).GetTotalNumHs(), 2)
        self.assertEqual(graph.atoms[0].element, 'O')

    def test_valid_molecule_preserves_indices_types_and_charges(self):
        # Ammonium and the isolated molecule CH3-C#N, with order deliberately
        # different from endpoint sort order to check bond-index preservation.
        graph = AtomGraph((atom(0, 'N', 1), atom(1), atom(2), atom(3, 'N')),
                          (bond(2, 3, 3), bond(1, 2, 1)))
        result = validate_atom_graph(graph)
        self.assertTrue(result.valid, result.errors)
        mol = result.molecule
        self.assertEqual([(a.GetIdx(), a.GetSymbol(), a.GetFormalCharge()) for a in mol.GetAtoms()],
                         [(0, 'N', 1), (1, 'C', 0), (2, 'C', 0), (3, 'N', 0)])
        self.assertEqual([(b.GetIdx(), b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondTypeAsDouble())
                          for b in mol.GetBonds()], [(0, 2, 3, 3.0), (1, 1, 2, 1.0)])
        self.assertEqual(mol.GetAtomWithIdx(0).GetTotalNumHs(), 4)
        self.assertIn('implicit_hydrogens', codes(result.warnings))

    def test_valid_double_bond(self):
        result = validate_atom_graph(AtomGraph((atom(0), atom(1, 'O')), (bond(0, 1, 2),)))
        self.assertTrue(result.valid, result.errors)
        self.assertEqual(result.molecule.GetBondWithIdx(0).GetBondTypeAsDouble(), 2)

    def test_benzene_aromatic_ring(self):
        graph = AtomGraph(tuple(atom(i) for i in range(6)),
                          tuple(bond(i, (i + 1) % 6, 1.5) for i in range(6)))
        result = validate_atom_graph(graph)
        self.assertTrue(result.valid, result.errors)
        self.assertTrue(all(a.GetIsAromatic() for a in result.molecule.GetAtoms()))
        self.assertTrue(all(b.GetIsAromatic() and b.GetBondTypeAsDouble() == 1.5
                            for b in result.molecule.GetBonds()))
        self.assertEqual([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in result.molecule.GetBonds()],
                         [(i, (i + 1) % 6) for i in range(6)])

    def test_kekule_benzene_is_normalized_without_reordering(self):
        graph = AtomGraph(tuple(atom(i) for i in range(6)),
                          tuple(bond(i, (i + 1) % 6, 1 if i % 2 else 2) for i in range(6)))
        result = validate_atom_graph(graph)
        self.assertTrue(result.valid, result.errors)
        self.assertTrue(all(b.GetIsAromatic() for b in result.molecule.GetBonds()))
        self.assertEqual([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in result.molecule.GetBonds()],
                         [(i, (i + 1) % 6) for i in range(6)])

    def test_invalid_valence_aromaticity_and_element(self):
        cases = [
            (AtomGraph(tuple(atom(i) for i in range(6)), tuple(bond(0, i) for i in range(1, 6))), 'sanitize'),
            (AtomGraph((atom(0), atom(1)), (bond(0, 1, 1.5),)), 'sanitize'),
            (AtomGraph((atom(0, 'Xx'),), ()), 'element'),
            (AtomGraph((atom(0, '*'),), ()), 'element'),
        ]
        for graph, code in cases:
            with self.subTest(graph=graph):
                result = validate_atom_graph(graph)
                self.assertFalse(result.valid)
                self.assertIn(code, codes(result.errors))
                self.assertIsNone(result.molecule)

    def test_stereo_labels_are_warned_not_assigned(self):
        graph = AtomGraph((atom(0, stereo='R'), atom(1, unit_stereo='L')), (bond(0, 1),))
        result = validate_atom_graph(graph)
        self.assertTrue(result.valid, result.errors)
        stereo_warnings = [w for w in result.warnings if w.code == 'unverified_stereochemistry']
        self.assertEqual([w.index for w in stereo_warnings], [0, 1])
        self.assertTrue(all(str(a.GetChiralTag()) == 'CHI_UNSPECIFIED' for a in result.molecule.GetAtoms()))


if __name__ == '__main__':
    unittest.main()
