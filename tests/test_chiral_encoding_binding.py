"""Declared encoding snapshots are not provenance or chemistry validation."""

import copy
import pickle
import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from cyclopeptide.flow.chiral_encoding_binding import ChiralEncodingBinding


class ChiralEncodingBindingTests(unittest.TestCase):
    def setUp(self):
        self.vocabularies = {
            'atoms': {'N': 1, 'C': 0},
            'bonds': {'single': 0, 'double': 1, 'aromatic': 2},
            'target_elements': {'N': 1, 'C': 0},
            'target_residues': {'B': 1, 'A': 0},
        }
        self.bond_categories = {2: 'double', 1.5: 'aromatic', 1: 'single'}

    def binding(self, *, coordinate_unit='angstrom', vocabularies=None,
                bond_categories=None):
        return ChiralEncodingBinding(
            coordinate_unit=coordinate_unit,
            vocabularies=self.vocabularies if vocabularies is None else vocabularies,
            bond_categories=self.bond_categories if bond_categories is None else bond_categories,
        )

    def test_canonical_order_and_semantic_equality(self):
        binding = self.binding()
        self.assertEqual(binding.coordinate_unit, 'angstrom')
        self.assertEqual(binding.vocabularies, (
            ('atoms', (('C', 0), ('N', 1))),
            ('bonds', (('aromatic', 2), ('double', 1), ('single', 0))),
            ('target_elements', (('C', 0), ('N', 1))),
            ('target_residues', (('A', 0), ('B', 1))),
        ))
        self.assertEqual(binding.bond_categories,
                         ((1, 'single'), (1.5, 'aromatic'), (2, 'double')))

        # Both the outer and inner insertion orders differ, but the declarations
        # describe exactly the same mapping. Numeric bond-order keys use value
        # semantics (1 and 1.0 are the same supported order).
        reversed_vocabularies = {
            name: dict(reversed(tuple(mapping.items())))
            for name, mapping in reversed(tuple(self.vocabularies.items()))
        }
        equivalent = self.binding(vocabularies=reversed_vocabularies,
                                  bond_categories={1.0: 'single', 1.5: 'aromatic',
                                                   2.0: 'double'})
        self.assertEqual(binding, equivalent)

        for name in self.vocabularies:
            swapped = copy.deepcopy(self.vocabularies)
            first, second = list(swapped[name])[:2]
            swapped[name][first], swapped[name][second] = (
                swapped[name][second], swapped[name][first])
            with self.subTest(vocabulary=name):
                self.assertNotEqual(binding, self.binding(vocabularies=swapped))
        self.assertNotEqual(binding, self.binding(coordinate_unit='nanometer'))
        self.assertNotEqual(binding, self.binding(
            bond_categories={1: 'double', 1.5: 'aromatic', 2: 'single'}))

    def test_deep_snapshot_frozen_slots_and_pickle_round_trip(self):
        vocabularies = copy.deepcopy(self.vocabularies)
        categories = dict(self.bond_categories)
        binding = self.binding(vocabularies=vocabularies, bond_categories=categories)
        independent = self.binding()
        self.assertEqual(binding, independent)
        self.assertFalse(hasattr(binding, '__dict__'))
        with self.assertRaises(FrozenInstanceError):
            binding.coordinate_unit = 'nanometer'
        with self.assertRaises(TypeError):
            binding.vocabularies[0][1][0][1] = 9
        with self.assertRaises(TypeError):
            binding.bond_categories[0][1] = 'different'

        vocabularies['atoms']['C'] = 99
        vocabularies['bonds'].clear()
        vocabularies['target_elements']['extra'] = 2
        vocabularies['target_residues'] = {'changed': 0}
        categories[1] = 'changed'
        categories.clear()
        self.assertEqual(binding, independent)
        restored = pickle.loads(pickle.dumps(binding))
        self.assertIsNot(restored, binding)
        self.assertEqual(restored, independent)
        self.assertFalse(hasattr(restored, '__dict__'))

    def test_invalid_units_are_rejected(self):
        for unit in (None, True, 2, '', '  '):
            with self.subTest(unit=unit):
                with self.assertRaises((TypeError, ValueError)) as error:
                    self.binding(coordinate_unit=unit)
                self.assertTrue(str(error.exception).strip())

    def test_invalid_vocabulary_declarations_are_rejected(self):
        variants = [None, [], {}, {**self.vocabularies, 'extra': {'X': 0}}]
        for name in self.vocabularies:
            # Preserve every original label, especially the bond-category
            # references, so another validation rule cannot hide an invalid
            # label or index in the vocabulary under test.
            original = self.vocabularies[name]
            indexed_one = next(label for label, index in original.items() if index == 1)
            first, second = list(original)[:2]
            malformed_mappings = [None, [], {}]
            for label in ('', '  ', 1):
                mapping = dict(original)
                mapping[label] = max(original.values()) + 1
                malformed_mappings.append(mapping)
            for invalid_index in (True, -1, 1.0):
                mapping = dict(original)
                mapping[indexed_one] = invalid_index
                if invalid_index is True or type(invalid_index) is float:
                    self.assertEqual(mapping, original)
                malformed_mappings.append(mapping)
            mapping = dict(original)
            mapping[second] = mapping[first]
            malformed_mappings.append(mapping)
            for mapping in malformed_mappings:
                variant = copy.deepcopy(self.vocabularies)
                variant[name] = mapping
                variants.append(variant)
            variant = copy.deepcopy(self.vocabularies)
            del variant[name]
            variants.append(variant)
        for variant in variants:
            with self.subTest(vocabularies=variant):
                with self.assertRaises((TypeError, ValueError)) as error:
                    ChiralEncodingBinding(coordinate_unit='angstrom', vocabularies=variant,
                                          bond_categories=self.bond_categories)
                self.assertTrue(str(error.exception).strip())

    def test_invalid_bond_categories_are_rejected(self):
        variants = (None, [], {}, {True: 'single'}, {'1': 'single'}, {0: 'single'},
                    {4: 'single'}, {1: ''}, {1: '  '}, {1: None},
                    {1: 'not-in-bond-vocabulary'}, {1: 'single', 2: 'single'})
        for variant in variants:
            with self.subTest(bond_categories=variant):
                with self.assertRaises((TypeError, ValueError)) as error:
                    ChiralEncodingBinding(coordinate_unit='angstrom', vocabularies=self.vocabularies,
                                          bond_categories=variant)
                self.assertTrue(str(error.exception).strip())


if __name__ == '__main__':
    unittest.main()
