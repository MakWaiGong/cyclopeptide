"""Synthetic projection semantics only; not source or chemistry authentication.

All atoms, identities, coordinates, and interface labels are caller declarations.
These tests do not establish a real interface, complete connectivity, leakage
absence, or recovery of precision lost before TypedTarget construction.
"""

import sys
import unittest
from dataclasses import fields, replace
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from cyclopeptide.flow.target_interface import InterfaceProjection, project_target_interface
from cyclopeptide.flow.typed_target import TargetBond, TypedTarget


_PER_ATOM_FIELDS = (
    'coordinates', 'elements', 'residue_types', 'interface_mask', 'atom_ids',
    'residue_ids', 'main_side_chain', 'formal_charges', 'aromatic',
    'hydrogen_bond_donor', 'hydrogen_bond_acceptor',
)
_OPTIONAL_ATOM_FIELDS = (
    'atom_ids', 'residue_ids', 'main_side_chain', 'formal_charges', 'aromatic',
    'hydrogen_bond_donor', 'hydrogen_bond_acceptor',
)


def _target():
    # Repeated residue IDs span selected and excluded atoms. Atom IDs are unique
    # but deliberately not in lexical order; neither ID determines selection.
    return TypedTarget(
        coordinates=((0, 0, 0), (11, 12, 13), (2, 2, 2), (31, 32, 33),
                     (4, 4, 4), (51, 52, 53)),
        coordinate_unit='declared-unit', coordinate_frame='declared-frame',
        elements=('B', 'N', 'X', 'O', 'K', 'S'),
        residue_types=('T0', 'T1', 'T2', 'T3', 'T4', 'T5'),
        interface_mask=(False, True, False, True, False, True),
        interface_source='user-declared',
        atom_ids=('outside-z', 'm19', 'outside-a', 'a01', 'outside-d', 'z13'),
        residue_ids=('same', 'same', 'other', 'same', 'same', 'same'),
        main_side_chain=(None, None, 'excluded', 'side', None, 'main'),
        formal_charges=(99, None, 42, 0, -99, -2),
        aromatic=(False, None, True, False, True, True),
        hydrogen_bond_donor=(True, False, True, None, False, True),
        hydrogen_bond_acceptor=(None, True, False, False, True, None),
        bonds=(TargetBond(5, 1, None), TargetBond(0, 1, 1),
               TargetBond(3, 5, 0), TargetBond(4, 0, 1.5),
               TargetBond(1, 3, 2), TargetBond(2, 5, -3)),
    )


def _single_atom(bonds):
    return TypedTarget(
        coordinates=((3, -1, 0),), coordinate_unit='u', coordinate_frame='f',
        elements=('opaque-element',), residue_types=('opaque-residue',),
        interface_mask=(True,), interface_source='user-declared',
        atom_ids=None, residue_ids=None, main_side_chain=None, bonds=bonds,
        formal_charges=None, aromatic=None, hydrogen_bond_donor=None,
        hydrogen_bond_acceptor=None,
    )


class TargetInterfaceProjectionTests(unittest.TestCase):
    def test_noncontiguous_rows_preserve_every_field_and_induced_bond_order(self):
        target = _target()
        result = project_target_interface(target)
        self.assertIs(type(result), InterfaceProjection)
        self.assertIs(type(result.target_snapshot), TypedTarget)
        self.assertIs(type(result.interface), TypedTarget)
        self.assertIsNot(result.target_snapshot, target)
        self.assertEqual(result.target_snapshot, target)
        self.assertIs(type(result.original_row_indices), tuple)
        self.assertEqual(result.original_row_indices, (1, 3, 5))

        projected = result.interface
        self.assertEqual(projected.coordinates,
                         ((11., 12., 13.), (31., 32., 33.), (51., 52., 53.)))
        self.assertEqual(projected.coordinate_unit, 'declared-unit')
        self.assertEqual(projected.coordinate_frame, 'declared-frame')
        self.assertEqual(projected.elements, ('N', 'O', 'S'))
        self.assertEqual(projected.residue_types, ('T1', 'T3', 'T5'))
        self.assertEqual(projected.interface_mask, (True, True, True))
        self.assertTrue(all(item is True for item in projected.interface_mask))
        self.assertEqual(projected.interface_source, 'user-declared')
        self.assertEqual(projected.atom_ids, ('m19', 'a01', 'z13'))
        self.assertEqual(projected.residue_ids, ('same', 'same', 'same'))
        self.assertEqual(projected.main_side_chain, (None, 'side', 'main'))
        self.assertEqual(projected.formal_charges, (None, 0, -2))
        self.assertIsNone(projected.formal_charges[0])
        self.assertIs(type(projected.formal_charges[1]), int)
        self.assertEqual(projected.aromatic, (None, False, True))
        self.assertIsNone(projected.aromatic[0])
        self.assertIs(projected.aromatic[1], False)
        self.assertIs(projected.aromatic[2], True)
        self.assertEqual(projected.hydrogen_bond_donor, (False, None, True))
        self.assertIs(projected.hydrogen_bond_donor[0], False)
        self.assertIsNone(projected.hydrogen_bond_donor[1])
        self.assertIs(projected.hydrogen_bond_donor[2], True)
        self.assertEqual(projected.hydrogen_bond_acceptor, (True, False, None))
        self.assertIs(projected.hydrogen_bond_acceptor[0], True)
        self.assertIs(projected.hydrogen_bond_acceptor[1], False)
        self.assertIsNone(projected.hydrogen_bond_acceptor[2])
        # These are the three internal input bonds, preserving direction and
        # declaration order rather than sorting either bonds or endpoints.
        self.assertEqual(projected.bonds, (TargetBond(2, 0, None),
                                           TargetBond(1, 2, 0),
                                           TargetBond(0, 1, 2)))
        self.assertIsNone(projected.bonds[0].order)
        self.assertEqual(projected.bonds[1].order, 0.0)
        self.assertEqual(result.target_snapshot.bonds, target.bonds)

    def test_reordering_upstream_rows_changes_projection_order_not_id_order(self):
        target = _target()
        permutation = (5, 0, 3, 2, 1, 4)
        changes = {name: tuple(getattr(target, name)[i] for i in permutation)
                   for name in _PER_ATOM_FIELDS}
        # Omit connectivity in this order-only case; remapping is tested above.
        changes['bonds'] = None
        reordered = replace(target, **changes)
        result = project_target_interface(reordered)
        self.assertEqual(result.original_row_indices, (0, 2, 4))
        self.assertEqual(result.interface.atom_ids, ('z13', 'a01', 'm19'))
        self.assertEqual(result.interface.coordinates,
                         ((51., 52., 53.), (31., 32., 33.), (11., 12., 13.)))
        self.assertEqual(result.interface.formal_charges, (-2, 0, None))
        self.assertEqual(result.interface.interface_mask, (True, True, True))
        self.assertIsNone(result.interface.bonds)

    def test_absent_ids_and_field_level_unknown_stay_unknown(self):
        changes = {name: None for name in _OPTIONAL_ATOM_FIELDS}
        changes['bonds'] = None
        target = replace(_target(), **changes)
        result = project_target_interface(target)
        self.assertEqual(result.original_row_indices, (1, 3, 5))
        self.assertEqual(result.interface.coordinates,
                         ((11., 12., 13.), (31., 32., 33.), (51., 52., 53.)))
        for name in _OPTIONAL_ATOM_FIELDS:
            with self.subTest(field=name):
                self.assertIsNone(getattr(result.target_snapshot, name))
                self.assertIsNone(getattr(result.interface, name))
        self.assertIsNone(result.interface.bonds)

    def test_none_empty_and_filtered_empty_bonds_are_distinct(self):
        target = _target()
        cases = (
            (None, None),
            ((), ()),
            ((TargetBond(1, 0, None), TargetBond(5, 2, 1)), ()),
        )
        for source_bonds, expected_bonds in cases:
            with self.subTest(source_bonds=source_bonds):
                result = project_target_interface(replace(target, bonds=source_bonds))
                self.assertEqual(result.target_snapshot.bonds, source_bonds)
                if source_bonds is None:
                    self.assertIsNone(result.interface.bonds)
                else:
                    self.assertIs(type(result.interface.bonds), tuple)
                    self.assertEqual(result.interface.bonds, expected_bonds)

    def test_single_atom_all_selected_and_duplicate_non_id_values(self):
        for bonds in (None, ()):
            with self.subTest(bonds=bonds):
                target = _single_atom(bonds)
                result = project_target_interface(target)
                self.assertEqual(result.original_row_indices, (0,))
                self.assertEqual(result.target_snapshot, target)
                self.assertEqual(result.interface, target)
                self.assertEqual(result.interface.interface_mask, (True,))
                if bonds is None:
                    self.assertIsNone(result.interface.bonds)
                else:
                    self.assertEqual(result.interface.bonds, ())

        # Equal coordinates and atom labels are not unique identity keys. Repeated
        # residue IDs are valid; only caller-supplied atom_ids must be unique.
        target = replace(
            _single_atom(()), coordinates=((1, 1, 1), (1, 1, 1), (1, 1, 1)),
            elements=('C', 'C', 'C'), residue_types=('R', 'R', 'R'),
            interface_mask=(True, True, True), atom_ids=('a', 'b', 'c'),
            residue_ids=('r', 'r', 'r'),
            bonds=(TargetBond(2, 0, None), TargetBond(0, 1, 0)),
        )
        result = project_target_interface(target)
        self.assertEqual(result.original_row_indices, (0, 1, 2))
        self.assertEqual(result.interface, target)
        self.assertEqual(result.interface.bonds,
                         (TargetBond(2, 0, None), TargetBond(0, 1, 0)))

    def test_result_is_read_only_and_isolated_from_later_original_changes(self):
        target = _target()
        result = project_target_interface(target)
        with self.assertRaises((AttributeError, TypeError)):
            result.original_row_indices = (0,)
        with self.assertRaises((AttributeError, TypeError)):
            result.interface.coordinates = ((0., 0., 0.),)

        # Bypassing a frozen record is used only to probe isolation of the
        # returned snapshot, not to claim resistance to arbitrary tampering.
        object.__setattr__(target, 'coordinates', ((100., 0., 0.),) + target.coordinates[1:])
        object.__setattr__(target.bonds[0], 'order', 99.0)
        self.assertEqual(result.target_snapshot.coordinates[0], (0., 0., 0.))
        self.assertIsNone(result.target_snapshot.bonds[0].order)
        self.assertIsNone(result.interface.bonds[0].order)
        self.assertEqual(result.interface.coordinates[0], (11., 12., 13.))

    def test_exact_typed_target_required(self):
        class TargetSubclass(TypedTarget):
            pass

        target = _target()
        subclass = TargetSubclass(**{field.name: getattr(target, field.name)
                                     for field in fields(TypedTarget)})
        for bad in (None, {}, object(), subclass):
            with self.subTest(input_type=type(bad)), self.assertRaises(ValueError):
                project_target_interface(bad)
        self.assertIs(type(project_target_interface(target).target_snapshot), TypedTarget)

    def test_invalid_forged_full_targets_are_rejected_before_filtering(self):
        # Each case is forged only after a valid construction. Several defects
        # are on row 0, which is outside the interface and must still be checked.
        cases = (
            ('empty coordinates', 'coordinates', ()),
            ('row length', 'coordinates', ((0., 0.),) + _target().coordinates[1:]),
            ('bool coordinate', 'coordinates', ((True, 0., 0.),) + _target().coordinates[1:]),
            ('nan coordinate', 'coordinates', ((float('nan'), 0., 0.),) + _target().coordinates[1:]),
            ('infinite coordinate', 'coordinates', ((float('inf'), 0., 0.),) + _target().coordinates[1:]),
            ('wrong coordinate type', 'coordinates', (('0', 0., 0.),) + _target().coordinates[1:]),
            ('blank excluded element', 'elements', ('',) + _target().elements[1:]),
            ('misaligned elements', 'elements', ('C',)),
            ('invalid interface item', 'interface_mask', (False, 1, False, True, False, True)),
            ('no selected rows', 'interface_mask', (False,) * 6),
            ('misaligned mask', 'interface_mask', (True,)),
            ('invalid source', 'interface_source', 'inferred'),
            ('duplicate atom IDs', 'atom_ids', ('m19', 'm19', 'x', 'y', 'z', 'w')),
            ('excluded charge bool', 'formal_charges', (False, None, 42, 0, -99, -2)),
            ('excluded aromatic integer', 'aromatic', (0, None, True, False, True, True)),
            ('bad optional length', 'hydrogen_bond_donor', (None,)),
            ('outside bond endpoint', 'bonds', (TargetBond(0, 6, None),)),
            ('duplicate unordered bonds', 'bonds', (TargetBond(0, 1, 1), TargetBond(1, 0, 1))),
            ('non-bond entry', 'bonds', ((0, 1, 1),)),
        )
        for label, name, invalid_value in cases:
            with self.subTest(label=label):
                target = _target()
                object.__setattr__(target, name, invalid_value)
                with self.assertRaises(ValueError):
                    project_target_interface(target)

    def test_forged_bond_contents_are_revalidated(self):
        class BondSubclass(TargetBond):
            pass

        for label, bond in (
            ('bool endpoint', TargetBond(0, 1, 1)),
            ('negative endpoint', TargetBond(0, 1, 1)),
            ('equal endpoints', TargetBond(0, 1, 1)),
            ('bool order', TargetBond(0, 1, 1)),
            ('nonfinite order', TargetBond(0, 1, 1)),
            ('subclass', BondSubclass(0, 1, 1)),
        ):
            target = _target()
            if label == 'bool endpoint':
                object.__setattr__(bond, 'first', False)
            elif label == 'negative endpoint':
                object.__setattr__(bond, 'first', -1)
            elif label == 'equal endpoints':
                object.__setattr__(bond, 'second', 0)
            elif label == 'bool order':
                object.__setattr__(bond, 'order', False)
            elif label == 'nonfinite order':
                object.__setattr__(bond, 'order', float('nan'))
            object.__setattr__(target, 'bonds', (bond,))
            with self.subTest(label=label), self.assertRaises(ValueError):
                project_target_interface(target)

    def test_binary64_boundaries_and_construction_precision_limit(self):
        # TypedTarget has already converted its source coordinates; projection
        # cannot recover or reject the original integer that was rounded there.
        rounded = 2 ** 53 + 1
        constructed = replace(_single_atom(None), coordinates=((rounded, 0, 0),))
        self.assertEqual(constructed.coordinates[0][0], float(2 ** 53))
        self.assertEqual(project_target_interface(constructed).interface.coordinates,
                         constructed.coordinates)

        # In contrast, deliberately forged post-construction coordinates are
        # validated against their current exact numeric values by the snapshot.
        for exact, expected in ((2 ** 53, float(2 ** 53)),
                                (2 ** 53 + 2, float(2 ** 53 + 2)),
                                (Fraction(1, 2), 0.5),
                                (float.fromhex('0x1.fffffffffffffp+1023'),
                                 float.fromhex('0x1.fffffffffffffp+1023')),
                                (float.fromhex('0x0.0000000000001p-1022'),
                                 float.fromhex('0x0.0000000000001p-1022'))):
            with self.subTest(exact=exact):
                target = _single_atom(None)
                object.__setattr__(target, 'coordinates', ((exact, 0, 0),))
                result = project_target_interface(target)
                self.assertEqual(result.target_snapshot.coordinates[0][0], expected)
                self.assertEqual(result.interface.coordinates[0][0], expected)
                self.assertIs(type(result.interface.coordinates[0][0]), float)
        for lossy in (2 ** 53 + 1, -(2 ** 53 + 1), Fraction(1, 10), 10 ** 400):
            with self.subTest(lossy=lossy):
                target = _single_atom(None)
                object.__setattr__(target, 'coordinates', ((lossy, 0, 0),))
                with self.assertRaises(ValueError):
                    project_target_interface(target)

    def test_snapshot_copy_failure_propagates_unchanged(self):
        failure = RuntimeError('sentinel from caller-owned value')

        class FailsOnCopy:
            def __deepcopy__(self, memo):
                raise failure

        target = _target()
        object.__setattr__(target, 'coordinate_frame', FailsOnCopy())
        with self.assertRaises(RuntimeError) as caught:
            project_target_interface(target)
        self.assertIs(caught.exception, failure)


if __name__ == '__main__':
    unittest.main()
