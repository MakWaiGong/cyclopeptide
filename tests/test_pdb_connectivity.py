"""Observed PDB connectivity only: synthetic, fixed-column, no distance inference."""
from __future__ import annotations

import unittest

from cyclopeptide.data.pdb import parse_pdb
from cyclopeptide.data.records import (CovalentConnection, DataValidationError, IndexEntry,
                                       ParsedChain, ParsedComplex)


def atom(serial=1, name='CA', residue='ALA', chain='R', number=1,
         altloc='', insertion='', record='ATOM', x=0.0):
    element = 'S' if name == 'SG' else name[0]
    return (f'{record:<6}{serial:5d} {name:<4}{altloc:1}{residue:>3} {chain:1}'
            f'{number:4d}{insertion:1}   {x:8.3f}{2.0:8.3f}{3.0:8.3f}'
            f'{1.0:6.2f}{20.0:6.2f}          {element:>2}  \n')


def fixed(record, fields):
    line = list(' ' * 80)
    line[:6] = f'{record:<6}'
    for start, text in fields:
        line[start:start + len(text)] = text
    return ''.join(line) + '\n'


def link(first=('C', '', 'ALA', 'L', 1, ''), second=('N', '', 'GLY', 'L', 2, ''),
         symmetry=('', '')):
    fields = []
    for offset, endpoint in zip((0, 30), (first, second)):
        name, altloc, residue, chain, number, insertion = endpoint
        fields.extend([(offset + 12, f'{name:<4}'), (offset + 16, f'{altloc:1}'),
                       (offset + 17, f'{residue:>3}'), (offset + 21, chain),
                       (offset + 22, f'{number:4d}'), (offset + 26, f'{insertion:1}')])
    fields.extend([(59, f'{symmetry[0]:>6}'), (66, f'{symmetry[1]:>6}')])
    return fixed('LINK', fields)


def ssbond(first=('L', 1, ''), second=('L', 2, ''), symmetry=('', '')):
    fields = [(7, '  1')]
    for offset, endpoint in zip((0, 14), (first, second)):
        chain, number, insertion = endpoint
        fields.extend([(offset + 11, 'CYS'), (offset + 15, chain),
                       (offset + 17, f'{number:4d}'), (offset + 21, f'{insertion:1}')])
    fields.extend([(59, f'{symmetry[0]:>6}'), (66, f'{symmetry[1]:>6}')])
    return fixed('SSBOND', fields)


def conect(first, *targets):
    return 'CONECT' + ''.join(f'{serial:5d}' for serial in (first, *targets)) + '\n'


def ter(chain='L', number=1):
    return fixed('TER', [(17, 'ALA'), (21, chain), (22, f'{number:4d}')])


class PDBConnectivityTests(unittest.TestCase):
    def parse(self, text):
        return parse_pdb(text.encode('ascii'), IndexEntry('fixture', 'R', 'L'),
                         source='fixture', split='train')

    def pair(self):
        return atom() + atom(2, 'C', 'ALA', 'L') + atom(3, 'N', 'GLY', 'L', 2)

    def sulfur(self):
        return atom() + atom(2, 'SG', 'CYS', 'L') + atom(3, 'SG', 'CYS', 'L', 2)

    def test_backward_compatible_defaults(self):
        chain = ParsedChain('L', (), (), ())
        sample = ParsedComplex('id', 'fixture', 'train', '', chain, chain, None, 1, '', '')
        self.assertEqual(chain.break_after, ())
        self.assertEqual(sample.connections, ())
        self.assertIsNone(sample.chemistry_binding)

    def test_no_connectivity_invented_from_coordinates(self):
        self.assertEqual(self.parse(self.pair()).connections, ())

    def test_conect_after_endmdl_and_after_last_model(self):
        text = ('MODEL        7\n' + self.pair() + 'ENDMDL\n' + conect(2, 3) +
                'MODEL        8\n' + self.pair() + 'ENDMDL\n' + conect(3, 2))
        sample = self.parse(text)
        self.assertEqual(sample.model, 7)
        self.assertEqual(sample.connections, (CovalentConnection(2, 3, 'CONECT'),))

    def test_other_model_connections_and_ter_are_ignored(self):
        text = ('MODEL        1\n' + self.pair() + 'ENDMDL\nMODEL        2\n' +
                self.pair() + conect(2, 999) + link(symmetry=('2555', '')) +
                ssbond() + ter() + 'ENDMDL\n')
        sample = self.parse(text)
        self.assertEqual(sample.connections, ())
        self.assertEqual(sample.peptide.break_after, ())

    def test_repeated_and_reversed_conect_keep_explicit_double_order(self):
        sample = self.parse(self.pair() + conect(3, 2, 2) + conect(2, 3) + conect(3, 2))
        self.assertEqual(sample.connections, (CovalentConnection(2, 3, 'CONECT', 2),))

    def test_conect_single_occurrences_leave_order_unknown(self):
        sample = self.parse(self.pair() + conect(2, 3) + conect(3, 2) + conect(2, 3))
        self.assertEqual(sample.connections, (CovalentConnection(2, 3, 'CONECT', None),))

    def test_conect_triple_order_and_explicit_order_merge(self):
        sample = self.parse(self.pair() + conect(2, 3) + conect(3, 2, 2, 2) + conect(2, 3, 3, 3))
        self.assertEqual(sample.connections, (CovalentConnection(2, 3, 'CONECT', 3),))

    def test_conflicting_or_unsupported_conect_order_rejected(self):
        for records in (conect(2, 3, 3) + conect(3, 2, 2, 2),
                        conect(2, 3, 3) + conect(2, 3, 3, 3), conect(2, 3, 3, 3, 3)):
            with self.subTest(records=records), self.assertRaisesRegex(DataValidationError, 'CONECT bond order'):
                self.parse(self.pair() + records)

    def test_legacy_non_covalent_conect_fields_not_read_as_bonds(self):
        sample = self.parse(self.pair() + fixed('CONECT', [(6, '    2'), (31, '  999')]))
        self.assertEqual(sample.connections, ())

    def test_link_before_model_resolves_fixed_columns(self):
        text = link(symmetry=('1555', '')) + 'MODEL        3\n' + self.pair() + 'ENDMDL\n'
        self.assertEqual(self.parse(text).connections, (CovalentConnection(2, 3, 'LINK'),))

    def test_link_matches_insertion_code_and_hetatm(self):
        text = (atom() + atom(2, 'C', 'ALA', 'L', -1, insertion='A', record='HETATM') +
                atom(3, 'N', 'GLY', 'L', 2, insertion='B') +
                link(('C', '', 'ALA', 'L', -1, 'A'), ('N', '', 'GLY', 'L', 2, 'B')))
        self.assertEqual(self.parse(text).connections, (CovalentConnection(2, 3, 'LINK'),))

    def test_ssbond_resolves_sulfur_and_keeps_distinct_source(self):
        text = self.sulfur() + ssbond(symmetry=('1555', '1555')) + conect(2, 3) + ssbond()
        self.assertEqual(self.parse(text).connections, (CovalentConnection(2, 3, 'SSBOND'),
                                                       CovalentConnection(2, 3, 'CONECT')))

    def test_ssbond_matches_insertion_codes(self):
        text = (atom() + atom(2, 'SG', 'CYS', 'L', 4, insertion='A') +
                atom(3, 'SG', 'CYS', 'L', 4, insertion='B') +
                ssbond(('L', 4, 'A'), ('L', 4, 'B')))
        self.assertEqual(self.parse(text).connections, (CovalentConnection(2, 3, 'SSBOND'),))

    def test_ter_marks_previous_selected_residue(self):
        text = atom() + atom(2, 'C', 'ALA', 'L') + ter() + atom(3, 'N', 'GLY', 'L', 2)
        sample = self.parse(text)
        self.assertEqual(sample.peptide.break_after, (sample.peptide.residues[0],))
        self.assertEqual(sample.receptor.break_after, ())
        self.assertEqual(sample.connections, ())

    def test_bare_ter_uses_preceding_chain(self):
        sample = self.parse(atom() + atom(2, 'C', 'ALA', 'L') + 'TER\n' + atom(3, 'N', 'GLY', 'L', 2))
        self.assertEqual(sample.peptide.break_after, (sample.peptide.residues[0],))

    def test_ter_on_other_chain_does_not_break_selected_chain(self):
        sample = self.parse(self.pair() + atom(4, chain='X') + 'TER\n')
        self.assertEqual(sample.peptide.break_after, ())
        self.assertEqual(sample.receptor.break_after, ())

    def test_ter_reused_location_fails_even_for_different_atom_name(self):
        with self.assertRaisesRegex(DataValidationError, 'across TER'):
            self.parse(atom() + atom(2, 'C', 'ALA', 'L') + ter() + atom(3, 'N', 'ALA', 'L'))

    def test_duplicate_selected_serial_rejected_without_connection(self):
        for text in (atom() + atom(1, chain='L'), self.pair() + atom(2, 'O', 'GLY', 'L', 2)):
            with self.subTest(text=text), self.assertRaisesRegex(DataValidationError, 'duplicate selected atom serial'):
                self.parse(text)

    def test_dangling_conect_and_named_endpoints_fail(self):
        for record in (conect(2, 999), conect(999, 2),
                       link(second=('O', '', 'GLY', 'L', 2, '')), ssbond()):
            with self.subTest(record=record), self.assertRaisesRegex(DataValidationError, 'dangling'):
                self.parse(self.pair() + record)

    def test_unselected_external_endpoint_rejected(self):
        extra = atom(4, 'N', 'GLY', 'X', 2)
        for record in (conect(2, 4), conect(4, 2),
                       link(second=('N', '', 'GLY', 'X', 2, '')), ssbond(second=('X', 2, ''))):
            with self.subTest(record=record), self.assertRaisesRegex(DataValidationError, 'unsupported external link'):
                self.parse(self.pair() + extra + record)

    def test_connections_only_on_other_chains_ignored(self):
        text = (self.pair() + atom(4, 'SG', 'CYS', 'X') + atom(5, 'SG', 'CYS', 'X', 2) +
                conect(4, 5) + ssbond(('X', 1, ''), ('X', 2, ''), symmetry=('2555', '')) +
                link(('SG', '', 'CYS', 'X', 1, ''), ('SG', '', 'CYS', 'X', 2, '')))
        self.assertEqual(self.parse(text).connections, ())

    def test_nonidentity_symmetry_on_selected_chains_rejected(self):
        for symmetry in (('2555', ''), ('', '1556'), ('1_555', '')):
            for record, atoms in ((link(symmetry=symmetry), self.pair()),
                                  (ssbond(symmetry=symmetry), self.sulfur())):
                with self.subTest(record=record), self.assertRaisesRegex(DataValidationError, 'unsupported symmetry'):
                    self.parse(atoms + record)

    def test_link_explicit_altloc_must_match_selected_atom(self):
        text = atom() + atom(2, 'C', 'ALA', 'L', altloc='A') + atom(3, 'N', 'GLY', 'L', 2)
        sample = self.parse(text + link(first=('C', 'A', 'ALA', 'L', 1, '')))
        self.assertEqual(sample.connections, (CovalentConnection(2, 3, 'LINK'),))
        for altloc in ('A', 'B'):
            with self.subTest(altloc=altloc), self.assertRaisesRegex(DataValidationError, 'unselected altloc'):
                self.parse(text + atom(4, 'C', 'ALA', 'L') + link(first=('C', altloc, 'ALA', 'L', 1, '')))

    def test_unspecified_altloc_with_multiple_conformers_is_ambiguous(self):
        text = self.pair() + atom(4, 'C', 'ALA', 'L', altloc='B')
        with self.assertRaisesRegex(DataValidationError, 'ambiguous LINK altloc'):
            self.parse(text + link())
        with self.assertRaisesRegex(DataValidationError, 'ambiguous SSBOND altloc'):
            self.parse(self.sulfur() + atom(4, 'SG', 'CYS', 'L', altloc='A') + ssbond())

    def test_conect_cannot_rebind_discarded_altloc_serial(self):
        text = atom() + atom(2, 'C', 'ALA', 'L', altloc='A') + atom(3, 'C', 'ALA', 'L')
        with self.assertRaisesRegex(DataValidationError, 'unselected altloc'):
            self.parse(text + conect(1, 2))
        self.assertEqual(self.parse(text + conect(1, 3)).connections,
                         (CovalentConnection(1, 3, 'CONECT'),))

    def test_conect_ambiguous_serial_with_unselected_chain_rejected(self):
        with self.assertRaisesRegex(DataValidationError, 'ambiguous CONECT serial'):
            self.parse(self.pair() + atom(2, chain='X') + conect(2, 3))

    def test_duplicate_names_and_residue_identity_rejected(self):
        for extra in (atom(4, 'C', 'ALA', 'L'), atom(4, 'O', 'GLY', 'L')):
            with self.subTest(extra=extra), self.assertRaises(DataValidationError):
                self.parse(self.pair() + extra + link())

    def test_self_connection_rejected(self):
        with self.assertRaisesRegex(DataValidationError, 'self connection'):
            self.parse(self.pair() + conect(2, 2))

    def test_invalid_numeric_and_truncated_connection_rejected(self):
        for record in ('CONECTxxxxx    2\n', 'LINK\n', 'SSBOND\n',
                       link().replace('   2', 'xxxx', 1)):
            with self.subTest(record=record), self.assertRaises(DataValidationError):
                self.parse(self.pair() + record)


if __name__ == '__main__':
    unittest.main()
