"""Self-contained synthetic CCD tests; fixtures are NOT chemical evidence."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from cyclopeptide.data.chemical_bridge import (
    AROMATIC_RULE, ChemicalBridgePolicy, LACTAM_RULE,
    build_chemical_complex, load_reference_library,
)
from cyclopeptide.data.records import (
    AtomRecord, CovalentConnection, DataValidationError, ParsedChain,
    ParsedComplex, ResidueIdentity,
)


POLICY = ChemicalBridgePolicy(True, True, True)


def fixture_atoms(code):
    # Independent reference geometry is reused to construct matching synthetic
    # observations, then deliberately changed in dedicated endpoint tests.
    if code == 'ACE':
        return [('CH3', 'C', (-1, 0, 0), 'N'), ('C', 'C', (0, 0, 0), 'N'),
                ('O', 'O', (0, 1, 0), 'N'), ('H', 'H', (-2, 0, 0), 'N')]
    if code == 'NME':
        return [('N', 'N', (0, 0, 0), 'N'), ('C', 'C', (1, 0, 0), 'N'),
                ('H', 'H', (0, 1, 0), 'N')]
    atoms = [('N', 'N', (0, 1, 0), 'N'), ('CA', 'C', (0, 0, 0), 'S'),
             ('C', 'C', (1, 0, 0), 'N'), ('O', 'O', (2, 0, 0), 'N'),
             ('OXT', 'O', (1, -1, 0), 'N')]
    if code == 'GLY':
        atoms[1] = ('CA', 'C', (0, 0, 0), 'N')
    else:
        atoms += [('CB', 'C', (0, 0, 1), 'S' if code in ('ILE', 'THR') else 'N')]
    if code == 'ILE':
        atoms += [('CG1', 'C', (1, 0, 2), 'N'), ('CG2', 'C', (0, 1, 2), 'N'),
                  ('CD1', 'C', (2, 0, 3), 'N')]
    if code == 'THR':
        atoms += [('OG1', 'O', (1, 0, 2), 'N'), ('CG2', 'C', (0, 1, 2), 'N')]
    if code == 'ASP':
        atoms += [('CG', 'C', (0, 0, 2), 'N'), ('OD1', 'O', (1, 0, 3), 'N'),
                  ('OD2', 'O', (-1, 0, 3), 'N')]
    if code == 'LYS':
        atoms += [(name, 'N' if name == 'NZ' else 'C', (0, 0, i), 'N')
                  for i, name in enumerate(('CG', 'CD', 'CE', 'NZ'), 2)]
    atoms += [('H', 'H', (-1, 1, 0), 'N')]
    return atoms


def fixture_bonds(code):
    if code == 'ACE':
        return [('CH3', 'C', 'SING'), ('C', 'O', 'DOUB'), ('CH3', 'H', 'SING')]
    if code == 'NME':
        return [('N', 'C', 'SING'), ('N', 'H', 'SING')]
    bonds = [('N', 'CA', 'SING'), ('CA', 'C', 'SING'), ('C', 'O', 'DOUB'),
             ('C', 'OXT', 'SING'), ('N', 'H', 'SING')]
    if code != 'GLY':
        bonds += [('CA', 'CB', 'SING')]
    if code == 'ILE':
        bonds += [('CB', 'CG1', 'SING'), ('CB', 'CG2', 'SING'), ('CG1', 'CD1', 'SING')]
    if code == 'THR':
        bonds += [('CB', 'OG1', 'SING'), ('CB', 'CG2', 'SING')]
    if code == 'ASP':
        bonds += [('CB', 'CG', 'SING'), ('CG', 'OD1', 'DOUB'), ('CG', 'OD2', 'SING')]
    if code == 'LYS':
        bonds += [(a, b, 'SING') for a, b in zip(('CB', 'CG', 'CD', 'CE'), ('CG', 'CD', 'CE', 'NZ'))]
    return bonds


def cif_bytes(code, *, charge='0', aromatic='N', stereo_override=None, ideal_missing=False):
    kind = 'NON-POLYMER' if code in ('ACE', 'NME') else 'L-PEPTIDE LINKING'
    lines = [f'data_{code}', f'_chem_comp.id {code}', f"_chem_comp.type '{kind}'", 'loop_']
    fields = ('comp_id', 'atom_id', 'type_symbol', 'charge', 'pdbx_stereo_config',
              'pdbx_leaving_atom_flag', 'pdbx_model_Cartn_x_ideal',
              'pdbx_model_Cartn_y_ideal', 'pdbx_model_Cartn_z_ideal')
    lines += ['_chem_comp_atom.' + field for field in fields]
    for name, element, position, stereo in fixture_atoms(code):
        if stereo_override is not None and stereo in ('R', 'S'):
            stereo = stereo_override
        coordinates = '? ? ?' if ideal_missing and name == 'CA' else ' '.join(map(str, position))
        lines += [f"{code} {name} {element} {charge} {stereo} {'Y' if name == 'OXT' else 'N'} {coordinates}"]
    lines += ['#', 'loop_']
    lines += ['_chem_comp_bond.' + field for field in
              ('comp_id', 'atom_id_1', 'atom_id_2', 'value_order', 'pdbx_aromatic_flag')]
    lines += [f'{code} {first} {second} {order} {aromatic}'
              for first, second, order in fixture_bonds(code)]
    return ('\n'.join(lines) + '\n').encode()


def write_library(path, raws):
    entries = []
    for code, raw in raws.items():
        (path / (code + '.cif')).write_bytes(raw)
        entries.append(dict(code=code, path=str(path / (code + '.cif')), bytes=len(raw),
                            sha256=hashlib.sha256(raw).hexdigest(), matched_original_receipt=True))
    manifest = dict(schema='ccd-bridge-verified-v1', historical_files_verified=entries, cap_downloads=[])
    (path / 'verification-manifest.json').write_text(json.dumps(manifest))
    return load_reference_library(path)


def sample(codes=('ALA',), *, omit=(), with_h=True, terminal_oxt=True,
           numbers=None, insertion_codes=None, break_indices=()):
    residues, records, mapping = [], [], []
    for index, code in enumerate(codes):
        residue = ResidueIdentity('L', numbers[index] if numbers else index + 1,
                                  insertion_codes[index] if insertion_codes else '', code, 'ATOM')
        residues.append(residue)
        for name, element, position, _ in fixture_atoms(code):
            if ((index, name) in omit or (not with_h and element == 'H')
                    or (name == 'OXT' and (index < len(codes) - 1 or not terminal_oxt))):
                continue
            coordinates = (position[0] + index * 5, position[1], position[2])
            records.append(AtomRecord(len(records) + 1, name, element, False, residue,
                                       coordinates, '', 1.0))
            mapping.append(index)
    peptide = ParsedChain('L', tuple(records), tuple(residues), tuple(mapping),
                          tuple(residues[i] for i in break_indices))
    target_residue = ResidueIdentity('R', 1, '', 'ALA', 'ATOM')
    target = AtomRecord(10000, 'CA', 'C', False, target_residue, (50., 50., 50.), '', 1.)
    receptor = ParsedChain('R', (target,), (target_residue,), (0,))
    return ParsedComplex('synthetic', 'unit-test', 'train', 'synthetic.pdb', receptor,
                         peptide, False, 1, '0' * 32, '1' * 64)


def serial(parsed, residue_index, atom_name):
    residue = parsed.peptide.residues[residue_index]
    return next(atom.serial for atom in parsed.peptide.atoms
                if atom.residue == residue and atom.name == atom_name)


class ChemicalBridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.raws = {code: cif_bytes(code) for code in ('ALA', 'GLY', 'ILE', 'THR', 'ASP', 'LYS', 'ACE', 'NME')}
        self.library = write_library(self.path, self.raws)

    def build(self, parsed=None, policy=POLICY):
        return build_chemical_complex(parsed or sample(), self.library, policy=policy)

    def test_hash_mismatch_rejected(self):
        with (self.path / 'ALA.cif').open('ab') as stream:
            stream.write(b'#tamper\n')
        with self.assertRaisesRegex(DataValidationError, 'SHA-256 mismatch'):
            load_reference_library(self.path)

    def test_manifest_duplicate_code_rejected(self):
        path = self.path / 'verification-manifest.json'
        manifest = json.loads(path.read_text())
        manifest['historical_files_verified'].append(manifest['historical_files_verified'][0])
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(DataValidationError, 'duplicate reference'):
            load_reference_library(self.path)

    def test_unknown_template_rejected(self):
        with self.assertRaisesRegex(DataValidationError, 'unknown ligand template'):
            self.build(sample(('UNK',)))

    def test_missing_heavy_atom_rejected(self):
        with self.assertRaisesRegex(DataValidationError, 'missing required heavy atom ALA.CB'):
            self.build(sample(omit=((0, 'CB'),)))

    def test_no_centers_rejected(self):
        with self.assertRaisesRegex(DataValidationError, 'no-center'):
            self.build(sample(('GLY',)))

    def test_ile_and_thr_have_two_independent_centers(self):
        for code in ('ILE', 'THR'):
            with self.subTest(code=code):
                result = self.build(sample((code,)))
                self.assertEqual([result.graph.atoms[c.center].name for c in result.stereo.centers], ['CA', 'CB'])
                for center in result.stereo.centers:
                    evidence = json.loads(center.verification_evidence)
                    self.assertEqual(evidence['ccd_sha256'], hashlib.sha256(self.raws[code]).hexdigest())
                    self.assertIn('not-chemical-admission', evidence['scope'])
                    self.assertEqual(evidence['ordered_atom_names'][1:], sorted(evidence['ordered_atom_names'][1:]))

    def test_hydrogen_stripping_order_and_target_unknowns(self):
        parsed = sample()
        result = self.build(parsed)
        expected = [atom for atom in parsed.peptide.atoms if atom.element != 'H']
        self.assertEqual([atom.name for atom in result.graph.atoms], [atom.name for atom in expected])
        self.assertEqual(result.endpoint.coordinates, tuple(atom.coordinates for atom in expected))
        self.assertEqual([row['pdb_serial'] for row in result.provenance['ligand_atom_mapping']],
                         [atom.serial for atom in expected])
        self.assertEqual(len(result.provenance['stripped_hydrogen_serials']), 1)
        self.assertEqual(result.target.interface_mask, (True,))
        for field in ('atom_ids', 'residue_ids', 'main_side_chain', 'bonds', 'formal_charges',
                      'aromatic', 'hydrogen_bond_donor', 'hydrogen_bond_acceptor'):
            self.assertIsNone(getattr(result.target, field))
        self.assertEqual(result.target.coordinate_frame, result.coordinate_frame)
        self.assertEqual(result.coordinate_unit, 'angstrom')
        json.dumps(result.provenance)

    def test_ace_nme_caps_use_exact_ccd_names_and_explicit_polymer_policy(self):
        result = self.build(sample(('ACE', 'ALA', 'NME')))
        self.assertEqual([(atom.unit_template, atom.name) for atom in result.graph.atoms
                          if atom.unit_template == 'NME'], [('NME', 'N'), ('NME', 'C')])
        self.assertEqual(len(result.stereo.centers), 1)
        self.assertEqual(len(result.provenance['ligand_stripped_hydrogen_serials']), 3)

    def test_lactam_requires_explicit_evidence_and_preserves_exception(self):
        parsed = sample(('LYS', 'ASP'), omit=((1, 'OD2'),))
        with self.assertRaisesRegex(DataValidationError, 'missing required heavy atom ASP.OD2'):
            self.build(parsed)
        connection = CovalentConnection(serial(parsed, 0, 'NZ'), serial(parsed, 1, 'CG'), 'CONECT')
        parsed = replace(parsed, connections=(connection,))
        result = self.build(parsed)
        self.assertEqual(len(result.provenance['reactions']), 1)
        reaction = result.provenance['reactions'][0]
        self.assertEqual(reaction['rule'], LACTAM_RULE)
        self.assertEqual(reaction['ccd_leaving_flag'], 'N')
        self.assertEqual(reaction['removed_unobserved_atom'], 'OD2')
        self.assertEqual(reaction['evidence']['source'], 'CONECT')
        self.assertTrue(any(bond.source == LACTAM_RULE and bond.order == 1 for bond in result.graph.bonds))
        with self.assertRaisesRegex(DataValidationError, 'accepted reaction policy'):
            self.build(parsed, ChemicalBridgePolicy(True, True, False))

    def test_lactam_does_not_drop_observed_od2(self):
        parsed = sample(('LYS', 'ASP'))
        parsed = replace(parsed, connections=(CovalentConnection(serial(parsed, 0, 'NZ'),
                                                                 serial(parsed, 1, 'CG'), 'LINK'),))
        with self.assertRaisesRegex(DataValidationError, 'absent ASP.OD2'):
            self.build(parsed)

    def test_multiple_lactams_cannot_reuse_reaction_port(self):
        for codes, omits, ends in (
            (('LYS', 'ASP', 'ASP'), ((1, 'OD2'), (2, 'OD2')), ((0, 'NZ', 1, 'CG'), (0, 'NZ', 2, 'CG'))),
            (('LYS', 'LYS', 'ASP'), ((2, 'OD2'),), ((0, 'NZ', 2, 'CG'), (1, 'NZ', 2, 'CG'))),
        ):
            parsed = sample(codes, omit=omits)
            connections = tuple(CovalentConnection(serial(parsed, a, an), serial(parsed, b, bn), 'CONECT')
                                for a, an, b, bn in ends)
            with self.subTest(codes=codes):
                with self.assertRaisesRegex(DataValidationError, 'port already occupied'):
                    self.build(replace(parsed, connections=connections))

    def test_multiple_backbone_bonds_cannot_reuse_port(self):
        parsed = sample(('ALA', 'ALA', 'ALA'))
        # Explicit residue 1 -> 3 conflicts with the accepted file-adjacent 1 -> 2.
        connection = CovalentConnection(serial(parsed, 0, 'C'), serial(parsed, 2, 'N'), 'LINK')
        with self.assertRaisesRegex(DataValidationError, 'port already occupied'):
            self.build(replace(parsed, connections=(connection,)))

    def test_outgoing_carbonyl_cannot_keep_oxt(self):
        parsed = sample(('ALA', 'ALA'))
        connection = CovalentConnection(serial(parsed, 1, 'C'), serial(parsed, 0, 'N'), 'LINK')
        with self.assertRaisesRegex(DataValidationError, 'observed OXT conflicts'):
            self.build(replace(parsed, connections=(connection,)))

    def test_explicit_intra_template_bond_must_exist_in_ccd(self):
        parsed = sample()
        connection = CovalentConnection(serial(parsed, 0, 'O'), serial(parsed, 0, 'CB'), 'CONECT')
        with self.assertRaisesRegex(DataValidationError, 'lacks a CCD bond'):
            self.build(replace(parsed, connections=(connection,)))

    def test_explicit_multiple_bond_order_must_match_template(self):
        parsed = sample()
        first, second = serial(parsed, 0, 'C'), serial(parsed, 0, 'O')
        accepted = replace(parsed, connections=(CovalentConnection(first, second, 'CONECT', 2),))
        self.build(accepted)
        rejected = replace(parsed, connections=(CovalentConnection(first, second, 'CONECT', 3),))
        with self.assertRaisesRegex(DataValidationError, 'explicit bond order conflicts with CCD'):
            self.build(rejected)

    def test_explicit_double_lactam_or_peptide_order_is_rejected(self):
        parsed = sample(('LYS', 'ASP'), omit=((1, 'OD2'),))
        connection = CovalentConnection(serial(parsed, 0, 'NZ'), serial(parsed, 1, 'CG'), 'CONECT', 2)
        with self.assertRaisesRegex(DataValidationError, 'single lactam rule'):
            self.build(replace(parsed, connections=(connection,)))
        parsed = sample(('ALA', 'ALA'))
        connection = CovalentConnection(serial(parsed, 0, 'C'), serial(parsed, 1, 'N'), 'CONECT', 2)
        with self.assertRaisesRegex(DataValidationError, 'single peptide rule'):
            self.build(replace(parsed, connections=(connection,)))

    def test_explicit_kekule_order_is_not_silently_reinterpreted(self):
        self.raws['ALA'] = cif_bytes('ALA', aromatic='Y')
        self.library = write_library(self.path, self.raws)
        parsed = sample()
        connection = CovalentConnection(serial(parsed, 0, 'C'), serial(parsed, 0, 'O'), 'CONECT', 2)
        with self.assertRaisesRegex(DataValidationError, 'aromatic/Kekule conversion unsupported'):
            self.build(replace(parsed, connections=(connection,)))

    def test_ter_and_gap_and_insertion_do_not_create_implicit_bonds(self):
        cases = [sample(('ALA', 'ALA'), break_indices=(0,)),
                 sample(('ALA', 'ALA'), numbers=(1, 3)),
                 sample(('ALA', 'ALA'), numbers=(1, 1), insertion_codes=('', 'A'))]
        for parsed in cases:
            with self.subTest(parsed=parsed.peptide.residues):
                with self.assertRaisesRegex(DataValidationError, 'disconnected ligand'):
                    self.build(parsed)
        parsed = cases[0]
        parsed = replace(parsed, connections=(CovalentConnection(serial(parsed, 0, 'C'),
                                                                 serial(parsed, 1, 'N'), 'LINK'),))
        result = self.build(parsed)
        self.assertEqual(len(result.provenance['ter_break_after']), 1)

    def test_polymer_policy_must_be_accepted(self):
        with self.assertRaisesRegex(DataValidationError, 'disconnected ligand'):
            self.build(sample(('ALA', 'ALA')), ChemicalBridgePolicy(False, True, False))
        with self.assertRaisesRegex(DataValidationError, 'explicit ChemicalBridgePolicy'):
            build_chemical_complex(sample(), self.library, policy=None)
        with self.assertRaisesRegex(DataValidationError, 'explicit bools'):
            ChemicalBridgePolicy(1, True, True)

    def test_terminal_oxt_policy_and_internal_omission_evidence(self):
        parsed = sample(('ALA', 'ALA'), terminal_oxt=False)
        with self.assertRaisesRegex(DataValidationError, 'terminal OXT'):
            self.build(parsed, ChemicalBridgePolicy(True, False, True))
        result = self.build(parsed)
        reasons = [row['reason'] for row in result.provenance['omitted_reference_atoms']]
        self.assertEqual(reasons, ['polymer-leaving-atom', 'unobserved-reference-terminal-group'])
        self.assertTrue(all(not row['coordinates_completed'] for row in result.provenance['omitted_reference_atoms']))

    def test_endpoint_rigid_transform_does_not_change_label_or_evidence(self):
        parsed = sample(('ILE',))
        baseline = self.build(parsed)
        rotated = tuple(replace(atom, coordinates=(-atom.coordinates[1] + 7,
                                                    atom.coordinates[0] - 2,
                                                    atom.coordinates[2] + 5))
                        for atom in parsed.peptide.atoms)
        transformed = self.build(replace(parsed, peptide=replace(parsed.peptide, atoms=rotated)))
        self.assertEqual(baseline.stereo, transformed.stereo)
        self.assertNotEqual(baseline.endpoint.coordinates, transformed.endpoint.coordinates)

    def test_mirrored_and_planar_endpoint_rejected_without_label_repair(self):
        parsed = sample()
        for planar in (False, True):
            records = tuple(replace(atom, coordinates=(atom.coordinates[0], atom.coordinates[1],
                                                       0.0 if planar else -atom.coordinates[2]))
                            for atom in parsed.peptide.atoms)
            with self.subTest(planar=planar):
                with self.assertRaisesRegex(DataValidationError, 'endpoint stereo'):
                    self.build(replace(parsed, peptide=replace(parsed.peptide, atoms=records)))

    def test_rs_token_is_not_direct_sign_mapping(self):
        first = self.build().stereo.centers[0].direction
        self.raws['ALA'] = cif_bytes('ALA', stereo_override='R')
        self.library = write_library(self.path, self.raws)
        self.assertEqual(self.build().stereo.centers[0].direction, first)

    def test_missing_ideal_geometry_does_not_fall_back_to_endpoint(self):
        self.raws['ALA'] = cif_bytes('ALA', ideal_missing=True)
        self.library = write_library(self.path, self.raws)
        with self.assertRaisesRegex(DataValidationError, 'missing CCD ideal geometry'):
            self.build()

    def test_unknown_charge_is_not_zero_filled(self):
        self.raws['ALA'] = cif_bytes('ALA', charge='?')
        with self.assertRaisesRegex(DataValidationError, 'required CCD field.*charge'):
            write_library(self.path, self.raws)

    def test_aromatic_rule_and_unknown_flag(self):
        self.raws['ALA'] = cif_bytes('ALA', aromatic='Y')
        self.library = write_library(self.path, self.raws)
        result = self.build()
        self.assertTrue(all(bond.order == 1.5 for bond in result.graph.bonds))
        self.assertEqual(result.provenance['rules']['aromatic'], AROMATIC_RULE)
        self.raws['ALA'] = cif_bytes('ALA', aromatic='?')
        with self.assertRaisesRegex(DataValidationError, 'required CCD field.*aromatic'):
            write_library(self.path, self.raws)

    def test_cross_target_covalent_and_unknown_crosslinks_rejected(self):
        parsed = sample(('ALA', 'ALA'))
        for connection, expected in (
            (CovalentConnection(serial(parsed, 0, 'CA'), 10000, 'LINK'), 'target-ligand'),
            (CovalentConnection(serial(parsed, 0, 'CB'), serial(parsed, 1, 'CB'), 'CONECT'), 'unsupported explicit'),
        ):
            with self.subTest(connection=connection):
                with self.assertRaisesRegex(DataValidationError, expected):
                    self.build(replace(parsed, connections=(connection,)))

    def test_flow_condition_has_exact_contract(self):
        result = self.build()
        condition = result.flow_condition('glob', retained_positions={})
        self.assertEqual(set(condition.data), {'mode', 'target', 'stereo', 'retained_positions'})
        self.assertIs(condition.graph, result.graph)
        with self.assertRaisesRegex(DataValidationError, 'glob requires'):
            result.flow_condition('glob', retained_positions={0: (0, 0, 0)})


if __name__ == '__main__':
    unittest.main()
