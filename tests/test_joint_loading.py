"""Small explicit fixtures only: these are not chemistry or real-data evidence."""
from dataclasses import replace
import json
import unittest
from types import MappingProxyType

from cyclopeptide.data.chemical_bridge import (
    ReferenceAtom, ReferenceBond, ReferenceLibrary, ReferenceTemplate,
)
from cyclopeptide.data.joint_catalog import build_explicit_joint_catalog
from cyclopeptide.data.joint_loading import (
    JointTrainingRecord, encode_joint_complex, record_from_dict, record_from_json,
    record_to_dict, record_to_json, validate_joint_training_record, validate_target_encoding,
)
from cyclopeptide.data.records import (
    AtomRecord, CovalentConnection, ParsedChain, ParsedComplex, ResidueIdentity,
)


def synthetic_library():
    templates = {}
    for index, code in enumerate(('ALA', 'CYS', 'GLY')):
        geometry = {'N': (0., 1., 0.), 'CA': (0., 0., 0.), 'C': (1., 0., 0.),
                    'O': (2., 0., 0.), 'OXT': (1., -1., 0.)}
        if code != 'GLY':
            geometry['CB'] = (0., 0., 1.)
        if code == 'CYS':
            geometry['SG'] = (0., 0., 2.)
        atoms = tuple(ReferenceAtom(name, name[0], 0,
                                    'S' if name == 'CA' and code != 'GLY' else 'N',
                                    name == 'OXT', point)
                      for name, point in geometry.items())
        bonds = [('N', 'CA', 1.), ('CA', 'C', 1.), ('C', 'O', 2.), ('C', 'OXT', 1.)]
        if code != 'GLY':
            bonds.append(('CA', 'CB', 1.))
        if code == 'CYS':
            bonds.append(('CB', 'SG', 1.))
        refs = tuple(ReferenceBond(a, b, order, 'DOUB' if order == 2 else 'SING', False)
                     for a, b, order in bonds)
        templates[code] = ReferenceTemplate(code, str(index + 1) * 64,
                                            'L-PEPTIDE LINKING', atoms, refs)
    return ReferenceLibrary('synthetic-only', '4' * 64, MappingProxyType(templates))


def synthetic_sample(library, codes=('ALA', 'CYS', 'GLY'), *, closure='HT',
                     explicit_backbone=True):
    residues = tuple(ResidueIdentity('L', i + 1, '', code, 'ATOM')
                     for i, code in enumerate(codes))
    atoms, indices = [], []
    for i, residue in enumerate(residues):
        for ref in library.templates[residue.name].atoms:
            if ref.name == 'OXT' and (i < len(residues) - 1 or closure == 'HT'):
                continue
            xyz = (ref.ideal[0] + i * 5., ref.ideal[1], ref.ideal[2])
            atoms.append(AtomRecord(len(atoms) + 1, ref.name, ref.element, False,
                                    residue, xyz, '', 1.))
            indices.append(i)
    peptide = ParsedChain('L', tuple(atoms), residues, tuple(indices), ())
    target_residue = ResidueIdentity('R', 5, '', 'ALA', 'ATOM')
    target_atoms = (
        AtomRecord(10001, 'CA', 'C', False, target_residue, (100., 0., 0.), '', 1.),
        AtomRecord(10002, 'O', 'O', False, target_residue, (0., 0., 0.), '', 1.),
        AtomRecord(10003, 'H', 'H', False, target_residue, (0., 1., 0.), '', 1.),
    )
    receptor = ParsedChain('R', target_atoms, (target_residue,), (0, 0, 0))

    def serial(i, name):
        return next(atom.serial for atom in atoms if atom.residue == residues[i] and atom.name == name)

    connections = []
    if explicit_backbone:
        connections += [CovalentConnection(serial(i, 'C'), serial(i + 1, 'N'), 'LINK')
                        for i in range(len(residues) - 1)]
    if closure == 'HT':
        connections.append(CovalentConnection(serial(len(residues) - 1, 'C'), serial(0, 'N'), 'LINK'))
    elif closure == 'SS':
        connections.append(CovalentConnection(serial(0, 'SG'), serial(len(residues) - 1, 'SG'), 'SSBOND'))
    return ParsedComplex('synthetic', 'synthetic-fixture', 'train', 'fixture.pdb',
                         receptor, peptide, False, 1, 'a' * 32, 'b' * 64,
                         connections=tuple(connections))


def with_atoms(sample, atoms):
    residues = sample.peptide.residues
    return replace(sample, peptide=replace(
        sample.peptide, atoms=tuple(atoms),
        atom_residue_indices=tuple(residues.index(atom.residue) for atom in atoms)))


class JointLoadingTests(unittest.TestCase):
    def setUp(self):
        self.library = synthetic_library()
        self.catalog = build_explicit_joint_catalog(
            self.library, residue_codes=('ALA', 'CYS', 'GLY'), min_residues=2, max_residues=4)

    def encode(self, sample=None, **kwargs):
        sample = sample or synthetic_sample(self.library)
        arguments = dict(source_id='fixture:1', parent_id='parent:1',
                         unit_order=sample.peptide.residues, interface_serials=(10001,),
                         accept_polymer_backbone=False)
        arguments.update(kwargs)
        return encode_joint_complex(sample, self.catalog, **arguments)

    def test_ht_explicit_graph_and_slot_bijection(self):
        sample = synthetic_sample(self.library)
        record = self.encode(sample)
        decoded = self.catalog.decode_endpoint(record.tokens)
        self.assertEqual(decoded.closure, ('HT', -1, -1))
        self.assertEqual(record.slot_indices, decoded.slot_indices)
        self.assertEqual(len(record.coordinates), len(sample.peptide.atoms))
        self.assertEqual(len(set(record.slot_indices)), len(record.coordinates))
        self.assertTrue(all(atom.name != 'OXT' for atom in decoded.graph.atoms))
        mapping = record.provenance['ligand_atom_mapping']
        self.assertEqual({row['pdb_serial'] for row in mapping}, {a.serial for a in sample.peptide.atoms})
        observed = {a.serial: a.coordinates for a in sample.peptide.atoms}
        slots = dict(zip(record.slot_indices, record.coordinates))
        for row in mapping:
            self.assertEqual(slots[row['slot_index']], observed[row['pdb_serial']])
        self.assertIsNone(validate_joint_training_record(record, catalog=self.catalog))

    def test_ss_explicit_closure_and_terminal_oxt(self):
        record = self.encode(synthetic_sample(self.library, ('CYS', 'ALA', 'CYS'), closure='SS'))
        decoded = self.catalog.decode_endpoint(record.tokens)
        self.assertEqual(decoded.closure, ('SS', 0, 2))
        self.assertEqual(sum(a.name == 'OXT' for a in decoded.graph.atoms), 1)
        self.assertTrue(any(row['source'] == 'explicit-SSBOND' for row in record.provenance['bond_evidence']))

    def test_training_encoder_rejects_declared_test_samples(self):
        sample = synthetic_sample(self.library)
        with self.assertRaisesRegex(ValueError, 'train/val samples only'):
            self.encode(replace(sample, split='test'))
        self.encode(replace(sample, split='val'))

    def test_all_gly_has_no_fabricated_stereo(self):
        record = self.encode(synthetic_sample(self.library, ('GLY', 'GLY'), closure='HT'))
        self.assertEqual(self.catalog.decode_endpoint(record.tokens).residue_codes, ('GLY', 'GLY'))

    def test_linear_and_lactam_like_extra_link_rejected(self):
        linear = synthetic_sample(self.library, closure=None)
        with self.assertRaises(ValueError):
            self.encode(linear)
        sample = synthetic_sample(self.library)
        first = next(a.serial for a in sample.peptide.atoms if a.residue.number == 1 and a.name == 'CB')
        second = next(a.serial for a in sample.peptide.atoms if a.residue.number == 2 and a.name == 'N')
        sample = replace(sample, connections=sample.connections + (CovalentConnection(first, second, 'LINK'),))
        with self.assertRaisesRegex(ValueError, 'unsupported explicit crosslink'):
            self.encode(sample)

    def test_missing_terminal_oxt_and_real_atom_rejected(self):
        sample = synthetic_sample(self.library, ('CYS', 'ALA', 'CYS'), closure='SS')
        for name in ('OXT', 'O'):
            with self.subTest(name=name):
                damaged = with_atoms(sample, [a for a in sample.peptide.atoms
                                             if not (a.residue.number == 3 and a.name == name)])
                with self.assertRaises(ValueError):
                    self.encode(damaged)

    def test_unknown_residue_extra_atom_and_element_mismatch_rejected(self):
        sample = synthetic_sample(self.library)
        bad_residue = replace(sample.peptide.residues[0], name='DAL')
        residues = (bad_residue,) + sample.peptide.residues[1:]
        atoms = tuple(replace(a, residue=bad_residue) if a.residue.number == 1 else a
                      for a in sample.peptide.atoms)
        unknown = replace(sample, peptide=replace(sample.peptide, residues=residues, atoms=atoms))
        with self.assertRaisesRegex(ValueError, 'unsupported ligand template'):
            self.encode(unknown)
        extra = replace(sample.peptide.atoms[0], serial=9000, name='XX')
        with self.assertRaisesRegex(ValueError, 'unknown/mismatched'):
            self.encode(with_atoms(sample, sample.peptide.atoms + (extra,)))
        bad = replace(sample.peptide.atoms[0], element='S')
        with self.assertRaisesRegex(ValueError, 'unknown/mismatched'):
            self.encode(with_atoms(sample, (bad,) + sample.peptide.atoms[1:]))

    def test_duplicate_names_and_serials_rejected(self):
        sample = synthetic_sample(self.library)
        extra = replace(sample.peptide.atoms[0], serial=9000)
        with self.assertRaisesRegex(ValueError, 'duplicate observed atom name'):
            self.encode(with_atoms(sample, sample.peptide.atoms + (extra,)))
        damaged = with_atoms(sample, (replace(sample.peptide.atoms[0], serial=10001),) + sample.peptide.atoms[1:])
        with self.assertRaisesRegex(ValueError, 'serials must be unique'):
            self.encode(damaged)

    def test_explicit_bond_order_conflict_rejected(self):
        sample = synthetic_sample(self.library)
        wrong = replace(sample.connections[-1], order=2)
        with self.assertRaisesRegex(ValueError, 'bond order conflicts'):
            self.encode(replace(sample, connections=sample.connections[:-1] + (wrong,)))
        c = next(a.serial for a in sample.peptide.atoms if a.residue.number == 1 and a.name == 'C')
        o = next(a.serial for a in sample.peptide.atoms if a.residue.number == 1 and a.name == 'O')
        with self.assertRaisesRegex(ValueError, 'bond order conflicts'):
            self.encode(replace(sample, connections=sample.connections + (CovalentConnection(c, o, 'CONECT', 1),)))

    def test_interface_is_explicit_not_ligand_contact(self):
        sample = synthetic_sample(self.library)
        record = self.encode(sample)
        # Far target selected, near target excluded, all target heavy rows retained.
        self.assertEqual(record.interface_mask, (True, False))
        self.assertEqual(record.target_coordinates, ((100., 0., 0.), (0., 0., 0.)))
        moved = with_atoms(sample, tuple(replace(a, coordinates=(a.coordinates[0] + 1000.,
                                                               a.coordinates[1], a.coordinates[2]))
                                         for a in sample.peptide.atoms))
        changed = self.encode(moved)
        self.assertEqual(record.interface_mask, changed.interface_mask)
        self.assertEqual(record.target_coordinates, changed.target_coordinates)
        self.assertEqual(record.provenance['target_encoding'], changed.provenance['target_encoding'])
        encoding = record.provenance['target_encoding']
        self.assertEqual(record.target_elements,
                         (encoding['target_elements']['C'], encoding['target_elements']['O']))
        self.assertEqual(record.target_residues,
                         (encoding['target_residues']['ALA'], encoding['target_residues']['ALA']))
        with self.assertRaisesRegex(ValueError, 'interface_serials'):
            self.encode(sample, interface_serials=(10003,))

    def test_unknown_unselected_target_category_rejected(self):
        sample = synthetic_sample(self.library)
        unknown = replace(sample.receptor.atoms[1], element='XX')
        receptor = replace(sample.receptor, atoms=(sample.receptor.atoms[0], unknown, sample.receptor.atoms[2]))
        with self.assertRaisesRegex(ValueError, 'unknown target category'):
            self.encode(replace(sample, receptor=receptor))

    def test_external_and_receptor_covalent_links_rejected(self):
        sample = synthetic_sample(self.library)
        for serial, phrase in ((10001, 'receptor-ligand'), (999999, 'unknown, external')):
            with self.subTest(serial=serial):
                link = CovalentConnection(sample.peptide.atoms[0].serial, serial, 'LINK')
                with self.assertRaisesRegex(ValueError, phrase):
                    self.encode(replace(sample, connections=sample.connections + (link,)))

    def test_polymer_rules_require_explicit_acceptance_and_no_ter(self):
        sample = synthetic_sample(self.library, explicit_backbone=False)
        self.encode(sample, accept_polymer_backbone=True)
        with self.assertRaises(ValueError):
            self.encode(sample)
        broken = replace(sample, peptide=replace(sample.peptide, break_after=(sample.peptide.residues[0],)))
        with self.assertRaises(ValueError):
            self.encode(broken, accept_polymer_backbone=True)
        # Declared bonds can cross TER; TER only prohibits inferring missing ones.
        explicit = synthetic_sample(self.library, explicit_backbone=True)
        explicit = replace(explicit, peptide=replace(explicit.peptide, break_after=(explicit.peptide.residues[0],)))
        self.encode(explicit)

    def test_polymer_does_not_infer_across_icode_or_number_gap(self):
        sample = synthetic_sample(self.library, explicit_backbone=False)
        for changes in ({'number': 20}, {'insertion_code': 'A'}):
            with self.subTest(changes=changes):
                old = sample.peptide.residues[1]
                new = replace(old, **changes)
                residues = tuple(new if r == old else r for r in sample.peptide.residues)
                atoms = tuple(replace(a, residue=new) if a.residue == old else a for a in sample.peptide.atoms)
                damaged = replace(sample, peptide=replace(sample.peptide, residues=residues, atoms=atoms))
                with self.assertRaises(ValueError):
                    self.encode(damaged, accept_polymer_backbone=True)

    def test_ht_external_rotation_anchor_and_direction(self):
        sample = synthetic_sample(self.library, explicit_backbone=False)
        order = sample.peptide.residues[1:] + sample.peptide.residues[:1]
        record = self.encode(sample, unit_order=order, accept_polymer_backbone=True)
        self.assertEqual(record.provenance['ht_anchor']['number'], 2)
        decoded = self.catalog.decode_endpoint(record.tokens)
        self.assertEqual(decoded.residue_codes, ('CYS', 'GLY', 'ALA'))
        mapping = record.provenance['ligand_atom_mapping']
        slots = dict(zip(record.slot_indices, record.coordinates))
        for row in mapping:
            self.assertEqual(slots[row['slot_index']], sample.peptide.atoms[row['source_row']].coordinates)
        with self.assertRaises(ValueError):
            self.encode(sample, unit_order=tuple(reversed(order)), accept_polymer_backbone=True)

    def test_source_atom_permutation_preserves_canonical_record_coordinates(self):
        sample = synthetic_sample(self.library)
        permuted = with_atoms(sample, tuple(reversed(sample.peptide.atoms)))
        original, reordered = self.encode(sample), self.encode(permuted)
        self.assertEqual(original.tokens, reordered.tokens)
        self.assertEqual(original.slot_indices, reordered.slot_indices)
        self.assertEqual(original.coordinates, reordered.coordinates)
        self.assertNotEqual(original.provenance['canonical_source_rows'], reordered.provenance['canonical_source_rows'])

    def test_catalog_direction_rejects_reflection_and_degeneracy(self):
        sample = synthetic_sample(self.library)
        for operation in ('reflect', 'flatten'):
            atoms = tuple(replace(a, coordinates=(a.coordinates[0], a.coordinates[1],
                                                   -a.coordinates[2] if operation == 'reflect' else 0.))
                          for a in sample.peptide.atoms)
            with self.subTest(operation=operation), self.assertRaises(ValueError):
                self.encode(with_atoms(sample, atoms))

    def test_value_serialization_roundtrip_and_no_alias(self):
        record = self.encode()
        raw = record_to_dict(record)
        self.assertEqual(record_from_dict(raw), record)
        self.assertEqual(record_from_json(record_to_json(record)), record)
        raw['provenance']['source'] = 'changed'
        self.assertNotEqual(raw['provenance'], record.provenance)
        self.assertEqual(record.layout_fingerprint, self.catalog.layout.fingerprint())

    def test_catalog_validation_rejects_json_mirror_and_degeneracy(self):
        record = self.encode()
        for operation in ('reflect', 'flatten'):
            value = record_to_dict(record)
            value['coordinates'] = [[x, y, -z if operation == 'reflect' else 0.]
                                    for x, y, z in value['coordinates']]
            loaded = record_from_json(json.dumps(value))
            # Structural JSON loading alone cannot authenticate a catalog; the
            # required catalog-aware training check must reject these endpoints.
            with self.subTest(operation=operation), self.assertRaisesRegex(ValueError, 'stereo|degenerate'):
                validate_joint_training_record(loaded, catalog=self.catalog)

    def test_catalog_validation_after_json_accepts_valid_ht_ss_and_gly(self):
        for codes, closure in ((('ALA', 'CYS', 'GLY'), 'HT'),
                               (('CYS', 'ALA', 'CYS'), 'SS'), (('GLY', 'GLY'), 'HT')):
            with self.subTest(codes=codes, closure=closure):
                record = self.encode(synthetic_sample(self.library, codes, closure=closure))
                loaded = record_from_json(record_to_json(record))
                self.assertIsNone(validate_joint_training_record(loaded, catalog=self.catalog))

    def test_strict_json_schema_types_finite_hashes_and_limits(self):
        record = self.encode()
        for change in (
                lambda x: x.update(extra=1),
                lambda x: x.update(schema='old'),
                lambda x: x.update(layout_fingerprint='bad'),
                lambda x: x['coordinates'][0].__setitem__(0, float('nan')),
                lambda x: x['tokens'].__setitem__(0, True),
                lambda x: x['slot_indices'].__setitem__(1, x['slot_indices'][0]),
                lambda x: x.update(interface_mask=[False, False]),
                lambda x: x.update(provenance={'bad': (1, 2)})):
            value = record_to_dict(record)
            change(value)
            with self.assertRaises(ValueError):
                record_from_dict(value)
        with self.assertRaisesRegex(ValueError, 'max_bytes'):
            record_from_json(record_to_json(record), max_bytes=10)
        with self.assertRaisesRegex(ValueError, 'duplicate JSON key'):
            record_from_json('{"schema":"x","schema":"y"}')
        with self.assertRaises(ValueError):
            record_from_json('{"bad":NaN}')
        with self.assertRaises(ValueError):
            record_from_json('{"bad":1e999}')
        with self.assertRaises(ValueError):
            record_from_json('not json')
        value = record_to_dict(record)
        value['slot_indices'].reverse()
        value['coordinates'].reverse()
        loose = record_from_dict(value)
        with self.assertRaisesRegex(ValueError, 'canonical'):
            validate_joint_training_record(loose, catalog=self.catalog)


class JointRecordValueTests(unittest.TestCase):
    """Standard-library serialization checks, without importing torch."""

    def record(self):
        return JointTrainingRecord(
            'source', 'parent', '1' * 64, (0, 0, 0), (1, 4),
            ((1., 2., 3.), (4., 5., 6.)), ((7., 8., 9.),), (1,), (2,), (True,),
            {'note': 'synthetic values only', 'pdb_sha256': 'a' * 64,
             'coordinate_unit': 'angstrom', 'coordinate_frame': 'synthetic-common-frame',
             'source_split': 'train',
             'target_encoding': {'target_elements': {'C': 0, 'N': 1},
                                 'target_residues': {'ALA': 0, 'GLY': 1, 'CYS': 2},
                                 'coordinate_unit': 'angstrom'}})

    def test_json_requires_explicit_common_unit_frame_and_training_split(self):
        for field, invalid in (('coordinate_unit', None), ('coordinate_unit', 'nanometer'),
                               ('coordinate_frame', None), ('coordinate_frame', ''),
                               ('coordinate_frame', '  '), ('source_split', None),
                               ('source_split', 'test'), ('source_split', 'unknown')):
            value = record_to_dict(self.record())
            if invalid is None:
                del value['provenance'][field]
            else:
                value['provenance'][field] = invalid
            with self.subTest(field=field, invalid=invalid), self.assertRaisesRegex(ValueError, field):
                record_from_json(json.dumps(value))
        record = self.record()
        record.provenance['coordinate_frame'] = ''
        with self.assertRaisesRegex(ValueError, 'coordinate_frame'):
            validate_joint_training_record(record)

    def test_target_encoding_required_exact_contiguous_and_in_range(self):
        record = self.record()
        encoding = record.provenance['target_encoding']
        self.assertIsNone(validate_target_encoding(encoding))
        for replacement in (None, {}, {'target_elements': {'C': 0}},
                            dict(encoding, coordinate_unit='nanometer'),
                            dict(encoding, extra='unsupported'),
                            dict(encoding, target_elements={'C': True, 'N': 1}),
                            dict(encoding, target_elements={'C': 0, 'N': 0}),
                            dict(encoding, target_elements={'C': 0, 'N': 2}),
                            dict(encoding, target_elements={'': 0, 'N': 1})):
            value = record_to_dict(record)
            if replacement is None:
                del value['provenance']['target_encoding']
            else:
                value['provenance']['target_encoding'] = replacement
            with self.subTest(replacement=replacement), self.assertRaisesRegex(ValueError, 'target_encoding'):
                record_from_json(json.dumps(value))
        for name in ('target_elements', 'target_residues'):
            value = record_to_dict(record)
            value[name][0] = len(encoding[name])
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'outside'):
                record_from_dict(value)

    def test_json_roundtrip_and_provenance_snapshot(self):
        record = self.record()
        self.assertEqual(record_from_json(record_to_json(record)), record)
        value = record_to_dict(record)
        loaded = record_from_dict(value)
        value['provenance']['note'] = 'changed'
        self.assertEqual(record, loaded)

    def test_shape_numeric_and_hash_rejections(self):
        for field, value in (('layout_fingerprint', 'unknown'), ('tokens', [True, 0, 0]),
                             ('coordinates', [[float('inf'), 0., 0.], [0., 0., 0.]]),
                             ('target_residues', [False]), ('interface_mask', [False])):
            with self.subTest(field=field):
                data = record_to_dict(self.record())
                data[field] = value
                with self.assertRaises(ValueError):
                    record_from_dict(data)

    def test_json_finite_duplicate_size_depth_and_schema(self):
        for text in ('{"value":NaN}', '{"value":1e999}', '{"x":1,"x":2}', 'not JSON'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                record_from_json(text)
        with self.assertRaisesRegex(ValueError, 'max_bytes'):
            record_from_json(record_to_json(self.record()), max_bytes=8)
        with self.assertRaisesRegex(ValueError, 'max_bytes'):
            record_to_json(self.record(), max_bytes=8)
        data = record_to_dict(self.record())
        data['extra'] = 1
        with self.assertRaises(ValueError):
            record_from_dict(data)
        data = record_to_dict(self.record())
        nested = {}
        for _ in range(34):
            nested = {'nested': nested}
        data['provenance'] = nested
        with self.assertRaisesRegex(ValueError, 'node/depth'):
            record_from_dict(data)


if __name__ == '__main__':
    unittest.main()
