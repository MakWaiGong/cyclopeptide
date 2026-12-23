"""Synthetic contract tests only: these fixtures are NOT chemical evidence."""
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from types import MappingProxyType
import unittest

from cyclopeptide.chemistry.expansion import AtomGraph, Bond
from cyclopeptide.data.chemical_bridge import (
    ReferenceAtom, ReferenceBond, ReferenceLibrary, ReferenceTemplate,
)
from cyclopeptide.data.joint_catalog import (
    BACKBONE_SOURCE, HT_SOURCE, SS_SOURCE, STANDARD_RESIDUE_CODES, InvalidJointEndpoint,
    build_explicit_joint_catalog, build_joint_catalog,
)
from cyclopeptide.data.records import DataValidationError
from cyclopeptide.flow.joint_schema import JointLayout


def synthetic_library(codes=('ALA', 'CYS', 'GLY')):
    """Trusted-in-test declarations, not independently validated real CCD data."""
    templates = {}
    for code in codes:
        if code not in ('ALA', 'CYS', 'GLY', 'ILE', 'THR'):
            raise ValueError('synthetic fixture implements only ALA/CYS/GLY/ILE/THR')
        rows = [('N', 'N', (0., 1., 0.), 'N'),
                ('CA', 'C', (0., 0., 0.), 'N' if code == 'GLY' else 'S'),
                ('C', 'C', (1., 0., 0.), 'N'), ('O', 'O', (2., 0., 0.), 'N'),
                ('OXT', 'O', (1., -1., 0.), 'N')]
        pairs = [('N', 'CA', 1.), ('CA', 'C', 1.), ('C', 'O', 2.), ('C', 'OXT', 1.)]
        if code != 'GLY':
            rows.append(('CB', 'C', (0., 0., 1.), 'S' if code in ('ILE', 'THR') else 'N'))
            pairs.append(('CA', 'CB', 1.))
        if code == 'CYS':
            rows.append(('SG', 'S', (0., 0., 2.), 'N'))
            pairs.append(('CB', 'SG', 1.))
        if code in ('ILE', 'THR'):
            first = 'CG1' if code == 'ILE' else 'OG1'
            rows.extend([(first, first[0], (1., 0., 2.), 'N'), ('CG2', 'C', (0., 1., 2.), 'N')])
            pairs.extend([('CB', first, 1.), ('CB', 'CG2', 1.)])
        if code == 'ILE':
            rows.append(('CD1', 'C', (2., 0., 3.), 'N'))
            pairs.append(('CG1', 'CD1', 1.))
        atoms = tuple(ReferenceAtom(name, element, 0, stereo, name == 'OXT', ideal)
                      for name, element, ideal, stereo in rows)
        bonds = tuple(ReferenceBond(first, second, order, 'SING' if order == 1 else 'DOUB', False)
                      for first, second, order in pairs)
        templates[code] = ReferenceTemplate(code, hashlib.sha256(code.encode()).hexdigest(),
                                            'PEPTIDE LINKING' if code == 'GLY' else 'L-PEPTIDE LINKING',
                                            atoms, bonds)
    return ReferenceLibrary('synthetic-no-real-ccd', 'a' * 64, MappingProxyType(templates))


def replace_template(library, code, **changes):
    templates = dict(library.templates)
    templates[code] = replace(templates[code], **changes)
    return replace(library, templates=MappingProxyType(templates))


def permute_graph(graph, permutation):
    new_indices = {old: new for new, old in enumerate(permutation)}
    atoms = tuple(replace(graph.atoms[old], index=new) for new, old in enumerate(permutation))
    bonds = tuple(replace(bond, first=new_indices[bond.first], second=new_indices[bond.second])
                  for bond in reversed(graph.bonds))
    return AtomGraph(atoms, bonds)


class JointCatalogTests(unittest.TestCase):
    def setUp(self):
        self.library = synthetic_library()
        self.catalog = self.build(self.library)
        self.layout = self.catalog.layout

    def build(self, library, *, min_residues=2, max_residues=4, codes=('ALA', 'CYS', 'GLY')):
        return build_explicit_joint_catalog(library, residue_codes=codes,
                                            min_residues=min_residues, max_residues=max_residues)

    def tokens(self, codes, closure=('HT', -1, -1)):
        return (tuple(self.layout.residue_codes.index(code) for code in codes)
                + (self.layout.pad_token,) * (self.layout.max_residues - len(codes))
                + (self.layout.closure_choices.index(closure),))

    def ideal_endpoint(self, decoded):
        templates = {template.code: template for template in self.catalog.templates}
        points = []
        for atom, slot in zip(decoded.graph.atoms, decoded.slot_indices):
            ideal = next(ref.ideal for ref in templates[atom.unit_template].atoms if ref.name == atom.name)
            points.append((ideal[0] + 7. * (slot // len(self.layout.atom_keys)), ideal[1], ideal[2]))
        return tuple(points)

    def unit_order(self, decoded):
        return tuple(f'residue:{i}' for i in range(len(decoded.residue_codes)))

    def slot(self, residue, code, name):
        return residue * len(self.layout.atom_keys) + self.layout.atom_keys.index((code, name))

    def test_layout_is_immutable_serializable_and_catalog_bound(self):
        with self.assertRaises(FrozenInstanceError):
            self.layout.max_residues = 9
        with self.assertRaises(FrozenInstanceError):
            self.catalog.templates = ()
        with self.assertRaises(FrozenInstanceError):
            self.catalog.templates[0].atoms[0].formal_charge = 5
        saved = json.loads(json.dumps(self.layout.to_dict()))
        restored = JointLayout.from_dict(saved)
        self.assertEqual(restored, self.layout)
        self.assertEqual(hash(restored), hash(self.layout))
        self.assertEqual(restored.fingerprint(), self.layout.fingerprint())
        other_length = self.build(self.library, max_residues=5).layout
        self.assertEqual(other_length.catalog_sha256, self.layout.catalog_sha256)
        self.assertNotEqual(other_length.fingerprint(), self.layout.fingerprint())
        other_min = self.build(self.library, min_residues=1).layout
        self.assertNotEqual(other_min.fingerprint(), self.layout.fingerprint())
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            replace(self.catalog, layout=replace(self.layout, catalog_sha256='b' * 64))

    def test_layout_slots_are_template_qualified_and_closures_zero_based(self):
        self.assertIn(('ALA', 'CA'), self.layout.atom_keys)
        self.assertIn(('CYS', 'CA'), self.layout.atom_keys)
        self.assertNotEqual(self.slot(0, 'ALA', 'CA'), self.slot(0, 'CYS', 'CA'))
        self.assertEqual(self.layout.closure_choices,
                         (('HT', -1, -1), ('SS', 0, 1), ('SS', 0, 2), ('SS', 0, 3),
                          ('SS', 1, 2), ('SS', 1, 3), ('SS', 2, 3)))
        self.assertEqual(self.layout.num_tokens, 5)
        self.assertEqual(self.layout.num_atom_slots, 4 * len(self.layout.atom_keys))
        self.assertEqual(self.layout.closure_mask_token, len(self.layout.closure_choices))

    def test_layout_rejects_mutable_unknown_or_missing_fields(self):
        for change in (dict(min_residues=0), dict(max_residues=True),
                       dict(min_residues=5), dict(residue_codes=['ALA']),
                       dict(atom_keys=[('ALA', 'CA')]), dict(catalog_sha256='not-a-hash'),
                       dict(atom_keys=(('ALA', 'CA'),)),
                       dict(atom_keys=self.layout.atom_keys + (self.layout.atom_keys[0],))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(self.layout, **change)
        saved = self.layout.to_dict()
        saved['unknown'] = 7
        with self.assertRaises(ValueError):
            JointLayout.from_dict(saved)
        saved = self.layout.to_dict()
        del saved['min_residues']
        with self.assertRaises(ValueError):
            JointLayout.from_dict(saved)

    def test_endpoint_pad_length_and_domain_validation(self):
        valid = self.tokens(('ALA', 'GLY'))
        self.layout.validate_tokens(valid, allow_mask=False)
        for bad in ([*valid], valid[:-1], (True,) + valid[1:], (-1,) + valid[1:],
                    (999,) + valid[1:], valid[:-1] + (999,),
                    self.tokens(('ALA',)), (0, self.layout.pad_token, 0, self.layout.pad_token, 0),
                    (self.layout.residue_mask_token,) + valid[1:],
                    valid[:-1] + (self.layout.closure_mask_token,)):
            with self.subTest(tokens=bad), self.assertRaises(ValueError):
                self.layout.validate_tokens(bad, allow_mask=False)
        with self.assertRaises(ValueError):
            self.layout.validate_tokens(valid, allow_mask=1)

    def test_ss_requires_active_cys_endpoints(self):
        for codes, closure in ((('ALA', 'CYS'), ('SS', 0, 1)),
                               (('CYS', 'CYS'), ('SS', 0, 2))):
            with self.subTest(codes=codes), self.assertRaises(InvalidJointEndpoint):
                self.catalog.decode_endpoint(self.tokens(codes, closure))

    def test_generated_endpoint_error_is_separate_from_catalog_configuration(self):
        with self.assertRaises(InvalidJointEndpoint):
            self.catalog.decode_endpoint((self.layout.pad_token,) * 4 + (0,))
        with self.assertRaises(DataValidationError) as caught:
            replace(self.catalog, recipe_version='unsupported')
        self.assertNotIsInstance(caught.exception, InvalidJointEndpoint)
        with self.assertRaises(ValueError) as caught:
            self.catalog.current_chemistry((999,) * 5)
        self.assertNotIsInstance(caught.exception, InvalidJointEndpoint)

    def test_explicit_minimum_one_is_recipe_only_not_macrocycle_admission(self):
        catalog = self.build(self.library, min_residues=1, max_residues=1)
        decoded = catalog.decode_endpoint((0, 0))
        self.assertEqual(len(decoded.residue_codes), 1)
        self.assertIn('not-chemical-admission', catalog.scope)
        self.assertEqual(catalog.graph_to_tokens(decoded.graph, unit_order=('residue:0',)), (0, 0))

    def test_ht_removes_every_oxt_and_preserves_explicit_bond_sources(self):
        result = self.catalog.decode_endpoint(self.tokens(('ALA', 'GLY', 'CYS')))
        self.assertFalse(any(atom.name == 'OXT' for atom in result.graph.atoms))
        self.assertEqual(result.residue_codes, ('ALA', 'GLY', 'CYS'))
        connections = [bond for bond in result.graph.bonds if bond.origin_kind == 'connection']
        self.assertEqual([bond.source for bond in connections].count(BACKBONE_SOURCE), 2)
        self.assertEqual([bond.source for bond in connections].count(HT_SOURCE), 1)
        self.assertTrue(all(bond.order == 1. for bond in connections))
        self.assertTrue(all(bond.source.startswith('CCD:') for bond in result.graph.bonds
                            if bond.origin_kind == 'template'))
        self.assertEqual(tuple(sorted(set(result.slot_indices))), result.slot_indices)

    def test_ss_keeps_only_free_c_terminal_oxt_and_sg_bridge(self):
        result = self.catalog.decode_endpoint(self.tokens(('CYS', 'ALA', 'CYS', 'GLY'), ('SS', 0, 2)))
        self.assertEqual([(atom.unit, atom.name) for atom in result.graph.atoms if atom.name == 'OXT'],
                         [('residue:3', 'OXT')])
        bridges = [bond for bond in result.graph.bonds if bond.source == SS_SOURCE]
        self.assertEqual(len(bridges), 1)
        self.assertEqual((result.graph.atoms[bridges[0].first].name,
                          result.graph.atoms[bridges[0].second].name), ('SG', 'SG'))

    def test_gly_has_no_fabricated_stereo_and_ile_thr_have_two_centers(self):
        result = self.catalog.current_chemistry(self.tokens(('GLY', 'GLY')))
        self.assertEqual(result.tetrahedra, ())
        self.assertEqual(result.signs, ())
        catalog = self.build(synthetic_library(('ILE', 'THR')), codes=('ILE', 'THR'))
        for template in catalog.templates:
            self.assertEqual(tuple(tetra[0] for tetra in template.tetrahedra), ('CA', 'CB'))
            self.assertEqual(len(template.signs), 2)
            self.assertTrue(all(tetra[1:] == tuple(sorted(tetra[1:])) for tetra in template.tetrahedra))

    def test_all_mask_has_no_real_bonds_or_stereo(self):
        tokens = ((self.layout.residue_mask_token,) * self.layout.max_residues
                  + (self.layout.closure_mask_token,))
        current = self.catalog.current_chemistry(tokens)
        self.assertEqual((current.bonds, current.tetrahedra, current.signs), ((), (), ()))
        self.assertEqual(self.catalog.current_chemistry(tokens[:-1] + (0,)), current)

    def test_current_chemistry_has_no_unknown_template_leakage(self):
        mask = self.layout.residue_mask_token
        tokens = (0, mask, self.layout.pad_token, self.layout.pad_token, self.layout.closure_mask_token)
        current = self.catalog.current_chemistry(tokens)
        known_slots = {self.slot(0, 'ALA', atom.name) for atom in self.catalog.templates[0].atoms
                       if atom.name != 'OXT'}
        self.assertTrue(current.bonds)
        self.assertTrue(all(set(bond[:2]) <= known_slots for bond in current.bonds))
        self.assertTrue(all(set(tetra) <= known_slots for tetra in current.tetrahedra))
        self.assertNotIn(self.slot(0, 'ALA', 'OXT'), {i for bond in current.bonds for i in bond[:2]})

    def test_partial_and_invalid_revealed_combinations_do_not_stop_dynamics(self):
        pad, mask = self.layout.pad_token, self.layout.residue_mask_token
        for tokens in ((pad, 0, pad, pad, 0), (pad, pad, pad, pad, 0),
                       (0, 1, pad, pad, 1), (1, 1, pad, pad, 2), (0, mask, pad, pad, 0)):
            with self.subTest(tokens=tokens):
                self.layout.validate_tokens(tokens, allow_mask=True)
                self.catalog.current_chemistry(tokens)
                with self.assertRaises(ValueError):
                    self.catalog.decode_endpoint(tokens)

    def test_complete_current_bonds_match_decoder_for_ht_and_ss(self):
        for codes, closure in ((('ALA', 'GLY'), ('HT', -1, -1)),
                               (('CYS', 'ALA', 'CYS'), ('SS', 0, 2))):
            tokens = self.tokens(codes, closure)
            decoded = self.catalog.decode_endpoint(tokens)
            expected = tuple(sorted((min(decoded.slot_indices[bond.first], decoded.slot_indices[bond.second]),
                                     max(decoded.slot_indices[bond.first], decoded.slot_indices[bond.second]),
                                     bond.order) for bond in decoded.graph.bonds))
            self.assertEqual(self.catalog.current_chemistry(tokens).bonds, expected)

    def test_catalog_hash_uses_reference_metadata_not_endpoint_geometry(self):
        template = self.library.templates['ALA']
        reflected = tuple(replace(atom, ideal=(atom.ideal[0], atom.ideal[1], -atom.ideal[2]))
                          for atom in template.atoms)
        other = self.build(replace_template(self.library, 'ALA', atoms=reflected))
        self.assertNotEqual(other.layout.catalog_sha256, self.layout.catalog_sha256)
        self.assertEqual(other.templates[0].signs, tuple(-sign for sign in self.catalog.templates[0].signs))
        # Reordering rows of an already loaded reference does not change its compiled identity.
        reordered = self.build(replace_template(self.library, 'ALA', atoms=tuple(reversed(template.atoms)),
                                                bonds=tuple(reversed(template.bonds))))
        self.assertEqual(reordered.layout.catalog_sha256, self.layout.catalog_sha256)
        self.assertNotEqual(self.build(replace(self.library, manifest_sha256='b' * 64)).layout.catalog_sha256,
                            self.layout.catalog_sha256)

    def test_missing_atom_fields_and_recipe_premises_are_rejected(self):
        template = self.library.templates['ALA']
        for name in ('CB', 'OXT', 'O'):
            with self.subTest(missing=name), self.assertRaisesRegex(ValueError, 'heavy atom inventory'):
                self.build(replace_template(self.library, 'ALA',
                                            atoms=tuple(atom for atom in template.atoms if atom.name != name)))
        for name, changes in (('O', dict(ideal=None)), ('CA', dict(stereo='N')),
                              ('CB', dict(formal_charge=None)), ('OXT', dict(leaving=False)),
                              ('CA', dict(ideal=(0., 0., float('nan'))))):
            atoms = tuple(replace(atom, **changes) if atom.name == name else atom for atom in template.atoms)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.build(replace_template(self.library, 'ALA', atoms=atoms))
        with self.assertRaisesRegex(ValueError, 'backbone/OXT'):
            self.build(replace_template(self.library, 'ALA',
                                        bonds=tuple(bond for bond in template.bonds if bond.second != 'OXT')))
        with self.assertRaises(ValueError):
            self.build(replace_template(self.library, 'ALA', component_type='D-PEPTIDE LINKING'))

    def test_production_requires_fixed_twenty_and_no_implicit_d_residues(self):
        self.assertEqual(len(STANDARD_RESIDUE_CODES), 20)
        with self.assertRaisesRegex(ValueError, 'required reference template ARG'):
            build_joint_catalog(self.library, min_residues=2, max_residues=4)
        with self.assertRaisesRegex(ValueError, 'standard amino-acid'):
            self.build(self.library, codes=('ALA', 'DAL'))
        with self.assertRaises(TypeError):
            build_joint_catalog(self.library)

    def test_graph_encoder_requires_explicit_bond_verified_unit_order(self):
        tokens = self.tokens(('ALA', 'CYS', 'GLY'))
        decoded = self.catalog.decode_endpoint(tokens)
        self.assertEqual(self.catalog.graph_to_tokens(decoded.graph, unit_order=self.unit_order(decoded)), tokens)
        with self.assertRaises(TypeError):
            self.catalog.graph_to_tokens(decoded.graph)
        with self.assertRaises(ValueError):
            self.catalog.graph_to_tokens(decoded.graph, unit_order=tuple(reversed(self.unit_order(decoded))))
        with self.assertRaises(ValueError):
            self.catalog.graph_to_tokens(decoded.graph, unit_order=self.unit_order(decoded)[:-1])

    def test_endpoint_binding_is_invariant_to_source_atom_row_permutation(self):
        tokens = self.tokens(('CYS', 'ALA', 'CYS'), ('SS', 0, 2))
        decoded = self.catalog.decode_endpoint(tokens)
        coordinates = self.ideal_endpoint(decoded)
        permutation = tuple(reversed(range(len(decoded.graph.atoms))))
        permuted = permute_graph(decoded.graph, permutation)
        kwargs = dict(unit_order=self.unit_order(decoded), coordinate_unit='angstrom', coordinate_frame='synthetic')
        endpoint = self.catalog.bind_graph_endpoint(permuted, tuple(coordinates[i] for i in permutation), **kwargs)
        self.assertEqual(endpoint.tokens, tokens)
        self.assertEqual(endpoint.slot_indices, tuple(decoded.slot_indices[i] for i in permutation))
        canonical = endpoint.canonicalized(self.catalog)
        self.assertEqual(canonical.slot_indices, decoded.slot_indices)
        self.assertEqual(canonical.coordinates, coordinates)
        self.assertEqual(self.catalog.bind_graph_endpoint(decoded.graph, coordinates, **kwargs), canonical)

    def test_encoder_rejects_missing_atoms_metadata_bonds_and_linear_sources(self):
        decoded = self.catalog.decode_endpoint(self.tokens(('CYS', 'CYS'), ('SS', 0, 1)))
        graph, order = decoded.graph, self.unit_order(decoded)
        changed_atom = replace(graph.atoms[0], formal_charge=graph.atoms[0].formal_charge + 1)
        bad_graphs = [replace(graph, atoms=(changed_atom,) + graph.atoms[1:]),
                      replace(graph, bonds=graph.bonds[1:]),
                      replace(graph, bonds=graph.bonds + (graph.bonds[0],)),
                      replace(graph, bonds=tuple(bond for bond in graph.bonds if bond.source != SS_SOURCE)),
                      replace(graph, bonds=(replace(graph.bonds[0], order=3.),) + graph.bonds[1:]),
                      replace(graph, bonds=(replace(graph.bonds[0], source=''),) + graph.bonds[1:])]
        for bad in bad_graphs:
            with self.subTest(graph=bad), self.assertRaises(ValueError):
                self.catalog.graph_to_tokens(bad, unit_order=order)
        oxt = next(atom.index for atom in graph.atoms if atom.name == 'OXT')
        kept = tuple(i for i in range(len(graph.atoms)) if i != oxt)
        indices = {old: new for new, old in enumerate(kept)}
        missing_oxt = AtomGraph(tuple(replace(graph.atoms[old], index=new) for new, old in enumerate(kept)),
                                tuple(replace(bond, first=indices[bond.first], second=indices[bond.second])
                                      for bond in graph.bonds if oxt not in (bond.first, bond.second)))
        with self.assertRaisesRegex(ValueError, 'missing atom/OXT'):
            self.catalog.graph_to_tokens(missing_oxt, unit_order=order)

    def test_endpoint_geometry_never_changes_reference_signs(self):
        decoded = self.catalog.decode_endpoint(self.tokens(('ALA', 'CYS')))
        coordinates = self.ideal_endpoint(decoded)
        kwargs = dict(unit_order=self.unit_order(decoded), coordinate_unit='angstrom', coordinate_frame='synthetic')
        digest, signs = self.layout.catalog_sha256, self.catalog.templates[0].signs
        with self.assertRaisesRegex(DataValidationError, 'contradicts'):
            self.catalog.bind_graph_endpoint(decoded.graph, tuple((x, y, -z) for x, y, z in coordinates), **kwargs)
        with self.assertRaisesRegex(DataValidationError, 'degenerate'):
            self.catalog.bind_graph_endpoint(decoded.graph, ((0., 0., 0.),) * len(coordinates), **kwargs)
        self.assertEqual(self.layout.catalog_sha256, digest)
        self.assertEqual(self.catalog.templates[0].signs, signs)

    def test_gly_only_endpoint_binding_accepts_empty_stereo(self):
        decoded = self.catalog.decode_endpoint(self.tokens(('GLY', 'GLY')))
        result = self.catalog.bind_graph_endpoint(decoded.graph, self.ideal_endpoint(decoded),
                                                  unit_order=self.unit_order(decoded),
                                                  coordinate_unit='angstrom', coordinate_frame='synthetic')
        self.assertEqual(result.tokens, self.tokens(('GLY', 'GLY')))


if __name__ == '__main__':
    unittest.main()
