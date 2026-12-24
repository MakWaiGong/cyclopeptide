"""Synthetic, deliberately uncalibrated diagnostics; never biological evidence."""
from copy import deepcopy
from dataclasses import asdict
import json
import unittest
from unittest.mock import patch

from test_joint_catalog import synthetic_library
from cyclopeptide.data.joint_catalog import build_explicit_joint_catalog
from cyclopeptide.chemistry.rdkit_validation import RDKitValidationResult, ValidationIssue
from cyclopeptide.scoring.joint_endpoint import (
    diagnose_closure_geometry, diagnose_joint_endpoint, validate_policy, _within,
)


def catalog_fixture():
    return build_explicit_joint_catalog(synthetic_library(), residue_codes=('ALA', 'CYS', 'GLY'),
                                        min_residues=2, max_residues=4)


def policy_fixture(catalog):
    # Wide intervals are TEST FIXTURES ONLY. They are not calibrated criteria.
    return dict(schema='joint-denovo-policy-v1', label='SYNTHETIC TEST ONLY - NOT CALIBRATED',
        closure=dict(HT=dict(distance=[.001, 1000.], angles=[[0.,180.],[0.,180.]], dihedrals=[[-180.,180.]]),
                     SS=dict(distance=[.001, 1000.], angles=[[0.,180.],[0.,180.]], dihedrals=[[-180.,180.]]),
                     length_epsilon=1e-8, cross_epsilon=1e-8),
        stereo=dict(length_threshold=1e-8, area_threshold=1e-8, relative_volume_threshold=1e-8,
                    reference_review=dict(catalog_sha256=catalog.layout.catalog_sha256,
                                          status='verified', evidence='synthetic fixture assertion only')),
        clash=dict(radii={element: 1. for element in ('C','N','O','S')},
                   radii_source='synthetic test-only radii in angstrom', tolerance=.1,
                   comparison='lt', max_clashes=0))


def sample_fixture(catalog, codes=('ALA', 'GLY'), closure=('HT', -1, -1), seed=7):
    layout = catalog.layout
    tokens = (tuple(layout.residue_codes.index(c) for c in codes)
              + (layout.pad_token,)*(layout.max_residues-len(codes))
              + (layout.closure_choices.index(closure),))
    decoded = catalog.decode_endpoint(tokens)
    templates = {t.code: t for t in catalog.templates}
    all_x = [[0., 0., 0.] for _ in range(layout.num_atom_slots)]
    for atom, slot in zip(decoded.graph.atoms, decoded.slot_indices):
        ideal = next(ref.ideal for ref in templates[atom.unit_template].atoms if ref.name == atom.name)
        all_x[slot] = [ideal[0]+7*(slot//len(layout.atom_keys)), ideal[1], ideal[2]]
    return dict(schema='joint-sample-v1', status='decoded-unvalidated',
        raw=dict(tokens=list(tokens), x=all_x, final_time=1., seed=seed, integrator='euler',
                 max_step=.5, max_model_calls=100, model_calls=12, events=[], steps=[]),
        graph=json.loads(json.dumps(asdict(decoded.graph))), slot_indices=list(decoded.slot_indices),
        residue_codes=list(codes), closure=list(closure),
        atom_coordinates=[all_x[i] for i in decoded.slot_indices],
        coordinate_unit='angstrom', coordinate_frame='synthetic-target-frame')


def context_fixture():
    return dict(schema='joint-denovo-target-context-v1', target_sha256='a'*64,
        coordinate_unit='angstrom', coordinate_frame='synthetic-target-frame',
        atoms=[dict(row_id='receptor/atom-0', element='C', coordinates=[100.,100.,100.])],
        model_to_full_rows=[0], scope=dict(kind='synthetic selected receptor'))


class EndpointTests(unittest.TestCase):
    def setUp(self):
        self.catalog = catalog_fixture()
        self.policy = policy_fixture(self.catalog)
        self.sample = sample_fixture(self.catalog)
        self.context = context_fixture()

    def diagnose(self, sample=None, context=None, policy=None):
        return diagnose_joint_endpoint(sample or self.sample, self.catalog,
                                       context or self.context, policy or self.policy)

    def test_policy_requires_every_explicit_scientific_field(self):
        validate_policy(self.policy, catalog_sha256=self.catalog.layout.catalog_sha256)
        for section, key in (('clash','radii'), ('closure','HT'), ('stereo','area_threshold')):
            value = deepcopy(self.policy)
            del value[section][key]
            with self.subTest(section=section), self.assertRaises(ValueError):
                validate_policy(value)
        value = deepcopy(self.policy)
        value['clash']['tolerance'] = 3
        with self.assertRaises(ValueError):
            validate_policy(value)
        value = deepcopy(self.policy)
        value['closure']['HT']['angles'] = [[0, 181], [0, 180]]
        with self.assertRaises(ValueError):
            validate_policy(value)

    def test_unavailable_rdkit_never_passes_overall_and_keeps_other_axes(self):
        missing = RDKitValidationResult((ValidationIssue('rdkit_unavailable','test unavailable'),), ())
        with patch('cyclopeptide.scoring.joint_endpoint.validate_atom_graph', return_value=missing):
            report = self.diagnose()
        self.assertEqual(report['axes']['graph']['status'], 'unavailable')
        self.assertTrue(report['axes']['graph']['topology']['connected'])
        self.assertEqual(report['axes']['stereo']['status'], 'passed')
        self.assertEqual(report['axes']['full_target_clash']['status'], 'passed')
        self.assertIsNone(report['qualification_pass'])
        self.assertIn('energy', report['unassessed'])

    def test_independent_reference_sign_rejects_mirror(self):
        value = deepcopy(self.sample)
        value['raw']['x'] = [[x,y,-z] for x,y,z in value['raw']['x']]
        value['atom_coordinates'] = [value['raw']['x'][i] for i in value['slot_indices']]
        report = self.diagnose(value)
        self.assertEqual(report['axes']['stereo']['status'], 'failed')
        self.assertIs(report['qualification_pass'], False)

    def test_degenerate_stereo_unknown_and_unreviewed_unavailable(self):
        value = deepcopy(self.sample)
        value['raw']['x'] = [[0.,0.,0.] for _ in value['raw']['x']]
        value['atom_coordinates'] = [value['raw']['x'][i] for i in value['slot_indices']]
        self.assertEqual(self.diagnose(value)['axes']['stereo']['status'], 'unknown')
        policy = deepcopy(self.policy)
        policy['stereo']['reference_review'].update(status='unreviewed', evidence=None)
        self.assertEqual(self.diagnose(policy=policy)['axes']['stereo']['status'], 'unavailable')
        gly = sample_fixture(self.catalog, ('GLY','GLY'))
        self.assertEqual(self.diagnose(gly)['axes']['stereo']['status'], 'not_applicable')

    def test_full_target_includes_all_rows_and_records_pairs(self):
        context = deepcopy(self.context)
        context['atoms'].append(dict(row_id='receptor/atom-1', element='C',
                                    coordinates=self.sample['atom_coordinates'][0]))
        report = self.diagnose(context=context)['axes']['full_target_clash']
        self.assertEqual(report['status'], 'failed')
        self.assertEqual(report['evidence']['comparison_count'], 2*len(self.sample['atom_coordinates']))
        self.assertTrue(any(pair['target_row'] == 1 for pair in report['evidence']['clashes']))

    def test_tampered_decoded_binding_and_frame_are_rejected(self):
        for key in ('slot_indices', 'atom_coordinates', 'graph', 'coordinate_frame'):
            value = deepcopy(self.sample)
            if key == 'slot_indices':
                value[key] = list(reversed(value[key]))
            elif key == 'atom_coordinates':
                value[key][0] = [999.,0.,0.]
            elif key == 'graph':
                value[key]['atoms'][0]['element'] = 'F'
            else:
                value[key] = 'different'
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.diagnose(value)

    def test_closure_distance_boundary_and_ss_indices(self):
        sample = sample_fixture(self.catalog, ('CYS','ALA','CYS'), ('SS',0,2))
        decoded = self.catalog.decode_endpoint(tuple(sample['raw']['tokens']))
        coords = tuple(tuple(p) for p in sample['atom_coordinates'])
        report = diagnose_closure_geometry(decoded.graph, coords, decoded.closure, 3, self.policy['closure'])
        self.assertEqual(report['kind'], 'SS')
        self.assertEqual(report['atom_ids'], ['residue:0/CB','residue:0/SG','residue:2/SG','residue:2/CB'])
        p = deepcopy(self.policy['closure'])
        p['SS']['distance'] = [report['distance'], report['distance']]
        self.assertIs(diagnose_closure_geometry(decoded.graph, coords, decoded.closure, 3, p)['checks'][0], True)
        p['SS']['distance'] = [.1,.2]
        self.assertEqual(diagnose_closure_geometry(decoded.graph, coords, decoded.closure, 3, p)['status'], 'failed')

    def test_periodic_endpoints_and_undefined_torsion(self):
        self.assertTrue(_within(-180., [[179.,180.]], periodic=True))
        self.assertTrue(_within(180., [[-180.,-179.]], periodic=True))
        self.assertFalse(_within(0., [[170.,180.],[-180.,-170.]], periodic=True))
        self.assertIsNone(_within(None, [[-180.,180.]], periodic=True))
        value = deepcopy(self.sample)
        value['raw']['x'] = [[float(i),0.,0.] for i in range(len(value['raw']['x']))]
        value['atom_coordinates'] = [value['raw']['x'][i] for i in value['slot_indices']]
        report = self.diagnose(value)['axes']['closure']
        self.assertEqual(report['status'], 'unknown')
        self.assertIsNone(report['dihedral_degrees'])


if __name__ == '__main__':
    unittest.main()
