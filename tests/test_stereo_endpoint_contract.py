import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cyclopeptide.chemistry.coordinates import BoundCoordinates
from cyclopeptide.chemistry.expansion import Atom, AtomGraph, Bond
from cyclopeptide.flow.stereo_condition import StereoCenterDeclaration, StereoCondition
from cyclopeptide.scoring.stereo_endpoint import DIRECTION_SEMANTICS, diagnose_stereo_endpoint


class StereoEndpointContractTests(unittest.TestCase):
    def setUp(self):
        atoms = tuple(Atom(i, 'unit', str(i), 'C', 0, '', '', 'template')
                      for i in range(4))
        bonds = tuple(Bond(0, i, 1, 'test', 'test') for i in (1, 2, 3))
        self.graph = AtomGraph(atoms, bonds)
        self.points = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
        self.center = StereoCenterDeclaration(
            0, (1, 2, 3), 1, DIRECTION_SEMANTICS, 'caller', 'verified', 'caller review')
        self.stereo = StereoCondition(4, 'graph claim', 'graph order claim', (self.center,))

    def diagnose(self, points=None, **changes):
        options = dict(graph=self.graph, reviewed_graph=self.graph, stereo=self.stereo,
                       required_center_indices=(0,), length_threshold=0.1,
                       area_threshold=0.1, relative_volume_threshold=0.1,
                       coordinate_unit='angstrom', coordinate_frame='frame',
                       reviewed_coordinate_unit='angstrom', reviewed_coordinate_frame='frame')
        options.update(changes)
        return diagnose_stereo_endpoint(self.points if points is None else points, **options)

    def test_match_mirror_and_odd_permutation(self):
        result = self.diagnose()
        self.assertEqual((result.status, result.centers[0].observed_sign), ('match', 1))
        self.assertEqual(result.centers[0].relative_volume, 1.0)
        self.assertAlmostEqual(result.centers[0].relative_area, math.sqrt(3.0))
        mirror = self.points[:3] + ((0, 0, -1),)
        result = self.diagnose(mirror)
        self.assertEqual((result.status, result.centers[0].observed_sign), ('mismatch', -1))

        flipped = replace(self.center, neighbors=(2, 1, 3))
        condition = replace(self.stereo, centers=(flipped,))
        result = self.diagnose(stereo=condition)
        self.assertEqual((result.status, result.centers[0].observed_sign), ('mismatch', -1))
        condition = replace(condition, centers=(replace(flipped, direction=-1),))
        result = self.diagnose(stereo=condition)
        self.assertEqual((result.status, result.centers[0].observed_sign), ('match', -1))

    def test_planar_and_equal_thresholds_are_unknown(self):
        planar = self.points[:3] + ((-1, 0, 0),)
        result = self.diagnose(planar)
        self.assertEqual((result.status, result.centers[0].reason),
                         ('unknown', 'volume_at_or_below_threshold'))
        self.assertIsNone(result.centers[0].observed_sign)

        baseline = self.diagnose().centers[0]
        self.assertEqual(baseline.rms_length, 1.0)
        for option, value, reason in (
            ('length_threshold', baseline.rms_length, 'length_at_or_below_threshold'),
            ('area_threshold', baseline.relative_area, 'area_at_or_below_threshold'),
            ('relative_volume_threshold', abs(baseline.relative_volume), 'volume_at_or_below_threshold'),
        ):
            with self.subTest(option=option):
                result = self.diagnose(**{option: value})
                self.assertEqual((result.status, result.centers[0].reason), ('unknown', reason))
                self.assertIsNone(result.centers[0].observed_sign)

    def test_empty_declared_and_required_sets_are_not_applicable(self):
        result = self.diagnose(stereo=replace(self.stereo, centers=()), required_center_indices=())
        self.assertEqual(result.status, 'not_applicable')
        self.assertEqual(result.centers, ())

    def test_rejects_inconsistent_graph_adjacency_and_review_claims(self):
        changed = replace(self.graph, atoms=(replace(self.graph.atoms[0], element='N'),)
                          + self.graph.atoms[1:])
        with self.assertRaisesRegex(ValueError, 'reviewed graph'):
            self.diagnose(reviewed_graph=changed)
        disconnected = replace(self.graph, bonds=self.graph.bonds[:2])
        with self.assertRaisesRegex(ValueError, 'adjacent'):
            self.diagnose(graph=disconnected, reviewed_graph=disconnected)
        with self.assertRaisesRegex(ValueError, 'exactly match'):
            self.diagnose(required_center_indices=())
        unreviewed = replace(self.center, review_status='unreviewed')
        with self.assertRaisesRegex(ValueError, 'verified declaration'):
            self.diagnose(stereo=replace(self.stereo, centers=(unreviewed,)))
        wrong_semantics = replace(self.center, direction_semantics='different convention')
        with self.assertRaisesRegex(ValueError, 'direction semantics'):
            self.diagnose(stereo=replace(self.stereo, centers=(wrong_semantics,)))
        for field in ('reviewed_coordinate_unit', 'reviewed_coordinate_frame'):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'unit/frame'):
                self.diagnose(**{field: 'different'})

    def test_bound_coordinates_matches_plain_and_rejects_different_graph(self):
        plain = self.diagnose()
        equal_graph = AtomGraph(tuple(replace(atom) for atom in self.graph.atoms),
                                tuple(replace(bond) for bond in self.graph.bonds))
        bound = self.diagnose(BoundCoordinates(equal_graph, self.points))
        self.assertEqual((plain.status, plain.centers, plain.coordinates),
                         (bound.status, bound.centers, bound.coordinates))
        self.assertEqual(plain.coordinate_binding, 'caller_order')
        self.assertEqual(bound.coordinate_binding, 'bound_coordinates')
        changed = replace(equal_graph, atoms=(replace(equal_graph.atoms[0], element='N'),)
                          + equal_graph.atoms[1:])
        with self.assertRaisesRegex(ValueError, 'BoundCoordinates graph'):
            self.diagnose(BoundCoordinates(changed, self.points))


if __name__ == '__main__':
    unittest.main()
