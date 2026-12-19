import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cyclopeptide.scoring.geometry import GeometryParameters, score_geometry


def params(**overrides):
    values = dict(contact_distance=2, inter_clash_distance=1,
                  intra_clash_distance=1, contact_weight=2,
                  inter_clash_weight=3, bond_weight=4,
                  intra_clash_weight=5, interface_tau=2, geometry_tau=4)
    values.update(overrides)
    return GeometryParameters(**values)


class GeometricScoringTests(unittest.TestCase):
    def test_terms_and_scores_are_auditable(self):
        result = score_geometry([(0, 0, 0), (0.5, 0, 0), (2, 0, 0)],
                                [(0, 0, 0), (4, 0, 0)], [(0, 2, 1)], params())
        self.assertEqual([t.count for t in (result.contact, result.inter_clash,
                                            result.bond, result.intra_clash)], [3, 6, 1, 2])
        self.assertEqual(result.excluded_intra, ((0, 2),))
        self.assertEqual(result.excluded_inter, ())
        self.assertEqual([x.second for x in result.contact.items], [0, 0, 0])
        self.assertAlmostEqual(result.contact.mean, 0)
        self.assertAlmostEqual(result.inter_clash.mean, 1.25 / 6)
        self.assertAlmostEqual(result.bond.mean, 1 / 3)
        self.assertAlmostEqual(result.intra_clash.mean, 0.25 / 2)
        di = 3 * (1.25 / 6)
        dg = 4 / 3 + 5 * .125
        self.assertAlmostEqual(result.interface_penalty, di)
        self.assertAlmostEqual(result.geometry_penalty, dg)
        self.assertAlmostEqual(result.interface, math.exp(-di / 2))
        self.assertAlmostEqual(result.geometry, math.exp(-dg / 4))
        self.assertEqual(result.parameters, params())
        for term in (result.contact, result.inter_clash, result.bond, result.intra_clash):
            self.assertAlmostEqual(term.weighted, term.weight * term.mean)
            self.assertTrue(all(0 <= item.penalty <= 1 for item in term.items))

    def test_continuity_thresholds_and_monotonicity(self):
        p = params(inter_clash_weight=0, intra_clash_weight=0)
        def contact(distance):
            return score_geometry([(0, 0, 0)], [(distance, 0, 0)], [], p).contact.mean
        self.assertEqual(contact(2), 0)
        self.assertAlmostEqual(contact(2 + 1e-8), 0, places=7)
        self.assertGreater(contact(10), contact(3))
        def inter(distance):
            return score_geometry([(0, 0, 0)], [(distance, 0, 0)], [], p).inter_clash.mean
        self.assertEqual(inter(1), 0)
        self.assertAlmostEqual(inter(1 - 1e-8), 0, places=12)
        self.assertGreater(inter(0), inter(.5))
        def bond(distance):
            return score_geometry([(0, 0, 0), (distance, 0, 0)],
                                  [(10, 0, 0)], [(0, 1, 2)], p).bond.mean
        self.assertEqual(bond(2), 0)
        self.assertGreater(bond(4), bond(3))
        self.assertGreater(bond(0), bond(1))
        self.assertAlmostEqual(bond(2 + 1e-8), 0, places=7)

    def test_normalization_and_no_population_calibration(self):
        p = params()
        a = score_geometry([(0, 0, 0)], [(4, 0, 0)], [], p)
        b = score_geometry([(0, 0, 0), (0, 0, 0)], [(4, 0, 0), (4, 0, 0)],
                           [], p, intra_exclusions=[(0, 1)])
        self.assertEqual(a.contact.mean, b.contact.mean)
        self.assertEqual(a.inter_clash.mean, b.inter_clash.mean)
        self.assertEqual(a.interface, b.interface)
        self.assertEqual(a, score_geometry([(0, 0, 0)], [(4, 0, 0)], [], p))
        self.assertNotEqual(a.interface, score_geometry([(0, 0, 0)], [(4, 0, 0)], [],
                                                         params(contact_weight=1)).interface)

    def test_explicit_exclusions_and_bond_exclusion(self):
        p = params()
        c = [(0, 0, 0), (.1, 0, 0), (.2, 0, 0)]
        t = [(0, 0, 0), (3, 0, 0)]
        result = score_geometry(c, t, [(1, 0, .1)], p,
                                intra_exclusions=[(2, 1), (0, 1)],
                                inter_exclusions=[(0, 0)])
        self.assertEqual(result.excluded_intra, ((0, 1), (1, 2)))
        self.assertEqual(result.excluded_inter, ((0, 0),))
        self.assertEqual([(x.first, x.second) for x in result.intra_clash.items], [(0, 2)])
        self.assertNotIn((0, 0), [(x.first, x.second) for x in result.inter_clash.items])
        self.assertEqual(result.contact.items[0].second, 1)
        with self.assertRaisesRegex(ValueError, 'no eligible target'):
            score_geometry([(0, 0, 0)], t, [], p, inter_exclusions=[(0, 0), (0, 1)])

    def test_empty_components_are_unassessed_not_silently_valid(self):
        r = score_geometry([(0, 0, 0)], [(10, 0, 0)], [], params())
        self.assertEqual((r.bond.count, r.intra_clash.count), (0, 0))
        self.assertEqual((r.bond.mean, r.intra_clash.mean, r.geometry), (0, 0, 1))
        for c, t in (([], [(0, 0, 0)]), ([(0, 0, 0)], []), ([], [])):
            with self.assertRaisesRegex(ValueError, 'nonempty'):
                score_geometry(c, t, [], params())

    def test_joint_rotation_translation_and_atom_order(self):
        c = [(1, 2, 3), (2, 3, 4), (5, 3, 1)]
        t = [(4, 0, 1), (1, 1, 1)]
        transform = lambda v: (-v[1] + 10, v[0] - 4, v[2] + 8)
        a = score_geometry(c, t, [(0, 1, 1.5)], params(), intra_exclusions=[(0, 2)])
        b = score_geometry(list(map(transform, c)), list(map(transform, t)),
                           [(1, 0, 1.5)], params(), intra_exclusions=[(2, 0)])
        self.assertAlmostEqual(a.interface, b.interface)
        self.assertAlmostEqual(a.geometry, b.geometry)
        for x, y in zip((a.contact, a.inter_clash, a.bond, a.intra_clash),
                        (b.contact, b.inter_clash, b.bond, b.intra_clash)):
            self.assertAlmostEqual(x.mean, y.mean)
        reordered = score_geometry([c[2], c[0], c[1]], [t[1], t[0]],
                                   [(1, 2, 1.5)], params(), intra_exclusions=[(0, 1)])
        self.assertAlmostEqual(a.interface, reordered.interface)
        self.assertAlmostEqual(a.geometry, reordered.geometry)

    def test_parameters_and_coordinates_validation(self):
        for name in ('contact_distance', 'inter_clash_distance', 'intra_clash_distance',
                     'interface_tau', 'geometry_tau'):
            for bad in (0, -1, math.nan, math.inf, True, '1'):
                with self.subTest(name=name, bad=bad), self.assertRaises(ValueError):
                    params(**{name: bad})
        for name in ('contact_weight', 'inter_clash_weight', 'bond_weight', 'intra_clash_weight'):
            for bad in (-1, math.nan, math.inf, True, '1'):
                with self.subTest(name=name, bad=bad), self.assertRaises(ValueError):
                    params(**{name: bad})
        for coords in (None, [()], [(0, 0)], [(0, 0, 0, 1)], [(0, math.nan, 0)],
                       [(0, math.inf, 0)], [(0, True, 0)], [('0', 0, 0)], [None]):
            with self.subTest(coords=coords), self.assertRaises(ValueError):
                score_geometry(coords, [(0, 0, 0)], [], params())
        with self.assertRaises(ValueError):
            score_geometry([(0, 0, 0)], [(0, 0, 0)], [], None)

    def test_pair_and_bond_validation(self):
        c, t, p = [(0, 0, 0), (1, 0, 0)], [(0, 0, 0)], params()
        bad_bonds = [None, [(0, 0, 1)], [(0, 2, 1)], [(-1, 1, 1)], [(True, 1, 1)],
                     [(0, 1, 0)], [(0, 1, -1)], [(0, 1, math.inf)],
                     [(0, 1, 1), (1, 0, 2)], [(0, 1)], [None]]
        for bonds in bad_bonds:
            with self.subTest(bonds=bonds), self.assertRaises(ValueError):
                score_geometry(c, t, bonds, p)
        for key, cases in [('intra_exclusions', [[(0, 0)], [(0, 2)], [(0, 1), (1, 0)], None]),
                           ('inter_exclusions', [[(0, 1)], [(0, 0), (0, 0)], [(True, 0)], None])]:
            for bad in cases:
                with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                    score_geometry(c, t, [], p, **{key: bad})

    def test_extreme_values_have_bounded_finite_results_or_clear_error(self):
        p = params(contact_distance=1e-300, inter_clash_distance=1e-300,
                   intra_clash_distance=1e-300, interface_tau=1e-300)
        r = score_geometry([(0., 0., 0.), (1e300, 0., 0.)],
                           [(1e300, 0., 0.)], [(0, 1, 1e300)], p)
        self.assertEqual(r.bond.mean, 0)
        self.assertEqual(r.interface, 0)
        for term in (r.contact, r.inter_clash, r.bond, r.intra_clash):
            self.assertTrue(math.isfinite(term.mean))
            self.assertTrue(0 <= term.mean <= 1)
        with self.assertRaisesRegex(ValueError, 'distance exceeds'):
            score_geometry([(-1e308, 0, 0)], [(1e308, 0, 0)], [], p)
        with self.assertRaisesRegex(ValueError, 'weighted penalty'):
            score_geometry([(0, 0, 0), (0, 0, 0), (0, 0, 0)], [(0, 0, 0)], [(0, 1, 1)],
                           params(inter_clash_weight=1e308, contact_weight=1e308,
                                  bond_weight=1e308, intra_clash_weight=1e308),
                           intra_exclusions=[])


if __name__ == '__main__':
    unittest.main()
