import unittest

from evaluation.src.aggregation.attribution import (
    factorial_contrasts, pareto_indices, symmetric_decomposition,
)


class TestAttribution(unittest.TestCase):
    def test_simpson_reversal(self):
        out = symmetric_decomposition([("A", .9)] * 2 + [("B", .3)] * 8,
                                      [("A", .8)] * 8 + [("B", .2)] * 2)
        for key, expected in dict(mu0=.42, mu1=.68, delta=.26,
                                  within=-.10, mix=.36).items():
            self.assertAlmostEqual(out[key], expected)
        self.assertAlmostEqual(out["within"] + out["mix"], out["delta"])

    def test_missing_support(self):
        with self.assertRaisesRegex(ValueError, "unequal"):
            symmetric_decomposition([("A", 1)], [("B", 2)])

    def test_bad_observation(self):
        with self.assertRaises(ValueError):
            factorial_contrasts([(0, 0, 1, float("nan"))])
        with self.assertRaises(ValueError):
            factorial_contrasts([(0, 1, 2)])

    def test_negative_interaction_with_best_joint_mean(self):
        out = factorial_contrasts([(.2, .4, .5, .6), (.3, .5, .6, .7)])
        self.assertEqual(out["n"], 2)
        self.assertAlmostEqual(out["interaction"], -.10)
        self.assertAlmostEqual(out["beta_a"], .20)
        self.assertAlmostEqual(out["beta_b"], .30)

    def test_pareto_does_not_splice_coordinates(self):
        self.assertEqual(pareto_indices([(.9, .2), (.3, .8), (.1, .1),
                                         (.3, .8)]), (0, 1, 3))
        self.assertEqual(pareto_indices([]), ())
        with self.assertRaises(ValueError):
            pareto_indices([(2, .1)])
