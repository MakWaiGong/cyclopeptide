import itertools
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cyclopeptide.evaluation.observation_math import paired_binary, symmetric_bounds, vector_risk


class ObservationTests(unittest.TestCase):
    def test_squared_vector_norm_is_per_record_not_per_coordinate(self):
        groups = {'a': dict(values=[[-1, 2], [1, 4]], prediction=[0, 4]),
                  'b': dict(values=[[0, 0]], prediction=[3, 4])}
        r = vector_risk(groups)
        self.assertEqual((r['n'], r['dimension']), (3, 2))
        self.assertAlmostEqual(r['mse'], (5+1+25)/3)
        self.assertAlmostEqual(r['within_variance'], 4/3)
        self.assertAlmostEqual(r['mean_deviation'], 9)
        self.assertAlmostEqual(r['mse'], r['within_variance'] + r['mean_deviation'])

    def test_scalar_counterexample_and_group_constant(self):
        r = vector_risk({'a': dict(values=[[-1], [1]], prediction=[0])})
        self.assertEqual((r['mse'], r['mean_deviation']), (1, 0))
        self.assertEqual(vector_risk({'a': dict(values=[[3, 4]], prediction=[3, 4])})['mse'], 0)

    def test_no_ragged_or_nonfinite_arrays(self):
        good = dict(values=[[1, 1]], prediction=[0, 0])
        for pred, obs in [([], [[]]), ([1], []), ([0, 1], [[2]]), ([0, 1], [[False, 1]]),
                          ([math.inf, 1], [[1, 1]]), ([0, 0], [[1, math.nan]]), ([0], [[1]])]:
            with self.subTest(pred=pred, obs=obs), self.assertRaises(ValueError):
                vector_risk({'a': good, 'b': dict(values=obs, prediction=pred)})

    def test_simpson_example(self):
        a = {'A': dict(n=2, mean=.9), 'B': dict(n=8, mean=.3)}
        b = {'A': dict(n=8, mean=.8), 'B': dict(n=2, mean=.2)}
        r = symmetric_bounds(a, b)
        self.assertEqual(r['within'], [-.1, -.1])
        self.assertEqual(r['mix'], [.36, .36])
        self.assertEqual(r['summary']['delta'], .26)

    def test_partial_support_matches_exhaustive_corner_enumeration(self):
        a = {'shared': dict(n=2, mean=.5), 'left': dict(n=3, mean=-1), 'lost': dict(n=1, mean=.2)}
        b = {'shared': dict(n=3, mean=.1), 'right': dict(n=2, mean=.8)}
        for before, after in [(a, b), (b, a), (a, {'other': dict(n=1, mean=0)}),
                              (a, {'shared': b['shared']})]:
            bounds = [-2, 3]
            r = symmetric_bounds(before, after, bounds)
            keys = before.keys() | after.keys()
            missing = sorted(before.keys() ^ after.keys())
            options = []
            for values in itertools.product(bounds, repeat=len(missing)):
                ext = dict(zip(missing, values))
                w = m = 0
                for k in keys:
                    p, q = [t.get(k, {'n': 0})['n']/sum(v['n'] for v in t.values()) for t in (before, after)]
                    x, y = [t[k]['mean'] if k in t else ext[k] for t in (before, after)]
                    w += (p+q)*(y-x)/2
                    m += (q-p)*(x+y)/2
                options.append((w, m))
            for key, vals in zip(('within', 'mix'), zip(*options)):
                self.assertAlmostEqual(r[key][0], min(vals))
                self.assertAlmostEqual(r[key][1], max(vals))
            for i in (0, 1):
                self.assertAlmostEqual(r['within'][i] + r['mix'][1-i], r['summary']['delta'])
            self.assertIsNone(symmetric_bounds(before, after)['within'])
            self.assertIsNone(symmetric_bounds(before, after)['mix'])

    def test_bounds_are_not_imputation(self):
        a = {'x': dict(n=1, mean=.2)}
        b = {'y': dict(n=1, mean=.8)}
        r = symmetric_bounds(a, b, [0, 1])
        self.assertEqual(r['within'], [-.2, .8])
        self.assertEqual(r['mix'], [-.2, .8])
        self.assertEqual(r['summary']['support_residual'], .6)
        with self.assertRaises(ValueError):
            symmetric_bounds(a, b, [0, .7])

    def test_exact_test_against_enumerated_signs(self):
        for n in range(1, 9):
            flips = list(itertools.product((-1, 1), repeat=n))
            for a in range(n+1):
                observed = abs(2*a-n)
                expected = sum(abs(sum(s)) >= observed for s in flips)/len(flips)
                r = paired_binary(n+6, n+5, a+2, n-a+2, 2)
                self.assertEqual(r['exact_two_sided_p'], expected)
                self.assertEqual(r['neither'], 3)
                self.assertEqual(r['difference_a_minus_b'], (2*a-n)/(n+5))

    def test_empty_missing_and_inconsistent_pairs(self):
        r = paired_binary(10, 0, 0, 0, 0)
        self.assertIsNone(r['exact_two_sided_p'])
        self.assertIsNone(r['difference_a_minus_b'])
        self.assertIsNone(paired_binary(10, 8, 3, 3, 3)['exact_two_sided_p'])
        for args in [(5, 5, 4, 3, None), (5, 5, 4, 3, 1), (4, 5, 4, 3, 2), (7, 7, 4, 3, True)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                paired_binary(*args)
