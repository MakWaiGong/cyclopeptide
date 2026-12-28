"""Synthetic fixed-frame tests; these do not validate chemistry or provenance."""
import itertools
import math
import unittest
from unittest.mock import patch

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'methods/ringweave/src'))

from ringweave.evolution.conformer_dedup import (
    Conformer, EnumerationBudgetExceeded, LabelledGraph,
)
from analysis.bridges import fixed_frame_matrix as matrix_module
from evaluation.src.metrics.metrics import coverage_matching


def graph(labels=('a',), edges=()):
    return LabelledGraph(labels, edges, True)


def conf(key, points, g=None, graph_key='g'):
    return Conformer(graph_key, key, g or graph(), points)


def matrix(refs, obs, **limits):
    args = dict(max_references=8, max_observations=8, max_cells=64,
                max_nodes=8, max_attempts=1000, max_pair_atom_permutations=10000)
    args.update(limits)
    return matrix_module.fixed_frame_matrix(refs, obs, **args)


class FixedFrameMatrixTests(unittest.TestCase):
    def test_rectangular_axis_order_and_metrics(self):
        refs = [conf('r1', ((0, 0, 0),)), conf('r2', ((3, 0, 0),))]
        obs = [conf('o1', ((1, 0, 0),)), conf('o2', ((4, 0, 0),)),
               conf('o3', ((-2, 0, 0),))]
        values = matrix(refs, obs)
        self.assertEqual(values, [[1, 4, 2], [2, 1, 5]])
        self.assertEqual(matrix(refs[::-1], obs[::-1]), [[5, 1, 2], [2, 4, 1]])
        self.assertEqual(coverage_matching(values, 1),
                         dict(n_reference=2, n_observed=3, cov_r=1, mat_r=1,
                              cov_p=2/3, mat_p=4/3))
        self.assertEqual(matrix([refs[0]], [refs[0]]), [[0]])

    def test_symmetry_and_bruteforce_oracle(self):
        g = graph(('center', 'x', 'x'), ((0, 1, 'e'), (0, 2, 'e')))
        refs = [conf('r', ((0, 0, 0), (1, 0, 0), (0, 2, 0)), g)]
        obs = [conf('o', ((0, 0, 0), (0, 2, 0), (1, 0, 0)), g),
               conf('p', ((1, 0, 0), (2, 0, 0), (0, 3, 0)), g)]
        with patch.object(matrix_module, 'automorphisms', wraps=matrix_module.automorphisms) as enum:
            actual = matrix(refs, obs)
        self.assertEqual(enum.call_count, 1)
        self.assertEqual(actual[0][0], 0)
        allowed = [(0,) + p for p in itertools.permutations((1, 2))]
        for j, other in enumerate(obs):
            expected = min(math.sqrt(sum((refs[0].coordinates[i][k] - other.coordinates[p[i]][k])**2
                                         for i in range(3) for k in range(3))/3)
                           for p in allowed)
            self.assertAlmostEqual(actual[0][j], expected)

    def test_direction_of_reused_pair_and_parity_is_caller_obligation(self):
        g = graph(('x', 'x', 'x'), ())
        first = conf('r', ((0, 0, 0), (1, 0, 0), (0, 2, 0)), g)
        second = conf('o', ((0, 2, 0), (0, 0, 0), (1, 0, 0)), g)
        seen = []
        original = matrix_module._distance
        def record(a, b, permutations):
            result = original(a, b, permutations)
            seen.append((a.conformation_key, b.conformation_key, result))
            return result
        with patch.object(matrix_module, '_distance', side_effect=record):
            self.assertEqual(matrix([first], [second]), [[0]])
        # Source reference row index i maps to observation index permutation[i].
        self.assertEqual(seen, [('r', 'o', (0.0, (1, 2, 0)))])

        # A false caller certification does not prohibit an odd tetrahedral swap.
        tetra = graph(('center', 'l', 'l', 'l', 'l'),
                      tuple((0, i, 'e') for i in range(1, 5)))
        points = ((0, 0, 0), (1, 1, 1), (1, -1, -1),
                  (-1, 1, -1), (-1, -1, 1))
        swapped = (points[0], points[2], points[1], points[3], points[4])
        self.assertEqual(matrix([conf('r', points, tetra)],
                                [conf('o', swapped, tetra)]), [[0]])

    def test_fixed_frame_neither_translation_nor_rotation_are_removed(self):
        g = graph(('a', 'b'), ())
        a = conf('a', ((0, 0, 0), (1, 0, 0)), g)
        translated = conf('t', ((1, 0, 0), (2, 0, 0)), g)
        rotated = conf('r', ((0, 0, 0), (0, 1, 0)), g)
        result = matrix([a], [translated, rotated])
        self.assertEqual(result[0][0], 1)
        self.assertAlmostEqual(result[0][1], 1)

    def test_invalid_axes_graph_and_occurrences(self):
        a = conf('a', ((0, 0, 0),))
        b = conf('b', ((0, 0, 0),), graph_key='different')
        other = conf('c', ((0, 0, 0),), graph(('different',)))
        for refs, obs in (([], [a]), ([a], []), ([a, a], [a]), ([a], [a, a]),
                          ([a], [b]), ([a], [other]), ([object()], [a])):
            with self.subTest(refs=refs, obs=obs), self.assertRaises(ValueError):
                matrix(refs, obs)
        self.assertEqual(matrix([a], [a]), [[0]])  # IDs are axis-local
        object.__setattr__(a, 'coordinates', ((float('nan'), 0, 0),))
        with self.assertRaises(ValueError):
            matrix([a], [a])

    def test_budgets_fail_before_pairs(self):
        a = conf('a', ((0, 0, 0),))
        b = conf('b', ((1, 0, 0),))
        for limits in (dict(max_references=1), dict(max_cells=1),
                       dict(max_pair_atom_permutations=1)):
            with self.subTest(limits=limits), patch.object(matrix_module, '_distance') as distance:
                with self.assertRaises(ValueError):
                    matrix([a, b], [a], **limits)
                distance.assert_not_called()
        g = graph(('x', 'x'), ())
        c = conf('c', ((0, 0, 0), (1, 0, 0)), g)
        for limits in (dict(max_attempts=1),):
            with self.subTest(limits=limits), patch.object(matrix_module, '_distance') as distance:
                with self.assertRaises(EnumerationBudgetExceeded):
                    matrix([c], [c], **limits)
                distance.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'structural bounds'):
            matrix([c], [c], max_nodes=1)
        for limits in (dict(max_nodes=True), dict(max_cells=0), dict(max_attempts=1000001),
                       dict(max_pair_atom_permutations=10000001), dict(max_observations=1025)):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                matrix([a], [a], **limits)
        self.assertEqual(matrix([a, b], [a], max_pair_atom_permutations=2), [[0], [1]])

    def test_symmetry_attempt_boundary_and_extreme_zero_short_circuit(self):
        g = graph(('x', 'x'), ())
        points = ((1e308, 0, 0), (-1e308, 0, 0))
        swapped = (points[1], points[0])
        a = conf('a', points, g)
        b = conf('b', swapped, g)
        with self.assertRaises(EnumerationBudgetExceeded):
            matrix([a], [b], max_attempts=5)
        self.assertEqual(matrix([a], [b], max_attempts=6), [[0]])
        # Without an exact-zero permutation, any overflowing permutation rejects.
        c = conf('c', ((1e308, 1, 0), (-1e308, 0, 0)), g)
        with self.assertRaisesRegex(ValueError, 'difference'):
            matrix([a], [c], max_attempts=6)

    def test_numeric_limits_and_failure_does_not_return_a_matrix(self):
        a = conf('a', ((0, 0, 0),))
        big = conf('b', ((1e101, 0, 0),))
        self.assertEqual(matrix([a], [conf('ok', ((1e100, 0, 0),))]), [[1e100]])
        with self.assertRaisesRegex(ValueError, '1e100'):
            matrix([a], [big])
        left = conf('left', ((-1e308, 0, 0),))
        right = conf('right', ((1e308, 0, 0),))
        with self.assertRaisesRegex(ValueError, 'difference'):
            matrix([left], [right])
        original = matrix_module._distance
        calls = []
        def fail_second(*args):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError('injected pair failure')
            return original(*args)
        output = 'not returned'
        with patch.object(matrix_module, '_distance', side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, 'injected'):
                output = matrix([a], [a, conf('b', ((1, 0, 0),))])
        self.assertEqual(output, 'not returned')
        self.assertEqual(len(calls), 2)


if __name__ == '__main__':
    unittest.main()
