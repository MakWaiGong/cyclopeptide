"""Synthetic checks for distance-only placement, not molecular validity."""
from copy import deepcopy
from math import isclose
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cyclopeptide.flow.placement import PlacementProblem, place_fragment


def make_problem(**overrides):
    kwargs = dict(inherited=[[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
                  initial_new=[[2.0, 0.5, 0.3], [3.0, 1.0, -0.2]],
                  seam=[(0, 0, 1.2), (1, 1, 2.1)],
                  shape=[(0, 1, 1.3)],
                  target=[[1.0, 3.0, 1.0]], contact=[(1, 0, 2.3)],
                  seam_weight=1.1, shape_weight=0.7, contact_weight=0.4)
    kwargs.update(overrides)
    return PlacementProblem(**kwargs)


class PlacementTests(unittest.TestCase):
    def test_gradient_matches_central_differences_including_coincident(self):
        for problem in (make_problem(), make_problem(initial_new=[[0, 0, 0], [0, 0, 0]],
                                                       epsilon=0.1)):
            x = [list(row) for row in problem.initial_new]
            _, gradient = problem.evaluate(x)
            h = 1e-6
            for i in range(len(x)):
                for j in range(3):
                    with self.subTest(initial=problem.initial_new, atom=i, axis=j):
                        x[i][j] += h
                        plus = problem.evaluate(x)[0]
                        x[i][j] -= 2 * h
                        minus = problem.evaluate(x)[0]
                        x[i][j] += h
                        finite_difference = (plus - minus) / (2*h)
                        self.assertTrue(isclose(gradient[i][j], finite_difference,
                                                abs_tol=2e-7, rel_tol=2e-6))

    def test_optimization_moves_descends_and_never_mutates_inputs(self):
        inherited = [[0., 0., 0.]]
        initial = [[3., 0., 0.]]
        seam = [[0, 0, 1.0]]
        saved = deepcopy((inherited, initial, seam))
        problem = make_problem(inherited=inherited, initial_new=initial, seam=seam,
                               shape=[], contact=[], target=[])
        result = place_fragment(problem)
        self.assertEqual((inherited, initial, seam), saved)
        self.assertEqual(result.inherited_coordinates, ((0., 0., 0.),))
        self.assertNotEqual(result.new_coordinates, tuple(map(tuple, initial)))
        self.assertLess(result.final_loss, result.initial_loss)
        self.assertEqual(result.status, "converged")
        self.assertLess(result.max_residuals["seam"], 1e-6)
        self.assertEqual(result, place_fragment(problem))

    def test_weight_zero_removes_only_that_group(self):
        for group, weight in (("seam", "seam_weight"), ("shape", "shape_weight"),
                              ("contact", "contact_weight")):
            with self.subTest(group=group):
                zero = make_problem(**{weight: 0.0})
                # Large, valid changes to disabled conditions cannot alter value or gradient.
                changed = make_problem(**{weight: 0.0, group: [(0, 1 if group == "shape" else 0, 99.0)]})
                self.assertEqual(zero.evaluate(zero.initial_new), changed.evaluate(changed.initial_new))
                self.assertEqual(place_fragment(zero).new_coordinates, place_fragment(changed).new_coordinates)
                # Changing an active condition must affect the objective and gradient.
                active = make_problem(**{group: [(0, 1 if group == "shape" else 0, 99.0)]})
                self.assertNotEqual(active.evaluate(active.initial_new), make_problem().evaluate(active.initial_new))

    def test_fixed_transform_covariance(self):
        p = make_problem()
        transform = lambda v: (-v[1] + 4, v[0] - 7, v[2] + 2)
        q = make_problem(inherited=list(map(transform, p.inherited)),
                         initial_new=list(map(transform, p.initial_new)),
                         target=list(map(transform, p.target)))
        a = place_fragment(p, gradient_tolerance=1e-7)
        b = place_fragment(q, gradient_tolerance=1e-7)
        self.assertEqual(a.status, b.status)
        self.assertTrue(isclose(a.final_loss, b.final_loss, abs_tol=1e-12, rel_tol=0.0))
        for got, original in zip(b.new_coordinates, a.new_coordinates):
            for actual, expected in zip(got, transform(original)):
                self.assertTrue(isclose(actual, expected, abs_tol=1e-8, rel_tol=0.0))

    def test_conflicting_and_degenerate_report_residual_not_success(self):
        conflict = make_problem(inherited=[[0, 0, 0]], initial_new=[[1.5, 0, 0]],
                                seam=[(0, 0, 1.0), (0, 0, 2.0)],
                                shape=[], contact=[], target=[])
        result = place_fragment(conflict)
        self.assertEqual(result.status, "stationary_with_residual")
        self.assertAlmostEqual(result.active_max_residual, 0.5)
        self.assertEqual(result.coincident_active_pairs, 0)
        degenerate = make_problem(inherited=[[0, 0, 0]], initial_new=[[0, 0, 0]],
                                  seam=[(0, 0, 1.0)], shape=[], contact=[], target=[])
        result = place_fragment(degenerate)
        self.assertEqual(result.status, "stationary_with_residual")
        self.assertEqual(result.coincident_active_pairs, 1)
        self.assertEqual(result.active_max_residual, 1)
        self.assertEqual(result.gradient_norm, 0)

    def test_zero_weight_residual_does_not_define_convergence(self):
        problem = make_problem(inherited=[[0, 0, 0]], initial_new=[[0, 0, 0]],
                               seam=[(0, 0, 1)], shape=[], contact=[], target=[],
                               seam_weight=0, shape_weight=0, contact_weight=0)
        result = place_fragment(problem)
        self.assertEqual(result.status, "converged")
        self.assertEqual(result.active_max_residual, 0)
        self.assertEqual(result.max_residuals["seam"], 1)
        self.assertEqual(result.coincident_active_pairs, 0)

    def test_iteration_budget_is_explicit(self):
        result = place_fragment(make_problem(), max_iterations=0)
        self.assertEqual(result.status, "max_iterations")
        self.assertEqual(result.iterations, 0)
        self.assertEqual(result.initial_loss, result.final_loss)

    def test_invalid_inputs_rejected_even_for_disabled_group(self):
        cases = [
            {"seam": [(True, 0, 1)]}, {"seam": [(-1, 0, 1)]},
            {"seam": [(0, 2, 1)]}, {"shape": [(0, 0, 1)]},
            {"contact": [(0, 1, 1)]}, {"seam": [(0, 0, float('nan'))]},
            {"shape": [(0, 1, -1)]}, {"initial_new": [[0, float('inf'), 0]]},
            {"seam_weight": -1}, {"shape_weight": float('nan')},
            {"contact_weight": True}, {"epsilon": 0}, {"target": []}, {"target": ""},
            {"seam_weight": 0, "seam": [(5, 0, 1)]},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                make_problem(**overrides)

    def test_invalid_stopping_options_rejected(self):
        cases = [{"max_iterations": -1}, {"max_iterations": True},
                 {"max_backtracks": 0}, {"initial_step": 0},
                 {"gradient_tolerance": float('inf')}, {"residual_tolerance": -1}]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                place_fragment(make_problem(), **kwargs)


if __name__ == "__main__":
    unittest.main()
