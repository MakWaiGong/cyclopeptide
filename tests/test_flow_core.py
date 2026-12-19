import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cyclopeptide.flow import (
    FlowCondition, flow_matching_loss, global_initial, integrate, linear_path,
    mixed_flow_loss, repair_initial, target_velocity,
)


class FlowCoreTests(unittest.TestCase):
    def test_linear_path_and_normalized_error(self):
        start = ((0, 2, -1), (2, 0, 4))
        target = ((2, 4, 3), (0, 2, 6))
        self.assertEqual(linear_path(start, target, 0), start)
        self.assertEqual(linear_path(start, target, 1), target)
        self.assertEqual(linear_path(start, target, 0.25), ((0.5, 2.5, 0), (1.5, 0.5, 4.5)))
        velocity = target_velocity(start, target)
        self.assertEqual(velocity, ((2, 2, 4), (-2, 2, 2)))
        self.assertEqual(flow_matching_loss(velocity, start, target), 0)
        self.assertEqual(flow_matching_loss(((3, 2, 4), (-2, 4, 2)), start, target), 5 / 6)

    def test_large_finite_mean_square_avoids_intermediate_overflow(self):
        loss = flow_matching_loss(((1e154, 1e154, 1e154),), ((0, 0, 0),), ((0, 0, 0),))
        self.assertTrue(math.isfinite(loss))
        self.assertAlmostEqual(loss / 1e308, 1.0)

    def test_rk4_adds_weighted_increment_once(self):
        result = integrate([(1.0, 0, 0)], FlowCondition(()),
                           lambda x, t, c: [(3e-16, 0, 0)], 1, 'rk4')
        self.assertEqual(result[0][0], 1.0 + 3e-16)

    def test_explicit_task_means_not_pooled(self):
        self.assertEqual(mixed_flow_loss([1, 3, 5], [10], 0.25), 4.75)
        self.assertEqual(mixed_flow_loss([1, 3], [10], 0), 2)
        self.assertEqual(mixed_flow_loss([1, 3], [10], 1), 10)
        for args in (([], [1], 0), ([1], [], 1), ([1], [2], -0.1), ([1], [2], 1.1), ([1], [-2], 0.5)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                mixed_flow_loss(*args)

    def test_initial_starts_and_inherited_atom_can_move(self):
        self.assertEqual(global_initial([(1, 2, 3)], [(1, -1, 2)], 0.5), ((1.5, 1.5, 4),))
        parent = [(3, 2, 1), (8, 9, 10)]
        start = repair_initial(parent, 3, {0: 1, 2: 0}, {1: (0, 0, 0)}, {1: (2, 4, 6)}, 0.5)
        self.assertEqual(start, ((8, 9, 10), (1, 2, 3), (3, 2, 1)))
        end = integrate(start, FlowCondition({"atoms": 3}), lambda x, t, c: [(1, 0, 0)] * 3, 4)
        self.assertEqual(end[0][0], 9)
        self.assertEqual(end[2][0], 4)
        self.assertEqual(parent, [(3, 2, 1), (8, 9, 10)])

    def test_euler_and_rk4_use_time_and_full_state(self):
        graph = {"atoms": ["A"], "bonds": []}
        condition = FlowCondition(graph, {"target": "reference"})
        calls = []
        def time_field(x, t, c):
            calls.append((t, c.graph, c.data))
            return [(t, 0, 0)]
        result = integrate([(0, 0, 0)], condition, time_field, 1, "rk4")
        self.assertAlmostEqual(result[0][0], 0.5)
        self.assertEqual([call[0] for call in calls], [0, 0.5, 0.5, 1])
        self.assertEqual(graph, {"atoms": ["A"], "bonds": []})
        self.assertTrue(all(c[1] == graph and c[2] == condition.data for c in calls))
        euler = integrate([(1, 0, 0)], condition, lambda x, t, c: [(x[0][0], 0, 0)], 10, "euler")
        rk4 = integrate([(1, 0, 0)], condition, lambda x, t, c: [(x[0][0], 0, 0)], 10, "rk4")
        self.assertAlmostEqual(euler[0][0], 1.1 ** 10)
        self.assertLess(abs(rk4[0][0] - math.e), 3e-6)

    def test_graph_mutation_rejected_and_input_protected(self):
        graph = {"atoms": ["A"]}
        def mutate(x, t, c):
            c.graph["atoms"].append("B")
            return [(0, 0, 0)]
        with self.assertRaisesRegex(ValueError, "fixed graph"):
            integrate([(0, 0, 0)], FlowCondition(graph), mutate, 1)
        self.assertEqual(graph, {"atoms": ["A"]})

    def test_bad_inputs(self):
        for start, target, t in (([], [], 0), ([(0, 0)], [(0, 0)], 0),
                                  ([(0, 0, 0)], [(0, 0, 0), (0, 0, 0)], 0),
                                  ([(0, 0, math.inf)], [(0, 0, 0)], 0),
                                  ([(0, 0, 0)], [(0, 0, 0)], math.nan),
                                  ([(0, 0, 0)], [(0, 0, 0)], 1.1)):
            with self.subTest(start=start, t=t), self.assertRaises(ValueError):
                linear_path(start, target, t)
        for args in ((0, {}, {}, {}), (2, {0: 0}, {}, {}),
                     (2, {0: 0, 1: 0}, {}, {}), (1, {0: 5}, {}, {}),
                     (1, {True: 0}, {}, {})):
            with self.subTest(args=args), self.assertRaises(ValueError):
                repair_initial([(0, 0, 0)], *args)
        with self.assertRaises(ValueError):
            global_initial([(0, 0, 0)], [(0, 0, 0)], -1)
        for steps, method in ((0, "euler"), (True, "rk4"), (1, "bad")):
            with self.subTest(steps=steps, method=method), self.assertRaises(ValueError):
                integrate([(0, 0, 0)], FlowCondition(()), lambda x, t, c: x, steps, method)
        for bad in ([], [(0, 0)], [(0, 0, float("nan"))], [(0, 0, 0), (0, 0, 0)]):
            with self.subTest(velocity=bad), self.assertRaises(ValueError):
                integrate([(0, 0, 0)], FlowCondition(()), lambda x, t, c: bad, 1)


if __name__ == "__main__":
    unittest.main()
