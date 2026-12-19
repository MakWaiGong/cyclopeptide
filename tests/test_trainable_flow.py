import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cyclopeptide.flow import FlowCondition, flow_matching_loss, integrate, linear_path
from cyclopeptide.flow.trainable import LinearConditionalVelocity, TrainingSample


def condition(points):
    return FlowCondition({"uninspected": "fixed graph"}, {"target_coordinates": points})


def samples():
    c = condition(((2, 0.5, -1), (-0.5, 1, 2)))
    return (
        TrainingSample(((0, 0, 0), (1, -1, 0.5)), ((1, 0.3, -0.2), (1.4, 0, 1)), 0.2, c),
        TrainingSample(((-0.5, 0.2, 1),), ((0.3, 0.6, 0.1),), 0.75, c),
    )


def transform(points):
    # A nontrivial proper rotation followed by translation.
    return tuple((-y + 3, x - 4, z + 2) for x, y, z in points)


def rotate(vectors):
    return tuple((-y, x, z) for x, y, z in vectors)


class TrainableFlowTests(unittest.TestCase):
    def test_loss_agrees_with_core_and_gradient_finite_difference(self):
        model = LinearConditionalVelocity((0.2, -0.4, 0.8, 0.3))
        batch = samples()
        loss, gradient = model.loss_and_gradient(batch)
        expected = sum(flow_matching_loss(model(linear_path(s.start, s.endpoint, s.time),
                                                  s.time, s.condition), s.start, s.endpoint)
                       for s in batch) / len(batch)
        self.assertAlmostEqual(loss, expected, places=14)
        for i in range(4):
            plus, minus = list(model.parameters), list(model.parameters)
            plus[i] += 1e-6
            minus[i] -= 1e-6
            numerical = (LinearConditionalVelocity(plus).loss_and_gradient(batch)[0] -
                         LinearConditionalVelocity(minus).loss_and_gradient(batch)[0]) / 2e-6
            self.assertAlmostEqual(gradient[i], numerical, places=8)

    def test_training_decreases_loss_and_seed_reproducibility(self):
        batch = samples()
        state = random.getstate()
        first, second = LinearConditionalVelocity(seed=123), LinearConditionalVelocity(seed=123)
        self.assertEqual(state, random.getstate())
        self.assertEqual(first.parameters, second.parameters)
        before = first.loss_and_gradient(batch)[0]
        for _ in range(80):
            first.step(batch, 0.1)
            second.step(batch, 0.1)
        after = first.loss_and_gradient(batch)[0]
        self.assertLess(after, before * 0.8)
        self.assertEqual(first.parameters, second.parameters)
        self.assertNotEqual(first.parameters, LinearConditionalVelocity(seed=124).parameters)

    def test_rigid_motion_equivariance_loss_and_integration(self):
        model = LinearConditionalVelocity((0.4, -0.1, 0.3, 0.2))
        s = samples()[0]
        moved_condition = condition(transform(s.condition.data["target_coordinates"]))
        moved = TrainingSample(transform(s.start), transform(s.endpoint), s.time, moved_condition)
        x = linear_path(s.start, s.endpoint, s.time)
        reference = rotate(model(x, s.time, s.condition))
        actual = model(transform(x), s.time, moved_condition)
        for a, b in zip(actual, reference):
            for v, w in zip(a, b):
                self.assertAlmostEqual(v, w, places=13)
        loss, gradient = model.loss_and_gradient((s,))
        moved_loss, moved_gradient = model.loss_and_gradient((moved,))
        self.assertAlmostEqual(loss, moved_loss, places=13)
        for v, w in zip(gradient, moved_gradient):
            self.assertAlmostEqual(v, w, places=13)
        endpoint = integrate(s.start, s.condition, model, 4)
        moved_endpoint = integrate(transform(s.start), moved_condition, model, 4)
        for a, b in zip(moved_endpoint, transform(endpoint)):
            for v, w in zip(a, b):
                self.assertAlmostEqual(v, w, places=13)

    def test_coincident_target_is_well_defined_and_time_matters(self):
        c = condition(((0, 0, 0),))
        model = LinearConditionalVelocity((0, 1, 0, 1))
        self.assertEqual(model(((0, 0, 0),), 0.8, c), ((0, 0, 0),))
        self.assertEqual(model(((1, 0, 0),), 0, c), ((0, 0, 0),))
        self.assertLess(model(((1, 0, 0),), 1, c)[0][0], 0)
        radial = LinearConditionalVelocity((0, 0, 1, 0))
        epsilon = 1e-6
        slope = (radial(((epsilon, 0, 0),), 0, c)[0][0] -
                 radial(((-epsilon, 0, 0),), 0, c)[0][0]) / (2 * epsilon)
        self.assertAlmostEqual(slope, -1.0, places=10)
        large = radial(((0, 0, 0),), 0, condition(((1e308, 1e308, 1e308),)))
        for component in large[0]:
            self.assertAlmostEqual(component, 1 / math.sqrt(3))

    def test_bad_inputs_and_failed_update_does_not_mutate(self):
        model = LinearConditionalVelocity()
        for parameters in ((1, 2), (1, 2, 3, math.inf), (1, 2, 3, True), None):
            if parameters is None:
                continue
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                LinearConditionalVelocity(parameters)
        for seed in (True, 1.2, "abc"):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                LinearConditionalVelocity(seed=seed)
        with self.assertRaises(ValueError):
            LinearConditionalVelocity((1, 2, 3, 4), seed=1)
        for coords, t, c in (([], 0, condition(((0, 0, 0),))),
                             (((0, 0, math.nan),), 0, condition(((0, 0, 0),))),
                             (((0, 0, 0),), 1.1, condition(((0, 0, 0),))),
                             (((0, 0, 0),), 0, FlowCondition({})),
                             (((0, 0, 0),), 0, condition(())),
                             (((-1e308, 0, 0),), 0, condition(((1e308, 0, 0),)))):
            with self.subTest(coords=coords, t=t, c=c), self.assertRaises(ValueError):
                model(coords, t, c)
        for batch in ((), (object(),), (TrainingSample(((0, 0, 0),), (), 0, condition(((0, 0, 0),))),)):
            with self.subTest(batch=batch), self.assertRaises(ValueError):
                model.loss_and_gradient(batch)
        for rate in (0, -1, math.nan, math.inf, True):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                model.step(samples(), rate)
        before = model.parameters
        large_gradient_sample = TrainingSample(((0, 0, 0),), ((100, 0, 0),), 0,
                                               condition(((1000, 0, 0),)))
        with self.assertRaises(ValueError):
            model.step((large_gradient_sample,), 1e308)
        self.assertEqual(model.parameters, before)


if __name__ == "__main__":
    unittest.main()
