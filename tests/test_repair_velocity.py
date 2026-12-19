import copy
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cyclopeptide.chemistry.expansion import Atom, AtomGraph, Bond
from cyclopeptide.flow.core import FlowCondition, flow_matching_loss, integrate, linear_path
from cyclopeptide.flow.repair_velocity import RepairConditionalVelocity
from cyclopeptide.flow.trainable import TrainingSample
from cyclopeptide.flow.training_data import LabeledStructure, build_training_pairs


def graph():
    return AtomGraph(tuple(Atom(i, "u", str(i), "C", 0, "", "", "ALA") for i in range(3)),
                     (Bond(0, 1, 1, "template", "template"), Bond(1, 2, 2, "template", "template")))


START = ((0., 0., 0.), (1., -1., .5), (-.5, 1., 2.))
END = ((.4, .2, -.5), (1.5, .3, 1.), (.3, .5, 1.))
TARGET = ((2., 1., -1.), (-1., 3., 2.), (6., -2., 1.))
PARAMS = (.2, -.1, .3, .4, .5, -.2, .1, .3, .2, -.3, .4, -.2, .7, .5)


def condition(mode="repair"):
    data = {"target_coordinates": TARGET, "interface_indices": (0, 2), "mode": mode}
    if mode == "repair":
        data.update(retained_indices=(2, 0), retained_coordinates=(START[2], START[0]),
                    shape_hint=None, contact_hint=None)
    return FlowCondition(graph(), data)


def transform(points):
    return tuple((-y + 3, x - 4, z + 2) for x, y, z in points)


def rotate(points):
    return tuple((-y, x, z) for x, y, z in points)


class RepairVelocityTests(unittest.TestCase):
    def assert_vectors_close(self, a, b):
        self.assertEqual(len(a), len(b))
        for row_a, row_b in zip(a, b):
            for x, y in zip(row_a, row_b):
                self.assertAlmostEqual(x, y, places=11)

    def test_training_data_and_integration(self):
        example = LabeledStructure("s", "p", graph(), TARGET, (0, 2), END, (0, 2))
        records = build_training_pairs((example,), {"train": ("p",), "val": (), "test": ()}, seed=1)
        model = RepairConditionalVelocity(seed=3)
        self.assertEqual({r.mode for r in records}, {"glob", "repair"})
        for r in records:
            s = r.sample
            self.assertTrue(math.isfinite(model.loss_and_gradient((s,))[0]))
            for method in ("euler", "rk4"):
                self.assertEqual(len(integrate(s.start, s.condition, model, 3, method)), 3)

    def test_gradient_finite_difference_loss_and_learning(self):
        samples = (TrainingSample(START, END, .37, condition()),
                   TrainingSample(START, END, .8, condition("glob")))
        model = RepairConditionalVelocity(PARAMS)
        loss, grad = model.loss_and_gradient(samples)
        expected = sum(flow_matching_loss(model(linear_path(s.start, s.endpoint, s.time),
                                                  s.time, s.condition), s.start, s.endpoint)
                       for s in samples) / len(samples)
        self.assertAlmostEqual(loss, expected, places=13)
        for i in range(len(PARAMS)):
            plus, minus = list(PARAMS), list(PARAMS)
            plus[i] += 1e-6
            minus[i] -= 1e-6
            fd = (RepairConditionalVelocity(plus).loss_and_gradient(samples)[0] -
                  RepairConditionalVelocity(minus).loss_and_gradient(samples)[0]) / 2e-6
            self.assertAlmostEqual(grad[i], fd, places=8)
        for _ in range(40):
            model.step(samples, .03)
        self.assertLess(model.loss_and_gradient(samples)[0], loss)

    def test_features_observe_interface_mode_mask_and_initial(self):
        current = linear_path(START, END, .5)
        def single(i):
            weights = [0.] * 14
            weights[i] = 1.
            return RepairConditionalVelocity(weights)
        c = condition()
        changed = copy.deepcopy(c.data)
        changed["interface_indices"] = (1,)
        self.assertNotEqual(single(0)(current, .5, c), single(0)(current, .5, FlowCondition(graph(), changed)))
        # Only selected target rows count, including when the other rows change.
        changed = copy.deepcopy(c.data)
        changed["target_coordinates"] = (TARGET[0], (999., 999., 999.), TARGET[2])
        self.assertEqual(single(0)(current, .5, c), single(0)(current, .5, FlowCondition(graph(), changed)))
        self.assertNotEqual(single(8)(current, .5, c), single(8)(current, .5, condition("glob")))
        changed = copy.deepcopy(c.data)
        changed.update(retained_indices=(1,), retained_coordinates=(START[1],))
        self.assertNotEqual(single(10)(current, .5, c), single(10)(current, .5, FlowCondition(graph(), changed)))
        changed = copy.deepcopy(c.data)
        changed["retained_coordinates"] = ((9, 3, 1), START[0])
        self.assertNotEqual(single(12)(current, .5, c), single(12)(current, .5, FlowCondition(graph(), changed)))
        self.assertEqual(single(12)(current, .5, condition("glob")), ((0., 0., 0.),) * 3)
        self.assertNotEqual(single(13)(current, .5, c), single(13)(current, 0., c))

    def test_rigid_motion_loss_gradient_and_integration(self):
        c = condition()
        d = copy.deepcopy(c.data)
        d["target_coordinates"] = transform(d["target_coordinates"])
        d["retained_coordinates"] = transform(d["retained_coordinates"])
        moved = FlowCondition(c.graph, d)
        model = RepairConditionalVelocity(PARAMS)
        self.assert_vectors_close(model(transform(START), .3, moved), rotate(model(START, .3, c)))
        s = TrainingSample(START, END, .3, c)
        ms = TrainingSample(transform(START), transform(END), .3, moved)
        a, b = model.loss_and_gradient((s,)), model.loss_and_gradient((ms,))
        self.assertAlmostEqual(a[0], b[0], places=11)
        for x, y in zip(a[1], b[1]):
            self.assertAlmostEqual(x, y, places=11)
        for method in ("euler", "rk4"):
            self.assert_vectors_close(integrate(transform(START), moved, model, 4, method),
                                      transform(integrate(START, c, model, 4, method)))

    def test_permutation_covariance(self):
        c = condition()
        perm = (2, 0, 1)
        inverse = {old: new for new, old in enumerate(perm)}
        g = c.graph
        atoms = tuple(Atom(i, g.atoms[j].unit, g.atoms[j].name, g.atoms[j].element,
                           g.atoms[j].formal_charge, g.atoms[j].stereochemistry,
                           g.atoms[j].unit_stereochemistry, g.atoms[j].unit_template)
                      for i, j in enumerate(perm))
        bonds = tuple(Bond(inverse[b.first], inverse[b.second], b.order, b.source, b.origin_kind)
                      for b in reversed(g.bonds))
        data = copy.deepcopy(c.data)
        data["retained_indices"] = tuple(inverse[i] for i in data["retained_indices"])
        # Also reorder target rows and their indices, preserving selected rows.
        target_perm = (1, 2, 0)
        ti = {old: new for new, old in enumerate(target_perm)}
        data["target_coordinates"] = tuple(TARGET[i] for i in target_perm)
        data["interface_indices"] = tuple(ti[i] for i in data["interface_indices"])
        pc = FlowCondition(AtomGraph(atoms, bonds), data)
        reorder = lambda rows: tuple(rows[i] for i in perm)
        model = RepairConditionalVelocity(PARAMS)
        self.assert_vectors_close(model(reorder(START), .4, pc), reorder(model(START, .4, c)))
        a = model.loss_and_gradient((TrainingSample(START, END, .4, c),))
        b = model.loss_and_gradient((TrainingSample(reorder(START), reorder(END), .4, pc),))
        self.assertAlmostEqual(a[0], b[0], places=11)
        for x, y in zip(a[1], b[1]):
            self.assertAlmostEqual(x, y, places=11)
        self.assert_vectors_close(integrate(reorder(START), pc, model, 4),
                                  reorder(integrate(START, c, model, 4)))

    def test_reject_invalid_and_leaking_conditions(self):
        model = RepairConditionalVelocity()
        c = condition()
        mutations = [
            {"interface_indices": ()}, {"interface_indices": (True,)},
            {"interface_indices": (0, 0)}, {"interface_indices": (-1,)},
            {"interface_indices": (3,)}, {"mode": "global"}, {"mode": None},
            {"retained_indices": (0, 0)}, {"retained_indices": (3,)},
            {"retained_indices": (0, 1, 2)}, {"retained_coordinates": ((0, 0, 0),)},
            {"retained_coordinates": ((math.nan, 0, 0), (0, 0, 0))},
            {"shape_hint": (1, 2)}, {"contact_hint": (1, 2)}, {"endpoint": END},
            {"extra": 1},
        ]
        for change in mutations:
            d = dict(c.data, **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                model(START, .5, FlowCondition(graph(), d))
        for key in ("target_coordinates", "interface_indices", "mode", "retained_indices", "retained_coordinates"):
            d = dict(c.data)
            del d[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                model(START, .5, FlowCondition(graph(), d))
        for extra in ("retained_indices", "retained_coordinates", "shape_hint", "contact_hint", "endpoint"):
            d = dict(condition("glob").data, **{extra: None})
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                model(START, .5, FlowCondition(graph(), d))
        conflict = copy.deepcopy(c.data)
        conflict["retained_coordinates"] = (END[2], START[0])
        with self.assertRaises(ValueError):
            model.loss_and_gradient((TrainingSample(START, END, .5, FlowCondition(graph(), conflict)),))
        with self.assertRaisesRegex(ValueError, 'retained coordinates'):
            integrate(START, FlowCondition(graph(), conflict), model, 2)
        with self.assertRaises(ValueError):
            model(START, .5, FlowCondition(None, c.data))
        for bad in ((0,) * 13, (0,) * 13 + (float("inf"),)):
            with self.assertRaises(ValueError):
                RepairConditionalVelocity(bad)
        with self.assertRaises(ValueError):
            model.loss_and_gradient(())


if __name__ == "__main__":
    unittest.main()
