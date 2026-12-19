import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cyclopeptide.chemistry.expansion import (Atom, AtomGraph, AtomTemplate, Bond,
                                               TemplateBond, UnitTemplate, expand_units)
from cyclopeptide.chemistry.subgraph import Edge, Endpoint, Unit, UnitGraph
from cyclopeptide.flow.core import FlowCondition, flow_matching_loss, integrate, linear_path
from cyclopeptide.flow.graph_velocity import GraphConditionalVelocity
from cyclopeptide.flow.trainable import TrainingSample


def graph(edges=((0, 1, 1), (1, 2, 2)), n=3):
    atoms = tuple(Atom(i, "u", str(i), "C", 0, "", "", "ALA") for i in range(n))
    return AtomGraph(atoms, tuple(Bond(a, b, order, "template", "template")
                                  for a, b, order in edges))


def condition(g=None, targets=((2, 1, -1), (-1, 3, 2))):
    return FlowCondition(graph() if g is None else g, {"target_coordinates": targets})


def sample():
    return TrainingSample(((0, 0, 0), (1, -1, 0.5), (-0.5, 1, 2)),
                          ((0.4, 0.2, -0.5), (1.5, 0.3, 1), (0.3, 0.5, 1)),
                          0.37, condition())


def transform(points):
    return tuple((-y + 3, x - 4, z + 2) for x, y, z in points)


def rotate(points):
    return tuple((-y, x, z) for x, y, z in points)


class GraphVelocityTests(unittest.TestCase):
    def assert_vectors_close(self, a, b):
        self.assertEqual(len(a), len(b))
        for row_a, row_b in zip(a, b):
            for x, y in zip(row_a, row_b):
                self.assertAlmostEqual(x, y, places=12)

    def test_gradient_matches_finite_difference_and_core_loss(self):
        s = sample()
        isolated = TrainingSample(((0, 0, 0),), ((0.3, -1, 1),), 0.8,
                                  condition(graph((), 1)))
        batch = (s, isolated)
        model = GraphConditionalVelocity((0.2, -0.4, 0.8, 0.3, -0.2, 0.5, 0.7, -0.1))
        loss, grad = model.loss_and_gradient(batch)
        expected = sum(flow_matching_loss(model(linear_path(a.start, a.endpoint, a.time),
                                                a.time, a.condition), a.start, a.endpoint)
                       for a in batch) / len(batch)
        self.assertAlmostEqual(loss, expected, places=14)
        for i in range(8):
            plus, minus = list(model.parameters), list(model.parameters)
            plus[i] += 1e-6
            minus[i] -= 1e-6
            fd = (GraphConditionalVelocity(plus).loss_and_gradient(batch)[0] -
                  GraphConditionalVelocity(minus).loss_and_gradient(batch)[0]) / 2e-6
            self.assertAlmostEqual(grad[i], fd, places=8)

    def test_rigid_motion_including_integration_and_gradient(self):
        s = sample()
        moved_c = condition(s.condition.graph, transform(s.condition.data["target_coordinates"]))
        moved = TrainingSample(transform(s.start), transform(s.endpoint), s.time, moved_c)
        model = GraphConditionalVelocity((0.2, -0.1, 0.3, 0.4, 0.5, -0.2, 0.1, 0.3))
        x = linear_path(s.start, s.endpoint, s.time)
        self.assert_vectors_close(model(transform(x), s.time, moved_c),
                                  rotate(model(x, s.time, s.condition)))
        loss, grad = model.loss_and_gradient((s,))
        moved_loss, moved_grad = model.loss_and_gradient((moved,))
        self.assertAlmostEqual(loss, moved_loss, places=12)
        for a, b in zip(grad, moved_grad):
            self.assertAlmostEqual(a, b, places=12)
        for method in ("euler", "rk4"):
            self.assert_vectors_close(integrate(moved.start, moved_c, model, 4, method),
                                      transform(integrate(s.start, s.condition, model, 4, method)))

    def test_atom_permutation_covariance(self):
        s = sample()
        permutation = (2, 0, 1)  # new row -> old row
        old_to_new = {old: new for new, old in enumerate(permutation)}
        old_g = s.condition.graph
        atoms = tuple(Atom(i, old_g.atoms[j].unit, old_g.atoms[j].name,
                           old_g.atoms[j].element, old_g.atoms[j].formal_charge,
                           old_g.atoms[j].stereochemistry, old_g.atoms[j].unit_stereochemistry,
                           old_g.atoms[j].unit_template)
                      for i, j in enumerate(permutation))
        bonds = tuple(Bond(old_to_new[b.first], old_to_new[b.second], b.order,
                           b.source, b.origin_kind) for b in reversed(old_g.bonds))
        new_c = condition(AtomGraph(atoms, bonds), s.condition.data["target_coordinates"])
        reordered = lambda rows: tuple(rows[i] for i in permutation)
        model = GraphConditionalVelocity((0.2, -0.1, 0.3, 0.4, 0.5, -0.2, 0.1, 0.3))
        self.assert_vectors_close(model(reordered(s.start), s.time, new_c),
                                  reordered(model(s.start, s.time, s.condition)))
        a = model.loss_and_gradient((s,))
        b = model.loss_and_gradient((TrainingSample(reordered(s.start), reordered(s.endpoint),
                                                     s.time, new_c),))
        self.assertAlmostEqual(a[0], b[0], places=12)
        for x, y in zip(a[1], b[1]):
            self.assertAlmostEqual(x, y, places=12)
        self.assert_vectors_close(integrate(reordered(s.start), new_c, model, 3),
                                  reordered(integrate(s.start, s.condition, model, 3)))

    def test_edges_orders_isolation_and_ignored_labels(self):
        x = ((0, 0, 0), (2, 0, 0), (0, 3, 0))
        model = GraphConditionalVelocity((0, 0, 0, 0, 1, 0, 0, 0))
        no_edges = model(x, 0.5, condition(graph(())))
        single = model(x, 0.5, condition(graph(((0, 1, 1),))))
        double = model(x, 0.5, condition(graph(((0, 1, 2),))))
        self.assertEqual(no_edges, ((0, 0, 0),) * 3)
        self.assertEqual(single, ((2, 0, 0), (-2, 0, 0), (0, 0, 0)))
        self.assertEqual(double, ((4, 0, 0), (-4, 0, 0), (0, 0, 0)))
        changed = AtomGraph(tuple(Atom(i, "other", "X", "N", 1, "R", "S", "other-template")
                                  for i in range(3)), graph().bonds)
        self.assertEqual(model(x, 0.5, condition(changed)), model(x, 0.5, condition()))

    def test_expanded_template_and_connection_bonds_are_both_used(self):
        template = UnitTemplate("res", (AtomTemplate("A", "N"), AtomTemplate("B", "C")),
                                (TemplateBond("A", "B", 1),), (("p", "B"),), "L")
        units = UnitGraph((Unit("u", "res", "L", ("p",)), Unit("v", "res", "L", ("p",))),
                          (Edge(Endpoint("u", "p"), Endpoint("v", "p"), "link"),))
        g = expand_units(units, {("res", "L"): template}, {"link": 2})
        x = ((0, 0, 0), (1, 0, 0), (0, 2, 0), (2, 0, 0))
        model = GraphConditionalVelocity((0, 0, 0, 0, 1, 0, 0, 0))
        self.assert_vectors_close(model(x, 0, condition(g)),
                                  ((1, 0, 0), (0.5, 0, 0), (2, -2, 0), (-2, 1, 0)))

    def test_seed_step_and_invalid_inputs(self):
        state = random.getstate()
        first, second = GraphConditionalVelocity(seed=7), GraphConditionalVelocity(seed=7)
        self.assertEqual(random.getstate(), state)
        before = first.loss_and_gradient((sample(),))[0]
        for _ in range(30):
            first.step((sample(),), 0.05)
            second.step((sample(),), 0.05)
        self.assertEqual(first.parameters, second.parameters)
        self.assertLess(first.loss_and_gradient((sample(),))[0], before)
        for params in ((1,) * 7, (0,) * 7 + (math.inf,), (0,) * 7 + (True,)):
            with self.subTest(params=params), self.assertRaises(ValueError):
                GraphConditionalVelocity(params)
        for seed in (True, 1.5, "x"):
            with self.assertRaises(ValueError):
                GraphConditionalVelocity(seed=seed)
        g = graph()
        bad_graphs = [None, graph(n=2), AtomGraph((g.atoms[1], g.atoms[0], g.atoms[2]), g.bonds),
                      AtomGraph(g.atoms, [g.bonds[0]]),
                      AtomGraph(g.atoms, (Bond(0, 3, 1, "", ""),)),
                      AtomGraph(g.atoms, (Bond(-1, 1, 1, "", ""),)),
                      AtomGraph(g.atoms, (Bond(True, 1, 1, "", ""),)),
                      AtomGraph(g.atoms, (Bond(0, 0, 1, "", ""),)),
                      AtomGraph(g.atoms, (Bond(0, 1, 4, "", ""),)),
                      AtomGraph(g.atoms, (Bond(0, 1, math.nan, "", ""),)),
                      AtomGraph(g.atoms, (g.bonds[0], Bond(1, 0, 1, "", ""))),
                      AtomGraph(g.atoms, (object(),))]
        for g in bad_graphs:
            with self.subTest(g=g), self.assertRaises(ValueError):
                first(sample().start, 0.5, FlowCondition(g, {"target_coordinates": ((0, 0, 0),)}))
        for bad in (FlowCondition(graph(), {}), condition(targets=()), None):
            with self.assertRaises(ValueError):
                first(sample().start, 0.5, bad)
        for bad in ((), (object(),)):
            with self.assertRaises(ValueError):
                first.loss_and_gradient(bad)
        old = first.parameters
        for rate in (0, -1, math.inf, True):
            with self.assertRaises(ValueError):
                first.step((sample(),), rate)
        self.assertEqual(first.parameters, old)


if __name__ == "__main__":
    unittest.main()
