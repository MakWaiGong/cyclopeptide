"""Synthetic tests only: no claim of chemical or stereochemical validation."""
import math
import itertools
from decimal import Decimal
from fractions import Fraction
from numbers import Real
import sys
import unittest

from cyclopeptide.evolution.conformer_dedup import (
    Conformer, EnumerationBudgetExceeded, LabelledGraph, automorphisms, deduplicate,
)


def graph(labels, edges):
    # These are abstract synthetic graphs, not certifications of molecules.
    return LabelledGraph(labels, edges, stereo_automorphisms_certified=True)


G = graph(("C", "O", "O"), ((0, 1, "single"), (0, 2, "single")))
P = ((0, 0, 0), (1, 0, 0), (0, 2, 0))


def c(name, coords=P, graph=G, graph_key="g", old=False, locked=False):
    return Conformer(graph_key, name, graph, coords, old=old, locked=locked)


def run(items, threshold=0, target=0, max_nodes=10, max_attempts=1000):
    return deduplicate(items, threshold, target=target, max_nodes=max_nodes,
                       max_attempts=max_attempts)


class ConformerDedupTests(unittest.TestCase):
    def test_caller_stereochemistry_declaration_and_parity_counterexample(self):
        edges = tuple((0, i, "bond") for i in range(1, 5))
        labels = ("centre:R", "ligand", "ligand", "ligand", "ligand")
        with self.assertRaises(TypeError):
            LabelledGraph(labels, edges)
        for declaration in (False, None, 1):
            with self.subTest(declaration=declaration), self.assertRaises(ValueError):
                LabelledGraph(labels, edges, declaration)

        # Hypothetical oriented tetrahedron: exchange of two positions is odd
        # and reverses its synthetic orientation. No chemical claims are made.
        # The deliberately false assertion demonstrates it is not verified.
        falsely_certified = graph(labels, edges)
        odd_swap = (0, 2, 1, 3, 4)
        self.assertIn(odd_swap, automorphisms(falsely_certified, max_nodes=5, max_attempts=1000))
        points = ((0, 0, 0), (1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))
        swapped = tuple(points[i] for i in odd_swap)
        def orientation(p):
            a, b, d = (tuple(p[k][i] - p[4][i] for i in range(3)) for k in (1, 2, 3))
            return (a[0] * (b[1]*d[2] - b[2]*d[1])
                    - a[1] * (b[0]*d[2] - b[2]*d[0])
                    + a[2] * (b[0]*d[1] - b[1]*d[0]))
        self.assertNotEqual(orientation(points), 0)
        self.assertEqual(orientation(points), -orientation(swapped))
        result = run([c("a", points, falsely_certified), c("b", swapped, falsely_certified)])
        self.assertEqual(result.merges[0].distance, 0)
        # One conservative representation excludes the forbidden swap. If that
        # is not possible without losing intended equivalences, do not use it.
        restrictive = graph(("centre:R", "l1", "l2", "l3", "l4"), edges)
        self.assertEqual(len(run([c("a", points, restrictive), c("b", swapped, restrictive)]).retained), 2)

    def test_full_symmetry_and_relabelled_coordinates(self):
        self.assertEqual(automorphisms(G, max_nodes=3, max_attempts=20),
                         ((0, 1, 2), (0, 2, 1)))
        swapped = (P[0], P[2], P[1])
        result = run([c("z", swapped), c("a", old=True)])
        self.assertEqual([x.conformation_key for x in result.retained], ["a"])
        self.assertEqual(result.merges[0].removed, ("g", "z"))
        self.assertEqual(result.merges[0].retained, ("g", "a"))
        self.assertEqual(result.merges[0].distance, 0)
        self.assertEqual(result.merges[0].permutation, (0, 2, 1))

    def test_permutation_ties_are_lexicographically_deterministic(self):
        symmetric = graph(("x", "x"), ())
        origin = ((0, 0, 0), (0, 0, 0))
        result = run([c("a", origin, symmetric), c("b", origin, symmetric)])
        self.assertEqual(result.merges[0].permutation, (0, 1))
        offset = ((1, 0, 0), (-1, 0, 0))
        result = run([c("a", origin, symmetric), c("b", offset, symmetric)], 1)
        self.assertEqual(result.merges[0].distance, 1)
        self.assertEqual(result.merges[0].permutation, (0, 1))

    def test_translation_and_joint_rigid_transform(self):
        moved = tuple((x + 3, y - 4, z) for x, y, z in P)
        result = run([c("a"), c("b", moved)], threshold=4.9)
        self.assertEqual(len(result.retained), 2)  # no per-peptide registration
        result = run([c("a"), c("b", moved)], threshold=5.0001)
        self.assertAlmostEqual(result.merges[0].distance, 5)
        transform = lambda pts: tuple((-y + 7, x - 2, z + 3) for x, y, z in pts)
        rotated = run([c("a", transform(P)), c("b", transform(moved))], threshold=5.0001)
        self.assertAlmostEqual(rotated.merges[0].distance, 5)

    def test_labels_change_automorphisms(self):
        node = graph(("C", "O1", "O2"), G.edges)
        edge = graph(G.labels, ((0, 1, "single"), (0, 2, "double")))
        for labelled in (node, edge):
            self.assertEqual(len(automorphisms(labelled, max_nodes=3, max_attempts=20)), 1)
            self.assertEqual(len(run([c("a", graph=labelled), c("b", (P[0], P[2], P[1]), graph=labelled)]).retained), 2)

    def test_automorphisms_against_independent_permutation_oracle(self):
        graphs = [
            graph(("x",) * 4, ((0, 1, "e"), (1, 2, "e"), (2, 3, "e"))),
            graph(("x", "x", "y", "y"), ((0, 2, "a"), (1, 3, "a"))),
            graph(("x",) * 4, ()),
        ]
        for labelled in graphs:
            edges = {(i, j): label for i, j, label in labelled.edges}
            expected = set()
            for p in itertools.permutations(range(4)):
                if any(labelled.labels[i] != labelled.labels[p[i]] for i in range(4)):
                    continue
                mapped = {tuple(sorted((p[i], p[j]))): label for (i, j), label in edges.items()}
                if mapped == edges:
                    expected.add(p)
            self.assertEqual(set(automorphisms(labelled, max_nodes=4, max_attempts=1000)), expected)

    def test_inclusive_threshold_and_finite_large_values(self):
        one = graph(("x",), ())
        a, b = c("a", ((0, 0, 0),), one), c("b", ((1, 0, 0),), one)
        self.assertEqual(len(run([a, b], math.nextafter(1.0, 0)).retained), 2)
        self.assertEqual(run([a, b], 1).merges[0].distance, 1)
        large = c("b", ((1e308, 0, 0),), one)
        self.assertEqual(run([a, large], 1e308).merges[0].distance, 1e308)
        with self.assertRaisesRegex(ValueError, "difference"):
            run([c("a", ((-1e308, 0, 0),), one), large], 1e308)
        tiny = math.ulp(0.0)
        self.assertEqual(run([a, c("b", ((tiny, 0, 0),), one)]).retained[1].conformation_key, "b")
        five = graph(tuple(str(i) for i in range(5)), ())
        origin = ((0, 0, 0),) * 5
        displaced = ((tiny, 0, 0),) + origin[1:]
        with self.assertRaisesRegex(ValueError, "not representable"):
            run([c("a", origin, five), c("b", displaced, five)])

    def test_zero_wins_over_overflowing_permutations(self):
        symmetric = graph(("x", "x"), ())
        points = ((1e308, 0, 0), (-1e308, 0, 0))
        swapped = (points[1], points[0])
        for other in (points, swapped):
            result = run([c("a", points, symmetric), c("b", other, symmetric)])
            self.assertEqual(result.merges[0].distance, 0)
            self.assertEqual(result.merges[0].permutation, (0, 1) if other == points else (1, 0))
        # Nonzero alternatives remain fail-closed; an overflowing difference
        # does not by itself prove the normalized RMSD is unrepresentable.
        nonzero = ((1e308, 1, 0), (-1e308, 0, 0))
        with self.assertRaisesRegex(ValueError, "difference"):
            run([c("a", points, symmetric), c("b", nonzero, symmetric)])

    def test_exact_binary64_input_conversion_and_thresholds(self):
        one = graph(("x",), ())
        smallest = Fraction(1, 2**1074)
        max_float = sys.float_info.max
        exacts = (0, 2**53, 2**53 + 2, 2**1023, Fraction(1, 4),
                  smallest, Fraction.from_float(max_float), 0.1, -0.0)
        for value in exacts:
            with self.subTest(value=value):
                item = c("a", ((value, 0, 0),), one)
                self.assertEqual(item.coordinates[0][0], float(value))
                if value >= 0:
                    run([], value)
        invalid = (2**53 + 1, -(2**53 + 1), Fraction(1, 10),
                   Fraction(1, 2**1075), Fraction(-1, 2**1075),
                   Fraction(2**53 + 1, 2**53), 2**1024,
                   Fraction.from_float(max_float) + 2**970)
        for value in invalid:
            with self.subTest(coordinate=value), self.assertRaisesRegex(ValueError, "representable"):
                c("a", ((value, 0, 0),), one)
            with self.subTest(threshold=value), self.assertRaisesRegex(ValueError, "representable"):
                run([], value)
        # Mixed int/float values are normalized only after exact conversion.
        first = c("a", ((2**53, 0, 0),), one)
        second = c("b", ((float(2**53 + 2), 0, 0),), one)
        self.assertEqual(len(run([first, second], 0).retained), 2)
        self.assertEqual(run([first, second], Fraction(2, 1)).merges[0].distance, 2)
        a = c("a", ((0, 0, 0),), one)
        b = c("b", ((1, 0, 0),), one)
        self.assertEqual(len(run([a, b], Fraction(2**53 - 1, 2**53)).retained), 2)
        with self.assertRaisesRegex(ValueError, "representable"):
            run([a, b], Fraction(2**54 - 1, 2**54))
        self.assertEqual(run([a, b], Fraction(1, 1)).merges[0].distance, 1)

    def test_untrusted_numeric_types_are_rejected_without_conversion_or_equality(self):
        class Liar:
            def __float__(self):
                raise AssertionError("must not convert foreign Real")
            def __eq__(self, other):
                raise AssertionError("must not trust foreign equality")
        Real.register(Liar)
        class EvilFloat(float):
            def __float__(self):
                raise AssertionError("must not convert subclass")
            def __eq__(self, other):
                raise AssertionError("must not trust subclass equality")
        class EvilInt(int):
            pass
        class EvilFraction(Fraction):
            pass
        one = graph(("x",), ())
        for value in (Liar(), EvilFloat(0), EvilInt(1), EvilFraction(1, 2), Decimal("0.5")):
            with self.subTest(type=type(value).__name__), self.assertRaises(ValueError):
                c("a", ((value, 0, 0),), one)
            with self.subTest(threshold_type=type(value).__name__), self.assertRaises(ValueError):
                run([], value)

    def test_spoofed_string_subclasses_are_rejected(self):
        class Liar(str):
            def __eq__(self, other):
                raise AssertionError("untrusted equality must not run")
            def __hash__(self):
                raise AssertionError("untrusted hash must not run")
            def strip(self):
                raise AssertionError("untrusted strip must not run")
        fake = Liar("x")
        for labels, edges in [((fake, "x"), ()),
                              (("x", "x"), ((0, 1, fake),))]:
            with self.subTest(labels=repr(labels), edges=repr(edges)), self.assertRaises(ValueError):
                graph(labels, edges)
        with self.assertRaises(ValueError):
            Conformer(fake, "c", G, P)
        with self.assertRaises(ValueError):
            Conformer("g", fake, G, P)

    def test_spoofed_integer_edge_indices_and_limits_are_rejected_first(self):
        calls = []
        class LiarInt(int):
            def __hash__(self):
                calls.append("hash")
                return 999999  # disagrees with the hash of equal built-in int
            def __eq__(self, other):
                calls.append("eq")
                return True
            def __le__(self, other):
                calls.append("le")
                return True
            def __ge__(self, other):
                calls.append("ge")
                return True

        for edges in (((LiarInt(0), 1, "e"),), ((0, LiarInt(1), "e"),)):
            with self.assertRaisesRegex(ValueError, "built-in int"):
                graph(("x", "x", "x"), edges)
        for kw in ({"max_nodes": LiarInt(10)}, {"max_attempts": LiarInt(1000)},
                   {"target": LiarInt(1)}):
            with self.assertRaisesRegex(ValueError, "built-in int"):
                run([], **kw)
        for kwargs in ({"max_nodes": LiarInt(3), "max_attempts": 20},
                       {"max_nodes": 3, "max_attempts": LiarInt(20)}):
            with self.assertRaisesRegex(ValueError, "built-in int"):
                automorphisms(G, **kwargs)
        self.assertEqual(calls, [])
        ordinary = graph(("x", "x", "x"), ((0, 1, "e"),))
        self.assertEqual(automorphisms(ordinary, max_nodes=3, max_attempts=100),
                         ((0, 1, 2), (1, 0, 2)))

    def test_nontransitive_nearest_and_shortage(self):
        one = graph(("x",), ())
        make = lambda name, x: c(name, ((x, 0, 0),), one, old=True)
        result = run([make("c", 1.8), make("b", 0.9), make("a", 0)], 1, target=4)
        self.assertEqual([x.conformation_key for x in result.retained], ["a", "c"])
        self.assertEqual(result.merges[0].retained, ("g", "a"))
        self.assertEqual(result.shortage, 2)
        self.assertEqual(run([make("a", 0)], target=0).shortage, 0)
        result = run([make("a", 0), make("b", 2), c("z", ((1.4, 0, 0),), one)], 1.5)
        self.assertEqual(result.merges[0].retained, ("g", "b"))

    def test_locked_priority_conflict_and_keys(self):
        result = run([c("a", old=True), c("z", old=True, locked=True)])
        self.assertEqual(result.retained[0].conformation_key, "z")
        with self.assertRaisesRegex(ValueError, "locked conformers conflict"):
            run([c("a", old=True, locked=True), c("b", old=True, locked=True)])
        result = run([c("a", old=True, locked=True), c("b", graph_key="other", old=True, locked=True)])
        self.assertEqual(len(result.retained), 2)
        different = graph(("C", "O", "X"), G.edges)
        with self.assertRaisesRegex(ValueError, "identical numbered graph"):
            run([c("a"), c("b", graph=different)])
        with self.assertRaisesRegex(ValueError, "unique"):
            run([c("a"), c("a")])

    def test_budget_is_strict_and_never_truncated(self):
        with self.assertRaises(EnumerationBudgetExceeded):
            automorphisms(G, max_nodes=2, max_attempts=100)
        with self.assertRaises(EnumerationBudgetExceeded):
            automorphisms(G, max_nodes=3, max_attempts=6)
        self.assertEqual(len(automorphisms(G, max_nodes=3, max_attempts=7)), 2)
        with self.assertRaises(EnumerationBudgetExceeded):
            run([c("a")], max_attempts=6)
        for kw in ({"max_nodes": True}, {"max_nodes": 33}, {"max_attempts": 0}, {"max_attempts": 1000001}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                run([], **kw)

    def test_invalid_inputs(self):
        invalid_graphs = [
            ((), ()), (("a",), ((0, 0, "x"),)),
            (("a", "b"), ((0, 1, "x"), (0, 1, "y"))),
            (("a", "b"), ((True, 1, "x"),)),
            (("a", "b"), ((0, 2, "x"),)),
            (("a", "b"), ((0, 1, ""),)),
        ]
        for labels, edges in invalid_graphs:
            with self.subTest(labels=labels, edges=edges), self.assertRaises(ValueError):
                graph(labels, edges)
        for bad in (float("nan"), float("inf"), True, "1", 10**400):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run([], bad)
            with self.subTest(coordinate=bad), self.assertRaises(ValueError):
                c("x", ((bad, 0, 0), P[1], P[2]))
        for bad in (-1, True, 1.2):
            with self.assertRaises(ValueError):
                run([], target=bad)
        with self.assertRaises(ValueError):
            run([], -0.1)
        with self.assertRaises(ValueError):
            c("x", ((0, 0), P[1], P[2]))
        with self.assertRaises(ValueError):
            c("x", locked=True)
        with self.assertRaises(ValueError):
            run([object()])


if __name__ == "__main__":
    unittest.main()
