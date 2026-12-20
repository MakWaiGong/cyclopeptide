import itertools
import math
from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cyclopeptide.evolution.selection import (
    Candidate, breeding_eligible, dominates, parent_pool, pareto_fronts,
    retain_population, tournament,
)


def c(name, a, b, conformer='x'):
    return Candidate(name, conformer, a, b)


class SelectionTests(unittest.TestCase):
    def test_validation(self):
        for graph, conf, a, b in [('', 'x', 0, 0), ('x', ' ', 0, 0),
                                   (None, 'x', 0, 0), ('x', 'x', True, 0),
                                   ('x', 'x', math.nan, 0), ('x', 'x', math.inf, 0),
                                   ('x', 'x', -0.01, 0), ('x', 'x', 0, 1.01),
                                   ('x', 'x', '0.5', 0)]:
            with self.subTest(graph=graph, a=a, b=b), self.assertRaises(ValueError):
                Candidate(graph, conf, a, b)
        for n in [-1, True, 1.0]:
            with self.assertRaises(ValueError):
                retain_population([], [], [], n)
        for w in [-.1, 1.1, math.nan, True]:
            with self.assertRaises(ValueError):
                tournament([c('a', .5, .5)], w)
        with self.assertRaises(ValueError):
            tournament([], .5)

    def test_fraction_boundaries_for_candidate_axes_and_tournament(self):
        lower_out = Fraction(-1, 2**1075)
        lower_in = Fraction(1, 2**1075)
        upper_in = Fraction(2**54 - 1, 2**54)
        upper_out = Fraction(2**54 + 1, 2**54)
        # Establish independently that rounding hides both out-of-range inputs.
        self.assertLess(lower_out, 0)
        self.assertGreater(upper_out, 1)
        self.assertEqual(float(lower_out), 0.0)
        self.assertEqual(float(upper_out), 1.0)
        self.assertGreater(lower_in, 0)
        self.assertLess(upper_in, 1)
        valid = ((Fraction(0), 0.0), (lower_in, 0.0), (0.1, 0.1),
                 (Fraction(1, 10), 0.1), (upper_in, 1.0), (Fraction(1), 1.0))
        invalid = (('below', lower_out), ('above', upper_out))

        for axis in ('interface', 'geometry'):
            for value, expected in valid:
                with self.subTest(axis=axis, valid=value):
                    axes = {'interface': Fraction(1, 2), 'geometry': Fraction(1, 2)}
                    axes[axis] = value
                    candidate = Candidate('g', 'x', **axes)
                    self.assertIs(type(getattr(candidate, axis)), float)
                    self.assertEqual(getattr(candidate, axis), expected)
            for label, value in invalid:
                with self.subTest(axis=axis, invalid=label):
                    axes = {'interface': .5, 'geometry': .5}
                    axes[axis] = value
                    with self.assertRaises(ValueError) as raised:
                        Candidate('g', 'x', **axes)
                    self.assertEqual(str(raised.exception),
                                     f'{axis} must be a finite real number in [0, 1]')

        candidate = c('g', .5, .5)
        for value, _ in valid:
            with self.subTest(weight_valid=value):
                self.assertIs(tournament([candidate], value), candidate)
        for label, value in invalid:
            with self.subTest(weight_invalid=label):
                with self.assertRaises(ValueError) as raised:
                    tournament([candidate], value)
                self.assertEqual(str(raised.exception),
                                 'weight must be a finite real number in [0, 1]')

    def test_pareto_layers_and_ties(self):
        a, b, tie, lower, last = (c('a', .9, .2), c('b', .2, .9),
                                  c('tie', .9, .2), c('lower', .2, .2), c('last', 0, 0))
        self.assertFalse(dominates(a, tie))
        self.assertTrue(dominates(a, lower))
        self.assertEqual([tuple(x.graph_key for x in f) for f in pareto_fronts([last, tie, b, a, lower])],
                         [('a', 'b', 'tie'), ('lower',), ('last',)])
        self.assertEqual(pareto_fronts([]), ())

    def test_tournament_is_local_pareto_and_weighted_gap(self):
        a, b, mid, dominated = c('a', .95, .2), c('b', .2, .95), c('mid', .7, .7), c('dom', .1, .1)
        self.assertEqual(tournament([a, b, mid, dominated], 1), a)
        self.assertEqual(tournament([a, b, mid, dominated], 0), b)
        self.assertEqual(tournament([a, b, mid, dominated], .5), mid)
        self.assertEqual(tournament([dominated], .5), dominated)  # local, not global
        same_score1, same_score2 = c('z', .7, .7), c('a', .7, .7)
        self.assertEqual(tournament([same_score1, same_score2], .5), same_score2)
        self.assertEqual(tournament([c('x', 1, .1), c('y', 1, .9)], 1).graph_key, 'y')

    def test_eligibility_and_parent_dedup_with_shortage(self):
        a, b, c1 = c('a', .9, .3), c('b', .3, .9), c('a', .4, .8, 'other')
        self.assertEqual(breeding_eligible([a, b, c1], [a], allow_locked=False), (c1, b))
        self.assertEqual(len(breeding_eligible([a, b, c1], [a])), 3)
        result = parent_pool([([a, b], 1), ([a, b], 1), ([a, c1], 0)], eligible=[a, b, c1], target=3)
        self.assertEqual(result.selected, (a, c1))
        self.assertEqual((result.requested, result.shortage), (3, 1))
        with self.assertRaises(ValueError):
            parent_pool([([a], .5)], eligible=[b], target=0)
        with self.assertRaises(ValueError):
            breeding_eligible([a], [b])

    def test_locked_duplicate_and_shortage(self):
        lock, b = c('lock', .3, .3), c('b', .2, .8)
        equal_copy = c('lock', .3, .3)
        result = retain_population([lock, b], [equal_copy, b], [lock], 4)
        self.assertIs(result.selected[0], lock)
        self.assertEqual(result.selected, (lock, b))
        self.assertEqual(result.shortage, 2)
        self.assertEqual(retain_population([lock], [], [lock], 1).shortage, 0)
        with self.assertRaises(ValueError):
            retain_population([lock], [c('lock', .4, .3)], [lock], 1)
        with self.assertRaises(ValueError):
            retain_population([lock], [], [lock], 0)
        with self.assertRaises(ValueError):
            retain_population([lock], [], [c('lock', .4, .3)], 1)

    def test_truncated_front_endpoints_novelty_and_nearest_distance(self):
        # The locked record's graph occurs in the front; unseen graph preference
        # outranks the larger score-space distance of another conformation.
        lock = c('old', .1, .1, 'locked')
        left = c('left', 1, 0)
        right = c('right', 0, 1)
        known = c('old', .7, .3, 'new')
        novel = c('new', .55, .45)
        r = retain_population([lock], [left, right, known, novel], [lock], 4)
        self.assertEqual({x.key for x in r.selected}, {x.key for x in (lock, left, right, novel)})
        # With no novelty, select the point farthest from its closest retained point.
        p, q = c('p', .7, .3), c('q', .52, .48)
        r = retain_population([], [left, right, p, q], [], 3)
        self.assertEqual({x.graph_key for x in r.selected}, {'left', 'right', 'q'})
        single = retain_population([], [left, right, c('balanced', .6, .6)], [], 1)
        self.assertEqual(single.selected[0].graph_key, 'balanced')  # empty retained set

    def test_permutation_invariance_and_complete_front_before_truncation(self):
        pop = [c('a', .9, .9), c('b', .8, .3), c('c', .3, .8), c('d', .1, .1)]
        expected = retain_population(pop, [], [], 2)
        self.assertEqual({x.graph_key for x in expected.selected}, {'a', 'b'})
        for perm in itertools.permutations(pop):
            self.assertEqual(retain_population(perm, [], [], 2), expected)
        with self.assertRaises(ValueError):
            pareto_fronts([c('a', .1, .2), c('a', .2, .2)])


if __name__ == '__main__':
    unittest.main()
