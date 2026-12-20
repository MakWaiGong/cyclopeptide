from dataclasses import FrozenInstanceError
from fractions import Fraction
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cyclopeptide.evolution.generation import (
    CandidateFailure, Individual, Proposal, run_generation,
)
from cyclopeptide.evolution.selection import Candidate


def individual(name, a=.5, b=.5, identity=None, conformer='x'):
    return Individual(Candidate(name, conformer, a, b),
                      name.encode() if identity is None else identity)


def proposal(name, identity=None, conformer='x'):
    return Proposal(name, conformer, name.encode() if identity is None else identity)


def run(pop=(), locks=(), tournaments=(), **kwargs):
    options = dict(population_target=3, parent_target=2, max_attempts=10,
                   max_completed_scores=2,
                   propose=lambda parents, n: proposal(str(n)),
                   score=lambda p: (.8, .8))
    options.update(kwargs)
    return run_generation(pop, locks, tournaments, **options)


class GenerationTests(unittest.TestCase):
    def test_full_generation_locks_parent_pool_and_independent_children(self):
        lock = individual('lock', .1, .1)
        a = individual('a', .9, .2)
        b = individual('b', .2, .9)
        inputs = [lock, a, b]
        calls = []
        def propose(parents, number):
            self.assertEqual(parents, (a, b))
            return proposal('forward' if number == 1 else 'reverse')
        def score(p):
            calls.append(p.key)
            return (.95, .95)
        result = run(inputs, [lock], [([a.candidate, b.candidate], 1),
                                     ([a.candidate, b.candidate], 0)],
                     propose=propose, score=score)
        self.assertEqual(result.parent_shortage, 0)
        self.assertEqual(result.locked, (lock,))
        self.assertIs(result.locked[0], lock)
        self.assertIs(result.population[0], lock)
        with self.assertRaises(FrozenInstanceError):
            lock.identity = b'changed'
        with self.assertRaises(FrozenInstanceError):
            lock.candidate.interface = 1
        self.assertEqual(result.population, (lock, *result.offspring))
        self.assertEqual(len(result.offspring), 2)
        self.assertEqual(calls, [('forward', 'x'), ('reverse', 'x')])
        self.assertEqual((result.score_calls, result.shortage, result.stop_reason),
                         (2, 0, 'completed_score_limit'))
        self.assertEqual(inputs, [lock, a, b])

    def test_duplicates_failures_and_attempt_limit(self):
        old = individual('old')
        def make(parents, n):
            if n == 1:
                raise CandidateFailure('invalid graph')
            return [None, None, proposal('old'), proposal('bad'), proposal('bad'),
                    proposal('good'), proposal('good')][n]
        scores = []
        def score(p):
            scores.append(p.key)
            if p.graph_key == 'bad':
                raise CandidateFailure('flow endpoint failed')
            return (.8, .7)
        result = run([old], (), (), population_target=5, parent_target=1,
                     max_attempts=6, max_completed_scores=2, propose=make, score=score)
        self.assertEqual([a.status for a in result.attempts],
                         ['proposal_failed', 'duplicate', 'score_failed', 'duplicate',
                          'scored', 'duplicate'])
        self.assertEqual(result.attempts[0].detail, 'invalid graph')
        self.assertEqual(result.attempts[2].detail, 'flow endpoint failed')
        self.assertEqual(scores, [('bad', 'x'), ('good', 'x')])
        self.assertEqual(result.score_calls, 2)
        self.assertEqual((result.shortage, result.parent_shortage, result.stop_reason),
                         (3, 1, 'attempt_limit'))
        self.assertEqual(set(i.key for i in result.population), {old.key, ('good', 'x')})

    def test_zero_limits_and_shortage(self):
        def forbidden(*args):
            self.fail('callbacks must not run')
        for attempts, scores, reason in [(0, 3, 'attempt_limit'),
                                         (5, 0, 'completed_score_limit')]:
            with self.subTest(attempts=attempts, scores=scores):
                result = run(population_target=2, max_attempts=attempts,
                             max_completed_scores=scores, propose=forbidden, score=forbidden)
                self.assertEqual((result.shortage, result.attempts, result.score_calls,
                                  result.stop_reason), (2, (), 0, reason))

    def test_distinct_conformations_and_old_duplicate(self):
        old = individual('same', conformer='old')
        def propose(parents, n):
            return proposal('same', b'same', 'old' if n == 1 else 'new')
        result = run([old], population_target=2, parent_target=0, max_attempts=2,
                     max_completed_scores=2, propose=propose)
        self.assertEqual([a.status for a in result.attempts], ['duplicate', 'scored'])
        self.assertEqual(result.score_calls, 1)
        self.assertEqual({i.key for i in result.population}, {('same', 'old'), ('same', 'new')})

    def test_identity_conflicts_do_not_get_silently_deduplicated(self):
        old = individual('old', identity=b'original')
        with self.assertRaisesRegex(ValueError, 'conflicting cached'):
            run([old, individual('old', identity=b'different')])
        with self.assertRaisesRegex(ValueError, 'conflicting cached'):
            run([old, individual('old', .7, identity=b'original')])
        with self.assertRaisesRegex(ValueError, 'must match'):
            run([old], [individual('old', identity=b'wrong')])
        with self.assertRaisesRegex(ValueError, 'conflicting identity'):
            run([old], propose=lambda parents, n: proposal('old', b'changed'))
        def failed(p):
            raise CandidateFailure('failed')
        with self.assertRaisesRegex(ValueError, 'conflicting identity'):
            run(propose=lambda parents, n: proposal('new', bytes([n])), score=failed)
        # Likewise after a successful score, not just for old or failed records.
        with self.assertRaisesRegex(ValueError, 'conflicting identity'):
            run(propose=lambda parents, n: proposal('new', bytes([n])))

    def test_expected_failure_only_and_invalid_callback_results_propagate(self):
        def raises(exc):
            def callback(*args):
                raise exc
            return callback
        for field in ('propose', 'score'):
            for exc in (RuntimeError('program error'), KeyboardInterrupt()):
                with self.subTest(field=field, exc=exc), self.assertRaises(type(exc)):
                    run(**{field: raises(exc)})
        with self.assertRaises(TypeError):
            run(propose=lambda *args: None)
        for value in [(math.nan, .5), (1.1, .5), (.5, True)]:
            with self.assertRaises(ValueError):
                run(score=lambda p: value)
        with self.assertRaises(TypeError):
            run(score=lambda p: None)

    def test_fraction_score_failure_stops_generation_after_one_call(self):
        invalid = (('below', Fraction(-1, 2**1075)),
                   ('above', Fraction(2**54 + 1, 2**54)))
        for axis in ('interface', 'geometry'):
            for label, value in invalid:
                with self.subTest(axis=axis, boundary=label):
                    axes = {'interface': .5, 'geometry': .5}
                    axes[axis] = value
                    propose = Mock(side_effect=lambda parents, n: proposal(f'child-{n}'))
                    score = Mock(return_value=(axes['interface'], axes['geometry']))
                    with self.assertRaises(ValueError) as raised:
                        run(parent_target=0, max_attempts=2, max_completed_scores=2,
                            propose=propose, score=score)
                    self.assertEqual(str(raised.exception),
                                     f'{axis} must be a finite real number in [0, 1]')
                    propose.assert_called_once_with((), 1)
                    score.assert_called_once_with(proposal('child-1'))

    def test_fraction_tournament_weight_rejected_before_callbacks(self):
        parent = individual('parent')
        for label, weight in (('below', Fraction(-1, 2**1075)),
                              ('above', Fraction(2**54 + 1, 2**54))):
            with self.subTest(boundary=label):
                propose, score = Mock(), Mock()
                with self.assertRaises(ValueError) as raised:
                    run([parent], tournaments=[([parent.candidate], weight)],
                        propose=propose, score=score)
                self.assertEqual(str(raised.exception),
                                 'weight must be a finite real number in [0, 1]')
                propose.assert_not_called()
                score.assert_not_called()

    def test_tournaments_validation_breeding_policy_and_immutable_identity(self):
        lock, other = individual('lock', .9, .9), individual('other', .4, .4)
        result = run([lock, other], [lock], [([other.candidate], .5)],
                     allow_locked_breeding=False, max_attempts=0)
        self.assertEqual(result.parents, (other,))
        self.assertEqual(result.parent_shortage, 1)
        with self.assertRaises(ValueError):
            run([lock], [lock], [([lock.candidate], .5)],
                allow_locked_breeding=False, max_attempts=0)
        with self.assertRaises(ValueError):
            run([lock], [lock], population_target=0)
        with self.assertRaises(ValueError):
            run(max_attempts=True)
        with self.assertRaises(ValueError):
            Proposal('g', 'c', bytearray(b'mutable'))
        with self.assertRaises(ValueError):
            Individual(lock.candidate, bytearray(b'mutable'))


if __name__ == '__main__':
    unittest.main()
