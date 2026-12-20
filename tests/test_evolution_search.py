"""Synthetic tests of multi-generation cache, not molecular performance."""
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cyclopeptide.evolution.generation import CachedFailure, CandidateFailure, Individual, Proposal
from cyclopeptide.evolution.search import GenerationPlan, run_search
from cyclopeptide.evolution.selection import Candidate


class SearchTests(unittest.TestCase):
    def test_eliminated_candidate_is_not_re_evaluated(self):
        # Parent score dominates child, so the child is eliminated and later retried.
        parent = Individual(Candidate('p', 'x', .9, .9), b'p')
        observed = []
        result = run_search([parent], generations=3, population_target=1, parent_target=1,
            max_attempts=1, max_completed_scores=1,
            plan=lambda g, pop: GenerationPlan((parent,), (((parent.candidate,), .5),)),
            propose=lambda g, parents, attempt: Proposal('child', 'pose', b'child'),
            score=lambda p: (observed.append(p.key) or (.2, .2)))
        self.assertEqual(observed, [('child', 'pose')])
        self.assertEqual((result.score_calls, result.score_cache_hits, result.score_failures), (1, 2, 0))
        self.assertEqual(result.population, (parent,))
        self.assertEqual([g.score_calls for g in result.generations], [1, 0, 0])

    def test_scoring_failure_is_not_retried_and_is_audited(self):
        def score(p):
            raise CandidateFailure('failed')
        result = run_search([], generations=3, population_target=0, parent_target=0,
            max_attempts=1, max_completed_scores=1,
            plan=lambda g, pop: GenerationPlan((), ()),
            propose=lambda g, parents, attempt: Proposal('x', 'pose', b'x'), score=score)
        self.assertEqual((result.score_calls, result.score_cache_hits, result.score_failures), (1, 2, 1))
        self.assertEqual([x.attempts[0].status for x in result.generations],
                         ['score_failed', 'cached_failure', 'cached_failure'])

    def test_cache_hit_does_not_consume_new_score_budget(self):
        parent = Individual(Candidate('p', 'x', .9, .9), b'p')
        def proposal(g, parents, attempt):
            return Proposal('old' if g == 0 or attempt == 1 else 'new', 'x',
                            b'old' if g == 0 or attempt == 1 else b'new')
        result = run_search([parent, parent], generations=2, population_target=1, parent_target=0,
            max_attempts=2, max_completed_scores=1,
            plan=lambda g, pop: (self.assertEqual(len(pop), 1) or GenerationPlan((parent,), ())),
            propose=proposal, score=lambda p: (.2, .2))
        self.assertEqual(result.score_calls, 2)
        self.assertEqual([a.status for a in result.generations[1].attempts], ['cached', 'scored'])
        self.assertEqual(result.generations[1].score_calls, 1)

    def test_physical_scorer_cannot_masquerade_as_cache_replay(self):
        def score(p):
            raise CachedFailure('physical scorer error')
        result = run_search([], generations=2, population_target=0, parent_target=0,
            max_attempts=1, max_completed_scores=1,
            plan=lambda g, pop: GenerationPlan((), ()),
            propose=lambda g, parents, attempt: Proposal('x', 'pose', b'x'), score=score)
        self.assertEqual([r.score_calls for r in result.generations], [1, 0])
        self.assertEqual([r.attempts[0].status for r in result.generations],
                         ['score_failed', 'cached_failure'])

    def test_same_key_different_identity_or_score_is_an_error(self):
        parent = Individual(Candidate('p', 'pose', .9, .9), b'p')
        def propose(g, parents, attempt):
            return Proposal('child', 'pose', b'a' if g == 0 else b'b')
        with self.assertRaisesRegex(ValueError, 'conflicting identity'):
            run_search([parent], generations=2, population_target=1, parent_target=0,
                max_attempts=1, max_completed_scores=1,
                plan=lambda g, pop: GenerationPlan((parent,), ()), propose=propose,
                score=lambda p: (.1, .1))
        duplicate = Individual(Candidate('p', 'pose', .8, .9), b'p')
        with self.assertRaisesRegex(ValueError, 'conflicting initial'):
            run_search([parent, duplicate], generations=1, population_target=1, parent_target=0,
                max_attempts=0, max_completed_scores=0,
                plan=lambda g, pop: GenerationPlan((), ()), propose=propose, score=lambda p: (.1, .1))

    def test_invalid_score_or_callback_error_propagates(self):
        kwargs = dict(population=[], generations=1, population_target=0, parent_target=0,
                      max_attempts=1, max_completed_scores=1,
                      plan=lambda g, pop: GenerationPlan((), ()),
                      propose=lambda g, parents, attempt: Proposal('x', 'pose', b'x'))
        with self.assertRaises(ValueError):
            run_search(**kwargs, score=lambda p: (1.1, 0))
        def crash(p):
            raise RuntimeError('bug')
        with self.assertRaisesRegex(RuntimeError, 'bug'):
            run_search(**kwargs, score=crash)

    def test_fraction_score_failure_stops_before_next_plan(self):
        invalid = (('below', Fraction(-1, 2**1075)),
                   ('above', Fraction(2**54 + 1, 2**54)))
        for axis in ('interface', 'geometry'):
            for label, value in invalid:
                with self.subTest(axis=axis, boundary=label):
                    axes = {'interface': .5, 'geometry': .5}
                    axes[axis] = value
                    plan = Mock(return_value=GenerationPlan((), ()))
                    propose = Mock(return_value=Proposal('child', 'pose', b'child'))
                    score = Mock(return_value=(axes['interface'], axes['geometry']))
                    with self.assertRaises(ValueError) as raised:
                        run_search([], generations=2, population_target=1, parent_target=0,
                                   max_attempts=2, max_completed_scores=2,
                                   plan=plan, propose=propose, score=score)
                    self.assertEqual(str(raised.exception),
                                     f'{axis} must be a finite real number in [0, 1]')
                    plan.assert_called_once_with(0, ())
                    propose.assert_called_once_with(0, (), 1)
                    score.assert_called_once_with(Proposal('child', 'pose', b'child'))

    def test_fraction_tournament_weight_rejected_before_propose_and_score(self):
        parent = Individual(Candidate('p', 'pose', .5, .5), b'p')
        for label, weight in (('below', Fraction(-1, 2**1075)),
                              ('above', Fraction(2**54 + 1, 2**54))):
            with self.subTest(boundary=label):
                plan = Mock(return_value=GenerationPlan((), (((parent.candidate,), weight),)))
                propose, score = Mock(), Mock()
                with self.assertRaises(ValueError) as raised:
                    run_search([parent], generations=2, population_target=1, parent_target=1,
                               max_attempts=1, max_completed_scores=1,
                               plan=plan, propose=propose, score=score)
                self.assertEqual(str(raised.exception),
                                 'weight must be a finite real number in [0, 1]')
                plan.assert_called_once_with(0, (parent,))
                propose.assert_not_called()
                score.assert_not_called()


if __name__ == '__main__':
    unittest.main()
