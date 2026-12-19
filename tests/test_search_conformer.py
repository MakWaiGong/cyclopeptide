"""Synthetic search integration: approximate filtering is not cache identity."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cyclopeptide.evolution.conformer_dedup import Conformer, LabelledGraph
from cyclopeptide.evolution.generation import (
    CandidateFailure, ConformerDedupConfig, Individual, Proposal,
)
from cyclopeptide.evolution.search import GenerationPlan, run_search
from cyclopeptide.evolution.selection import Candidate


GRAPH = LabelledGraph(('atom',), (), stereo_automorphisms_certified=True)


def individual(name, value=.2):
    return Individual(Candidate('g', name, value, value), name.encode())


def config(positions, **kwargs):
    def metadata(item):
        # Flags are deliberately false; actual old/locked provenance comes from inputs.
        return Conformer(*item.key, GRAPH, ((positions[item.key], 0, 0),))
    return ConformerDedupConfig(metadata, kwargs.get('threshold', .1),
                                kwargs.get('max_nodes', 1), kwargs.get('max_attempts', 10))


def execute(population, plan, propose, score, **kwargs):
    args = dict(generations=2, population_target=3, parent_target=0,
                max_attempts=2, max_completed_scores=2)
    args.update(kwargs)
    return run_search(population, plan=plan, propose=propose, score=score, **args)


class SearchConformerTests(unittest.TestCase):
    def test_two_generations_precise_cache_and_locked_old_priority(self):
        old, locked = individual('a'), individual('z')
        positions = {old.key: 0, locked.key: .05, ('g', 'child'): .06, ('g', 'near'): .07}
        observed = []
        seen_plans = []
        cfg = config(positions)

        def plan(g, pop):
            seen_plans.append(pop)
            return GenerationPlan((locked,), ())

        def propose(g, parents, attempt):
            if g == 0 and attempt == 2:
                raise CandidateFailure('unused synthetic slot')
            name = 'child' if g == 0 or attempt == 1 else 'near'
            return Proposal('g', name, name.encode())

        def score(p):
            observed.append((p.key, p.identity))
            return (.9, .9)

        result = execute([old, locked], plan, propose, score, conformer_dedup=cfg)
        first, second = result.generations
        self.assertEqual(seen_plans, [(old, locked), (locked,)])
        self.assertEqual(observed, [(('g', 'child'), b'child'), (('g', 'near'), b'near')])
        self.assertEqual((result.score_calls, result.score_cache_hits, result.score_failures), (2, 1, 0))
        self.assertEqual([a.status for a in first.attempts], ['scored', 'proposal_failed'])
        self.assertEqual([a.status for a in second.attempts], ['cached', 'scored'])
        self.assertEqual([g.score_calls for g in result.generations], [1, 1])
        self.assertEqual(first.population, (locked,))
        self.assertIs(first.population[0], locked)
        self.assertEqual(second.population, (locked,))
        self.assertEqual([g.shortage for g in result.generations], [2, 2])
        self.assertEqual({(m.removed, m.retained) for m in first.merges},
                         {(old.key, locked.key), (('g', 'child'), locked.key)})
        self.assertEqual({(m.removed, m.retained) for m in second.merges},
                         {(('g', 'child'), locked.key), (('g', 'near'), locked.key)})
        self.assertEqual(second.offspring[0].identity, b'child')
        self.assertEqual(second.offspring[0].candidate.interface, .9)

    def test_unlocked_old_precedes_better_new(self):
        old = individual('old')
        result = execute([old], lambda g, pop: GenerationPlan((), ()),
                         lambda g, p, n: Proposal('g', 'child', b'child'),
                         lambda p: (.9, .9), max_attempts=1, max_completed_scores=1,
                         population_target=2,
                         conformer_dedup=config({old.key: 0, ('g', 'child'): .05}))
        self.assertEqual([g.population for g in result.generations], [(old,), (old,)])
        self.assertEqual([g.shortage for g in result.generations], [1, 1])
        self.assertEqual([g.attempts[0].status for g in result.generations], ['scored', 'cached'])

    def test_omitted_config_matches_explicit_none(self):
        old = individual('old')
        kwargs = dict(population=[old], plan=lambda g, pop: GenerationPlan((), ()),
                      propose=lambda g, p, n: Proposal('g', 'new', b'new'),
                      score=lambda p: (.9, .9), max_attempts=1, max_completed_scores=1,
                      population_target=2)
        default = execute(**kwargs)
        explicit = execute(**kwargs, conformer_dedup=None)
        self.assertEqual(default, explicit)
        self.assertEqual({i.key for i in default.population}, {old.key, ('g', 'new')})
        self.assertEqual([g.merges for g in default.generations], [(), ()])

    def test_identity_conflict_after_approximate_removal_is_rejected(self):
        old = individual('old')
        calls = []
        def propose(g, parents, attempt):
            return Proposal('g', 'child', b'first' if g == 0 else b'different')
        def score(p):
            calls.append(p.identity)
            return (.9, .9)
        with self.assertRaisesRegex(ValueError, 'conflicting identity'):
            execute([old], lambda g, pop: GenerationPlan((old,), ()), propose, score,
                    max_attempts=1, max_completed_scores=1,
                    conformer_dedup=config({old.key: 0, ('g', 'child'): .05}))
        self.assertEqual(calls, [b'first'])

    def test_invalid_config_does_not_invoke_proposal_or_score(self):
        calls = []
        def plan(g, pop):
            calls.append('plan')
            return GenerationPlan((), ())
        def propose(g, parents, attempt):
            calls.append('propose')
            return Proposal('g', 'child', b'child')
        def score(p):
            calls.append('score')
            return (.5, .5)
        def metadata(item):
            calls.append('metadata')
            return Conformer(*item.key, GRAPH, ((0, 0, 0),))
        for invalid in (object(), ConformerDedupConfig(None, .1, 1, 10),
                        ConformerDedupConfig(metadata, -1, 1, 10),
                        ConformerDedupConfig(metadata, float('nan'), 1, 10),
                        ConformerDedupConfig(metadata, .1, 0, 10),
                        ConformerDedupConfig(metadata, .1, 33, 10),
                        ConformerDedupConfig(metadata, .1, 1, 0),
                        ConformerDedupConfig(metadata, .1, 1, 1000001)):
            calls.clear()
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                execute([], plan, propose, score, conformer_dedup=invalid)
            # Shared static validation occurs before any search callbacks.
            self.assertEqual(calls, [])

    def test_locked_conflict_and_late_metadata_failure_do_not_roll_back_score(self):
        a, b = individual('a'), individual('b')
        calls = []
        def score(p):
            calls.append(p.key)
            return (.9, .9)
        def propose(g, parents, attempt):
            return Proposal('g', 'child', b'child')
        with self.assertRaisesRegex(ValueError, 'locked conformers conflict'):
            execute([a, b], lambda g, pop: GenerationPlan((a, b), ()), propose, score,
                    max_attempts=1, max_completed_scores=1,
                    conformer_dedup=config({a.key: 0, b.key: .05, ('g', 'child'): 10}))
        self.assertEqual(calls, [('g', 'child')])
        calls.clear()
        def bad_metadata(item):
            raise RuntimeError('metadata failure')
        with self.assertRaisesRegex(RuntimeError, 'metadata failure'):
            execute([a], lambda g, pop: GenerationPlan((a,), ()), propose, score,
                    max_attempts=1, max_completed_scores=1,
                    conformer_dedup=ConformerDedupConfig(bad_metadata, .1, 1, 10))
        self.assertEqual(calls, [('g', 'child')])

    def test_second_generation_metadata_failure_preserves_prior_side_effects(self):
        old = individual('old')
        calls = []
        state = {'generation': 0}
        def plan(g, pop):
            state['generation'] = g
            return GenerationPlan((old,), ())
        def score(p):
            calls.append(p.key)
            return (.9, .9)
        def metadata(item):
            if state['generation'] == 1:
                raise RuntimeError('late metadata failure')
            return Conformer(*item.key, GRAPH, ((0, 0, 0),))
        def propose(g, parents, attempt):
            return Proposal('g', str(g), str(g).encode())
        # Deliberately unstable metadata tests failure propagation, not a valid
        # scientific use: caller state must in practice remain stable.
        with self.assertRaisesRegex(RuntimeError, 'late metadata failure'):
            execute([old], plan, propose, score, max_attempts=1, max_completed_scores=1,
                    conformer_dedup=ConformerDedupConfig(metadata, .1, 1, 10))
        self.assertEqual(calls, [('g', '0'), ('g', '1')])

    def test_score_failure_is_cached_when_dedup_enabled(self):
        old = individual('old')
        calls = []
        def score(p):
            calls.append(p.key)
            raise CandidateFailure('synthetic failure')
        result = execute([old], lambda g, pop: GenerationPlan((old,), ()),
                         lambda g, p, n: Proposal('g', 'child', b'child'), score,
                         max_attempts=1, max_completed_scores=1,
                         conformer_dedup=config({old.key: 0}))
        self.assertEqual(calls, [('g', 'child')])
        self.assertEqual([g.attempts[0].status for g in result.generations],
                         ['score_failed', 'cached_failure'])
        self.assertEqual((result.score_calls, result.score_cache_hits, result.score_failures), (1, 1, 1))


if __name__ == '__main__':
    unittest.main()
