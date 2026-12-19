"""Synthetic integration tests; graph certification is not chemical evidence."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cyclopeptide.evolution.conformer_dedup import (
    Conformer, EnumerationBudgetExceeded, LabelledGraph,
)
from cyclopeptide.evolution.generation import (
    ConformerDedupConfig, Individual, Proposal, run_generation,
)
from cyclopeptide.evolution.selection import Candidate


G = LabelledGraph(("atom",), (), stereo_automorphisms_certified=True)


def individual(name, score=.2, identity=None):
    return Individual(Candidate("g", name, score, score),
                      name.encode() if identity is None else identity)


def config(positions, *, threshold=0.1, max_nodes=1, max_attempts=10):
    def metadata(item):
        # Deliberately misstate both flags to check they are not trusted.
        return Conformer(*item.key, G, ((positions[item.key], 0, 0),),
                         old=True, locked=True)
    return ConformerDedupConfig(metadata, threshold, max_nodes, max_attempts)


def run(pop=(), locks=(), *, dedup=None, score=None, propose=None,
        population_target=3, max_attempts=0, max_completed_scores=1):
    return run_generation(
        pop, locks, (), population_target=population_target, parent_target=0,
        max_attempts=max_attempts, max_completed_scores=max_completed_scores,
        propose=propose or (lambda parents, n: Proposal("g", "new", b"new")),
        score=score or (lambda p: (.9, .9)), conformer_dedup=dedup,
    )


class GenerationConformerTests(unittest.TestCase):
    def test_new_near_old_is_scored_then_old_retained_without_score_transfer(self):
        old = individual("old", .2)
        calls = []
        def score(proposal):
            calls.append(proposal.key)
            return (.9, .9)
        result = run([old], dedup=config({old.key: 0, ("g", "new"): .05}),
                     score=score, max_attempts=1, population_target=2)
        self.assertEqual(calls, [("g", "new")])
        self.assertEqual(result.score_calls, 1)
        self.assertEqual(result.offspring[0].candidate.interface, .9)
        self.assertEqual(result.offspring[0].identity, b"new")
        self.assertEqual(result.population, (old,))
        self.assertIs(result.population[0], old)
        self.assertEqual(result.population[0].candidate.interface, .2)
        self.assertEqual(result.shortage, 1)
        self.assertEqual((result.merges[0].removed, result.merges[0].retained),
                         (("g", "new"), old.key))

    def test_locked_precedes_old_even_with_misleading_metadata_flags(self):
        old, locked = individual("a"), individual("z")
        result = run([old, locked], [locked], population_target=2,
                     dedup=config({old.key: 0, locked.key: .05}))
        self.assertEqual(result.population, (locked,))
        self.assertIs(result.population[0], locked)
        self.assertEqual(result.merges[0].removed, old.key)
        self.assertEqual(result.shortage, 1)

    def test_merge_representative_may_not_survive_pareto_selection(self):
        a, b = individual("a", .2), individual("b", .8)
        result = run(
            [a, b], population_target=1, max_attempts=1,
            propose=lambda parents, n: Proposal("g", "z", b"z"),
            score=lambda p: (.9, .9),
            dedup=config({a.key: 0, b.key: 5, ("g", "z"): .05}),
        )
        self.assertEqual(result.population, (b,))
        self.assertIs(result.population[0], b)
        self.assertEqual(len(result.merges), 1)
        self.assertEqual((result.merges[0].removed, result.merges[0].retained),
                         (("g", "z"), a.key))
        self.assertNotIn(result.merges[0].retained, {i.key for i in result.population})

    def test_locked_conflict_reported_after_scoring(self):
        a, b = individual("a"), individual("b")
        calls = []
        def score(p):
            calls.append(p.key)
            return (.9, .9)
        with self.assertRaisesRegex(ValueError, "locked conformers conflict"):
            run([a, b], [a, b], population_target=3, max_attempts=1,
                score=score, dedup=config({a.key: 0, b.key: .05, ("g", "new"): 10}))
        self.assertEqual(calls, [("g", "new")])

    def test_initial_conflicts_and_target_fail_before_any_callback(self):
        old = individual("old")
        calls = []
        def propose(*args):
            calls.append("propose")
            return Proposal("g", "new", b"new")
        def metadata(item):
            calls.append("metadata")
            return Conformer(*item.key, G, ((0, 0, 0),))
        cfg = ConformerDedupConfig(metadata, 1, 1, 10)
        for conflicting in (individual("old", .8), individual("old", identity=b"other")):
            with self.assertRaisesRegex(ValueError, "conflicting cached"):
                run([old, conflicting], dedup=cfg, propose=propose, max_attempts=1)
        with self.assertRaisesRegex(ValueError, "locked individuals exceed target"):
            run([old], [old], population_target=0, dedup=cfg, propose=propose, max_attempts=1)
        self.assertEqual(calls, [])

    def test_identity_conflict_after_score_is_not_hidden_by_proximity(self):
        calls = []
        def propose(parents, n):
            return Proposal("g", "new", bytes([n]))
        def score(p):
            calls.append(p.key)
            return (.9, .9)
        with self.assertRaisesRegex(ValueError, "conflicting identity"):
            run(dedup=config({("g", "new"): 0}), propose=propose, score=score,
                max_attempts=2, max_completed_scores=2)
        self.assertEqual(calls, [("g", "new")])

    def test_missing_wrong_metadata_and_inconsistent_graph_fail(self):
        a, b = individual("a"), individual("b")
        with self.assertRaises(KeyError):
            run([a, b], dedup=config({a.key: 0}))
        wrong = Conformer("g", "wrong", G, ((0, 0, 0),))
        cfg = ConformerDedupConfig(lambda _: wrong, 1, 1, 10)
        with self.assertRaisesRegex(ValueError, "metadata must match"):
            run([a], dedup=cfg)
        cfg = ConformerDedupConfig(lambda _: None, 1, 1, 10)
        with self.assertRaisesRegex(ValueError, "metadata must match"):
            run([a], dedup=cfg)
        other = LabelledGraph(("different",), (), True)
        cfg = ConformerDedupConfig(
            lambda i: Conformer(*i.key, G if i == a else other, ((0, 0, 0),)),
            1, 1, 10,
        )
        with self.assertRaisesRegex(ValueError, "identical numbered graph"):
            run([a, b], dedup=cfg)

    def test_budget_is_fail_closed_after_scoring(self):
        calls = []
        def score(p):
            calls.append(p.key)
            return (.9, .9)
        large_graph = LabelledGraph(("a", "b"), (), True)
        cfg = ConformerDedupConfig(
            lambda i: Conformer(*i.key, large_graph, ((0, 0, 0), (1, 0, 0))),
            .1, 1, 10,
        )
        with self.assertRaises(EnumerationBudgetExceeded):
            run(dedup=cfg, score=score, max_attempts=1)
        self.assertEqual(calls, [("g", "new")])

    def test_invalid_static_config_rejected_before_callbacks(self):
        calls = []
        def propose(*args):
            calls.append("propose")
            return Proposal("g", "new", b"new")
        def score(*args):
            calls.append("score")
            return (.9, .9)
        def metadata(*args):
            calls.append("metadata")
            raise AssertionError("metadata must not run")
        for threshold, nodes, attempts in ((-1, 1, 10), (float("nan"), 1, 10),
                                            (0, 0, 10), (0, 33, 10),
                                            (0, 1, 0), (0, 1, 1000001)):
            with self.subTest(threshold=threshold, nodes=nodes, attempts=attempts):
                cfg = ConformerDedupConfig(metadata, threshold, nodes, attempts)
                with self.assertRaises(ValueError):
                    run(dedup=cfg, propose=propose, score=score, max_attempts=1)
        self.assertEqual(calls, [])

    def test_valid_config_with_empty_population(self):
        def metadata(_):
            self.fail("empty population has no metadata")
        result = run(dedup=ConformerDedupConfig(metadata, 0, 1, 10),
                     population_target=2)
        self.assertEqual(result.population, ())
        self.assertEqual(result.shortage, 2)
        self.assertEqual(result.merges, ())
        self.assertEqual(result.score_calls, 0)

    def test_disabled_and_survivor_pareto_order(self):
        a, b, c = individual("a", .2), individual("b", .5), individual("c", .9)
        baseline = run([a, b, c], population_target=2)
        explicit = run([a, b, c], population_target=2, dedup=None)
        self.assertEqual(baseline, explicit)
        self.assertEqual(baseline.merges, ())
        result = run([a, b, c], population_target=2,
                     dedup=config({a.key: 0, b.key: 5, c.key: 10}))
        self.assertEqual(result.population, baseline.population)
        self.assertEqual(result.shortage, 0)


if __name__ == "__main__":
    unittest.main()
