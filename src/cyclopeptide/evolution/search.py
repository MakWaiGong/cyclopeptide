"""Multi-generation orchestration with an explicit cross-generation score cache.

All chemistry, proposal, scoring, and parent tournaments are caller-supplied.
Identity keys and bytes must cover the whole immutable candidate *and* scoring
context. Cached numbers are not evidence of molecular validity or binding.
"""
from dataclasses import dataclass
from typing import Callable

from .generation import (CachedFailure, CachedScore, CandidateFailure, Individual, Proposal,
                         _validate_conformer_dedup, run_generation)


@dataclass(frozen=True)
class GenerationPlan:
    """Caller-selected locked originals and explicit selection tournaments."""
    locked: tuple
    tournaments: tuple


@dataclass(frozen=True)
class SearchResult:
    population: tuple
    generations: tuple
    score_calls: int
    score_cache_hits: int
    score_failures: int


def _positive_int(value, name, *, zero=False):
    if type(value) is not int or value < (0 if zero else 1):
        raise ValueError(f'{name} must be a valid integer')


def run_search(population, *, generations, population_target, parent_target,
               max_attempts, max_completed_scores, plan: Callable,
               propose: Callable, score: Callable, allow_locked_breeding=True,
               conformer_dedup=None):
    """Run bounded generations without recomputing an identical scored identity.

    `plan(g, population)` returns GenerationPlan with locked Individuals and
    explicit tournaments of selection.Candidate records. `propose(g, parents,
    attempt)` returns a Proposal; `score(proposal)` returns two scores. All
    callbacks own their reproducibility and scientific validity.

    The cache starts from incoming population scores. It records successful and
    expected failed evaluations even if a child is later eliminated. Different
    identity bytes for the same key are rejected. A repeated expected scoring
    failure raises CandidateFailure without calling the scorer again. The output
    reports actual `score` calls, not cache hits. Each GenerationResult also
    reports physical score calls; cache hits do not consume its new-score budget.
    Initial duplicate individuals are collapsed before the first plan. Scope is
    one run_search call only.

    ``conformer_dedup`` is an optional generation.ConformerDedupConfig passed
    unchanged to every generation. Its metadata callback and any external state
    it reads must be trusted, side-effect-free, and stable across the entire
    search, consistent with each immutable identity and scoring context. Nearby
    conformers never share cache entries: only exact keys and identity bytes
    determine a cache hit. Static configuration checks run before any plan,
    proposal, score, or metadata callback. Each generation also validates its
    configuration. Late failures do not roll back earlier callbacks or scoring.
    """
    for value, name, zero in ((generations, 'generations', False),
                              (population_target, 'population_target', True),
                              (parent_target, 'parent_target', True),
                              (max_attempts, 'max_attempts', True),
                              (max_completed_scores, 'max_completed_scores', True)):
        _positive_int(value, name, zero=zero)
    if any(not callable(f) for f in (plan, propose, score)):
        raise ValueError('plan, propose and score must be callable')
    if type(allow_locked_breeding) is not bool:
        raise ValueError('allow_locked_breeding must be bool')
    _validate_conformer_dedup(conformer_dedup, population_target)
    try:
        population = tuple(population)
    except TypeError:
        raise ValueError('population must be iterable') from None
    # key -> (identity, scores or None for a prior candidate-specific failure)
    cache = {}
    for item in population:
        if not isinstance(item, Individual):
            raise ValueError('population must contain Individual records')
        scores = (item.candidate.interface, item.candidate.geometry)
        if item.key in cache and cache[item.key] != (item.identity, scores):
            raise ValueError(f'conflicting initial individual {item.key!r}')
        cache[item.key] = (item.identity, scores)
    unique_population = {}
    for item in population:
        unique_population.setdefault(item.key, item)
    population = tuple(unique_population.values())
    calls = hits = failures = 0
    history = []

    def cached_score(proposal):
        nonlocal calls, hits, failures
        if proposal.key in cache:
            identity, previous = cache[proposal.key]
            if identity != proposal.identity:
                raise ValueError(f'conflicting identity for individual {proposal.key!r}')
            hits += 1
            if previous is None:
                raise CachedFailure('previous scoring failure; not retried')
            return CachedScore(previous)
        calls += 1
        try:
            result = score(proposal)
        except CandidateFailure as exc:
            cache[proposal.key] = (proposal.identity, None)
            failures += 1
            # A user-supplied scorer may itself raise the public cache-marker
            # subclass. Convert physical failures so the generation accounting
            # cannot mistake a real invocation for an internal cache replay.
            raise CandidateFailure(str(exc)) from exc
        # Candidate performs strict score validation; cache only validated data.
        from .selection import Candidate
        try:
            interface, geometry = result
        except (TypeError, ValueError):
            raise ValueError('score must return exactly two values') from None
        validated = Candidate(proposal.graph_key, proposal.conformation_key, interface, geometry)
        values = (validated.interface, validated.geometry)
        cache[proposal.key] = (proposal.identity, values)
        return values

    for generation in range(generations):
        spec = plan(generation, population)
        if not isinstance(spec, GenerationPlan):
            raise ValueError('plan must return GenerationPlan')
        result = run_generation(population, spec.locked, spec.tournaments,
                                population_target=population_target,
                                parent_target=parent_target,
                                max_attempts=max_attempts,
                                max_completed_scores=max_completed_scores,
                                propose=lambda parents, attempt: propose(generation, parents, attempt),
                                score=cached_score,
                                allow_locked_breeding=allow_locked_breeding,
                                conformer_dedup=conformer_dedup)
        history.append(result)
        population = result.population
    return SearchResult(population, tuple(history), calls, hits, failures)
