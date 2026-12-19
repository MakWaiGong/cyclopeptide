"""One bounded generation over caller-provided proposals and scores.

This is component orchestration, not a chemical validator, flow model, or
biological evaluator. A proposal callback must do any desired generation and
hard validation before returning a completed candidate for endpoint scoring.

A (graph_key, conformation_key) pair is a caller-defined cache identity. The
immutable ``identity`` bytes must be a stable, lossless representation of the
candidate's graph and target-frame conformation under that identity, including
any information affecting the score. Use the same scoring context and identity
scheme for the whole run and its incoming cache. Same-key different bytes or
cached scores are errors; neither structural equivalence nor score-context
compatibility can be inferred here. The callback must not mutate external data
on which those bytes or already-cached scores depend.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

from .selection import Candidate, SelectionResult, breeding_eligible, parent_pool, retain_population


class CandidateFailure(Exception):
    """An expected failure of this one proposal or its endpoint evaluation.

    Callbacks should raise this only for candidate-specific failures. Other
    exceptions, malformed returns, identity conflicts and invalid scores propagate.
    """


class CachedFailure(CandidateFailure):
    """A previous candidate-specific failure served without a new score call."""


@dataclass(frozen=True)
class CachedScore:
    """A validated prior score served without a new completed evaluation."""
    scores: tuple[float, float]


@dataclass(frozen=True)
class Proposal:
    """A completed, unscored candidate and its immutable identity payload."""
    graph_key: str
    conformation_key: str
    identity: bytes

    def __post_init__(self):
        for name in ("graph_key", "conformation_key"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        if not isinstance(self.identity, bytes):
            raise ValueError("identity must be immutable bytes")

    @property
    def key(self):
        return self.graph_key, self.conformation_key


@dataclass(frozen=True)
class Individual:
    """An externally scored candidate with the identity covered by that score."""
    candidate: Candidate
    identity: bytes

    def __post_init__(self):
        if not isinstance(self.candidate, Candidate):
            raise ValueError("candidate must be a selection.Candidate")
        if not isinstance(self.identity, bytes):
            raise ValueError("identity must be immutable bytes")

    @property
    def key(self):
        return self.candidate.key


@dataclass(frozen=True)
class Attempt:
    """One proposal attempt: scored, duplicate, proposal_failed, or score_failed."""
    number: int
    status: str
    key: tuple[str, str] | None = None
    detail: str = ""


@dataclass(frozen=True)
class GenerationResult:
    locked: tuple[Individual, ...]
    parents: tuple[Individual, ...]
    parent_shortage: int
    offspring: tuple[Individual, ...]
    population: tuple[Individual, ...]
    shortage: int
    attempts: tuple[Attempt, ...]
    score_calls: int
    stop_reason: str


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _index(items: Iterable[Individual]):
    result = {}
    for item in items:
        if not isinstance(item, Individual):
            raise ValueError("population and locks must contain Individual instances")
        old = result.get(item.key)
        if old is not None and old != item:
            raise ValueError(f"conflicting cached individual {item.key!r}")
        result.setdefault(item.key, item)
    return result


def run_generation(
    population: Iterable[Individual],
    locked: Iterable[Individual],
    tournaments,
    *,
    population_target: int,
    parent_target: int,
    max_attempts: int,
    max_completed_scores: int,
    propose: Callable[[tuple[Individual, ...], int], Proposal],
    score: Callable[[Proposal], tuple[float, float]],
    allow_locked_breeding: bool = True,
) -> GenerationResult:
    """Run one generation with explicit tournaments and per-candidate callbacks.

    ``tournaments`` is an iterable of (group, weight), where group contains
    selection.Candidate records from the eligible input population. ``propose``
    receives the immutable selected parent pool and a 1-based attempt number;
    it independently chooses mutation, directed crossover, resampling, etc.
    ``score`` receives a completed Proposal and returns the two endpoint scores.
    No internal random choices or scientific models are supplied.

    Each attempt produces at most one proposal. A new identity is passed to the
    scorer at most once, including on CandidateFailure; subsequent occurrences
    are recorded as duplicates, not retried. Score failures count in score_calls
    but not the completed-score limit; cached results wrapped as CachedScore are
    eligible offspring but do not consume the new-score budget. CachedFailure
    also consumes no score call. All attempts, including failures, cache hits
    and duplicates, count against max_attempts. The loop stops at either limit.
    Locks are original input records, not copied or re-evaluated. A short parent
    pool does not itself prevent the caller from proposing a single-parent or
    independent candidate. Empty/short output is reported without padding.
    """
    for value, name in ((population_target, "population_target"),
                        (parent_target, "parent_target"),
                        (max_attempts, "max_attempts"),
                        (max_completed_scores, "max_completed_scores")):
        _integer(value, name)
    if not callable(propose) or not callable(score):
        raise ValueError("propose and score must be callable")
    pop = _index(population)
    locks = _index(locked)
    for key, item in locks.items():
        if key not in pop or pop[key] != item:
            raise ValueError(f"locked individual {key!r} must match the population")
    # Validate locks, target and all explicit tournaments before invoking callbacks.
    lock_candidates = tuple(pop[key].candidate for key in locks)
    pop_candidates = tuple(item.candidate for item in pop.values())
    retain_population(pop_candidates, (), lock_candidates, population_target)
    eligible = breeding_eligible(pop_candidates, lock_candidates,
                                 allow_locked=allow_locked_breeding)
    pool: SelectionResult = parent_pool(tournaments, eligible=eligible, target=parent_target)
    parents = tuple(pop[c.key] for c in pool.selected)
    lock_originals = tuple(pop[c.key] for c in sorted(lock_candidates, key=lambda c: c.key))

    # Includes failed evaluations: an evaluated identity is never evaluated twice.
    seen = {key: item.identity for key, item in pop.items()}
    offspring = []
    attempts = []
    score_calls = 0
    completed_scores = 0
    while len(attempts) < max_attempts and completed_scores < max_completed_scores:
        number = len(attempts) + 1
        try:
            proposal = propose(parents, number)
        except CandidateFailure as exc:
            attempts.append(Attempt(number, "proposal_failed", detail=str(exc)))
            continue
        if not isinstance(proposal, Proposal):
            raise TypeError("propose must return a Proposal")
        if proposal.key in seen:
            if seen[proposal.key] != proposal.identity:
                raise ValueError(f"conflicting identity for individual {proposal.key!r}")
            attempts.append(Attempt(number, "duplicate", proposal.key))
            continue
        seen[proposal.key] = proposal.identity
        score_calls += 1
        try:
            scores = score(proposal)
        except CachedFailure as exc:
            score_calls -= 1
            attempts.append(Attempt(number, "cached_failure", proposal.key, str(exc)))
            continue
        except CandidateFailure as exc:
            attempts.append(Attempt(number, "score_failed", proposal.key, str(exc)))
            continue
        cached = isinstance(scores, CachedScore)
        if cached:
            score_calls -= 1
            scores = scores.scores
        interface, geometry = scores
        child = Individual(Candidate(proposal.graph_key, proposal.conformation_key,
                                     interface, geometry), proposal.identity)
        offspring.append(child)
        if not cached:
            completed_scores += 1
        attempts.append(Attempt(number, "cached" if cached else "scored", proposal.key))

    retained = retain_population(pop_candidates, (i.candidate for i in offspring),
                                 lock_candidates, population_target)
    all_individuals = dict(pop)
    all_individuals.update((item.key, item) for item in offspring)
    return GenerationResult(
        locked=lock_originals, parents=parents, parent_shortage=pool.shortage,
        offspring=tuple(offspring),
        population=tuple(all_individuals[c.key] for c in retained.selected),
        shortage=retained.shortage, attempts=tuple(attempts), score_calls=score_calls,
        stop_reason=("completed_score_limit" if completed_scores >= max_completed_scores
                     else "attempt_limit"),
    )
