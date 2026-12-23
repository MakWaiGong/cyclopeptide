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

from .attempt_ledger import AttemptLedger, LedgerError, StartResult, State
from .conformer_dedup import Conformer, Merge, deduplicate
from .selection import Candidate, SelectionResult, breeding_eligible, parent_pool, retain_population
from .unified_budget import UnifiedBudget, UnifiedError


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
class ScoreAuthorizations:
    """Caller-owned, preallocated IDs for score callback authorizations.

    IDs are indexed by proposal-attempt position, including skipped positions.
    They must be globally unique for this ledger, across runs and generations.
    Keep this object and the ledger accessible to recover an ID after an error.
    Optional ``on_cleanup_error(request_id, error)`` observes a failed finish
    while handling a score exception. It must be trusted and should avoid
    exposing identifiers or exception contents; observer errors are suppressed.
    It does not perform or imply reconciliation or cross-caller coordination.
    """
    ledger: AttemptLedger
    configuration: str
    request_ids: tuple[str, ...]
    on_cleanup_error: Callable[[str, BaseException], None] | None = None


def _validate_score_authorizations(config, required):
    if config is None:
        return
    if (not isinstance(config, ScoreAuthorizations)
            or not isinstance(config.ledger, AttemptLedger)
            or type(config.configuration) is not str or not config.configuration
            or type(config.request_ids) is not tuple
            or len(config.request_ids) < required
            or any(type(x) is not str or not x for x in config.request_ids)
            or len(set(config.request_ids)) != len(config.request_ids)
            or (config.on_cleanup_error is not None and not callable(config.on_cleanup_error))):
        raise ValueError("invalid score_authorizations or preallocated request IDs")


@dataclass(frozen=True)
class UnifiedScoreAuthorizations:
    """Opt-in cooperative attempt/resource accounting for score callbacks.

    Caller owns unique, globally exclusive request IDs and pre-call estimates;
    IDs are not bound here to a proposal. Estimates are exact dicts and are
    snapshotted before callbacks. The optional trusted measure(id) executes
    outside the budget lock immediately after score returns or raises; it must
    independently retain its observation before returning a complete exact dict
    of actual integer amounts or None. It is a caller assertion, not verified
    physical measurement. Missing, invalid or failing observation leaves costs
    unknown. Caller must not mutate estimates while they are being snapshotted,
    or an observation during its return and snapshot; the independently captured
    dimensions and multiple estimates are not a global atomic measurement. A
    concurrent structural mutation detected during capture fails closed.
    Caller-owned exact dicts intents, observation_errors and settlement_errors
    expose payloads and failures keyed by request ID on a best-effort basis;
    retain and protect them, and do not mutate them concurrently. The interval
    ends on callback return: later iteration, lazy score computation and framework
    work are excluded. Use eager, side-effect-free score results when accounting
    for a complete score operation. The adapter cannot enforce that requirement.

    Retain original outcome/actual independently for reconciliation. If a start
    or settle receipt is lost, lookup the ID; never replay score. Identical
    settlement payloads may be retried, never guessed. A returned score is not
    recoverable here if settlement succeeded but its receipt was lost. No process
    crash, arbitrary async interruption or cross-process coordination guarantee.
    Do not use this alongside ScoreAuthorizations: their locks cannot transact.
    """
    ledger: UnifiedBudget
    configuration: str
    request_ids: tuple[str, ...]
    estimates: tuple[dict, ...]
    measure: Callable[[str], dict] | None
    intents: dict
    observation_errors: dict
    settlement_errors: dict


class UnknownScoreCosts(UnifiedError):
    """Observation is missing, invalid, failed or contains unknown amounts."""


def _validate_amount_snapshot(items, dimensions, *, unknown):
    """Validate one captured item tuple before hashing or sorting any key."""
    if (any(type(k) is not str for k, _ in items)
            or any(not (unknown and value is None)
                   and (type(value) is not int or value < 0)
                   for _, value in items)):
        raise ValueError("invalid resource amounts")
    ordered = tuple(sorted(items, key=lambda item: item[0]))
    if tuple(key for key, _ in ordered) != dimensions:
        raise ValueError("resource amounts must exactly cover dimensions")
    return ordered


def _snapshot_amounts(value, dimensions, *, unknown):
    if type(value) is not dict:
        raise ValueError("resource amounts must be an exact dict")
    # Iterating exact-dict items does not hash/compare keys. A size change is
    # rejected by the iterator; value changes are outside the caller contract.
    return _validate_amount_snapshot(tuple(value.items()), dimensions, unknown=unknown)


def _prepare_unified_score(config, required):
    if config is None:
        return None
    if (type(config) is not UnifiedScoreAuthorizations
            or not isinstance(config.ledger, UnifiedBudget)
            or type(config.configuration) is not str or not config.configuration
            or config.configuration != config.configuration.strip()
            or type(config.request_ids) is not tuple
            or type(config.estimates) is not tuple
            or len(config.request_ids) < required or len(config.estimates) < required
            or len(config.request_ids) != len(config.estimates)
            or any(type(x) is not str or not x or x != x.strip() for x in config.request_ids)
            or len(set(config.request_ids)) != len(config.request_ids)
            or (config.measure is not None and not callable(config.measure))
            or type(config.intents) is not dict or type(config.observation_errors) is not dict
            or type(config.settlement_errors) is not dict
            or config.intents is config.observation_errors
            or config.intents is config.settlement_errors
            or config.observation_errors is config.settlement_errors):
        raise ValueError("invalid unified score authorization configuration")
    if any(request_id in config.intents for request_id in config.request_ids):
        raise ValueError("request IDs must not have existing settlement intents")
    dimensions = tuple(k for k, _ in config.ledger.snapshot().limits)
    estimates = []
    for estimate in config.estimates:
        estimates.append(_snapshot_amounts(estimate, dimensions, unknown=False))
    return dimensions, tuple(estimates)


def _unified_score(config, prepared, index, score, proposal):
    """Authorize once and settle from caller-observed costs, never estimates."""
    dimensions, estimates = prepared
    request_id = config.request_ids[index]
    ledger = config.ledger
    try:
        ledger.reserve(request_id, config.configuration, dict(estimates[index]))
        started = ledger.start(request_id)
    except CandidateFailure as original:
        raise _ScoreCleanupFailure(original) from None
    if started != 'NEW':
        raise UnifiedError("existing authorization is not permission to call score")
    try:
        result = score(proposal)
    except BaseException as original:
        # Snapshot the native chain before any caller-supplied observer runs.
        carrier = _ScoreCleanupFailure(original)
        outcome = 'failure' if isinstance(original, CandidateFailure) else 'unknown'
        try:
            known = _settle_unified(config, request_id, dimensions, outcome)
        except BaseException as secondary:
            # Keep a diagnostic when possible; do not replace the scorer error.
            try:
                _record_settlement_error(config, request_id, secondary)
            except BaseException:
                pass
            raise carrier from None
        if isinstance(original, CandidateFailure) and known:
            raise
        # Unknown cost or an unexpected scorer exception must stop the run.
        raise carrier from None
    try:
        known = _settle_unified(config, request_id, dimensions, 'success')
    except BaseException as original:
        carrier = _ScoreCleanupFailure(original)
        try:
            _record_settlement_error(config, request_id, original)
        except BaseException:
            pass
        raise carrier from None
    if not known:
        raise UnknownScoreCosts("score returned but its actual costs remain unknown")
    return result


def _record_settlement_error(config, request_id, error):
    """Best-effort diagnostic only; never controls authorization or recovery."""
    config.settlement_errors[request_id] = error


def _settle_unified(config, request_id, dimensions, outcome):
    unknown = {key: None for key in dimensions}
    try:
        if config.measure is None:
            raise UnknownScoreCosts("no measurement observer")
        observed = config.measure(request_id)
        actual = dict(_snapshot_amounts(observed, dimensions, unknown=True))
    except BaseException as error:
        config.observation_errors[request_id] = error
        actual = unknown
    payload = outcome, tuple((key, actual[key]) for key in dimensions)
    if request_id in config.intents:
        raise UnifiedError("settlement intent already exists")
    config.intents[request_id] = payload
    config.ledger.settle(request_id, outcome, actual)
    return all(value is not None for value in actual.values())


# Direct built-in descriptors bypass properties and attribute hooks installed by
# exception subclasses. Keep the original exception object and its native chain.
_EXCEPTION_CAUSE = BaseException.__dict__["__cause__"]
_EXCEPTION_CONTEXT = BaseException.__dict__["__context__"]
_EXCEPTION_SUPPRESS_CONTEXT = BaseException.__dict__["__suppress_context__"]
_EXCEPTION_TRACEBACK = BaseException.__dict__["__traceback__"]


class _ScoreCleanupFailure(BaseException):
    def __init__(self, original):
        self.original = original
        self.cause = _EXCEPTION_CAUSE.__get__(original)
        self.context = _EXCEPTION_CONTEXT.__get__(original)
        self.suppress_context = _EXCEPTION_SUPPRESS_CONTEXT.__get__(original)
        self.traceback = _EXCEPTION_TRACEBACK.__get__(original)


def _authorized_score(config, request_id, score, proposal):
    """Dispatch only on NEW; leave ambiguous ledger operations for caller recovery."""
    if config is None:
        return score(proposal)
    ledger = config.ledger
    try:
        ledger.reserve(request_id, config.configuration)
        started = ledger.start(request_id)
    except CandidateFailure as original:
        # Infrastructure errors must never be treated as candidate failures.
        raise _ScoreCleanupFailure(original) from None
    if started is not StartResult.NEW:
        raise LedgerError("existing authorization is not permission to call score")
    try:
        result = score(proposal)
    except BaseException as original:
        carrier = _ScoreCleanupFailure(original)
        outcome = State.FAILURE if isinstance(original, CandidateFailure) else State.UNKNOWN
        try:
            ledger.finish(request_id, outcome)
        except BaseException as cleanup_error:
            if config.on_cleanup_error is not None:
                try:
                    config.on_cleanup_error(request_id, cleanup_error)
                except BaseException:
                    pass
            # Prevent CandidateFailure from being swallowed by orchestration
            # when its bookkeeping itself failed; unwrap at the outer boundary.
            raise carrier from None
        raise
    try:
        ledger.finish(request_id, State.SUCCESS)
    except CandidateFailure as original:
        raise _ScoreCleanupFailure(original) from None
    return result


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
class ConformerDedupConfig:
    """Opt-in round-end deduplication using caller-certified structural metadata.

    ``metadata`` receives each original scored Individual and returns a Conformer
    with the same key. Its old/locked flags are ignored: provenance is derived
    from the generation inputs. The callback must be pure and must faithfully
    describe the structure covered by the Individual's identity and score.
    Graph chemistry, numbered atoms, stereochemical certification, units, common
    target frame and consistency with identity bytes are trusted, not verified.
    """
    metadata: Callable[[Individual], Conformer]
    threshold: float
    max_nodes: int
    max_attempts: int


@dataclass(frozen=True)
class GenerationResult:
    """One generation's result, including optional pre-selection merges.

    Each merge's retained key is its representative at deduplication time. That
    representative can itself be excluded by the subsequent Pareto selection;
    a merge therefore does not guarantee that its retained key is in population.
    """
    locked: tuple[Individual, ...]
    parents: tuple[Individual, ...]
    parent_shortage: int
    offspring: tuple[Individual, ...]
    population: tuple[Individual, ...]
    shortage: int
    attempts: tuple[Attempt, ...]
    score_calls: int
    stop_reason: str
    merges: tuple[Merge, ...] = ()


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


def _validate_conformer_dedup(config, target):
    """Validate opt-in configuration; target=None checks only its callback.

    The two-phase form preserves generation's existing validation order. A
    caller with a validated population target should pass that target to check
    the conformer primitive's static limits as well.
    """
    if config is None:
        return
    if not isinstance(config, ConformerDedupConfig) or not callable(config.metadata):
        raise ValueError("conformer_dedup must have a callable metadata callback")
    if target is not None:
        deduplicate([], config.threshold, target=target, max_nodes=config.max_nodes,
                    max_attempts=config.max_attempts)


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
    conformer_dedup: ConformerDedupConfig | None = None,
    score_authorizations: ScoreAuthorizations | None = None,
    unified_score_authorizations: UnifiedScoreAuthorizations | None = None,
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

    If enabled, deduplication runs only after the ordinary identity checks and
    independent scoring, over all scored old and new individuals. Locked, then
    old representatives take precedence; Pareto selection runs on survivors.
    Scores and identity bytes are never transferred between nearby keys. This
    uses the conformer primitive's fixed-frame and certification assumptions.
    Metadata is trusted and must have no side effects. Failures, including late
    metadata, locked-conflict or enumeration failures, do not roll back earlier
    score calls. Static deduplication limits are validated before proposals.
    Optional ``score_authorizations`` counts issued permissions to invoke
    ``score``, not physical calls, resources, or operations inside the callback.
    An authorization can be consumed even if the callback is never invoked: for
    example, start may publish AUTHORIZED and lose its NEW return. Allocate at
    least max_attempts distinct IDs before calling, indexed by 1-based attempt
    minus one; duplicate proposals and proposal failures leave their IDs unused.
    Direct generation requests authorization before invoking its score callback,
    even if the callback implements its own cache. Retain IDs across errors. A callback
    raising CandidateFailure is recorded FAILURE; other exceptions are reported
    UNKNOWN when possible. SUCCESS means only that the callback returned; it
    does not mean its result was evaluated, unpacked or validated. For example,
    a returned generator may fail later. Ledger publication/cleanup errors can
    leave either state: query the
    retained ID, do not rerun an AUTHORIZED or completed request, and cancel
    only a confirmed RESERVED request. UNKNOWN requires caller-confirmed
    reconciliation. No automatic coordination is provided for uncertain outcomes;
    callers sharing the ledger must externally block new work until uncertainty
    is recorded and resolved. Normal synchronous exceptions only: no guarantee
    for arbitrary asynchronous interruption, process loss or exactly-once effects.
    ``unified_score_authorizations`` is a separate, mutually exclusive opt-in
    for one shared attempt/resource ledger. See UnifiedScoreAuthorizations for
    caller-owned IDs, observation, recovery, and lazy-result limits. Unknown
    costs stop this run and remain blocked until independently reconciled.
    """
    for value, name in ((population_target, "population_target"),
                        (parent_target, "parent_target"),
                        (max_attempts, "max_attempts"),
                        (max_completed_scores, "max_completed_scores")):
        _integer(value, name)
    if score_authorizations is not None and unified_score_authorizations is not None:
        raise ValueError("score authorization options are mutually exclusive")
    _validate_score_authorizations(score_authorizations, max_attempts)
    unified_prepared = _prepare_unified_score(unified_score_authorizations, max_attempts)
    if not callable(propose) or not callable(score):
        raise ValueError("propose and score must be callable")
    _validate_conformer_dedup(conformer_dedup, None)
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
    # Check static arguments before callbacks; the actual graph and locked
    # conflict checks necessarily happen after metadata and scoring.
    _validate_conformer_dedup(conformer_dedup, population_target)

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
            request_id = (score_authorizations.request_ids[number - 1]
                          if score_authorizations is not None else None)
            if unified_score_authorizations is None:
                scores = _authorized_score(score_authorizations, request_id, score, proposal)
            else:
                scores = _unified_score(unified_score_authorizations, unified_prepared,
                                        number - 1, score, proposal)
        except _ScoreCleanupFailure as interrupted:
            # Raising from inside this handler changes the original exception's
            # context and suppress flag. Restore its saved chain while unwinding.
            try:
                raise BaseException.with_traceback(interrupted.original,
                    interrupted.traceback)
            finally:
                _EXCEPTION_CAUSE.__set__(interrupted.original, interrupted.cause)
                _EXCEPTION_CONTEXT.__set__(interrupted.original, interrupted.context)
                _EXCEPTION_SUPPRESS_CONTEXT.__set__(interrupted.original,
                                                    interrupted.suppress_context)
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

    # Validate the complete scored population before any approximate filtering.
    all_individuals = _index([*pop.values(), *offspring])
    retained = retain_population(pop_candidates, (i.candidate for i in offspring),
                                 lock_candidates, population_target)
    merges = ()
    if conformer_dedup is not None:
        conformers = []
        for key, item in all_individuals.items():
            metadata = conformer_dedup.metadata(item)
            if not isinstance(metadata, Conformer) or metadata.key != key:
                raise ValueError(f"conformer metadata must match individual {key!r}")
            conformers.append(Conformer(*key, metadata.graph, metadata.coordinates,
                                        old=key in pop, locked=key in locks))
        dedup = deduplicate(conformers, conformer_dedup.threshold,
                            target=population_target, max_nodes=conformer_dedup.max_nodes,
                            max_attempts=conformer_dedup.max_attempts)
        surviving = {item.key for item in dedup.retained}
        retained = retain_population(
            (item.candidate for key, item in pop.items() if key in surviving),
            (item.candidate for item in offspring if item.key in surviving),
            lock_candidates, population_target,
        )
        merges = dedup.merges
    return GenerationResult(
        locked=lock_originals, parents=parents, parent_shortage=pool.shortage,
        offspring=tuple(offspring),
        population=tuple(all_individuals[c.key] for c in retained.selected),
        shortage=retained.shortage, attempts=tuple(attempts), score_calls=score_calls,
        stop_reason=("completed_score_limit" if completed_scores >= max_completed_scores
                     else "attempt_limit"),
        merges=merges,
    )
