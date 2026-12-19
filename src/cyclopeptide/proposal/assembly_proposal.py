"""Experimental scalar sampling over explicit immutable assembly states.

This is independent of the older UnitGraph proposal API and is not a trained
model. A separate optional adapter can supply learned logits; it is not wired in
automatically. Candidate enumeration, chemistry, feature provenance and
equivalence are caller responsibilities. In particular, conditional policy
acceptance is not authentication of chemical validity.

All callbacks must be deterministic, pure and trusted; side effects, including
mutations by callbacks or Random subclasses, cannot be rolled back. The sampler
itself changes no input state and consumes only the supplied RNG. Candidate
order and max_steps are part of the sampling protocol; no candidate, including
STOP, is inserted implicitly. A step is one sampled action, including STOP.
"""

from dataclasses import dataclass
from enum import Enum
from math import exp, fsum, isfinite
from numbers import Real
from random import Random
from typing import Any, Callable, ClassVar, Optional, Sequence, Tuple, Union

from cyclopeptide.proposal.backbone_assembly import (
    AppendResidue,
    AssemblyActionError,
    AssemblyState,
    AssemblyStateError,
    AssemblyTerminalResult,
    CloseMacrocycle,
    apply_assembly_action,
    check_assembly_terminal,
)


@dataclass(frozen=True)
class StopAssembly:
    """Frozen, fieldless stop singleton; it leaves the assembly state unchanged."""

    _instance: ClassVar[Any] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance


STOP = StopAssembly()
AssemblyCandidate = Union[AppendResidue, CloseMacrocycle, StopAssembly]


@dataclass(frozen=True)
class AssemblyProposalCallbacks:
    """Pure callback protocol; every callback receives the complete state.

    * candidates(state, protein, region): deterministic ordered sequence of
      exact AppendResidue, CloseMacrocycle or STOP values, each hashable and
      unique. It must include STOP explicitly if stopping is desired.
    * equivalence_key(state, action, protein, region): hashable caller-declared
      identity for each candidate. Duplicate keys are rejected, not merged. A
      caller treating a particular closure rule as undirected must give its two
      endpoint orders the same key; directed rules may use different keys. This
      declaration is not verified and candidate completeness is not checked.
    * legal(state, action, protein, region): literal bool. Structural preflight
      precedes this callback for non-STOP actions; only AssemblyActionError is
      masked. For STOP the policy must also conditionally accept a closed state.
    * logits(state, legal_actions, protein, region): one finite real per legal
      candidate, in order. Illegal candidates never reach this callback.
    * edge_semantics(state, first_unit, first_port, second_unit, second_port,
      rule, role, protein, region): conditional edge declaration in the stored
      edge order. graph_semantics(state, protein, region) and
      backbone_direction(state, protein, region) receive the exact state.
      These three policy callbacks must return literal True for acceptance, as
      required by the underlying policy. The state retains graph, N-to-C order
      and roles; protein and region are passed through without interpretation.

    Callers must select appropriate directional/equivalence rules and prevent
    leakage in protein, region and other features. Callbacks are trusted and
    exceptions propagate; the module does not establish chemical validity.
    """

    candidates: Callable
    equivalence_key: Callable
    legal: Callable
    logits: Callable
    edge_semantics: Callable
    graph_semantics: Callable
    backbone_direction: Callable

    def __post_init__(self):
        for name in ("candidates", "equivalence_key", "legal", "logits",
                     "edge_semantics", "graph_semantics", "backbone_direction"):
            if not callable(getattr(self, name)):
                raise ValueError(f"{name} must be callable")


class AssemblyProposalStatus(str, Enum):
    SUCCESS = "success"
    NO_LEGAL_ACTIONS = "no_legal_actions"
    MAX_STEPS = "max_steps"
    STOP_REVALIDATION_FAILED = "stop_revalidation_failed"


@dataclass(frozen=True)
class AssemblyProposalStep:
    """One sampling decision: state before action and aligned distribution.

    ``actions`` and ``probabilities`` contain only legal actions, in caller
    order, including STOP only when it passed both masks. Probabilities may
    underflow to zero. ``selected`` is one of those actions; STOP is recorded as
    the final selected action and never mutates the state.
    """

    state: AssemblyState
    actions: Tuple[AssemblyCandidate, ...]
    probabilities: Tuple[float, ...]
    selected: AssemblyCandidate


@dataclass(frozen=True)
class AssemblyProposalResult:
    """Final state and sampled history, with the STOP recheck when performed.

    ``terminal_check`` is the fresh check after selecting STOP, including its
    exact state and policy; it is None on all other normal exits. Preselection
    checks are not retained. This is not a full audit log: original logits,
    random draws and equivalence keys are not saved and must be recorded by the
    caller if needed. Terminal acceptance remains a conditional declaration.
    """

    status: AssemblyProposalStatus
    state: AssemblyState
    actions: Tuple[AssemblyCandidate, ...]
    steps: Tuple[AssemblyProposalStep, ...]
    terminal_check: Optional[AssemblyTerminalResult]


def _validate_state(state: AssemblyState) -> None:
    if not isinstance(state, AssemblyState):
        raise AssemblyStateError("state must be an AssemblyState")
    # Revalidate the full sidecar even for an empty candidate list or budget.
    # This constructs a validation witness, not the state passed to callbacks.
    AssemblyState(state.graph, state.n_to_c_unit_ids, state.roles)


def _sequence(value: Any, name: str) -> tuple:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence")
    return tuple(value)


def _require_hashable(value: Any, name: str) -> None:
    try:
        hash(value)
    except TypeError:
        raise ValueError(f"{name} must be hashable") from None


def _terminal(state, protein, region, callbacks):
    """Run the policy against this exact state, not a cached decision."""
    return check_assembly_terminal(
        state,
        edge_semantics=lambda u1, p1, u2, p2, rule, role: callbacks.edge_semantics(
            state, u1, p1, u2, p2, rule, role, protein, region),
        graph_semantics=lambda graph, roles: callbacks.graph_semantics(
            state, protein, region),
        backbone_direction=lambda graph, order, roles: callbacks.backbone_direction(
            state, protein, region),
    )


def _closed(state):
    return any(role.role != "backbone" for role in state.roles)


def _legal_with_successors(state, protein, region, callbacks):
    _validate_state(state)
    candidates = _sequence(callbacks.candidates(state, protein, region), "candidates")
    seen_actions, seen_keys = set(), set()
    # Validate the complete candidate set before invoking legality or scoring.
    for action in candidates:
        if type(action) not in (AppendResidue, CloseMacrocycle, StopAssembly):
            raise ValueError("unsupported assembly candidate type")
        _require_hashable(action, "candidate")
        if action in seen_actions:
            raise ValueError("candidate actions must be unique")
        seen_actions.add(action)
        key = callbacks.equivalence_key(state, action, protein, region)
        _require_hashable(key, "equivalence key")
        if key in seen_keys:
            raise ValueError("candidate equivalence keys must be unique")
        seen_keys.add(key)

    actions, successors = [], []
    for action in candidates:
        if type(action) is StopAssembly:
            if not _closed(state):
                continue
            successor = state
        else:
            try:
                successor = apply_assembly_action(state, action)
            except AssemblyActionError:
                continue
        allowed = callbacks.legal(state, action, protein, region)
        if type(allowed) is not bool:
            raise ValueError("legal must return bool")
        if not allowed:
            continue
        if type(action) is StopAssembly and _terminal(state, protein, region, callbacks).policy.status != "accepted":
            continue
        actions.append(action)
        successors.append(successor)
    return tuple(actions), tuple(successors)


def _distribution(state, actions, protein, region, callbacks):
    if not actions:
        return ()
    values = _sequence(callbacks.logits(state, actions, protein, region), "logits")
    if len(values) != len(actions):
        raise ValueError("logits must match the number of legal actions")
    logits = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("logits must be finite real numbers")
        try:
            converted = float(value)
        except (ValueError, OverflowError):
            raise ValueError("logits must be finite real numbers") from None
        if not isfinite(converted):
            raise ValueError("logits must be finite real numbers")
        logits.append(converted)
    maximum = max(logits)
    weights = tuple(exp(value - maximum) for value in logits)
    total = fsum(weights)
    return tuple(weight / total for weight in weights)


def assembly_masked_distribution(state: AssemblyState, protein: Any, region: Any,
                                 callbacks: AssemblyProposalCallbacks):
    """Return legal candidates and aligned softmax probabilities, or ((), ()).

    Structural preflight creates immutable successor states but does not apply
    them to the caller's state. No random values are consumed. STOP admission is
    conditional and is not a reusable terminal acceptance token.
    """
    if not isinstance(callbacks, AssemblyProposalCallbacks):
        raise ValueError("callbacks must be AssemblyProposalCallbacks")
    actions, _ = _legal_with_successors(state, protein, region, callbacks)
    return actions, _distribution(state, actions, protein, region, callbacks)


def propose_assembly(initial: AssemblyState, protein: Any, region: Any,
                     callbacks: AssemblyProposalCallbacks, rng: Random,
                     max_steps: int) -> AssemblyProposalResult:
    """Sample up to max_steps actions, returning the exact state and history.

    STOP costs a step. Only a sampled STOP followed by a fresh terminal check on
    the same full state yields SUCCESS. An empty mask, budget exhaustion and a
    failed STOP recheck have distinct statuses. Callback exceptions propagate;
    no implicit completion check or hidden candidate is added on failure.
    """
    if not isinstance(callbacks, AssemblyProposalCallbacks):
        raise ValueError("callbacks must be AssemblyProposalCallbacks")
    if not isinstance(rng, Random):
        raise ValueError("rng must be an explicit random.Random instance")
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    _validate_state(initial)
    state = initial
    history, steps = [], []
    for _ in range(max_steps):
        actions, successors = _legal_with_successors(state, protein, region, callbacks)
        if not actions:
            return AssemblyProposalResult(AssemblyProposalStatus.NO_LEGAL_ACTIONS,
                                          state, tuple(history), tuple(steps), None)
        probabilities = _distribution(state, actions, protein, region, callbacks)
        draw = rng.random()
        if isinstance(draw, bool) or not isinstance(draw, Real) or not 0 <= draw < 1:
            raise ValueError("rng.random() must return a real number in [0, 1)")
        cumulative = 0.0
        index = None
        for i, probability in enumerate(probabilities):
            cumulative += probability
            if draw < cumulative:
                index = i
                break
        if index is None:  # Correct only for floating-point summation roundoff.
            index = next(i for i in range(len(probabilities) - 1, -1, -1)
                         if probabilities[i] > 0)
        chosen = actions[index]
        steps.append(AssemblyProposalStep(state, actions, probabilities, chosen))
        history.append(chosen)
        if type(chosen) is StopAssembly:
            terminal = _terminal(state, protein, region, callbacks)
            status = (AssemblyProposalStatus.SUCCESS if terminal.policy.status == "accepted"
                      else AssemblyProposalStatus.STOP_REVALIDATION_FAILED)
            return AssemblyProposalResult(status, state, tuple(history), tuple(steps), terminal)
        state = successors[index]
    return AssemblyProposalResult(AssemblyProposalStatus.MAX_STEPS,
                                  state, tuple(history), tuple(steps), None)
