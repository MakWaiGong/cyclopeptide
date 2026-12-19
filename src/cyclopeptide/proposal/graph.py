"""Masked graph-proposal mathematics, not a model or a chemistry rulebook.

The caller owns candidate enumeration, legality, transitions, conditioning,
and *complete* graph validation. All graph states are immutable UnitGraphs.
Actions are distinct hashable values; their ordering is part of the contract
and controls reproducible sampling. The stop action does not transition.
The callbacks must be deterministic and side-effect free for a fixed input.
This scalar implementation is not an autodifferentiable training network.
"""

from dataclasses import dataclass
from enum import Enum
from math import exp, fsum, isfinite, log1p
from numbers import Real
from random import Random
from typing import Any, Callable, Hashable, Sequence, Tuple

from cyclopeptide.chemistry.subgraph import UnitGraph


@dataclass(frozen=True)
class ProposalCallbacks:
    """Callbacks take (graph, protein, region), except as specified below.

    candidates returns an ordered sequence of unique hashable actions. legal
    takes (graph, action, protein, region) and returns bool. transition takes
    (graph, action) and returns UnitGraph. logits takes (graph, legal_actions,
    protein, region) and returns one finite real per action, in that order.
    validate_complete takes graph and returns bool; it must implement the
    caller's complete graph validity policy, including chemistry as needed.
    """
    candidates: Callable
    legal: Callable
    transition: Callable
    logits: Callable
    validate_complete: Callable
    stop_action: Hashable

    def __post_init__(self):
        for name in ("candidates", "legal", "transition", "logits", "validate_complete"):
            if not callable(getattr(self, name)):
                raise ValueError(f"{name} must be callable")
        _hashable(self.stop_action)


class ProposalStatus(str, Enum):
    SUCCESS = "success"
    NO_LEGAL_ACTIONS = "no_legal_actions"
    INVALID_COMPLETE_GRAPH = "invalid_complete_graph"
    MAX_STEPS = "max_steps"


@dataclass(frozen=True)
class ProposalResult:
    status: ProposalStatus
    graph: UnitGraph
    actions: Tuple[Hashable, ...]
    complete_graph_valid: bool


def _hashable(value: Any) -> None:
    try:
        hash(value)
    except TypeError:
        raise ValueError("actions must be hashable") from None


def _graph(graph: Any) -> UnitGraph:
    if not isinstance(graph, UnitGraph):
        raise ValueError("graph state must be a UnitGraph")
    return graph


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must return bool")
    return value


def _complete(callbacks: ProposalCallbacks, graph: UnitGraph) -> bool:
    return _boolean(callbacks.validate_complete(graph), "validate_complete")


def _sequence(value: Any, name: str) -> tuple:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence")
    return tuple(value)


def legal_actions(graph: UnitGraph, protein: Any, region: Any,
                  callbacks: ProposalCallbacks) -> Tuple[Hashable, ...]:
    """Return candidates passing the explicit legality and stop-validity masks."""
    _graph(graph)
    if not isinstance(callbacks, ProposalCallbacks):
        raise ValueError("callbacks must be ProposalCallbacks")
    candidates = _sequence(callbacks.candidates(graph, protein, region), "candidates")
    seen = set()
    result = []
    for action in candidates:
        _hashable(action)
        if action in seen:
            raise ValueError("candidate actions must be unique")
        seen.add(action)
        allowed = _boolean(callbacks.legal(graph, action, protein, region), "legal")
        if allowed and action == callbacks.stop_action:
            allowed = _complete(callbacks, graph)
        if allowed:
            result.append(action)
    return tuple(result)


def _logits(graph, actions, protein, region, callbacks):
    values = _sequence(callbacks.logits(graph, actions, protein, region), "logits")
    if len(values) != len(actions):
        raise ValueError("logits must match the number of legal actions")
    converted = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("logits must be finite real numbers")
        try:
            value = float(value)
        except (ValueError, OverflowError):
            raise ValueError("logits must be finite real numbers") from None
        if not isfinite(value):
            raise ValueError("logits must be finite real numbers")
        converted.append(value)
    return tuple(converted)


def _weights(logits):
    maximum = max(logits)
    return tuple(exp(value - maximum) for value in logits)


def masked_distribution(graph: UnitGraph, protein: Any, region: Any,
                        callbacks: ProposalCallbacks):
    """Return (legal actions, normalized probabilities); illegal actions absent.

    If there are no legal actions, return two empty tuples without calling the
    logit callback. Probabilities may underflow to zero for extreme differences.
    """
    actions = legal_actions(graph, protein, region, callbacks)
    if not actions:
        return (), ()
    weights = _weights(_logits(graph, actions, protein, region, callbacks))
    total = fsum(weights)
    return actions, tuple(weight / total for weight in weights)


def propose_graph(initial: UnitGraph, protein: Any, region: Any,
                  callbacks: ProposalCallbacks, rng: Random, max_steps: int) -> ProposalResult:
    """Sample at most max_steps actions, including stop, with no rejection sampling.

    Every exit calls validate_complete. A valid graph without an explicitly
    sampled stop is still a failure; its validity is returned for diagnostics.
    """
    graph = _graph(initial)
    if not isinstance(callbacks, ProposalCallbacks):
        raise ValueError("callbacks must be ProposalCallbacks")
    if not isinstance(rng, Random):
        raise ValueError("rng must be an explicit random.Random instance")
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    history = []
    for _ in range(max_steps):
        actions, probabilities = masked_distribution(graph, protein, region, callbacks)
        if not actions:
            valid = _complete(callbacks, graph)
            return ProposalResult(ProposalStatus.NO_LEGAL_ACTIONS, graph, tuple(history), valid)
        draw = rng.random()
        if isinstance(draw, bool) or not isinstance(draw, Real) or not 0 <= draw < 1:
            raise ValueError("rng.random() must return a real number in [0, 1)")
        cumulative = 0.0
        missing = object()
        chosen = missing
        for action, probability in zip(actions, probabilities):
            cumulative += probability
            if draw < cumulative:
                chosen = action
                break
        if chosen is missing:  # roundoff: choose the last strictly positive weight
            chosen = next(action for action, probability in zip(reversed(actions), reversed(probabilities))
                          if probability > 0)
        history.append(chosen)
        if chosen == callbacks.stop_action:
            valid = _complete(callbacks, graph)
            status = ProposalStatus.SUCCESS if valid else ProposalStatus.INVALID_COMPLETE_GRAPH
            return ProposalResult(status, graph, tuple(history), valid)
        graph = _graph(callbacks.transition(graph, chosen))
    valid = _complete(callbacks, graph)
    return ProposalResult(ProposalStatus.MAX_STEPS, graph, tuple(history), valid)


def supervised_cross_entropy(initial: UnitGraph, target_actions: Sequence[Hashable],
                             protein: Any, region: Any, callbacks: ProposalCallbacks) -> float:
    """Sum -log q(target | state, protein, region) along one assembly order.

    The order must end with a legal stop and contain no earlier stop. Invalid
    targets are rejected rather than assigned a finite loss. This returns a
    Python float, not an autodifferentiable tensor or a trained model.
    """
    graph = _graph(initial)
    if not isinstance(callbacks, ProposalCallbacks):
        raise ValueError("callbacks must be ProposalCallbacks")
    targets = _sequence(target_actions, "target_actions")
    if not targets:
        raise ValueError("target_actions must include a final stop")
    losses = []
    for index, target in enumerate(targets):
        _hashable(target)
        if (target == callbacks.stop_action) != (index == len(targets) - 1):
            raise ValueError("target_actions must end with exactly one stop")
        actions = legal_actions(graph, protein, region, callbacks)
        if target not in actions:
            raise ValueError("target action is not legal")
        logits = _logits(graph, actions, protein, region, callbacks)
        maximum = max(logits)
        max_index = logits.index(maximum)
        # log1p retains tiny contributions when one logit dominates.
        rest = fsum(exp(value - maximum) for i, value in enumerate(logits) if i != max_index)
        loss = (maximum - logits[actions.index(target)]) + log1p(rest)
        if not isfinite(loss):
            raise ValueError("cross entropy exceeds finite floating-point range")
        losses.append(loss)
        if target != callbacks.stop_action:
            graph = _graph(callbacks.transition(graph, target))
        elif not _complete(callbacks, graph):
            raise ValueError("complete graph validation rejected the target")
    try:
        result = fsum(losses)
    except OverflowError:
        raise ValueError("cross entropy exceeds finite floating-point range") from None
    if not isfinite(result):
        raise ValueError("cross entropy exceeds finite floating-point range")
    return result
