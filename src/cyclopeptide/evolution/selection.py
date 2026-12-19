"""Deterministic selection over externally evaluated, paired objective scores.

This module neither generates structures nor measures scores. Keys are supplied
by the caller; their scientific equivalence/canonicalization is not inferred.
All tie breaks are explicit and stable for the same keys and input data.
"""
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Iterable


def _unit(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number in [0, 1]")
    try:
        value = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f"{name} must be a finite real number in [0, 1]") from None
    if not isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a finite real number in [0, 1]")
    return value


@dataclass(frozen=True)
class Candidate:
    """An already-evaluated individual identified by graph and conformation keys.

    Keys are nonempty strings in a caller-chosen stable namespace. No claim is
    made that different keys imply distinct molecular structures in reality.
    """
    graph_key: str
    conformation_key: str
    interface: float
    geometry: float

    def __post_init__(self):
        for name in ("graph_key", "conformation_key"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        object.__setattr__(self, "interface", _unit(self.interface, "interface"))
        object.__setattr__(self, "geometry", _unit(self.geometry, "geometry"))

    @property
    def key(self):
        return self.graph_key, self.conformation_key


def _unique(items: Iterable[Candidate]):
    """Deduplicate exact keys; contradictory cached scores are an error."""
    result = {}
    for item in items:
        if not isinstance(item, Candidate):
            raise ValueError("all individuals must be Candidate instances")
        if item.key in result and result[item.key] != item:
            raise ValueError(f"conflicting scores for individual {item.key!r}")
        result.setdefault(item.key, item)
    return result


def dominates(a: Candidate, b: Candidate):
    if not isinstance(a, Candidate) or not isinstance(b, Candidate):
        raise ValueError("dominance requires two Candidate instances")
    return (a.interface >= b.interface and a.geometry >= b.geometry and
            (a.interface > b.interface or a.geometry > b.geometry))


def pareto_fronts(candidates: Iterable[Candidate]):
    """Return successive non-dominated layers, sorted by key within each."""
    remaining = _unique(candidates)
    fronts = []
    while remaining:
        front = tuple(c for c in remaining.values()
                      if not any(dominates(other, c) for other in remaining.values()))
        front = tuple(sorted(front, key=lambda c: c.key))
        fronts.append(front)
        for candidate in front:
            del remaining[candidate.key]
    return tuple(fronts)


def _balanced_key(c):
    # Shortest maximum gap, then higher total, then stable caller keys.
    return (-min(c.interface, c.geometry), -(c.interface + c.geometry), c.key)


def tournament(candidates: Iterable[Candidate], weight):
    """One caller-specified tournament; no random group or weight is sampled.

    First remove locally dominated candidates, then minimize the weighted
    maximum gap to (1, 1). At endpoint weights the other objective breaks ties;
    other ties use the balanced rule followed by the supplied keys.
    """
    w = _unit(weight, "weight")
    fronts = pareto_fronts(candidates)
    if not fronts:
        raise ValueError("tournament must contain at least one individual")
    def rank(c):
        gap = max(w * (1-c.interface), (1-w) * (1-c.geometry))
        endpoint_other = -c.geometry if w == 1 else -c.interface if w == 0 else 0
        return (gap, endpoint_other, *_balanced_key(c))
    return min(fronts[0], key=rank)


def breeding_eligible(population, locked, *, allow_locked=True):
    """Return eligible originals; locked members may breed only if enabled."""
    if not isinstance(allow_locked, bool):
        raise ValueError("allow_locked must be a bool")
    pop = _unique(population)
    locks = _unique(locked)
    _validate_locks(pop, locks)
    return tuple(pop[k] for k in sorted(pop) if allow_locked or k not in locks)


def _validate_locks(pop, locks):
    for key, item in locks.items():
        if key not in pop or pop[key] != item:
            raise ValueError(f"locked individual {key!r} must match the population")


def parent_pool(tournaments, *, eligible, target):
    """Deduplicate winners from explicit (group, weight) pairs.

    Each group must contain only eligible individuals with matching cached
    scores. The caller controls group creation, operation budget and pairing.
    All supplied tournaments are validated, even once the pool is full; only
    the first `target` distinct winners enter the pool. Shortfall is explicit.
    """
    if isinstance(target, bool) or not isinstance(target, int) or target < 0:
        raise ValueError("target must be a nonnegative integer")
    eligible = _unique(eligible)
    winners = {}
    for group, weight in tournaments:
        group = _unique(group)
        for key, item in group.items():
            if key not in eligible or eligible[key] != item:
                raise ValueError(f"tournament member {key!r} is not eligible")
        winner = tournament(group.values(), weight)
        if len(winners) < target:
            winners.setdefault(winner.key, eligible[winner.key])
    return SelectionResult(tuple(winners.values()), target, target - len(winners))


@dataclass(frozen=True)
class SelectionResult:
    selected: tuple[Candidate, ...]
    requested: int
    shortage: int


def _last_front(front, count, selected):
    """Protect endpoints first; remaining slots prefer unseen graph keys.

    When no records have yet been retained and only one slot exists, use the
    balanced rule. With one slot and existing records, protect the better-balanced
    endpoint. When distances tie, the balanced rule and keys settle the result.
    Distances are in score space, not molecular/structural space.
    """
    available = {c.key: c for c in front}
    if count == 1 and not selected:
        return [min(front, key=_balanced_key)]
    chosen = []
    iface = min(front, key=lambda c: (-c.interface, -c.geometry, c.key))
    geom = min(front, key=lambda c: (-c.geometry, -c.interface, c.key))
    endpoints = sorted({c.key: c for c in (iface, geom)}.values(), key=_balanced_key)
    for c in endpoints[:count]:
        chosen.append(c)
        del available[c.key]
    while len(chosen) < count:
        retained = selected + chosen
        seen = {c.graph_key for c in retained}
        novel = [c for c in available.values() if c.graph_key not in seen]
        options = novel or list(available.values())
        def rank(c):
            if not retained:
                return (0, *_balanced_key(c))
            distance = min(max(abs(c.interface - s.interface), abs(c.geometry - s.geometry))
                           for s in retained)
            return (-distance, *_balanced_key(c))
        c = min(options, key=rank)
        chosen.append(c)
        del available[c.key]
    return chosen


def retain_population(population, offspring, locked, target):
    """Keep locked originals plus Pareto-ranked parents and offspring.

    Duplicate keys never fill multiple slots; inconsistent scores raise rather
    than silently choosing a result. Returns a shortage instead of padding.
    """
    if isinstance(target, bool) or not isinstance(target, int) or target < 0:
        raise ValueError("target must be a nonnegative integer")
    population = _unique(population)
    locks = _unique(locked)
    children = _unique(offspring)
    _validate_locks(population, locks)
    if len(locks) > target:
        raise ValueError("locked individuals exceed target")
    merged = _unique([*population.values(), *children.values(), *locks.values()])
    selected = [locks[k] for k in sorted(locks)]
    candidates = [c for k, c in merged.items() if k not in locks]
    slots = target - len(selected)
    for front in pareto_fronts(candidates):
        if slots == 0:
            break
        if len(front) <= slots:
            selected.extend(front)
            slots -= len(front)
        else:
            selected.extend(_last_front(front, slots, selected))
            slots = 0
            break
    return SelectionResult(tuple(selected), target, slots)
