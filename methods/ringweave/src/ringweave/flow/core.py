"""Numerical primitives for fixed-graph conditional flow matching.

Time is a dimensionless generation parameter, not physical time. These
functions supply no trained model, graph proposer, placement optimiser, or
claim of molecular validity. Coordinates are nonempty N x 3 sequences.
"""

from copy import deepcopy
from dataclasses import dataclass
from math import fsum, isfinite
from numbers import Real
from typing import Any, Callable, Mapping, Sequence, Tuple

Coordinates = Tuple[Tuple[float, float, float], ...]
VelocityField = Callable[[Coordinates, float, "FlowCondition"], Sequence[Sequence[float]]]


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        result = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f"{name} must be a finite real number") from None
    if not isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _coordinates(value: Sequence[Sequence[float]], name: str) -> Coordinates:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a nonempty N x 3 sequence")
    try:
        rows = tuple(value)
    except TypeError:
        raise ValueError(f"{name} must be a nonempty N x 3 sequence") from None
    if not rows:
        raise ValueError(f"{name} must be a nonempty N x 3 sequence")
    result = []
    for row in rows:
        if isinstance(row, (str, bytes)):
            raise ValueError(f"{name} must be a nonempty N x 3 sequence")
        try:
            row = tuple(row)
        except TypeError:
            raise ValueError(f"{name} must be a nonempty N x 3 sequence") from None
        if len(row) != 3:
            raise ValueError(f"{name} must be a nonempty N x 3 sequence")
        result.append(tuple(_number(x, name) for x in row))
    return tuple(result)


def _paired(first: Sequence[Sequence[float]], second: Sequence[Sequence[float]]) -> Tuple[Coordinates, Coordinates]:
    x = _coordinates(first, "first coordinates")
    y = _coordinates(second, "second coordinates")
    if len(x) != len(y):
        raise ValueError("coordinate arrays must have the same number of atoms")
    return x, y


def _time(t: float) -> float:
    t = _number(t, "t")
    if not 0.0 <= t <= 1.0:
        raise ValueError("t must be in [0, 1]")
    return t


def _combine(x: Coordinates, y: Coordinates, a: float, b: float) -> Coordinates:
    try:
        rows = tuple(tuple(a * v + b * w for v, w in zip(row_x, row_y))
                     for row_x, row_y in zip(x, y))
    except OverflowError:
        raise ValueError("non-finite numerical result") from None
    return _coordinates(rows, "numerical result")


def linear_path(start: Sequence[Sequence[float]], target: Sequence[Sequence[float]], t: float) -> Coordinates:
    """Return Y_t = (1-t) start + t target for fixed atom ordering."""
    x, y = _paired(start, target)
    t = _time(t)
    return _combine(x, y, 1.0 - t, t)


def target_velocity(start: Sequence[Sequence[float]], target: Sequence[Sequence[float]]) -> Coordinates:
    """Constant displacement target X* - Z of the linear training path."""
    x, y = _paired(start, target)
    return _combine(y, x, 1.0, -1.0)


def flow_matching_loss(predicted: Sequence[Sequence[float]], start: Sequence[Sequence[float]], target: Sequence[Sequence[float]]) -> float:
    """Frobenius squared error, normalized by 3 times the atom count."""
    expected = target_velocity(start, target)
    pred, expected = _paired(predicted, expected)
    differences = tuple(a - b for row, ref in zip(pred, expected)
                        for a, b in zip(row, ref))
    if not all(isfinite(d) for d in differences):
        raise ValueError("non-finite numerical result")
    scale = max(abs(d) for d in differences)
    if scale == 0:
        return 0.0
    # Scale before squaring and before summation: the sum of squares can
    # overflow even when its mean is representable as a finite float.
    mean_scaled = fsum((d / scale) ** 2 for d in differences) / len(differences)
    loss = scale * (scale * mean_scaled)
    return _number(loss, "loss")


def mixed_flow_loss(global_losses: Sequence[float], repair_losses: Sequence[float], alpha: float) -> float:
    """Mix task means as (1-alpha)*mean(global) + alpha*mean(repair).

    Both groups must be supplied even at alpha's endpoints, preventing an
    accidentally pooled or silently absent task from changing the objective.
    """
    alpha = _number(alpha, "alpha")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    means = []
    for label, values in (("global losses", global_losses), ("repair losses", repair_losses)):
        try:
            values = tuple(_number(v, label) for v in values)
        except TypeError:
            raise ValueError(f"{label} must be a nonempty sequence") from None
        if not values or any(v < 0 for v in values):
            raise ValueError(f"{label} must contain nonnegative losses")
        try:
            means.append(fsum(v / len(values) for v in values))
        except OverflowError:
            raise ValueError("non-finite numerical result") from None
    return _number((1 - alpha) * means[0] + alpha * means[1], "mixed loss")


def global_initial(centres: Sequence[Sequence[float]], noise: Sequence[Sequence[float]], sigma: float = 1.0) -> Coordinates:
    """Construct a global start from supplied centres and noise samples.

    The caller supplies the distribution and target-interface-relative centres;
    this function does not claim to sample or infer either one.
    """
    centres, noise = _paired(centres, noise)
    sigma = _number(sigma, "sigma")
    if sigma < 0:
        raise ValueError("sigma must be nonnegative")
    return _combine(centres, noise, 1.0, sigma)


def repair_initial(parent: Sequence[Sequence[float]], atom_count: int, inherited: Mapping[int, int], placement: Mapping[int, Sequence[float]], noise: Mapping[int, Sequence[float]], sigma: float = 1.0) -> Coordinates:
    """Combine inherited A coordinates with placed-plus-noise new atoms.

    Keys are child atom indices; inherited values are parent atom indices.
    Placement and noise must each cover exactly the new-atom complement. The
    caller supplies placement and noise; these are starts, not frozen atoms.
    """
    parent = _coordinates(parent, "parent")
    if isinstance(atom_count, bool) or not isinstance(atom_count, int) or atom_count <= 0:
        raise ValueError("atom_count must be a positive integer")
    sigma = _number(sigma, "sigma")
    if sigma < 0:
        raise ValueError("sigma must be nonnegative")
    if not all(isinstance(m, Mapping) for m in (inherited, placement, noise)):
        raise ValueError("inherited, placement and noise must be mappings")
    for mapping in (inherited, placement, noise):
        if any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < atom_count for i in mapping):
            raise ValueError("child atom indices must be in range")
    new = set(range(atom_count)) - set(inherited)
    if set(placement) != new or set(noise) != new:
        raise ValueError("placement and noise must cover exactly the new atoms")
    if any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(parent) for i in inherited.values()):
        raise ValueError("parent atom indices must be in range")
    if len(set(inherited.values())) != len(inherited):
        raise ValueError("inherited parent atom indices must be unique")
    result = [None] * atom_count
    for child, source in inherited.items():
        result[child] = parent[source]
    for child in new:
        pos, eps = _paired((placement[child],), (noise[child],))
        result[child] = _combine(pos, eps, 1.0, sigma)[0]
    return _coordinates(result, "repair start")


@dataclass(frozen=True)
class FlowCondition:
    """Opaque graph and conditioning data (protein, interface, hints, etc.).

    Graphs must support deepcopy and meaningful value equality. A private copy
    is given to each velocity call; graph mutation by a callback is rejected.
    No chemistry or protein semantics are inferred here.
    """
    graph: Any
    data: Any = None


def integrate(start: Sequence[Sequence[float]], condition: FlowCondition, velocity: VelocityField, steps: int, method: str = "rk4") -> Coordinates:
    """Integrate all atom coordinates from generation t=0 to t=1.

    Euler and classical RK4 use a fresh copy of one fixed graph at each stage.
    The returned endpoint is not a validity or binding assertion.
    """
    x = _coordinates(start, "start")
    if not isinstance(condition, FlowCondition):
        raise ValueError("condition must be a FlowCondition")
    if not callable(velocity):
        raise ValueError("velocity must be callable")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    if method not in ("euler", "rk4"):
        raise ValueError("method must be 'euler' or 'rk4'")
    frozen = deepcopy(condition)
    # Some conditional fields carry an initial-state contract (e.g. retained
    # coordinates). Validate it once, not at later integration stages.
    start_validator = getattr(velocity, "validate_start", None)
    if start_validator is not None:
        if not callable(start_validator):
            raise ValueError("velocity validate_start must be callable")
        start_validator(x, deepcopy(frozen))

    def evaluate(state: Coordinates, t: float) -> Coordinates:
        local = deepcopy(frozen)
        result = velocity(state, _time(t), local)
        if local.graph != frozen.graph:
            raise ValueError("velocity field must not mutate the fixed graph")
        result = _coordinates(result, "velocity")
        if len(result) != len(x):
            raise ValueError("velocity must have the same atom count as start")
        return result

    h = 1.0 / steps
    for i in range(steps):
        t = i / steps
        k1 = evaluate(x, t)
        if method == "euler":
            x = _combine(x, k1, 1.0, h)
        else:
            k2 = evaluate(_combine(x, k1, 1.0, h / 2), t + h / 2)
            k3 = evaluate(_combine(x, k2, 1.0, h / 2), t + h / 2)
            k4 = evaluate(_combine(x, k3, 1.0, h), (i + 1) / steps)
            # Combine the weighted increments before adding to the state;
            # adding them separately can round each small increment away.
            try:
                x = _coordinates(tuple(
                    tuple(value + h * fsum((a / 6, b / 3, c / 3, d / 6))
                          for value, a, b, c, d in zip(row, r1, r2, r3, r4))
                    for row, r1, r2, r3, r4 in zip(x, k1, k2, k3, k4)
                ), "numerical result")
            except OverflowError:
                raise ValueError("non-finite numerical result") from None
    return x
