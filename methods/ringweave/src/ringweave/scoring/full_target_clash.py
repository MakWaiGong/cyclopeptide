"""All-supplied-target versus candidate atom-pair distance diagnostic.

This is independent of scoring and model execution. It considers every coordinate
row in the supplied TypedTarget, never its interface selection, against every
candidate row. There are no inter-molecular exclusions or inferred atoms.

Units, frame, row identities, radii and their alignment are caller declarations.
Equality of metadata does not authenticate the structure's completeness, pose,
radius provenance, or inference-time availability. No unit or frame conversion
is performed. An empty clash list is not independent physical validation, a
chemical or physical assessment, a formal qualification, or certification that
the real target is complete.
"""

from collections.abc import Mapping, Set
from dataclasses import dataclass
from math import dist, isfinite
from numbers import Real

from ..flow.typed_target import TypedTarget


@dataclass(frozen=True, slots=True)
class RowRadius:
    """A caller-declared radius bound to an explicit, ordered row identity."""

    row_id: str
    radius: object


@dataclass(frozen=True, slots=True)
class ClashPair:
    target_row: int
    candidate_row: int
    distance: float
    threshold: float


@dataclass(frozen=True, slots=True)
class CandidateMinimum:
    candidate_row: int
    target_row: int
    distance: float


@dataclass(frozen=True, slots=True)
class FullTargetClashDiagnostic:
    """Pair results and exact numerical inputs, not a source authentication.

    Coordinates are the finite floating-point snapshots actually used in the
    calculation; they bind this report to those rows, not to an external pose.
    """

    target_coordinates: tuple[tuple[float, float, float], ...]
    candidate_coordinates: tuple[tuple[float, float, float], ...]
    clashes: tuple[ClashPair, ...]
    candidate_minima: tuple[CandidateMinimum, ...]
    comparison_count: int
    target_row_ids: tuple[str, ...]
    candidate_row_ids: tuple[str, ...]
    target_radii: tuple[float, ...]
    candidate_radii: tuple[float, ...]
    tolerance: float
    comparison: str
    coordinate_unit: str
    coordinate_frame: str


def _ordered(value, name):
    if isinstance(value, (str, bytes, Mapping, Set)):
        raise ValueError(f"{name} must be an ordered iterable")
    try:
        return tuple(value)
    except TypeError:
        raise ValueError(f"{name} must be an ordered iterable") from None


def _text(value, name):
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")
    return value


def _row_ids(value, size, name):
    ids = _ordered(value, name)
    if len(ids) != size:
        raise ValueError(f"{name} must have exactly one identity per row")
    for row_id in ids:
        _text(row_id, name)
    if len(set(ids)) != size:
        raise ValueError(f"{name} must be unique")
    return ids


def _finite_real(value, name, *, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f"{name} must be a finite real") from None
    if not isfinite(number) or (nonnegative and number < 0):
        raise ValueError(f"{name} must be a finite{' nonnegative' if nonnegative else ''} real")
    return number


def _coordinates(value, name):
    rows = _ordered(value, name)
    if not rows:
        raise ValueError(f"{name} must be nonempty")
    result = []
    for row in rows:
        point = _ordered(row, f"{name} row")
        if len(point) != 3:
            raise ValueError(f"{name} rows must have exactly three coordinates")
        result.append(tuple(_finite_real(x, f"{name} coordinate") for x in point))
    return tuple(result)


def _radii(value, row_ids, name):
    records = _ordered(value, name)
    if len(records) != len(row_ids):
        raise ValueError(f"{name} must have exactly one radius per row")
    result = []
    for index, (record, row_id) in enumerate(zip(records, row_ids)):
        if type(record) is not RowRadius or record.row_id != row_id:
            raise ValueError(f"{name} identity mismatch at row {index}")
        result.append(_finite_real(record.radius, f"{name} radius", nonnegative=True))
    return tuple(result)


def diagnose_full_target_clashes(
    target,
    candidate_coordinates,
    *,
    target_row_ids,
    candidate_row_ids,
    candidate_coordinate_unit,
    candidate_coordinate_frame,
    target_radii,
    candidate_radii,
    tolerance,
    comparison,
):
    """Diagnose all supplied target/candidate pairs without exclusions.

    Row IDs are nonblank, unique strings in coordinate order. If target.atom_ids
    exists, target_row_ids must match it exactly; otherwise they are solely the
    caller's identity declaration. Each radii input is an ordered sequence of
    RowRadius records with identities matching its corresponding coordinate rows.
    The candidate's unit and frame must exactly equal the target's declarations.
    Radii and tolerance use that same unit. All are explicit; none are inferred.

    For each pair, threshold = target radius + candidate radius - tolerance.
    Every threshold must be finite and strictly positive. ``comparison`` must be
    exactly ``'lt'`` (distance < threshold) or ``'le'`` (distance <= threshold).
    Every pair is computed, and ties for a candidate's minimum select the first
    target row. Invalid, empty, nonfinite, or overflowing input/computation raises
    ValueError rather than producing a partial or passing result.
    """
    if type(target) is not TypedTarget:
        raise ValueError("target must be a TypedTarget")
    target_points = _coordinates(target.coordinates, "target coordinates")
    candidate_points = _coordinates(candidate_coordinates, "candidate coordinates")
    target_ids = _row_ids(target_row_ids, len(target_points), "target_row_ids")
    candidate_ids = _row_ids(candidate_row_ids, len(candidate_points), "candidate_row_ids")
    if target.atom_ids is not None and target_ids != target.atom_ids:
        raise ValueError("target_row_ids do not match target.atom_ids in row order")

    unit = _text(candidate_coordinate_unit, "candidate_coordinate_unit")
    frame = _text(candidate_coordinate_frame, "candidate_coordinate_frame")
    if unit != target.coordinate_unit or frame != target.coordinate_frame:
        raise ValueError("candidate and target coordinate unit and frame must match exactly")
    target_rs = _radii(target_radii, target_ids, "target_radii")
    candidate_rs = _radii(candidate_radii, candidate_ids, "candidate_radii")
    tolerance = _finite_real(tolerance, "tolerance", nonnegative=True)
    if type(comparison) is not str or comparison not in ("lt", "le"):
        raise ValueError("comparison must be exactly 'lt' or 'le'")

    clashes = []
    minima = []
    for candidate_index, candidate_point in enumerate(candidate_points):
        minimum_distance = None
        minimum_target = None
        for target_index, target_point in enumerate(target_points):
            radius_sum = target_rs[target_index] + candidate_rs[candidate_index]
            if not isfinite(radius_sum):
                raise ValueError("radius sum exceeds floating-point range")
            threshold = radius_sum - tolerance
            if not isfinite(threshold) or threshold <= 0:
                raise ValueError("every pair threshold must be finite and strictly positive")
            try:
                distance = dist(target_point, candidate_point)
            except OverflowError:
                raise ValueError("distance exceeds floating-point range") from None
            if not isfinite(distance):
                raise ValueError("distance exceeds floating-point range")
            if minimum_distance is None or distance < minimum_distance:
                minimum_distance = distance
                minimum_target = target_index
            if distance < threshold or (comparison == "le" and distance == threshold):
                clashes.append(ClashPair(target_index, candidate_index, distance, threshold))
        minima.append(CandidateMinimum(candidate_index, minimum_target, minimum_distance))

    return FullTargetClashDiagnostic(
        target_points, candidate_points,
        tuple(clashes), tuple(minima), len(target_points) * len(candidate_points),
        target_ids, candidate_ids, target_rs, candidate_rs, tolerance, comparison,
        unit, frame,
    )
