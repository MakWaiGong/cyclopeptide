"""Optional, uncalibrated geometric scoring prototype; not for formal benchmarks.

This is neither learned affinity nor a complete chemical, stereochemical or
energy model. Coordinates and all distance parameters must use the same units.
Parameters are supplied explicitly and must be frozen across samples externally.
Only the target atoms supplied by the caller are scored; they define Omega.

Each candidate atom contributes the distance to its nearest *eligible* target
atom. Contact penalty is zero at or below contact_distance, otherwise
1-contact_distance/distance. Each eligible collision pair contributes
max(0, 1-distance/clash_distance)**2. Each known bond contributes
abs(distance-ideal)/(distance+ideal), computed stably. Terms are arithmetic
means over respectively candidate atoms, inter pairs, bonds, and intra pairs.
Empty bond or intra/inter collision sets have zero penalty and count zero: this
means unassessed, not geometrically valid. Candidate and target sets must both
be nonempty; every candidate needs an eligible target for the contact term.
No sample- or population-dependent scaling is performed.
"""
from dataclasses import dataclass
from math import dist, exp, fsum, isfinite
from numbers import Integral, Real


def _number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite {'positive' if positive else 'nonnegative'} real")
    try:
        value = float(value)
    except (ValueError, OverflowError):
        raise ValueError(f"invalid {name}") from None
    if not isfinite(value) or (value <= 0 if positive else value < 0):
        raise ValueError(f"invalid {name}")
    return value


@dataclass(frozen=True)
class GeometryParameters:
    contact_distance: float
    inter_clash_distance: float
    intra_clash_distance: float
    contact_weight: float
    inter_clash_weight: float
    bond_weight: float
    intra_clash_weight: float
    interface_tau: float
    geometry_tau: float

    def __post_init__(self):
        for name in ('contact_distance', 'inter_clash_distance', 'intra_clash_distance',
                     'interface_tau', 'geometry_tau'):
            object.__setattr__(self, name, _number(getattr(self, name), name, positive=True))
        for name in ('contact_weight', 'inter_clash_weight', 'bond_weight', 'intra_clash_weight'):
            object.__setattr__(self, name, _number(getattr(self, name), name))


@dataclass(frozen=True)
class PairPenalty:
    first: int
    second: int
    distance: float
    penalty: float
    # Set for bonds; otherwise the corresponding term's distance threshold.
    reference: float


@dataclass(frozen=True)
class PenaltyTerm:
    items: tuple[PairPenalty, ...]
    mean: float
    weight: float
    weighted: float

    @property
    def count(self):
        return len(self.items)


@dataclass(frozen=True)
class GeometryScore:
    contact: PenaltyTerm
    inter_clash: PenaltyTerm
    bond: PenaltyTerm
    intra_clash: PenaltyTerm
    interface_penalty: float
    geometry_penalty: float
    interface: float
    geometry: float
    parameters: GeometryParameters
    # Canonical intra pairs include every bonded pair and explicit exclusions.
    excluded_intra: tuple[tuple[int, int], ...]
    excluded_inter: tuple[tuple[int, int], ...]


def _coordinates(coords, name):
    try:
        rows = tuple(coords)
    except TypeError:
        raise ValueError(f"{name} must be a nonempty sequence of 3D points") from None
    if not rows:
        raise ValueError(f"{name} must be nonempty")
    result = []
    for row in rows:
        try:
            values = tuple(row)
        except TypeError:
            raise ValueError(f"invalid {name} point") from None
        if len(values) != 3:
            raise ValueError(f"{name} points must have three coordinates")
        point = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} coordinates must be finite reals")
            try:
                v = float(value)
            except (OverflowError, ValueError):
                raise ValueError(f"{name} coordinates must be finite reals") from None
            if not isfinite(v):
                raise ValueError(f"{name} coordinates must be finite reals")
            point.append(v)
        result.append(tuple(point))
    return tuple(result)


def _pair(pair, n, m, name, *, intra=False):
    try:
        pair = tuple(pair)
    except TypeError:
        raise ValueError(f"invalid {name} pair") from None
    if len(pair) != 2:
        raise ValueError(f"invalid {name} pair")
    i, j = pair
    if any(isinstance(x, bool) or not isinstance(x, Integral) for x in pair):
        raise ValueError(f"{name} indices must be integers")
    i, j = int(i), int(j)
    if not 0 <= i < n or not 0 <= j < m or (intra and i == j):
        raise ValueError(f"{name} pair indices out of range or identical")
    return (min(i, j), max(i, j)) if intra else (i, j)


def _pairs(pairs, n, m, name, *, intra=False):
    result = set()
    try:
        iterator = iter(pairs)
    except TypeError:
        raise ValueError(f"{name} must be iterable") from None
    for raw in iterator:
        pair = _pair(raw, n, m, name, intra=intra)
        if pair in result:
            raise ValueError(f"duplicate {name} pair: {pair}")
        result.add(pair)
    return result


def _distance(a, b):
    value = dist(a, b)
    if not isfinite(value):
        raise ValueError("coordinate distance exceeds floating-point range")
    return value


def _term(items, weight):
    items = tuple(items)
    mean = fsum(item.penalty / len(items) for item in items) if items else 0.0
    return PenaltyTerm(items, mean, weight, mean * weight)


def score_geometry(candidate_coordinates, target_coordinates, bonds, parameters,
                   *, intra_exclusions=(), inter_exclusions=()):
    """Return two scores and auditable terms for a candidate in target frame.

    ``bonds`` is an iterable of (candidate_index, candidate_index, ideal_length)
    triples, one per known graph bond. Every supplied bond is always excluded from
    intra collision checks. Extra graph-neighbor exclusions are explicit unordered
    candidate index pairs. Inter exclusions are ordered (candidate, target) pairs;
    they are excluded from both contact and inter-collision checks. No graph
    connectivity, chemical bond type, or neighborhood is inferred. Duplicate
    entries within an input are rejected; bond and intra exclusion overlap is OK.
    Distances and ideal lengths are caller-defined in one consistent unit system.
    """
    if not isinstance(parameters, GeometryParameters):
        raise ValueError("parameters must be GeometryParameters")
    candidate = _coordinates(candidate_coordinates, 'candidate')
    target = _coordinates(target_coordinates, 'target')
    n, m = len(candidate), len(target)
    excluded_intra = _pairs(intra_exclusions, n, n, 'intra exclusions', intra=True)
    excluded_inter = _pairs(inter_exclusions, n, m, 'inter exclusions')
    bond_map = {}
    try:
        iterator = iter(bonds)
    except TypeError:
        raise ValueError("bonds must be iterable") from None
    for raw in iterator:
        try:
            parts = tuple(raw)
        except TypeError:
            raise ValueError("bond must be an index-index-length triple") from None
        if len(parts) != 3:
            raise ValueError("bond must be an index-index-length triple")
        pair = _pair(parts[:2], n, n, 'bond', intra=True)
        if pair in bond_map:
            raise ValueError(f"duplicate bond: {pair}")
        bond_map[pair] = _number(parts[2], 'ideal bond length', positive=True)
    excluded_intra.update(bond_map)

    inter_items, contacts = [], []
    for i, a in enumerate(candidate):
        eligible = []
        for j, b in enumerate(target):
            if (i, j) in excluded_inter:
                continue
            d = _distance(a, b)
            eligible.append((d, j))
            p = max(0.0, 1.0 - d / parameters.inter_clash_distance) ** 2
            inter_items.append(PairPenalty(i, j, d, p, parameters.inter_clash_distance))
        if not eligible:
            raise ValueError(f"candidate atom {i} has no eligible target for contact")
        d, j = min(eligible)  # index breaks exact distance ties deterministically
        p = max(0.0, 1.0 - parameters.contact_distance / d) if d else 0.0
        contacts.append(PairPenalty(i, j, d, p, parameters.contact_distance))

    bond_items = []
    for (i, j), ideal in sorted(bond_map.items()):
        d = _distance(candidate[i], candidate[j])
        # Scale first to avoid overflow in distance + ideal.
        scale = max(d, ideal)
        p = abs(d / scale - ideal / scale) / (d / scale + ideal / scale)
        bond_items.append(PairPenalty(i, j, d, p, ideal))
    intra_items = []
    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) in excluded_intra:
                continue
            d = _distance(candidate[i], candidate[j])
            p = max(0.0, 1.0 - d / parameters.intra_clash_distance) ** 2
            intra_items.append(PairPenalty(i, j, d, p, parameters.intra_clash_distance))

    contact = _term(contacts, parameters.contact_weight)
    inter = _term(inter_items, parameters.inter_clash_weight)
    bond = _term(bond_items, parameters.bond_weight)
    intra = _term(intra_items, parameters.intra_clash_weight)
    try:
        di = fsum((contact.weighted, inter.weighted))
        dg = fsum((bond.weighted, intra.weighted))
    except OverflowError:
        raise ValueError("weighted penalty exceeds floating-point range") from None
    if not isfinite(di) or not isfinite(dg):
        raise ValueError("weighted penalty exceeds floating-point range")
    return GeometryScore(contact, inter, bond, intra, di, dg,
                         exp(-di / parameters.interface_tau),
                         exp(-dg / parameters.geometry_tau), parameters,
                         tuple(sorted(excluded_intra)), tuple(sorted(excluded_inter)))
