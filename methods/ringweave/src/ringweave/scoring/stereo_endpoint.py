"""Independent, caller-declared endpoint orientation diagnostic.

This checks one candidate, not model intermediate masks. Graph equality,
coordinate correspondence, units, review and completeness are caller claims;
none establishes provenance, actual chemical stereocenters, CIP/R/S or scientific
correctness. No neighbor is selected and no sign is inferred from atom labels.
Coordinates alone are not a source or evidence of a real structure.
"""

from dataclasses import dataclass
from math import hypot, isfinite, sqrt

from ..chemistry.coordinates import BoundCoordinates
from ..chemistry.expansion import Atom, AtomGraph, Bond
from ..flow.stereo_condition import StereoCenterDeclaration, StereoCondition


DIRECTION_SEMANTICS = 'sign((a-o) dot ((b-o) cross (c-o)))'


@dataclass(frozen=True)
class CenterOrientation:
    center: int
    neighbors: tuple
    target_sign: int
    observed_sign: object
    lengths: tuple
    rms_length: float
    relative_area: float
    relative_volume: float
    status: str
    reason: str


@dataclass(frozen=True)
class StereoEndpointDiagnostic:
    """Immutable inputs and results, in the supplied declaration order.

    Numeric snapshots retain the original built-in int/float values as supplied;
    evaluated_coordinates and evaluated_thresholds are the actual float inputs.
    Graph snapshots contain every atom/bond field, preserving their order. They
    are value snapshots, not authenticated identities or provenance records.
    """

    status: str
    centers: tuple
    coordinates: tuple
    evaluated_coordinates: tuple
    coordinate_binding: str
    graph: tuple
    reviewed_graph: tuple
    stereo: StereoCondition
    required_center_indices: tuple
    thresholds: tuple
    evaluated_thresholds: tuple
    coordinate_unit: str
    coordinate_frame: str
    reviewed_coordinate_unit: str
    reviewed_coordinate_frame: str


def _ordered(value, name):
    # Do not give unordered collections a spurious row/center order.
    if type(value) not in (tuple, list):
        raise ValueError(f'{name} must be a tuple or list')
    return tuple(value)


def _number(value, name):
    # Deliberately accept built-in reals only, excluding bool and mutable objects.
    if type(value) not in (int, float):
        raise ValueError(f'{name} must be a built-in int or float')
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f'{name} is outside floating-point range') from None
    if not isfinite(result):
        raise ValueError(f'{name} must be finite')
    return result


def _text(value, name):
    if type(value) is not str or not value.strip():
        raise ValueError(f'{name} must be a nonblank string')
    return value


def _graph_snapshot(graph, count):
    """Validate the structural contract of training_data._graph without importing it."""
    if (type(graph) is not AtomGraph or type(graph.atoms) is not tuple or
            type(graph.bonds) is not tuple or len(graph.atoms) != count):
        raise ValueError('graph must be an AtomGraph matching the coordinate count')
    atoms = []
    identities = set()
    for index, atom in enumerate(graph.atoms):
        if (type(atom) is not Atom or type(atom.index) is not int or atom.index != index or
                any(type(s) is not str for s in (atom.unit, atom.name, atom.element,
                    atom.stereochemistry, atom.unit_stereochemistry, atom.unit_template)) or
                type(atom.formal_charge) is not int):
            raise ValueError('graph atoms must be indexed structural Atom records')
        if not atom.unit.strip() or not atom.name.strip() or (atom.unit, atom.name) in identities:
            raise ValueError('graph requires unique nonblank (unit, name) identities')
        identities.add((atom.unit, atom.name))
        atoms.append((atom.index, atom.unit, atom.name, atom.element, atom.formal_charge,
                      atom.stereochemistry, atom.unit_stereochemistry, atom.unit_template))
    bonds = []
    edges = set()
    for bond in graph.bonds:
        if (type(bond) is not Bond or type(bond.first) is not int or
                type(bond.second) is not int or not 0 <= bond.first < count or
                not 0 <= bond.second < count or bond.first == bond.second or
                type(bond.source) is not str or type(bond.origin_kind) is not str):
            raise ValueError('graph bonds must be structural Bond records')
        order = _number(bond.order, 'bond order')
        if order not in (1.0, 1.5, 2.0, 3.0):
            raise ValueError('unsupported bond order')
        edge = tuple(sorted((bond.first, bond.second)))
        if edge in edges:
            raise ValueError('graph bonds must not contain duplicate atom pairs')
        edges.add(edge)
        bonds.append((bond.first, bond.second, bond.order, bond.source, bond.origin_kind))
    return (tuple(atoms), tuple(bonds)), edges


def _cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2],
            a[0]*b[1] - a[1]*b[0])


def diagnose_stereo_endpoint(coordinates, *, graph, reviewed_graph, stereo,
                             required_center_indices, length_threshold,
                             area_threshold, relative_volume_threshold,
                             coordinate_unit, coordinate_frame,
                             reviewed_coordinate_unit, reviewed_coordinate_frame):
    """Diagnose ordered center directions for a single endpoint.

    Both graphs must be value-equal structural snapshots with the same ordered
    atoms and bonds; their numeric bond orders compare by numeric equality.
    ``coordinates`` may be a BoundCoordinates whose graph must also equal graph
    by value, or a plain ordered tuple/list of rows: then row binding is solely
    the caller's assertion. Both forms place coordinates in graph atom order.
    The reviewed graph, complete required
    center set, reviewed status and frame/unit metadata are explicit caller
    assertions. The two unit strings and the two frame strings must match exactly;
    no conversion or actual coordinate correspondence verification is possible.
    The declared centers must exactly equal the required set, with no duplicates;
    every center must be caller-verified and every ordered neighbor actually bonded.
    The exact direction semantics must be DIRECTION_SEMANTICS.

    Let d_a=a-o, d_b=b-o, d_c=c-o, and L=sqrt((|d_a|^2+|d_b|^2+
    |d_c|^2)/3), in coordinate units. Let u_a=d_a/L, u_b=d_b/L,
    u_c=d_c/L. Relative area is |(u_b-u_c) cross (u_a-u_c)| and
    relative volume is u_a dot (u_b cross u_c), both dimensionless. The
    individually recorded lengths are |d_a|, |d_b|, |d_c|. All three caller
    thresholds are finite and strictly positive. A center is unknown if
    L <= length_threshold, relative area <= area_threshold, or
    abs(relative_volume) <= relative_volume_threshold.
    Otherwise its observed sign is that of the stated triple product and status
    is match/mismatch. Exactly-on-threshold is unknown. Normalized geometry is
    computed even for small nonzero L; if L is zero its area and
    volume are recorded as zero. Overflow or nonfinite arithmetic raises
    ValueError, never a success. Calculations use ordinary binary floating-point;
    rounding, cancellation and underflow can affect results, especially near a
    threshold. A computed zero metric is unknown, not proof of exact degeneracy.

    Candidate status is match only if there is at least one center and all match;
    any mismatch yields mismatch, otherwise an unknown yields unknown. An empty
    required/declaration set yields not_applicable. None of these outcomes certifies
    that the caller's set includes all real chemical centers or that their stated
    signs, stereochemistry, coordinates or reviews are scientifically correct.
    """
    binding = 'caller_order'
    bound_graph = None
    if type(coordinates) is BoundCoordinates:
        bound_graph = coordinates.graph
        coordinates = coordinates.coordinates
        binding = 'bound_coordinates'
    raw_points = _ordered(coordinates, 'coordinates')
    if not raw_points:
        raise ValueError('coordinates must be nonempty')
    raw_points = tuple(_ordered(row, 'coordinate row') for row in raw_points)
    if any(len(row) != 3 for row in raw_points):
        raise ValueError('each coordinate row must have exactly three values')
    points = tuple(tuple(_number(x, 'coordinate') for x in row) for row in raw_points)
    graph_value, edges = _graph_snapshot(graph, len(points))
    reviewed_value, _ = _graph_snapshot(reviewed_graph, len(points))
    if graph_value != reviewed_value:
        raise ValueError('graph differs from caller-reviewed graph by value')
    if binding == 'bound_coordinates':
        bound_value, _ = _graph_snapshot(bound_graph, len(points))
        if bound_value != graph_value:
            raise ValueError('BoundCoordinates graph differs from the actual graph')
    unit = _text(coordinate_unit, 'coordinate_unit')
    frame = _text(coordinate_frame, 'coordinate_frame')
    reviewed_unit = _text(reviewed_coordinate_unit, 'reviewed_coordinate_unit')
    reviewed_frame = _text(reviewed_coordinate_frame, 'reviewed_coordinate_frame')
    if unit != reviewed_unit or frame != reviewed_frame:
        raise ValueError('coordinate and reviewed unit/frame declarations must match')
    raw_thresholds = (length_threshold, area_threshold, relative_volume_threshold)
    thresholds = tuple(_number(value, 'threshold') for value in raw_thresholds)
    if any(value <= 0 for value in thresholds):
        raise ValueError('all thresholds must be strictly positive')
    if type(stereo) is not StereoCondition or stereo.atom_count != len(points):
        raise ValueError('stereo must be a StereoCondition matching the atom count')
    required = _ordered(required_center_indices, 'required_center_indices')
    if (any(type(i) is not int or not 0 <= i < len(points) for i in required) or
            len(set(required)) != len(required)):
        raise ValueError('required centers must be unique in-range integer indices')
    if {row.center for row in stereo.centers} != set(required):
        raise ValueError('declared centers must exactly match required centers')
    # Reconstruct to snapshot and revalidate even if a frozen object was bypassed.
    rows = tuple(StereoCenterDeclaration(row.center, row.neighbors, row.direction,
                 row.direction_semantics, row.label_source, row.review_status,
                 row.verification_evidence) for row in stereo.centers)
    snapshot = StereoCondition(stereo.atom_count, stereo.graph_identity,
                               stereo.indexing_description, rows)
    results = []
    for row in rows:
        if row.review_status != 'verified' or row.direction_semantics != DIRECTION_SEMANTICS:
            raise ValueError('every center needs a verified declaration with exact direction semantics')
        if any(tuple(sorted((row.center, neighbor))) not in edges for neighbor in row.neighbors):
            raise ValueError('each selected neighbor must be adjacent to its center')
        origin = points[row.center]
        vectors = tuple(tuple(points[n][j] - origin[j] for j in range(3)) for n in row.neighbors)
        if any(not isfinite(x) for vector in vectors for x in vector):
            raise ValueError('center-neighbor difference exceeds floating-point range')
        lengths = tuple(hypot(*v) for v in vectors)
        if any(not isfinite(length) for length in lengths):
            raise ValueError('center-neighbor length exceeds floating-point range')
        scale = max(lengths)
        length = (scale * sqrt(sum((x / scale) ** 2 for x in lengths) / 3.0)
                  if scale else 0.0)
        if not isfinite(length):
            raise ValueError('RMS length exceeds floating-point range')
        if length == 0.0:
            area, volume = 0.0, 0.0
        else:
            u, v, w = tuple(tuple(x / length for x in vector) for vector in vectors)
            area = hypot(*_cross(tuple(v[j] - w[j] for j in range(3)),
                                 tuple(u[j] - w[j] for j in range(3))))
            normal = _cross(v, w)
            volume = sum(u[j] * normal[j] for j in range(3))
        if not isfinite(area) or not isfinite(volume):
            raise ValueError('nonfinite normalized geometry')
        if length <= thresholds[0]:
            status, sign, reason = 'unknown', None, 'length_at_or_below_threshold'
        elif area <= thresholds[1]:
            status, sign, reason = 'unknown', None, 'area_at_or_below_threshold'
        elif abs(volume) <= thresholds[2]:
            status, sign, reason = 'unknown', None, 'volume_at_or_below_threshold'
        else:
            sign = 1 if volume > 0 else -1
            status = 'match' if sign == row.direction else 'mismatch'
            reason = 'direction_comparison'
        results.append(CenterOrientation(row.center, row.neighbors, row.direction,
                                         sign, lengths, length, area, volume, status, reason))
    if not results:
        status = 'not_applicable'
    elif any(row.status == 'mismatch' for row in results):
        status = 'mismatch'
    elif any(row.status == 'unknown' for row in results):
        status = 'unknown'
    else:
        status = 'match'
    return StereoEndpointDiagnostic(status, tuple(results), raw_points, points, binding,
        graph_value, reviewed_value, snapshot, required, raw_thresholds, thresholds,
        unit, frame, reviewed_unit, reviewed_frame)
