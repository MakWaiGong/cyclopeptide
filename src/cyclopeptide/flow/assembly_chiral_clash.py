"""Same-call assembly integration and all-supplied-target clash diagnostics.

The target passed by this bridge to generation contains only declared interface
rows; the clash diagnostic, when evaluated, consumes *all supplied* target rows.
Both derive from one validated full snapshot. ``projection.original_row_indices``
maps interface rows back to that snapshot's original row order. The projection
itself retains the full target: do not pass it to the generation path. The pipeline
may project or copy the interface again, so its condition target is not guaranteed
to be the same object as this bridge's ``projection.interface``.

These are declared-value relationships, not authentication of the caller's or a
separate pipeline invocation's condition construction, information sources or
absence of leakage, chemical closure, unit scale or coordinate frame, model
weights, numerical accuracy, or completeness of a real target. Nor do the
supplied target or row IDs establish implicit hydrogens or physical identity.
The cross-molecule relationship is a separate caller declaration, not a finding.
All-pairs diagnosis has O(target rows * candidate rows) time and, in the worst
case, the same order of clash-result space; results are not truncated. Candidate
minima are center-to-center distances, not surface gaps.

Integration completion is not proof of an earlier sampled STOP, chemical
validity or binding. Stereo match and an empty clash list are not success or
qualification claims. The caller must be trusted and must prevent concurrent
mutation. Callbacks, models and sinks may have side effects; this module neither
provides tamper resistance nor rolls back effects. The caller retains the sink.
"""

from copy import deepcopy
from dataclasses import dataclass, fields
from math import isfinite
from numbers import Real

from ..chemistry.admission import AdmissionResult
from ..chemistry.coordinates import BoundCoordinates
from ..chemistry.expansion import Atom
from ..scoring.full_target_clash import RowRadius, diagnose_full_target_clashes
from ..scoring.stereo_endpoint import _graph_snapshot
from .assembly_chiral_pipeline import run_assembly_chiral_pipeline
from .target_interface import project_target_interface
from .typed_target import TargetBond, TypedTarget
from ._snapshots import _lossless_coordinates, _ordered, _target_snapshot


@dataclass(frozen=True, slots=True)
class CandidateRowBinding:
    """Caller-declared candidate row ID paired with its complete Atom label."""

    atom: Atom
    row_id: str


@dataclass(frozen=True, slots=True)
class ClashInputSnapshot:
    """Validated ID and binary64 numerical inputs, including when not evaluated.

    The original numeric scalar types/dtypes are not retained. Target coordinates
    had already been converted by TypedTarget, so their pre-construction source
    precision is unavailable.
    """

    target_row_ids: tuple
    target_radii: tuple
    candidate_radii: tuple
    tolerance: float
    comparison: str


@dataclass(frozen=True, slots=True)
class AssemblyChiralClashResult:
    """Generation evidence and either a diagnostic or explicit non-evaluation.

    ``target_projection`` retains the full target as well as its interface. Its
    default preserves seven-argument construction, but adding this dataclass field
    changes field enumeration, equality, serialization and ``__match_args__``.
    It records the projection used to construct the pipeline target argument, not
    independent authentication of condition values at each model forward. It does
    not prevent callback mutation or subsequent tampering.
    """

    generation: object
    target_snapshot: TypedTarget
    candidate_bindings: tuple
    cross_binding: str
    clash_status: str
    clash: object
    clash_inputs: ClashInputSnapshot
    target_projection: object = None


class AssemblyChiralClashError(RuntimeError):
    """A post-generation failure retaining its result and input evidence.

    ``stage`` is status_validation, endpoint_validation, or clash_diagnostic.
    The triggering exception is retained as ``__cause__``; callers must not
    automatically retry operations with potentially side-effecting callbacks.
    ``target_projection`` retains the full target, not just the interface.
    """

    def __init__(self, stage, generation, target_snapshot, candidate_bindings,
                 cross_binding, clash_inputs, target_projection=None):
        super().__init__(f'assembly clash bridge failed during {stage}')
        self.stage = stage
        self.generation = generation
        self.target_snapshot = target_snapshot
        self.candidate_bindings = candidate_bindings
        self.cross_binding = cross_binding
        self.clash_inputs = clash_inputs
        self.target_projection = target_projection


def _text(value, name):
    if type(value) is not str or not value.strip():
        raise ValueError(f'{name} must be an exact nonblank str')
    return value


def _atom_value(atom):
    if (type(atom) is not Atom or type(atom.index) is not int or
            type(atom.formal_charge) is not int or
            any(type(value) is not str for value in (
                atom.unit, atom.name, atom.element, atom.stereochemistry,
                atom.unit_stereochemistry, atom.unit_template))):
        raise ValueError('candidate atoms must use exact Atom field types')
    return (atom.index, atom.unit, atom.name, atom.element, atom.formal_charge,
            atom.stereochemistry, atom.unit_stereochemistry, atom.unit_template)


def _bindings_snapshot(bindings):
    result = []
    seen_indices = set()
    for binding in _ordered(bindings, 'candidate_bindings'):
        if type(binding) is not CandidateRowBinding:
            raise ValueError('candidate_bindings must contain exact CandidateRowBinding records')
        atom = Atom(*_atom_value(binding.atom))
        if atom.index < 0 or atom.index in seen_indices:
            raise ValueError('candidate atom indices must be nonnegative and unique')
        seen_indices.add(atom.index)
        row_id = _text(binding.row_id, 'candidate row ID')
        result.append(CandidateRowBinding(atom, row_id))
    ids = tuple(binding.row_id for binding in result)
    if len(set(ids)) != len(ids):
        raise ValueError('candidate row IDs must be unique')
    return tuple(result)


def _row_ids(value, count, name):
    result = _ordered(value, name)
    if len(result) != count:
        raise ValueError(f'{name} must have one ID per row')
    for row_id in result:
        _text(row_id, name)
    if len(set(result)) != count:
        raise ValueError(f'{name} must be unique')
    return result


def _nonnegative_binary64(value, name):
    # Check the original number before conversion: negative underflow must not
    # turn into accepted -0.0, and rounding must not create spurious equality.
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f'{name} must be a nonnegative finite real')
    if value < 0:
        raise ValueError(f'{name} must be nonnegative')
    return _lossless_coordinates(((value, 0, 0),), name)[0][0]


def _radii_snapshot(records, row_ids, name):
    records = _ordered(records, name)
    if len(records) != len(row_ids):
        raise ValueError(f'{name} must have one radius per row')
    result = []
    for index, (record, expected) in enumerate(zip(records, row_ids)):
        if type(record) is not RowRadius:
            raise ValueError(f'{name} must contain exact RowRadius records')
        row_id = _text(record.row_id, f'{name} row ID')
        if row_id != expected:
            raise ValueError(f'{name} identity mismatch at row {index}')
        value = record.radius
        result.append(RowRadius(row_id, _nonnegative_binary64(value, f'{name} radius')))
    return tuple(result)


def _float_coordinates(value, name):
    """Read ordered coordinates once without rounding any input for comparison."""
    rows = _ordered(value, name)
    if not rows:
        raise ValueError(f'{name} must be nonempty')
    result = []
    for row in rows:
        point = _ordered(row, f'{name} row')
        if len(point) != 3 or any(type(x) is not float or not isfinite(x) for x in point):
            raise ValueError(f'{name} must contain finite built-in float triples')
        result.append(point)
    return tuple(result)


def _diagnostic_graph_value(value):
    """Check types as well as values: bool must not compare equal to an int."""
    if type(value) is not tuple or len(value) != 2:
        raise ValueError('diagnostic graph snapshot must have atoms and bonds')
    atoms, bonds = value
    if type(atoms) is not tuple or type(bonds) is not tuple:
        raise ValueError('diagnostic graph snapshot must contain ordered tuples')
    for atom in atoms:
        if (type(atom) is not tuple or len(atom) != 8 or type(atom[0]) is not int or
                type(atom[4]) is not int or
                any(type(atom[i]) is not str for i in (1, 2, 3, 5, 6, 7))):
            raise ValueError('diagnostic graph atom field types are invalid')
    for bond in bonds:
        if (type(bond) is not tuple or len(bond) != 5 or
                type(bond[0]) is not int or type(bond[1]) is not int or
                type(bond[2]) not in (int, float) or
                type(bond[3]) is not str or type(bond[4]) is not str):
            raise ValueError('diagnostic graph bond field types are invalid')
    return value


def _completed_snapshot(generation, target, bindings):
    endpoint = generation.endpoint
    if type(endpoint) is not BoundCoordinates:
        raise ValueError('completed endpoint must be exact BoundCoordinates')
    admission = generation.admission
    if type(admission) is not AdmissionResult or admission.admitted is not True:
        raise ValueError('completed endpoint requires an admitted AdmissionResult')
    points = _float_coordinates(endpoint.coordinates, 'endpoint coordinates')
    count = len(points)
    endpoint_graph, _ = _graph_snapshot(endpoint.graph, count)
    admitted_graph, _ = _graph_snapshot(admission.atoms, count)
    if endpoint_graph != admitted_graph:
        raise ValueError('endpoint graph differs from admitted graph')
    if (len(bindings) != count or
            tuple(_atom_value(binding.atom) for binding in bindings) != endpoint_graph[0]):
        raise ValueError('candidate bindings differ from endpoint atom rows')

    diagnostic = generation.endpoint_diagnostic
    if (type(diagnostic.coordinate_binding) is not str or
            diagnostic.coordinate_binding != 'bound_coordinates'):
        raise ValueError('endpoint diagnostic must be bound to coordinates')
    if (_diagnostic_graph_value(diagnostic.graph) != endpoint_graph or
            _diagnostic_graph_value(diagnostic.reviewed_graph) != endpoint_graph):
        raise ValueError('endpoint diagnostic graph evidence differs from endpoint')
    raw_points = _float_coordinates(diagnostic.coordinates, 'diagnostic coordinates')
    evaluated = _float_coordinates(diagnostic.evaluated_coordinates,
                                   'diagnostic evaluated_coordinates')
    if raw_points != points or evaluated != points:
        raise ValueError('endpoint diagnostic coordinates differ from endpoint')
    unit = _text(diagnostic.coordinate_unit, 'diagnostic coordinate_unit')
    frame = _text(diagnostic.coordinate_frame, 'diagnostic coordinate_frame')
    reviewed_unit = _text(diagnostic.reviewed_coordinate_unit, 'reviewed coordinate_unit')
    reviewed_frame = _text(diagnostic.reviewed_coordinate_frame, 'reviewed coordinate_frame')
    if (unit != reviewed_unit or frame != reviewed_frame or
            unit != target.coordinate_unit or frame != target.coordinate_frame):
        raise ValueError('endpoint, reviewed and target unit/frame must match')
    return points, unit, frame


def run_assembly_chiral_with_clash(
    *, target, generation_args, candidate_bindings, target_row_ids, target_radii,
    candidate_radii, tolerance, comparison, cross_binding,
):
    """Integrate once and, when declared noncovalent, diagnose every supplied pair.

    ``generation_args`` must be an exact dict without ``target``; its other
    entries pass unchanged to the existing pipeline. Before calling it, this
    entry point projects one deep-copied, revalidated full TypedTarget and
    snapshots and validates all static IDs, bindings, radii, tolerance, comparison
    and the relationship declaration. The pipeline receives only the projection's
    interface; target IDs, radii, frame checks and clash diagnosis use the full
    snapshot. Thus even a terminal/admission rejection or a non-evaluated
    relationship can be preceded by an input validation error. Binding-to-actual-
    atom and endpoint checks necessarily occur afterwards.

    The returned projection retains the full snapshot. Its
    ``original_row_indices`` maps interface rows to full-snapshot rows; it must
    not itself be supplied to generation. The pipeline may independently project
    or copy its input, so its eventual condition target need not be identical to
    ``target_projection.interface``. These relationships concern declared values,
    not a security boundary or a certification of caller-built or standalone
    pipeline conditions, sources, closure, units, weights, numerical accuracy,
    or real-target completeness.

    Only ``noncovalent_declared`` runs the all-pairs, no-exclusion diagnostic;
    ``unknown`` and ``covalent`` mean not evaluated, never zero clashes. An
    integration rejection is also not evaluated. Each pair's finite strictly
    positive threshold is checked by the underlying diagnostic if it runs; zero
    individual radii and tolerance are allowed. The threshold is computed as
    (target radius + candidate radius) - tolerance using the existing binary64
    operations; intermediate rounding may make it nonpositive and cause rejection
    even when the inputs themselves were converted exactly. Binary64 normalization
    is exact for each original radius and tolerance, but TypedTarget already
    normalized its source coordinates, whose original precision cannot be recovered.

    Completed endpoints require a literal admitted AdmissionResult and are checked
    against its graph and diagnostic snapshots, including the diagnostic's own
    reviewed unit/frame and the target.
    These are consistency checks, not authentication of history or provenance.
    After generation returns, validation/diagnostic exceptions are wrapped in
    AssemblyChiralClashError with the generation and target snapshot and original
    cause. Exceptions raised by the pipeline itself propagate unchanged; its
    caller-owned sink may already contain partial effects.
    """
    if type(generation_args) is not dict or 'target' in generation_args:
        raise ValueError('generation_args must be an exact dict without target')
    if type(cross_binding) is not str or cross_binding not in (
            'noncovalent_declared', 'unknown', 'covalent'):
        raise ValueError('invalid cross_binding declaration')
    projection = project_target_interface(target)
    target_snapshot = projection.target_snapshot
    bindings = _bindings_snapshot(candidate_bindings)
    candidate_ids = tuple(binding.row_id for binding in bindings)
    target_ids = _row_ids(target_row_ids, len(target_snapshot.coordinates), 'target_row_ids')
    if target_snapshot.atom_ids is not None and target_ids != target_snapshot.atom_ids:
        raise ValueError('target_row_ids do not match target.atom_ids in row order')
    target_rs = _radii_snapshot(target_radii, target_ids, 'target_radii')
    candidate_rs = _radii_snapshot(candidate_radii, candidate_ids, 'candidate_radii')
    normalized_tolerance = _nonnegative_binary64(tolerance, 'tolerance')
    if type(comparison) is not str or comparison not in ('lt', 'le'):
        raise ValueError("comparison must be exactly 'lt' or 'le'")
    inputs = ClashInputSnapshot(target_ids, target_rs, candidate_rs,
                                normalized_tolerance, comparison)

    generation = run_assembly_chiral_pipeline(target=projection.interface, **generation_args)
    stage = 'status_validation'
    try:
        status = generation.status
        if type(status) is not str or status not in (
                'terminal_rejected', 'admission_rejected', 'integration_completed'):
            raise ValueError('unknown generation status')
        if status in ('terminal_rejected', 'admission_rejected'):
            return AssemblyChiralClashResult(generation, target_snapshot, bindings,
                                             cross_binding, 'not_evaluated', None, inputs,
                                             projection)
        stage = 'endpoint_validation'
        points, unit, frame = _completed_snapshot(generation, target_snapshot, bindings)
        if cross_binding != 'noncovalent_declared':
            return AssemblyChiralClashResult(generation, target_snapshot, bindings,
                                             cross_binding, 'not_evaluated', None, inputs,
                                             projection)
        stage = 'clash_diagnostic'
        clash = diagnose_full_target_clashes(
            target_snapshot, points, target_row_ids=inputs.target_row_ids,
            candidate_row_ids=candidate_ids, candidate_coordinate_unit=unit,
            candidate_coordinate_frame=frame, target_radii=inputs.target_radii,
            candidate_radii=inputs.candidate_radii, tolerance=inputs.tolerance,
            comparison=inputs.comparison)
        return AssemblyChiralClashResult(generation, target_snapshot, bindings,
                                         cross_binding, 'evaluated', clash, inputs, projection)
    except Exception as exc:
        raise AssemblyChiralClashError(stage, generation, target_snapshot, bindings,
                                       cross_binding, inputs, projection) from exc
