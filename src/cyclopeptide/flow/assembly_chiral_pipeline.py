"""Narrow, caller-declared closed-assembly to glob integration bridge.

This rechecks a supplied closed state, not whether a proposal sampled STOP or
reported success. Those are separate caller obligations. Admission and a finished
integration prove neither chemical validity nor binding affinity. Coordinates,
frame/unit, graph review, required centers and target interface are declarations,
not authenticated provenance or an inference of all chemical stereocenters.
Atom-labelled start records are rebound and compared with the supplied rows;
the labels themselves do not authenticate the coordinates or their source.
Each start or record coordinate sequence is normalized once; the resulting
immutable rows are reused for binding, comparison, diagnosis and integration.
Coordinates are normalized to binary64 floats before comparison and initial
diagnosis, as in the numerical core. Each conversion must preserve the exact
numeric value; unrepresentable values such as 2**53+1 are rejected. Numeric
equality does not assert the same scalar type or physical coordinate provenance.
Coordinate sequences and rows must be ordered and reusable: mappings, sets and
one-shot iterators are rejected. Non-integral Real scalars must expose an
integer as_integer_ratio() for the exact-conversion check; unsupported forms
are rejected even if the numerical core alone would accept them.
This exactness check applies only to input conversion into the numerical core's
binary64 representation. The adapter subsequently converts values to the model
parameter dtype (for example float32 or float16), which may round or overflow.
This interface does not validate model-dtype precision or the coordinate unit
scale and makes no end-to-end losslessness claim.
Only target rows selected by TypedTarget.interface_mask, their coordinates,
elements and residue types are used by the model.

Semantic and compatibility callbacks must be trusted and pure. This bridge does
not detect or roll back mutations or other side effects of callbacks, including
mutations of the graph, sidecar, model, its parameters or mode, or the sink via
closures. Concurrent modification is unsupported. Callback exceptions propagate.
Deepcopy is not a security boundary. The sink is intentionally stateful, belongs to the
caller, must be fresh per invocation, and is never cleared, including on failure.
An empty sink can be checked, but an earlier use that produced no records cannot
be detected: the caller is responsible for allocating a genuinely fresh sink.
"""

from copy import deepcopy
from collections.abc import Mapping, Set
from dataclasses import dataclass
from numbers import Integral

from ..chemistry.admission import admit_unit_graph
from ..chemistry.coordinates import AtomCoordinate, BoundCoordinates, bind_atom_coordinates
from ..chemistry.expansion import Atom
from ..proposal.backbone_assembly import check_assembly_terminal
from ..scoring.stereo_endpoint import diagnose_stereo_endpoint
from .core import _coordinates
from .inference import generate_fixed_graph
from .torch_chiral_adapter import ChiralDiagnosticSink, TorchChiralVelocityAdapter


@dataclass(frozen=True)
class AssemblyChiralPipelineResult:
    """Stage evidence; integration completion is not a chemical success claim."""

    status: str
    terminal: object
    admission: object
    start_diagnostic: object
    endpoint: object
    endpoint_diagnostic: object
    model_evaluations: tuple


def _lossless_coordinates(value, name):
    """Use the core's float coordinates only when every numeric value is exact."""
    if isinstance(value, (str, bytes, Mapping, Set)):
        raise ValueError(f'{name} must be an ordered nonempty N x 3 sequence')
    try:
        outer = iter(value)
        if outer is value:
            raise ValueError(f'{name} must be reusable, not a one-shot iterator')
        rows = []
        for row in outer:
            if isinstance(row, (str, bytes, Mapping, Set)):
                raise ValueError(f'{name} rows must be ordered sequences')
            row_iterator = iter(row)
            if row_iterator is row:
                raise ValueError(f'{name} rows must be reusable, not one-shot iterators')
            rows.append(tuple(row_iterator))
        rows = tuple(rows)
    except TypeError:
        raise ValueError(f'{name} must be a nonempty N x 3 sequence') from None
    normalized = _coordinates(rows, name)
    for source_row, float_row in zip(rows, normalized):
        for source, converted in zip(source_row, float_row):
            try:
                if isinstance(source, Integral):
                    numerator, denominator = int(source), 1
                else:
                    numerator, denominator = source.as_integer_ratio()
                    if not isinstance(numerator, Integral) or not isinstance(denominator, Integral):
                        raise ValueError
                    numerator, denominator = int(numerator), int(denominator)
                float_numerator, float_denominator = converted.as_integer_ratio()
                if (denominator <= 0 or
                        numerator * float_denominator != float_numerator * denominator):
                    raise ValueError
            except (AttributeError, TypeError, ValueError, OverflowError, ZeroDivisionError):
                raise ValueError(f'{name} must be exactly representable as binary64') from None
    return normalized


def run_assembly_chiral_pipeline(
    *, state, start, start_atom_records, reviewed_graph, target, stereo, required_center_indices,
    coordinate_unit, coordinate_frame, reviewed_coordinate_unit,
    reviewed_coordinate_frame, model, atoms, bonds, target_elements,
    target_residues, bond_categories, length_threshold, area_threshold,
    relative_volume_threshold, edge_semantics, graph_semantics,
    backbone_direction, templates, connection_orders, compatibility, steps,
    method, sink,
):
    """Check this state, admit its graph and integrate one explicitly bound start.

    A terminal or atom admission rejection returns its original decision object
    without invoking later stages. Invalid inputs and callback errors raise. The
    initial orientation diagnostic is evidence, not a gate: mismatch and unknown
    do not prevent integration. The endpoint is separately diagnosed and its
    status is retained without treating intermediate model masks as endpoint checks.
    Geometry thresholds here are explicitly supplied diagnostic thresholds; model
    mask thresholds are separately bound and checked by the adapter.
    On an exception no partial stage result is returned; the caller-owned sink
    retains any previously recorded model evaluations.
    """
    if type(sink) is not ChiralDiagnosticSink or sink.records:
        raise ValueError('sink must be a fresh ChiralDiagnosticSink')
    for name, callback in (('edge_semantics', edge_semantics),
                           ('graph_semantics', graph_semantics),
                           ('backbone_direction', backbone_direction),
                           ('compatibility', compatibility)):
        if not callable(callback):
            raise ValueError(f'{name} must be callable')

    terminal = check_assembly_terminal(
        state, edge_semantics=edge_semantics, graph_semantics=graph_semantics,
        backbone_direction=backbone_direction)
    if terminal.policy.status != 'accepted':
        return AssemblyChiralPipelineResult('terminal_rejected', terminal, None,
                                            None, None, None, ())

    admission = admit_unit_graph(state.graph, templates, connection_orders,
                                 compatibility=compatibility)
    if not admission.admitted:
        return AssemblyChiralPipelineResult('admission_rejected', terminal,
                                            admission, None, None, None, ())
    graph = admission.atoms
    if type(start) is not BoundCoordinates:
        raise ValueError('start must be BoundCoordinates')
    if type(start_atom_records) not in (tuple, list):
        raise ValueError('start_atom_records must be a tuple or list')
    normalized_records = []
    for record in start_atom_records:
        if not isinstance(record, AtomCoordinate):
            raise ValueError('start_atom_records must contain AtomCoordinate records')
        atom = record.atom
        if (type(atom) is not Atom or type(atom.index) is not int or
                type(atom.formal_charge) is not int or
                any(type(value) is not str for value in (
                    atom.unit, atom.name, atom.element, atom.stereochemistry,
                    atom.unit_stereochemistry, atom.unit_template))):
            raise ValueError('atom-coordinate labels must use exact Atom field types')
        position = _lossless_coordinates((record.coordinate,), 'atom coordinate')[0]
        normalized_records.append(AtomCoordinate(deepcopy(atom), position))
    normalized_start = BoundCoordinates(deepcopy(start.graph),
                                        _lossless_coordinates(start.coordinates, 'start'))
    rebound = bind_atom_coordinates(graph, normalized_records)
    if rebound.coordinates != normalized_start.coordinates:
        raise ValueError('start coordinates differ from atom-labelled records')

    diagnostic_arguments = dict(
        graph=graph, reviewed_graph=reviewed_graph, stereo=stereo,
        required_center_indices=required_center_indices,
        length_threshold=length_threshold, area_threshold=area_threshold,
        relative_volume_threshold=relative_volume_threshold,
        coordinate_unit=coordinate_unit, coordinate_frame=coordinate_frame,
        reviewed_coordinate_unit=reviewed_coordinate_unit,
        reviewed_coordinate_frame=reviewed_coordinate_frame)
    start_diagnostic = diagnose_stereo_endpoint(normalized_start, **diagnostic_arguments)

    adapter = TorchChiralVelocityAdapter(
        model, graph=graph, stereo=stereo, coordinate_unit=coordinate_unit,
        coordinate_frame=coordinate_frame, atoms=atoms, bonds=bonds,
        target_elements=target_elements, target_residues=target_residues,
        bond_categories=bond_categories,
        required_center_indices=required_center_indices, sink=sink)
    condition_data = dict(mode='glob', target=target, stereo=stereo,
                          retained_positions={})
    reviewed_snapshot = deepcopy(reviewed_graph)
    admitted_snapshot = deepcopy(graph)
    condition_snapshot = deepcopy(condition_data)

    def graph_admission(candidate):
        return bool(candidate == admitted_snapshot and candidate == reviewed_snapshot)

    def condition_validator(coordinates, condition):
        if condition.data != condition_snapshot:
            raise ValueError('condition differs from the declared snapshot')
        if adapter.validate_start(coordinates, condition) is not None:
            raise ValueError('adapter.validate_start must return None on success')
        if condition.data != condition_snapshot:
            raise ValueError('condition validation must not mutate condition data')
        return True

    endpoint = generate_fixed_graph(
        graph=graph, start=normalized_start.coordinates, condition_data=condition_data,
        velocity=adapter, steps=steps, method=method,
        graph_admission=graph_admission, condition_validator=condition_validator)
    endpoint_diagnostic = diagnose_stereo_endpoint(endpoint, **diagnostic_arguments)
    return AssemblyChiralPipelineResult('integration_completed', terminal, admission,
                                        start_diagnostic, endpoint,
                                        endpoint_diagnostic, sink.records)
