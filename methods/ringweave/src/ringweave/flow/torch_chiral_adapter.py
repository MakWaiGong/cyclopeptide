"""Experimental inference bridge for the native chiral velocity model.

This is not a formal admission gate, chemical validator, provenance checker, or
security boundary. The caller must obtain independent chemical review of the
exact graph, ordered tetrahedra and signs, and must ensure target and retained
inputs are available at inference without endpoint/contact/label leakage. A
``verified`` status and an evidence string are only caller assertions.

The adapter binds a complete structural graph and StereoCondition by value, not
object identity or the caller's graph_identity string; this survives the copies
made by inference and integrate. It checks actual indexed rows, bonds, adjacency,
and ordered declarations, but cannot authenticate their origin or the claimed
coordinate correspondence. Unit/frame equality compares declarations only.

Condition data must be exactly ``mode``, ``target`` (TypedTarget), ``stereo``
(StereoCondition), and ``retained_positions`` (dict of atom row to initial
position, explicitly empty in glob mode). Only selected target coordinates,
elements and residue types reach the model. The caller explicitly maps numeric
bond orders to named string categories; no bond category is inferred. The other
three vocabularies use graph atom element and target element/residue strings.
Bind all four vocabularies and the complete numeric-order mapping on the model
before constructing this adapter; equality is checked on every call. The three
geometry mask thresholds are snapshotted at construction and checked per call.
This does not freeze model weights or protect against concurrent modification.

The caller must explicitly supply the required center indices. Their nonempty
set must equal the declared center set throughout the integration; this is only
a caller declaration, not proof of the full set of chemical stereocenters.
Independent chemical review is still required.

Every successful model evaluation appends its time, ordered tetrahedra, signs
and geometry-validity mask to the explicitly supplied ChiralDiagnosticSink.
The velocity callback is therefore *not pure*. The sink belongs outside the
condition: it is never passed as graph_admission or condition_validator, which
must remain pure. Allocate a separate sink for each integration and preserve it
even on failure; records are per successful forward evaluation (RK4 has four
per step), not endpoint evaluations or proof of chemical validity or of a
completed integration. Concurrent use is not supported. This bridge runs
without autograd and does not set model eval mode.
"""

from copy import deepcopy
from math import isfinite

import torch

from .core import FlowCondition, _coordinates, _time
from .stereo_condition import StereoCondition
from .torch_chiral_velocity import TorchChiralAtomVelocity
from .training_data import _graph
from .typed_target import TypedTarget


# A strict convention, not an R/S-to-sign conversion.
DIRECTION_SEMANTICS = 'sign((a-o) dot ((b-o) cross (c-o)))'


class ChiralDiagnosticSink:
    """Explicitly stateful per-integration sink; records survive failed runs.

    ``records`` is an immutable snapshot of (time, tetrahedra, signs, valid),
    one record per successful forward with a valid mask, not an endpoint check.
    Earlier records remain when a later evaluation or integration fails. A mask
    describes numerical geometry only. Do not share between concurrent
    integrations; the caller owns separation and retention of run records.
    """

    def __init__(self):
        self._records = []

    @property
    def records(self):
        return tuple(self._records)

    def _record(self, time, tetrahedra, signs, valid):
        self._records.append((time, tetrahedra, signs, valid))


class TorchChiralVelocityAdapter:
    """Bind one reviewed-by-caller graph/declaration to a model and sink.

    ``graph`` and ``stereo`` must be the exact structural content reviewed
    independently by the caller, not just matching identity strings. This
    comparison does not itself establish that such a review took place. Each
    graph atom must have a unique (unit, name) identity in the bound snapshot.
    ``required_center_indices`` is an explicit caller-declared set, not an
    independently established complete set of chemical centers. The input
    coordinate rows still need independent correspondence checking.
    """

    def __init__(self, model, *, graph, stereo, coordinate_unit, coordinate_frame,
                 atoms, bonds, target_elements, target_residues, bond_categories,
                 required_center_indices, sink):
        if type(model) is not TorchChiralAtomVelocity:
            raise ValueError('model must be a TorchChiralAtomVelocity')
        if type(sink) is not ChiralDiagnosticSink:
            raise ValueError('an explicit ChiralDiagnosticSink is required')
        if type(coordinate_unit) is not str or not coordinate_unit.strip():
            raise ValueError('coordinate_unit must be a nonblank string')
        if type(coordinate_frame) is not str or not coordinate_frame.strip():
            raise ValueError('coordinate_frame must be a nonblank string')
        if model.coordinate_unit != coordinate_unit:
            raise ValueError('model and declared coordinate units differ')
        if type(stereo) is not StereoCondition:
            raise ValueError('stereo must be a StereoCondition')
        bound_graph = _graph(graph, stereo.atom_count)
        identities = [(atom.unit, atom.name) for atom in bound_graph.atoms]
        if (any(not unit.strip() or not name.strip() for unit, name in identities)
                or len(set(identities)) != len(identities)):
            raise ValueError('graph requires unique nonblank (unit, name) atom identities')
        if (type(required_center_indices) not in (tuple, list) or
                not required_center_indices or
                any(type(i) is not int or not 0 <= i < stereo.atom_count
                    for i in required_center_indices) or
                len(set(required_center_indices)) != len(required_center_indices)):
            raise ValueError('required_center_indices must be nonempty unique atom indices')
        self._required_centers = frozenset(required_center_indices)
        self._check_stereo(bound_graph, stereo, self._required_centers)
        self.model = model
        self._graph = bound_graph
        self._stereo = deepcopy(stereo)
        self._unit = coordinate_unit
        self._frame = coordinate_frame
        self._sink = sink
        self._vocabularies = deepcopy(dict(atoms=atoms, bonds=bonds,
                                           target_elements=target_elements,
                                           target_residues=target_residues))
        if (type(bond_categories) is not dict or
                any(type(order) not in (int, float) or order not in (1, 1.5, 2, 3)
                    or type(category) is not str or not category.strip()
                    for order, category in bond_categories.items()) or
                len(set(bond_categories.values())) != len(bond_categories)):
            raise ValueError('bond_categories must map supported numeric orders to unique strings')
        self._bond_categories = dict(bond_categories)
        state = model.get_extra_state()
        if type(state.get('version')) is not int or state['version'] != 2:
            raise ValueError('model metadata must use bond-binding version 2')
        self._thresholds = tuple(state[name] for name in ('length_eps', 'area_eps', 'volume_eps'))
        if (any(type(value) not in (int, float) or not isfinite(value) or value <= 0
                for value in self._thresholds) or self._thresholds[2] >= 1):
            raise ValueError('model geometry thresholds must be valid')
        self._check_vocabularies()
        self._check_bond_categories(bound_graph)

    @staticmethod
    def _check_stereo(graph, stereo, required_centers):
        if not stereo.centers:
            raise ValueError('at least one explicitly reviewed stereo center is required')
        if {row.center for row in stereo.centers} != required_centers:
            raise ValueError('stereo centers must exactly match required_center_indices')
        edges = {frozenset((bond.first, bond.second)) for bond in graph.bonds}
        for row in stereo.centers:
            if (row.review_status != 'verified' or type(row.direction) is not int
                    or row.direction not in (-1, 1)):
                raise ValueError('each center requires a nonzero reviewed direction declaration')
            if row.direction_semantics != DIRECTION_SEMANTICS:
                raise ValueError('direction semantics must explicitly match the model convention')
            if any(frozenset((row.center, neighbor)) not in edges for neighbor in row.neighbors):
                raise ValueError('every declared tetrahedron neighbor must be adjacent to its center')

    def _check_vocabularies(self):
        if self.model.coordinate_unit != self._unit:
            raise ValueError('model coordinate unit changed')
        state = self.model.get_extra_state()
        thresholds = tuple(state[name] for name in ('length_eps', 'area_eps', 'volume_eps'))
        if any(type(current) is not type(bound) or current != bound
               for current, bound in zip(thresholds, self._thresholds)):
            raise ValueError('model geometry thresholds changed since adapter binding')
        # check_vocabularies validates but accepts an unbound model: check the
        # actual frozen binding first, including after a checkpoint reload.
        if state.get('vocabularies') is None:
            raise ValueError('model vocabularies must already be bound')
        if state['vocabularies'] != self._vocabularies:
            raise ValueError('model vocabulary binding does not match the adapter')
        self.model.check_vocabularies(**self._vocabularies)

    def _check_bond_categories(self, graph):
        state = self.model.get_extra_state()
        if type(state.get('version')) is not int or state['version'] != 2:
            raise ValueError('model metadata must use bond-binding version 2')
        if state.get('bond_categories') is None:
            raise ValueError('model bond categories must already be bound')
        if state['bond_categories'] != self._bond_categories:
            raise ValueError('model bond category binding does not match the adapter')
        self.model.check_bond_categories(self._bond_categories)
        if any(category not in self._vocabularies['bonds']
               for category in self._bond_categories.values()):
            raise ValueError('bond category is absent from the bound vocabulary')
        if any(bond.order not in self._bond_categories for bond in graph.bonds):
            raise ValueError('each actual bond order requires an explicit category')

    def _inputs(self, coordinates, condition):
        self._check_vocabularies()
        x = _coordinates(coordinates, 'coordinates')
        if type(condition) is not FlowCondition or type(condition.data) is not dict:
            raise ValueError('condition must be a FlowCondition with a plain dict')
        data = condition.data
        if set(data) != {'mode', 'target', 'stereo', 'retained_positions'}:
            raise ValueError('condition data has missing or unexpected fields')
        graph = _graph(condition.graph, len(x))
        if graph != self._graph:
            raise ValueError('actual AtomGraph differs from the bound graph snapshot')
        self._check_bond_categories(graph)
        stereo = data['stereo']
        if type(stereo) is not StereoCondition or stereo != self._stereo:
            raise ValueError('stereo declarations differ from the bound ordered snapshot')
        self._check_stereo(graph, stereo, self._required_centers)
        target = data['target']
        if type(target) is not TypedTarget:
            raise ValueError('target must be a TypedTarget')
        if target.coordinate_unit != self._unit or target.coordinate_frame != self._frame:
            raise ValueError('target unit/frame differs from the declared coordinate unit/frame')
        mode = data['mode']
        if type(mode) is not str or mode not in ('glob', 'repair'):
            raise ValueError('mode must be glob or repair')
        retained = data['retained_positions']
        if type(retained) is not dict:
            raise ValueError('retained_positions must be an explicit dict')
        if any(type(i) is not int or not 0 <= i < len(x) for i in retained):
            raise ValueError('retained atom indices must be in range')
        if mode == 'glob' and retained:
            raise ValueError('glob mode requires empty retained_positions')
        if mode == 'repair' and not 0 < len(retained) < len(x):
            raise ValueError('repair requires retained and non-retained atom rows')
        retained = {i: _coordinates((point,), 'retained position')[0]
                    for i, point in retained.items()}
        selected = [i for i, enabled in enumerate(target.interface_mask) if enabled]
        if not selected:
            raise ValueError('target interface must select at least one row')
        try:
            atom_ids = [self._vocabularies['atoms'][a.element] for a in graph.atoms]
            bond_ids = [self._vocabularies['bonds'][self._bond_categories[b.order]] for b in graph.bonds]
            elements = [self._vocabularies['target_elements'][target.elements[i]] for i in selected]
            residues = [self._vocabularies['target_residues'][target.residue_types[i]] for i in selected]
        except KeyError as error:
            raise ValueError(f'missing vocabulary entry: {error.args[0]!r}') from None
        return x, graph, stereo, target, selected, mode, retained, atom_ids, bond_ids, elements, residues

    def validate_start(self, coordinates, condition):
        """Validate retained positions against start, without recording an event."""
        x, _, _, _, _, _, retained, _, _, _, _ = self._inputs(coordinates, condition)
        if any(x[i] != position for i, position in retained.items()):
            raise ValueError('retained positions must match their start rows')

    def _encode(self, inputs):
        """Encode previously validated inputs identically for inference and training."""
        (x, graph, stereo, target, selected, mode, retained, atom_ids,
         bond_ids, elements, residues) = inputs
        parameter = self.model.atom_embedding.weight
        device, dtype = parameter.device, parameter.dtype
        long = lambda value: torch.tensor(value, device=device, dtype=torch.long)
        floating = lambda value: torch.tensor(value, device=device, dtype=dtype)
        tetrahedra = tuple((row.center,) + row.neighbors for row in stereo.centers)
        signs = tuple(row.direction for row in stereo.centers)
        shared = dict(
            atom_types=long(atom_ids),
            bond_index=long([(bond.first, bond.second) for bond in graph.bonds]).reshape(-1, 2).T.contiguous(),
            bond_types=long(bond_ids),
            target_coordinates=floating([target.coordinates[i] for i in selected]),
            target_elements=long(elements), target_residues=long(residues),
            interface_mask=torch.ones(len(selected), device=device, dtype=torch.bool),
            tetrahedra=long(tetrahedra), target_sign=long(signs))
        retained_mask = torch.tensor([i in retained for i in range(len(x))],
                                     device=device, dtype=torch.bool)
        retained_rows = floating([retained.get(i, (0.0, 0.0, 0.0)) for i in range(len(x))])
        return shared, retained_rows, retained_mask, tetrahedra, signs

    def __call__(self, coordinates, time, condition):
        inputs = self._inputs(coordinates, condition)
        time = _time(time)
        x, _, _, _, _, mode, _, _, _, _, _ = inputs
        shared, retained_rows, retained_mask, tetrahedra, signs = self._encode(inputs)
        parameter = self.model.atom_embedding.weight
        floating = lambda value: torch.tensor(value, device=parameter.device, dtype=parameter.dtype)
        with torch.no_grad():
            result, valid = self.model(
                floating(x), shared['atom_types'], shared['bond_index'], shared['bond_types'],
                shared['target_coordinates'], shared['target_elements'], shared['target_residues'],
                shared['interface_mask'], floating(time), mode, retained_rows, retained_mask,
                shared['tetrahedra'], shared['target_sign'])
        if (not isinstance(valid, torch.Tensor) or valid.dtype != torch.bool or
                tuple(valid.shape) != (len(tetrahedra),)):
            raise ValueError('model returned an invalid geometry-validity mask')
        # Record immediately after a valid forward result, even if a later
        # velocity conversion or integrator stage rejects the evaluation.
        validity = tuple(valid.detach().cpu().tolist())
        self._sink._record(time, tetrahedra, signs, validity)
        velocity = _coordinates(result.detach().cpu().tolist(), 'velocity')
        if len(velocity) != len(x):
            raise ValueError('model velocity atom count differs from input')
        return velocity
