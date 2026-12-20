"""Explicit, experimental bridge from two flow conditions to a training pair.

The caller supplies one pair per source, its endpoint, times, identities and
coordinate correspondence. No replica is chosen, noise generated, data fetched,
or endpoint-derived stereochemical label constructed here. Equality of the
caller declarations does not establish provenance, absence of leakage, chemical
correctness, or a shared physical coordinate frame. This is not admission.
"""

from collections import Counter

import torch

from ..chemistry.coordinates import BoundCoordinates
from .chiral_encoding_binding import ChiralEncodingBinding
from .core import _coordinates, _time
from .torch_chiral_adapter import TorchChiralVelocityAdapter
from .torch_chiral_loss import ChiralCondition
from .torch_chiral_training import PairedChiralSample
from .training_data import _graph


def build_paired_chiral_sample(adapter, *, source_id, parent_id,
                               condition_global, condition_repair,
                               start_global, start_repair, endpoint,
                               t_global, t_repair,
                               raw_endpoint_order_matches_graph=None):
    """Encode one explicitly supplied global/repair pair with a shared endpoint.

    Both conditions must match the adapter binding and each other in actual graph,
    target and ordered stereo declarations. Their modes must respectively be
    ``glob`` and ``repair``; repair retained positions must equal its start rows.
    A BoundCoordinates endpoint must carry the same actual graph by value. For
    raw endpoint rows the caller must explicitly pass
    ``raw_endpoint_order_matches_graph=True``; this assertion is not verified.
    Units and frames are declarations checked against both targets and the
    adapter, not a verification or conversion of the supplied coordinate rows.
    The full target is checked for exact inclusion of all endpoint coordinates,
    including duplicate counts, even though only selected rows reach the model.
    A second check compares the model-dtype endpoint with the selected target
    rows after conversion, accounting for rounding and duplicate counts. These
    narrow guards cannot detect partial, transformed or encoded leakage; they
    also conservatively reject coincidental complete matches.

    The caller must enforce uniqueness across calls (one pair per source) and
    verify all data access, split, provenance and chemistry requirements. This
    function does not execute the model or write its diagnostic sink. Returned
    tensors are independent no-grad leaves but remain mutable. The returned
    encoding binding independently snapshots the adapter's unit, vocabularies
    and bond categories and checks them against the model's own declarations.
    These are declarations, not proof of the tensor values or their provenance.
    Callbacks are trusted and concurrent use is unsupported.
    """
    if type(adapter) is not TorchChiralVelocityAdapter:
        raise ValueError('adapter must be a TorchChiralVelocityAdapter')
    for value, name in ((source_id, 'source_id'), (parent_id, 'parent_id')):
        if type(value) is not str or not value.strip():
            raise ValueError(f'{name} must be a nonblank string')
    global_inputs = adapter._inputs(start_global, condition_global)
    repair_inputs = adapter._inputs(start_repair, condition_repair)
    xg, graph_g, stereo_g, target_g, _, mode_g, _, _, _, _, _ = global_inputs
    xr, graph_r, stereo_r, target_r, _, mode_r, retained, _, _, _, _ = repair_inputs
    if mode_g != 'glob' or mode_r != 'repair':
        raise ValueError('conditions must have glob and repair modes respectively')
    if graph_g != graph_r or stereo_g != stereo_r or target_g != target_r:
        raise ValueError('pair must share the actual graph, target and stereo declarations')
    if any(xr[i] != position for i, position in retained.items()):
        raise ValueError('retained positions must match their repair start rows')
    if isinstance(endpoint, BoundCoordinates):
        endpoint_graph = _graph(endpoint.graph, len(xg))
        if endpoint_graph != graph_g:
            raise ValueError('bound endpoint graph differs from the pair graph')
        endpoint = endpoint.coordinates
    elif raw_endpoint_order_matches_graph is not True:
        raise ValueError('raw endpoint requires an explicit graph-order assertion')
    endpoint = _coordinates(endpoint, 'endpoint')
    if len(endpoint) != len(xg) or len(xr) != len(xg):
        raise ValueError('starts and endpoint must match the graph atom count')
    if not (Counter(endpoint) - Counter(target_g.coordinates)):
        raise ValueError('target contains every clean endpoint coordinate')
    t_global, t_repair = _time(t_global), _time(t_repair)
    encoding_binding = ChiralEncodingBinding(
        coordinate_unit=adapter._unit, vocabularies=adapter._vocabularies,
        bond_categories=adapter._bond_categories)
    model_state = adapter.model.get_extra_state()
    model_binding = ChiralEncodingBinding(
        coordinate_unit=model_state['coordinate_unit'],
        vocabularies=model_state['vocabularies'],
        bond_categories=model_state['bond_categories'])
    if encoding_binding != model_binding:
        raise ValueError('adapter encoding binding does not match the model binding')
    shared, _, _, _, _ = adapter._encode(global_inputs)
    _, _, retained_mask, _, _ = adapter._encode(repair_inputs)
    parameter = adapter.model.atom_embedding.weight
    if not parameter.is_floating_point():
        raise ValueError('model coordinates require a floating-point dtype')

    def floating(value, name):
        result = torch.tensor(value, device=parameter.device, dtype=parameter.dtype)
        if not torch.isfinite(result).all().item():
            raise ValueError(f'{name} is non-finite in model dtype')
        return result

    condition = ChiralCondition(**shared)
    endpoint_tensor = floating(endpoint, 'endpoint')
    # Compare the values actually representable in the model dtype, not just
    # source coordinates, without converting any unselected target rows.
    endpoint_rows = (tuple(row) for row in endpoint_tensor.detach().cpu().tolist())
    target_rows = (tuple(row) for row in
                   condition.target_coordinates.detach().cpu().tolist())
    if not (Counter(endpoint_rows) - Counter(target_rows)):
        raise ValueError('selected target contains every endpoint coordinate in model dtype')
    return PairedChiralSample(
        source_id=source_id, parent_id=parent_id, condition=condition,
        start_global=floating(xg, 'start_global'), start_repair=floating(xr, 'start_repair'),
        endpoint=endpoint_tensor, t_global=floating(t_global, 't_global'),
        t_repair=floating(t_repair, 't_repair'), retained_mask=retained_mask,
        encoding_binding=encoding_binding)
