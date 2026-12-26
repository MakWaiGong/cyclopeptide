"""Experimental two-path CFM loss for the orientation-conditioned model.

This module does not perform formal admission, data loading or splitting,
training, optimization, or checkpointing. A condition is a caller-supplied
snapshot, not evidence of its provenance, chemical correctness or absence of
endpoint leakage. No alias or value check can establish those properties.
"""

from collections import Counter
from dataclasses import dataclass, fields
import math

import torch

from .torch_chiral_velocity import TorchChiralAtomVelocity
from .torch_velocity import _finite, _float_like, _indices, _tensor


@dataclass(frozen=True, eq=False)
class ChiralCondition:
    """Shared single-graph condition, defensively copied and structurally checked.

    Field bindings are frozen, but PyTorch tensors themselves are mutable. The
    constructor clones them and the loss takes another validated snapshot per
    call; do not mutate them concurrently. This is not an adversarial immutable
    object or a security boundary. No condition is constructed from endpoints.
    Categorical upper bounds are checked by the model against its vocabulary.
    Unselected target rows are ignored, as in the model.
    """

    atom_types: torch.Tensor
    bond_index: torch.Tensor
    bond_types: torch.Tensor
    target_coordinates: torch.Tensor
    target_elements: torch.Tensor
    target_residues: torch.Tensor
    interface_mask: torch.Tensor
    tetrahedra: torch.Tensor
    target_sign: torch.Tensor

    def __post_init__(self):
        for field in fields(self):
            value = _tensor(getattr(self, field.name), field.name)
            object.__setattr__(self, field.name, value.clone())
        atoms = self.atom_types
        if atoms.dtype != torch.long or atoms.ndim != 1 or not atoms.numel():
            raise ValueError('atom_types must be long [N] with N>0')
        device, n = atoms.device, atoms.numel()
        if (atoms < 0).any().item():
            raise ValueError('atom_types must be nonnegative')
        edges = self.bond_index
        if edges.ndim != 2 or edges.shape[0] != 2:
            raise ValueError('bond_index must have shape [2,E]')
        e = edges.shape[1]
        _indices(edges, 'bond_index', device, (2, e), n)
        if (self.bond_types.dtype != torch.long or self.bond_types.device != device or
                tuple(self.bond_types.shape) != (e,) or
                (self.bond_types < 0).any().item()):
            raise ValueError('bond_types must be nonnegative long [E] on the graph device')
        if e and ((edges[0] == edges[1]).any().item() or
                  torch.unique(torch.sort(edges, dim=0).values, dim=1).shape[1] != e):
            raise ValueError('bonds must be distinct undirected non-self edges')
        target = self.target_coordinates
        if (not target.is_floating_point() or target.device != device or
                target.ndim != 2 or target.shape[1] != 3):
            raise ValueError('target_coordinates must be floating [M,3] on the graph device')
        m = target.shape[0]
        mask = self.interface_mask
        if (mask.dtype != torch.bool or mask.device != device or
                tuple(mask.shape) != (m,) or not mask.any().item()):
            raise ValueError('interface_mask must select target atoms on the graph device')
        _finite(target[mask], 'selected target_coordinates')
        for name in ('target_elements', 'target_residues'):
            value = getattr(self, name)
            if (value.dtype != torch.long or value.device != device or
                    tuple(value.shape) != (m,) or (value[mask] < 0).any().item()):
                raise ValueError(f'{name} must be long [M] with nonnegative selected entries')
        tetra = self.tetrahedra
        if tetra.ndim != 2 or tetra.shape[1] != 4:
            raise ValueError('tetrahedra must have shape [K,4]')
        k = tetra.shape[0]
        _indices(tetra, 'tetrahedra', device, (k, 4), n)
        sign = self.target_sign
        if (sign.dtype != torch.long or sign.device != device or tuple(sign.shape) != (k,) or
                ((sign != -1) & (sign != 1)).any().item()):
            raise ValueError('target_sign must be long [K] with entries -1 or 1')
        if k:
            ordered = tetra.sort(dim=1).values
            if ((ordered[:, 1:] == ordered[:, :-1]).any().item() or
                    torch.unique(tetra[:, 0]).numel() != k):
                raise ValueError('tetrahedra require distinct atoms and unique centers')


@dataclass(frozen=True, eq=False)
class ChiralLosses:
    """Differentiable scalar losses and per-center intermediate geometry masks."""

    glob: torch.Tensor
    repair: torch.Tensor
    total: torch.Tensor
    glob_valid: torch.Tensor
    repair_valid: torch.Tensor


def chiral_cfm_loss(model, *, condition, vocabularies, bond_categories,
                    start_global, endpoint_global, t_global,
                    start_repair, endpoint_repair, t_repair, retained_mask, alpha):
    """Compute two 3N velocity MSEs and their explicit alpha-weighted mixture.

    All four coordinate tensors are floating [N,3], N>0, same dtype/device and
    atom order; times are scalar floating tensors in [0,1] of that dtype/device.
    ``vocabularies`` is a dict with exactly the four model mappings ``atoms``,
    ``bonds``, ``target_elements`` and ``target_residues``. It must match the
    model's previously bound mappings exactly. ``bond_categories`` is the
    explicit numeric-order-to-bond-category mapping, also previously bound to
    the model and required to match. Actual bond IDs must belong to the mapped
    categories. These checks cannot authenticate each bond's true numeric order,
    the semantics of sample IDs, or their provenance. A direct call does not
    accept or check a PairedChiralSample encoding binding; the caller must ensure
    that every tensor's encoding and coordinate unit match the model declaration.
    ``alpha`` is a finite Python int/float (not bool) in [0,1]. Repair must have
    both retained and new atoms, as in the existing CFM loss. Retained positions
    come from the actual repair start; global has an empty retained mask. Neither
    mask freezes coordinates. Both branches are evaluated even when alpha is 0
    or 1. All losses retain autograd history; exceptions propagate.

    Even when called directly with a ChiralCondition, before either forward
    pass this function rejects complete exact inclusion of either endpoint in
    the selected target rows, counting duplicate coordinate rows in model dtype.
    This is only a local heuristic: it cannot authenticate provenance or detect
    partial, transformed or encoded leakage, and may conservatively reject
    coincidental complete matches.

    Returned [K] bool masks describe geometry at each interpolated position in
    the condition's tetrahedron order, not endpoint chirality or a pass/fail
    result. Degenerate intermediate centers are allowed and masked by the model.
    The shared snapshot cannot establish chemical correctness, common atom
    identity, units, input provenance or absence of derived/encoded leakage.
    This experimental function assumes trusted, unmodified model code and no
    concurrent mutation: exact model type is not a defense against hooks or
    monkeypatching. It is not a sandbox or formal admission mechanism.
    """
    if type(model) is not TorchChiralAtomVelocity:
        raise TypeError('model must be a TorchChiralAtomVelocity')
    if type(condition) is not ChiralCondition:
        raise TypeError('condition must be a ChiralCondition')
    keys = ('atoms', 'bonds', 'target_elements', 'target_residues')
    if (type(vocabularies) is not dict or set(vocabularies) != set(keys) or
            any(type(vocabularies[key]) is not dict for key in keys)):
        raise ValueError('vocabularies must contain the four explicit mappings')
    vocabularies = {key: dict(vocabularies[key]) for key in keys}
    state = model.get_extra_state()
    bound = state['vocabularies']
    if bound is None:
        raise ValueError('model vocabularies must already be bound')
    model.check_vocabularies(**vocabularies)
    if bound != vocabularies:
        raise ValueError('vocabularies do not match model binding')
    if type(bond_categories) is not dict:
        raise ValueError('bond_categories must be an explicit mapping')
    bond_categories = dict(bond_categories)
    bound_categories = state['bond_categories']
    if bound_categories is None:
        raise ValueError('model bond categories must already be bound')
    model.check_bond_categories(bond_categories)
    if bound_categories != bond_categories:
        raise ValueError('bond categories do not match model binding')
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise TypeError('alpha must be a finite real number')
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError('alpha must be in [0,1]')
    _tensor(start_global, 'start_global')
    if (not start_global.is_floating_point() or start_global.ndim != 2 or
            start_global.shape[1] != 3 or not start_global.shape[0]):
        raise ValueError('start_global must be floating [N,3] with N>0')
    _finite(start_global, 'start_global')
    shape = tuple(start_global.shape)
    for value, name in ((endpoint_global, 'endpoint_global'),
                        (start_repair, 'start_repair'),
                        (endpoint_repair, 'endpoint_repair')):
        _float_like(value, name, start_global, shape)
    for time, name in ((t_global, 't_global'), (t_repair, 't_repair')):
        _float_like(time, name, start_global, ())
        if not 0 <= time.item() <= 1:
            raise ValueError(f'{name} must be in [0,1]')
    _tensor(retained_mask, 'retained_mask')
    n = shape[0]
    if (retained_mask.dtype != torch.bool or retained_mask.device != start_global.device or
            tuple(retained_mask.shape) != (n,)):
        raise ValueError('retained_mask must be bool [N] on the coordinates device')
    if not retained_mask.any().item() or retained_mask.all().item():
        raise ValueError('repair mask must contain retained and new atoms')
    # Revalidate a private snapshot: the frozen container cannot freeze tensors.
    shared = ChiralCondition(**{field.name: getattr(condition, field.name)
                                for field in fields(ChiralCondition)})
    if (shared.atom_types.shape[0] != n or shared.atom_types.device != start_global.device or
            shared.target_coordinates.dtype != start_global.dtype):
        raise ValueError('condition must match the coordinate count, dtype and device')
    parameter = model.atom_embedding.weight
    if start_global.dtype != parameter.dtype or start_global.device != parameter.device:
        raise ValueError('coordinates must match model dtype and device')
    # Compare only the selected, validated snapshot values visible to the model.
    # Counter subtraction preserves duplicate multiplicities for each endpoint.
    selected = shared.target_coordinates[shared.interface_mask]
    target_rows = Counter(tuple(row) for row in selected.detach().cpu().tolist())
    for endpoint, name in ((endpoint_global, 'endpoint_global'),
                           (endpoint_repair, 'endpoint_repair')):
        endpoint_rows = Counter(tuple(row) for row in endpoint.detach().cpu().tolist())
        if not (endpoint_rows - target_rows):
            raise ValueError(f'selected target contains every {name} coordinate in model dtype')
    # Check only target rows that the model is permitted to inspect. Membership
    # detects unused embedding IDs, but cannot authenticate what an ID means.
    encoded = (
        ('atoms', shared.atom_types),
        ('bonds', shared.bond_types),
        ('target_elements', shared.target_elements[shared.interface_mask]),
        ('target_residues', shared.target_residues[shared.interface_mask]),
    )
    for key, values in encoded:
        if not set(values.detach().cpu().tolist()) <= set(vocabularies[key].values()):
            raise ValueError(f'{key} contains an ID absent from the bound vocabulary')
    allowed_bond_ids = {vocabularies['bonds'][name] for name in bond_categories.values()}
    if not set(shared.bond_types.detach().cpu().tolist()) <= allowed_bond_ids:
        raise ValueError('bond_types contains an ID absent from the bound bond categories')

    def branch(start, endpoint, time, mode, mask):
        position = (1 - time) * start + time * endpoint
        expected = endpoint - start
        _finite(position, f'{mode} interpolated coordinates')
        _finite(expected, f'{mode} target velocity')
        # Independent clones give each call the same validated condition values.
        common = {field.name: getattr(shared, field.name).clone()
                  for field in fields(ChiralCondition)}
        velocity, valid = model(position, t=time, mode=mode,
                                retained_positions=start.clone(), retained_mask=mask.clone(),
                                **common)
        _float_like(velocity, f'{mode} velocity', start_global, shape)
        _tensor(valid, f'{mode} valid')
        if (valid.dtype != torch.bool or valid.device != start_global.device or
                tuple(valid.shape) != (shared.tetrahedra.shape[0],)):
            raise ValueError(f'{mode} geometry mask must be bool [K] on the coordinates device')
        loss = ((velocity - expected) ** 2).mean()
        _finite(loss, f'{mode} loss')
        return loss, valid

    empty = torch.zeros(n, dtype=torch.bool, device=start_global.device)
    glob, glob_valid = branch(start_global, endpoint_global, t_global, 'glob', empty)
    repair, repair_valid = branch(start_repair, endpoint_repair, t_repair, 'repair', retained_mask)
    total = (1 - alpha) * glob + alpha * repair
    _finite(total, 'total loss')
    return ChiralLosses(glob, repair, total, glob_valid, repair_valid)
