"""Differentiable single-graph atom velocity prototype (no batching).

All coordinates share the target reference frame. Bond entries are undirected,
listed once each; target points are an untyped interface, not a protein model.
The network is O(3)-equivariant, so it cannot encode chirality by itself.
This module does not validate chemistry, generate graphs, or integrate flows.
"""

import math

import torch
from torch import nn


def _tensor(value, name):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a Tensor")
    return value


def _finite(value, name):
    if not torch.isfinite(value).all().item():
        raise ValueError(f"{name} must be finite")


def _float_like(value, name, reference, shape=None):
    _tensor(value, name)
    if not value.is_floating_point():
        raise TypeError(f"{name} must have floating dtype")
    if value.dtype != reference.dtype or value.device != reference.device:
        raise ValueError(f"{name} must match coordinates dtype and device")
    if shape is not None and tuple(value.shape) != shape:
        raise ValueError(f"{name} has invalid shape")
    _finite(value, name)


def _indices(value, name, device, shape, upper):
    _tensor(value, name)
    if value.dtype != torch.long:
        raise TypeError(f"{name} must have dtype torch.long")
    if value.device != device or tuple(value.shape) != shape:
        raise ValueError(f"{name} has invalid shape or device")
    if value.numel() and ((value < 0).any().item() or (value >= upper).any().item()):
        raise ValueError(f"{name} contains an out-of-range index")


def _mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, outputs))


class TorchAtomVelocity(nn.Module):
    """Learn scalar messages from graph, interface and retained positions.

    ``coordinates`` [N,3], ``atom_types`` [N] and ``bond_types`` [E] use
    categorical indices; ``bond_index`` [2,E] lists each undirected bond once.
    ``interface`` is [M,3], M>0, ``t`` is a scalar float Tensor in [0,1],
    ``mode`` is 'glob' or 'repair', and retained positions/mask are [N,3]/[N].
    The mask indicates available source positions, never frozen atoms. Positions
    outside the mask are ignored. ``glob`` requires an all-false mask.
    Use one molecule per call: there is no implicit cross-sample information.
    """

    def __init__(self, num_atom_types, num_bond_types, hidden=32):
        super().__init__()
        for value, name in ((num_atom_types, 'num_atom_types'),
                            (num_bond_types, 'num_bond_types'), (hidden, 'hidden')):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.num_atom_types = num_atom_types
        self.num_bond_types = num_bond_types
        self._element_vocabulary = None
        self._bond_vocabulary = None
        self.atom_embedding = nn.Embedding(num_atom_types, hidden)
        self.bond_embedding = nn.Embedding(num_bond_types, hidden)
        self.node = _mlp(hidden + 3, hidden, hidden)
        self.edge = _mlp(3 * hidden + 1, hidden, hidden)
        self.update = _mlp(2 * hidden, hidden, hidden)
        self.edge_weight = _mlp(3 * hidden + 1, hidden, 1)
        self.interface_weight = _mlp(hidden + 1, hidden, 1)
        self.retained_weight = _mlp(hidden + 1, hidden, 1)

    def bind_vocabulary(self, element_types, bond_types):
        """Bind explicit training encodings; an existing binding cannot change.

        Unbound models remain useful for low-level synthetic experiments, but
        callers must not treat their categorical IDs as semantically verified.
        State dictionaries include the binding; callers must still authenticate
        checkpoint provenance and avoid loading untrusted serialized files.
        Loading requires vocabulary state even with ``strict=False``, including
        when this module is nested in another module. Invalid vocabulary state is
        rejected before this module's parameters are copied. This is not a
        transaction: other parameter errors or an enclosing module may leave
        partial changes. Load into a fresh model and publish it only on success.
        """
        elements, bonds = self._validated_vocabularies(element_types, bond_types)
        self._element_vocabulary, self._bond_vocabulary = elements, bonds

    def _validated_vocabularies(self, element_types, bond_types):
        if not isinstance(element_types, dict) or not element_types or any(
                type(k) is not str or not k.strip() for k in element_types):
            raise ValueError('element vocabulary must contain nonempty string keys')
        if not isinstance(bond_types, dict) or not bond_types or any(
                type(k) not in (int, float) or k not in (1, 1.5, 2, 3) for k in bond_types):
            raise ValueError('bond vocabulary keys must be supported bond orders')
        for vocab, limit in ((element_types, self.num_atom_types), (bond_types, self.num_bond_types)):
            if any(type(v) is not int or not 0 <= v < limit for v in vocab.values()):
                raise ValueError('vocabulary indices are invalid')
            if len(set(vocab.values())) != len(vocab):
                raise ValueError('vocabulary indices must be unique')
        elements, bonds = dict(element_types), dict(bond_types)
        if self._element_vocabulary is not None and (
                self._element_vocabulary != elements or self._bond_vocabulary != bonds):
            raise ValueError('vocabulary does not match model binding')
        return elements, bonds

    def check_vocabulary(self, element_types, bond_types):
        if self._element_vocabulary is not None and (
                self._element_vocabulary != element_types or self._bond_vocabulary != bond_types):
            raise ValueError('vocabulary does not match model binding')

    def get_extra_state(self):
        return {'version': 1, 'elements': None if self._element_vocabulary is None else dict(self._element_vocabulary),
                'bonds': None if self._bond_vocabulary is None else dict(self._bond_vocabulary)}

    def _validated_extra_state(self, state):
        if not isinstance(state, dict) or set(state) != {'version', 'elements', 'bonds'} or state['version'] != 1:
            raise ValueError('invalid vocabulary state')
        elements, bonds = state['elements'], state['bonds']
        if elements is None and bonds is None:
            if self._element_vocabulary is not None:
                raise ValueError('cannot replace a bound vocabulary with an unbound state')
            return None, None
        return self._validated_vocabularies(elements, bonds)

    def set_extra_state(self, state):
        self._element_vocabulary, self._bond_vocabulary = self._validated_extra_state(state)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # PyTorch recursively calls this hook even when our model is a child.
        # Refuse absent or incompatible metadata before it can copy this model's
        # embeddings, including for load_state_dict(..., strict=False).
        key = prefix + '_extra_state'
        if key not in state_dict:
            raise ValueError(f'missing vocabulary state: {key}')
        self._validated_extra_state(state_dict[key])
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def forward(self, coordinates, atom_types, bond_index, bond_types, interface,
                t, mode, retained_positions, retained_mask):
        x = _tensor(coordinates, 'coordinates')
        if not x.is_floating_point():
            raise TypeError('coordinates must have floating dtype')
        if x.ndim != 2 or x.shape[1] != 3 or x.shape[0] == 0:
            raise ValueError('coordinates must have shape [N,3] with N>0')
        _finite(x, 'coordinates')
        parameter = self.atom_embedding.weight
        if x.dtype != parameter.dtype or x.device != parameter.device:
            raise ValueError('coordinates must match model dtype and device')
        n = x.shape[0]
        _indices(atom_types, 'atom_types', x.device, (n,), self.num_atom_types)
        _tensor(bond_index, 'bond_index')
        if bond_index.ndim != 2 or bond_index.shape[0] != 2:
            raise ValueError('bond_index must have shape [2,E]')
        e = bond_index.shape[1]
        _indices(bond_index, 'bond_index', x.device, (2, e), n)
        _indices(bond_types, 'bond_types', x.device, (e,), self.num_bond_types)
        if e:
            if (bond_index[0] == bond_index[1]).any().item():
                raise ValueError('self bonds are not supported')
            canonical = torch.sort(bond_index, dim=0).values
            if torch.unique(canonical, dim=1).shape[1] != e:
                raise ValueError('each undirected bond must be listed once')
        _tensor(interface, 'interface')
        if interface.ndim != 2 or interface.shape[1] != 3 or not interface.shape[0]:
            raise ValueError('interface must have shape [M,3] with M>0')
        _float_like(interface, 'interface', x)
        _float_like(t, 't', x, ())
        if not 0 <= t.item() <= 1:
            raise ValueError('t must be in [0,1]')
        if not isinstance(mode, str) or mode not in ('glob', 'repair'):
            raise ValueError("mode must be 'glob' or 'repair'")
        _float_like(retained_positions, 'retained_positions', x, (n, 3))
        _tensor(retained_mask, 'retained_mask')
        if retained_mask.dtype != torch.bool:
            raise TypeError('retained_mask must be bool')
        if retained_mask.device != x.device or tuple(retained_mask.shape) != (n,):
            raise ValueError('retained_mask has invalid shape or device')
        if mode == 'glob' and retained_mask.any().item():
            raise ValueError('global mode requires an empty retained mask')

        mask = retained_mask.to(x.dtype).unsqueeze(1)
        h = self.node(torch.cat((self.atom_embedding(atom_types), t.expand(n, 1),
                                 x.new_full((n, 1), float(mode == 'repair')), mask), dim=1))
        # Add reverse directions, preserving the undirected edge attributes.
        src = torch.cat((bond_index[0], bond_index[1]))
        dst = torch.cat((bond_index[1], bond_index[0]))
        be = self.bond_embedding(torch.cat((bond_types, bond_types)))
        displacement = x[src] - x[dst]
        distance2 = (displacement ** 2).sum(dim=-1, keepdim=True)
        edge_features = torch.cat((h[dst], h[src], be, distance2), dim=1)
        message = self.edge(edge_features)
        aggregate = torch.zeros_like(h).index_add(0, dst, message)
        degree = x.new_zeros((n, 1)).index_add(0, dst, x.new_ones((2 * e, 1))).clamp_min(1)
        h = self.update(torch.cat((h, aggregate / degree), dim=1))
        edge_features = torch.cat((h[dst], h[src], be, distance2), dim=1)
        edge_v = x.new_zeros((n, 3)).index_add(
            0, dst, self.edge_weight(edge_features) * displacement) / degree
        delta = interface.unsqueeze(0) - x.unsqueeze(1)
        dist2 = (delta ** 2).sum(dim=-1, keepdim=True)
        pair_h = h.unsqueeze(1).expand(-1, interface.shape[0], -1)
        target_v = (self.interface_weight(torch.cat((pair_h, dist2), dim=-1)) * delta).mean(dim=1)
        # Select first: subtracting an ignored extreme value can overflow and
        # inf * 0 would become NaN instead of being masked out.
        retained_delta = torch.where(retained_mask.unsqueeze(1), retained_positions, x) - x
        retained_dist2 = (retained_delta ** 2).sum(dim=-1, keepdim=True)
        retained_v = self.retained_weight(torch.cat((h, retained_dist2), dim=1)) * retained_delta
        result = edge_v + target_v + retained_v
        _finite(result, 'velocity')
        return result


def cfm_loss(model, *, start_global, start_repair, endpoint, atom_types, bond_index,
             bond_types, interface, t_global, t_repair, retained_mask, alpha):
    """Return mixed 3N-mean CFM loss; conditions never store endpoint.

    Repair source positions are taken only from ``start_repair`` and masked by
    the model. Both branch starts and endpoint must be caller-supplied same-graph
    training tensors. Like the inference adapter, repair training requires at
    least one retained atom and one new atom. This function cannot establish
    their data provenance.
    """
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise TypeError('alpha must be a finite real number')
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError('alpha must be in [0,1]')
    _tensor(start_global, 'start_global')
    if not start_global.is_floating_point() or start_global.ndim != 2 or start_global.shape[1] != 3 or not start_global.shape[0]:
        raise ValueError('start_global must be floating [N,3], N>0')
    _finite(start_global, 'start_global')
    _float_like(start_repair, 'start_repair', start_global, tuple(start_global.shape))
    _float_like(endpoint, 'endpoint', start_global, tuple(start_global.shape))
    _float_like(t_global, 't_global', start_global, ())
    _float_like(t_repair, 't_repair', start_global, ())
    _tensor(retained_mask, 'retained_mask')
    if (retained_mask.dtype != torch.bool or retained_mask.device != start_global.device or
            tuple(retained_mask.shape) != (start_global.shape[0],)):
        raise ValueError('retained_mask must be a bool vector matching the atom count and device')
    if not retained_mask.any().item() or retained_mask.all().item():
        raise ValueError('repair mask must contain retained and new atoms')
    zero_mask = torch.zeros(start_global.shape[0], dtype=torch.bool, device=start_global.device)
    common = dict(atom_types=atom_types, bond_index=bond_index, bond_types=bond_types, interface=interface)
    yg = (1 - t_global) * start_global + t_global * endpoint
    yr = (1 - t_repair) * start_repair + t_repair * endpoint
    vg = model(yg, t=t_global, mode='glob', retained_positions=start_global,
               retained_mask=zero_mask, **common)
    vr = model(yr, t=t_repair, mode='repair', retained_positions=start_repair,
               retained_mask=retained_mask, **common)
    loss_g = ((vg - (endpoint - start_global)) ** 2).mean()
    loss_r = ((vr - (endpoint - start_repair)) ** 2).mean()
    loss = (1 - alpha) * loss_g + alpha * loss_r
    _finite(loss, 'loss')
    return loss
