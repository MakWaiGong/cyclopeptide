"""Single-graph SE(3)-equivariant, orientation-conditioned velocity model.

This is an untrained model, not a stereochemical constraint or validity test.
It does not authenticate labels, vocabularies, interface provenance, units, atom
identity, connectivity or CIP assignments. In particular, a nonzero sign is not
proof of chemical review. Formal use requires independent provenance, chemical
review and binding of labels and encodings to the input graph.

All positions and the length threshold must use the explicitly declared common
coordinate unit and frame. No conversion or unit verification is performed.
The existing pure-coordinate O(3) model remains separate as an ablation.
"""

import math

import torch
from torch import nn

from .torch_velocity import _finite, _float_like, _indices, _mlp, _tensor


class TorchChiralAtomVelocity(nn.Module):
    """Learn a graph/typed-interface velocity with an oriented branch.

    All constructor arguments are required. Vocabulary and numeric bond-category
    bindings are optional metadata, not authenticated encoders; bind them
    explicitly before formal use, vocabularies first.
    One call contains one graph, no batching. ``forward`` returns velocity [N,3]
    and a bool validity mask [K] in the original tetrahedron row order.

    Tetrahedra [K,4] are (o,a,b,c), with distinct zero-based atom indices and a
    unique o per row. ``target_sign`` [K] is torch.long and must contain only
    -1 or 1: its sign is that of (a-o) dot ((b-o) cross (c-o)) in the desired
    structure, not the current geometry and not an R/S label. Changing the
    neighbor order by an odd permutation requires flipping this sign. The
    current dimensionless determinant is calculated solely from coordinates.
    Multiple centers may belong to one residue; no residue uniqueness is used.

    ``target_coordinates`` [M,3], ``target_elements`` and ``target_residues``
    [M] are caller-provided fixed categorical encodings; ``interface_mask`` [M]
    selects at least one target atom. Unselected rows are never inspected or
    encoded. ``retained_positions`` [N,3] with ``retained_mask`` [N] supplies
    optional source positions, not frozen atoms; unselected positions are not
    inspected. ``mode`` is 'glob' or 'repair'; glob requires an empty retained
    mask. ``t`` is a floating scalar in [0,1]. Bond indices [2,E] contain each
    undirected non-self edge once, bond types [E] align with that order.

    Geometry with RMS length <= length_eps, dimensionless face area <= area_eps,
    absolute dimensionless volume <= volume_eps, or unrepresentable intermediate
    geometry is masked per row. In particular a planar center is masked even
    when its three neighbors have a nonzero face area.
    The validity mask has no chemical meaning. Mask thresholds are discontinuous.
    Independently overflowed baseline features or output are rejected. No fixed
    volume target, extra volume loss, training or generation adapter is supplied.
    """

    def __init__(self, *, num_atom_types, num_bond_types, num_target_elements,
                 num_target_residues, hidden, length_eps, area_eps, volume_eps,
                 coordinate_unit):
        super().__init__()
        sizes = (num_atom_types, num_bond_types, num_target_elements,
                 num_target_residues, hidden)
        for value in sizes:
            if type(value) is not int or value <= 0:
                raise ValueError('vocabulary sizes and hidden must be positive integers')
        for value, name in ((length_eps, 'length_eps'), (area_eps, 'area_eps'),
                            (volume_eps, 'volume_eps')):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be a positive finite number')
        if volume_eps >= 1:
            raise ValueError('volume_eps must be less than 1 for normalized geometry')
        if type(coordinate_unit) is not str or not coordinate_unit.strip():
            raise ValueError('coordinate_unit must be a nonblank explicit string')
        self.num_atom_types = num_atom_types
        self.num_bond_types = num_bond_types
        self.num_target_elements = num_target_elements
        self.num_target_residues = num_target_residues
        self.hidden = hidden
        self.length_eps = float(length_eps)
        self.area_eps = float(area_eps)
        self.volume_eps = float(volume_eps)
        self.coordinate_unit = coordinate_unit
        self._vocabularies = None
        self._bond_categories = None
        self.atom_embedding = nn.Embedding(num_atom_types, hidden)
        self.bond_embedding = nn.Embedding(num_bond_types, hidden)
        self.target_element_embedding = nn.Embedding(num_target_elements, hidden)
        self.target_residue_embedding = nn.Embedding(num_target_residues, hidden)
        self.node = _mlp(hidden + 3, hidden, hidden)
        self.chiral_feature = _mlp(hidden + 1, hidden, hidden)
        self.edge = _mlp(3 * hidden + 1, hidden, hidden)
        self.update = _mlp(2 * hidden, hidden, hidden)
        self.edge_weight = _mlp(3 * hidden + 1, hidden, 1)
        self.target_weight = _mlp(3 * hidden + 1, hidden, 1)
        self.retained_weight = _mlp(hidden + 1, hidden, 1)
        self.chiral_weight = _mlp(hidden + 1, hidden, 1)

    def _validate_vocabularies(self, value):
        keys = ('atoms', 'bonds', 'target_elements', 'target_residues')
        limits = (self.num_atom_types, self.num_bond_types,
                  self.num_target_elements, self.num_target_residues)
        if type(value) is not dict or set(value) != set(keys):
            raise ValueError('vocabularies must contain the four named mappings')
        result = {}
        for key, limit in zip(keys, limits):
            mapping = value[key]
            if type(mapping) is not dict or not mapping:
                raise ValueError(f'{key} vocabulary must be a nonempty dict')
            if any(type(k) is not str or not k.strip() for k in mapping):
                raise ValueError(f'{key} vocabulary keys must be nonblank strings')
            if any(type(v) is not int or not 0 <= v < limit for v in mapping.values()):
                raise ValueError(f'{key} vocabulary indices are invalid')
            if len(set(mapping.values())) != len(mapping):
                raise ValueError(f'{key} vocabulary indices must be unique')
            result[key] = dict(mapping)
        if self._vocabularies is not None and self._vocabularies != result:
            raise ValueError('vocabularies do not match the frozen binding')
        return result

    def bind_vocabularies(self, *, atoms, bonds, target_elements, target_residues):
        """Freeze caller-declared encodings; this does not establish their origin."""
        self._vocabularies = self._validate_vocabularies(
            dict(atoms=atoms, bonds=bonds, target_elements=target_elements,
                 target_residues=target_residues))

    def check_vocabularies(self, *, atoms, bonds, target_elements, target_residues):
        """Validate explicit encodings and compare them to any existing binding."""
        self._validate_vocabularies(dict(atoms=atoms, bonds=bonds,
                                         target_elements=target_elements,
                                         target_residues=target_residues))

    def _validate_bond_categories(self, value, vocabularies):
        if vocabularies is None:
            raise ValueError('vocabularies must be bound before bond categories')
        if type(value) is not dict or not value:
            raise ValueError('bond categories must be a nonempty dict')
        if any(type(order) not in (int, float) or order not in (1, 1.5, 2, 3)
               or type(category) is not str or not category.strip()
               or category not in vocabularies['bonds']
               for order, category in value.items()):
            raise ValueError('bond categories must map supported numeric orders to bound bond categories')
        if len(set(value.values())) != len(value):
            raise ValueError('bond categories must be unique')
        result = dict(value)
        if self._bond_categories is not None and self._bond_categories != result:
            raise ValueError('bond categories do not match the frozen binding')
        return result

    def bind_bond_categories(self, bond_categories):
        """Freeze an explicit numeric-order mapping after binding vocabularies."""
        self._bond_categories = self._validate_bond_categories(
            bond_categories, self._vocabularies)

    def check_bond_categories(self, bond_categories):
        """Validate an explicit mapping and compare it to any existing binding."""
        self._validate_bond_categories(bond_categories, self._vocabularies)

    def get_extra_state(self):
        return {'version': 2, 'coordinate_unit': self.coordinate_unit,
                'length_eps': self.length_eps, 'area_eps': self.area_eps,
                'volume_eps': self.volume_eps,
                'vocabularies': None if self._vocabularies is None else
                {key: dict(value) for key, value in self._vocabularies.items()},
                'bond_categories': None if self._bond_categories is None else
                dict(self._bond_categories)}

    def _validate_extra_state(self, state):
        if (type(state) is not dict or
                set(state) != {'version', 'coordinate_unit', 'length_eps', 'area_eps',
                               'volume_eps', 'vocabularies', 'bond_categories'} or
                type(state['version']) is not int or state['version'] != 2 or
                state['coordinate_unit'] != self.coordinate_unit or
                state['length_eps'] != self.length_eps or state['area_eps'] != self.area_eps or
                state['volume_eps'] != self.volume_eps):
            raise ValueError('incompatible model metadata')
        vocabularies = state['vocabularies']
        if vocabularies is None:
            if self._vocabularies is not None:
                raise ValueError('cannot replace bound vocabularies with an unbound state')
        else:
            vocabularies = self._validate_vocabularies(vocabularies)
        bond_categories = state['bond_categories']
        if bond_categories is None:
            if self._bond_categories is not None:
                raise ValueError('cannot replace bound bond categories with an unbound state')
        else:
            bond_categories = self._validate_bond_categories(bond_categories, vocabularies)
        return vocabularies, bond_categories

    def set_extra_state(self, state):
        vocabularies, bond_categories = self._validate_extra_state(state)
        self._vocabularies = vocabularies
        self._bond_categories = bond_categories

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        key = prefix + '_extra_state'
        if key not in state_dict:
            raise ValueError(f'missing model metadata: {key}')
        self._validate_extra_state(state_dict[key])
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def forward(self, coordinates, atom_types, bond_index, bond_types,
                target_coordinates, target_elements, target_residues, interface_mask,
                t, mode, retained_positions, retained_mask, tetrahedra, target_sign):
        x = _tensor(coordinates, 'coordinates')
        if not x.is_floating_point() or x.ndim != 2 or x.shape[1] != 3 or not x.shape[0]:
            raise ValueError('coordinates must be floating [N,3] with N>0')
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
            if torch.unique(torch.sort(bond_index, dim=0).values, dim=1).shape[1] != e:
                raise ValueError('each undirected bond must be listed once')

        _tensor(target_coordinates, 'target_coordinates')
        if target_coordinates.ndim != 2 or target_coordinates.shape[1] != 3:
            raise ValueError('target_coordinates must have shape [M,3]')
        m = target_coordinates.shape[0]
        if (not target_coordinates.is_floating_point() or target_coordinates.dtype != x.dtype or
                target_coordinates.device != x.device):
            raise ValueError('target_coordinates must match coordinates dtype and device')
        _tensor(interface_mask, 'interface_mask')
        if (interface_mask.dtype != torch.bool or interface_mask.device != x.device or
                tuple(interface_mask.shape) != (m,) or not interface_mask.any().item()):
            raise ValueError('interface_mask must select at least one target atom')
        for values, name in ((target_elements, 'target_elements'), (target_residues, 'target_residues')):
            _tensor(values, name)
            if values.dtype != torch.long or values.device != x.device or tuple(values.shape) != (m,):
                raise ValueError(f'{name} must be long [M] on the coordinates device')
        target = target_coordinates[interface_mask]
        elements = target_elements[interface_mask]
        residues = target_residues[interface_mask]
        _finite(target, 'selected target_coordinates')
        _indices(elements, 'selected target_elements', x.device, (target.shape[0],), self.num_target_elements)
        _indices(residues, 'selected target_residues', x.device, (target.shape[0],), self.num_target_residues)
        _float_like(t, 't', x, ())
        if not 0 <= t.item() <= 1:
            raise ValueError('t must be in [0,1]')
        if type(mode) is not str or mode not in ('glob', 'repair'):
            raise ValueError("mode must be 'glob' or 'repair'")
        _tensor(retained_positions, 'retained_positions')
        if (not retained_positions.is_floating_point() or retained_positions.dtype != x.dtype or
                retained_positions.device != x.device or tuple(retained_positions.shape) != (n, 3)):
            raise ValueError('retained_positions must match coordinates shape, dtype and device')
        _tensor(retained_mask, 'retained_mask')
        if retained_mask.dtype != torch.bool or retained_mask.device != x.device or tuple(retained_mask.shape) != (n,):
            raise ValueError('retained_mask must be bool [N] on the coordinates device')
        if mode == 'glob' and retained_mask.any().item():
            raise ValueError('glob mode requires an empty retained mask')
        _finite(retained_positions[retained_mask], 'selected retained_positions')

        _tensor(tetrahedra, 'tetrahedra')
        if tetrahedra.ndim != 2 or tetrahedra.shape[1] != 4:
            raise ValueError('tetrahedra must have shape [K,4]')
        k = tetrahedra.shape[0]
        _indices(tetrahedra, 'tetrahedra', x.device, (k, 4), n)
        _tensor(target_sign, 'target_sign')
        if target_sign.dtype != torch.long or target_sign.device != x.device or tuple(target_sign.shape) != (k,):
            raise ValueError('target_sign must be long [K] on the coordinates device')
        if ((target_sign != -1) & (target_sign != 1)).any().item():
            raise ValueError('every target sign must be explicitly -1 or 1')
        if k:
            ordered = tetrahedra.sort(dim=1).values
            if (ordered[:, 1:] == ordered[:, :-1]).any().item():
                raise ValueError('each tetrahedron must have four distinct atoms')
            if torch.unique(tetrahedra[:, 0]).numel() != k:
                raise ValueError('each tetrahedron center must be unique')

        h = self.node(torch.cat((self.atom_embedding(atom_types), t.expand(n, 1),
                                 x.new_full((n, 1), float(mode == 'repair')),
                                 retained_mask.to(x.dtype).unsqueeze(1)), dim=1))
        valid = torch.zeros(k, dtype=torch.bool, device=x.device)
        chosen = torch.empty(0, dtype=torch.long, device=x.device)
        q_good = x.new_empty((0, 1))
        base_good = x.new_empty((0, 3))
        if k:
            # The detached probe prevents rejected, potentially non-finite
            # geometry from poisoning gradients through a zero-index mask.
            # Recompute only safe rows below with gradients enabled.
            points = x[tetrahedra].detach()
            scale = points.abs().amax(dim=(1, 2))
            scale_safe = torch.where(scale > 0, scale, torch.ones_like(scale))
            p = points / scale_safe[:, None, None]
            r = p[:, 1:] - p[:, :1]
            relative_l = torch.linalg.vector_norm(r.reshape(k, 9), dim=1) / math.sqrt(3.0)
            length = scale_safe * relative_l
            sized = torch.isfinite(length) & (length > self.length_eps) & (relative_l > 0)
            safe_l = torch.where(sized, relative_l, torch.ones_like(relative_l))
            u = r / safe_l[:, None, None]
            normal = torch.linalg.cross(u[:, 1] - u[:, 2], u[:, 0] - u[:, 2], dim=1)
            area = torch.linalg.vector_norm(normal, dim=1)
            determinant = (u[:, 0] * torch.linalg.cross(u[:, 1], u[:, 2], dim=1)).sum(dim=1)
            oriented = target_sign.to(x.dtype) * determinant
            base = target_sign.to(x.dtype).unsqueeze(1) * normal * length.unsqueeze(1)
            valid = (sized & torch.isfinite(area) & (area > self.area_eps) &
                     torch.isfinite(oriented) & (determinant.abs() > self.volume_eps) &
                     torch.isfinite(base).all(dim=1))
            chosen = torch.nonzero(valid, as_tuple=True)[0]
            if chosen.numel():
                points = x[tetrahedra[chosen]]
                scale = points.abs().amax(dim=(1, 2))
                p = points / scale[:, None, None]
                r = p[:, 1:] - p[:, :1]
                relative_l = torch.linalg.vector_norm(r.reshape(-1, 9), dim=1) / math.sqrt(3.0)
                length = scale * relative_l
                u = r / relative_l[:, None, None]
                normal = torch.linalg.cross(u[:, 1] - u[:, 2], u[:, 0] - u[:, 2], dim=1)
                determinant = (u[:, 0] * torch.linalg.cross(u[:, 1], u[:, 2], dim=1)).sum(dim=1)
                signs = target_sign[chosen].to(x.dtype)
                q_good = (signs * determinant).unsqueeze(1)
                base_good = signs.unsqueeze(1) * normal * length.unsqueeze(1)
                center = tetrahedra[chosen, 0]
                feature = self.chiral_feature(torch.cat((h[center], q_good), dim=1))
                h = h.index_add(0, center, feature)

        src = torch.cat((bond_index[0], bond_index[1]))
        dst = torch.cat((bond_index[1], bond_index[0]))
        be = self.bond_embedding(torch.cat((bond_types, bond_types)))
        displacement = x[src] - x[dst]
        distance2 = (displacement ** 2).sum(dim=-1, keepdim=True)
        _finite(distance2, 'bond squared distances')
        edge_features = torch.cat((h[dst], h[src], be, distance2), dim=1)
        aggregate = torch.zeros_like(h).index_add(0, dst, self.edge(edge_features))
        degree = x.new_zeros((n, 1)).index_add(0, dst, x.new_ones((2 * e, 1))).clamp_min(1)
        h = self.update(torch.cat((h, aggregate / degree), dim=1))
        edge_features = torch.cat((h[dst], h[src], be, distance2), dim=1)
        edge_v = x.new_zeros((n, 3)).index_add(
            0, dst, self.edge_weight(edge_features) * displacement) / degree
        delta = target.unsqueeze(0) - x.unsqueeze(1)
        dist2 = (delta ** 2).sum(dim=-1, keepdim=True)
        _finite(dist2, 'selected target squared distances')
        target_h = torch.cat((self.target_element_embedding(elements),
                              self.target_residue_embedding(residues)), dim=1)
        target_features = torch.cat((h.unsqueeze(1).expand(-1, target.shape[0], -1),
                                     target_h.unsqueeze(0).expand(n, -1, -1), dist2), dim=2)
        target_v = (self.target_weight(target_features) * delta).mean(dim=1)
        retained_delta = torch.where(retained_mask.unsqueeze(1), retained_positions, x) - x
        retained_dist2 = (retained_delta ** 2).sum(dim=-1, keepdim=True)
        _finite(retained_dist2, 'selected retained squared distances')
        retained_v = self.retained_weight(torch.cat((h, retained_dist2), dim=1)) * retained_delta
        center = tetrahedra[chosen, 0]
        chiral_v = x.new_zeros((n, 3)).index_add(
            0, center, self.chiral_weight(torch.cat((h[center], q_good), dim=1)) * base_good)
        result = edge_v + target_v + retained_v + chiral_v
        _finite(result, 'velocity')
        return result, valid
