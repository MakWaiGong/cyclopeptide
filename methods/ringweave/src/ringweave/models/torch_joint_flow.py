"""Single-state, target-conditioned discrete/continuous joint flow prototype.

All template-qualified latent atom slots participate, including MASK and PAD.
Only current tokens may activate catalog chemistry. This is not a chemical
validator or a pretrained model; endpoint validation belongs to the decoder.
Coordinates, retained references and thresholds share caller-declared units.
"""

from dataclasses import dataclass
import math
import re

import torch
from torch import nn

from ..data.joint_loading import validate_target_encoding
from ringweave.flow.torch_velocity import _finite, _float_like, _indices, _mlp, _tensor


@dataclass(frozen=True)
class JointPrediction:
    velocity: torch.Tensor
    residue_logits: torch.Tensor
    closure_logits: torch.Tensor
    geometry_valid: torch.Tensor


class TorchJointFlow(nn.Module):
    """Shared invariant geometry trunk with token and equivariant velocity heads.

    Constructor settings are explicit. ``catalog`` implements the JointCatalog
    protocol, with a validated JointLayout and current_chemistry(tuple(tokens)).
    No endpoint, occupancy, true bonds, or ideal coordinates are accepted.
    Target rows outside interface_mask and references outside retained_mask
    are not numerically inspected. Repair requires known, valid endpoint tokens,
    but every coordinate, including a retained coordinate, remains movable.

    Checkpoints require this complete architecture and matching catalog/layout
    metadata even under strict=False or nested loading. This does not authenticate
    checkpoint provenance. Load into a fresh instance and publish only on success;
    loading an enclosing module is not transactional.

    ``bind_target_encoding`` freezes caller-declared name/index mappings and
    angstrom units. An unbound instance is for isolated mathematical tests only;
    training/CLI admission requires a binding. The binding does not authenticate
    names or convert coordinates. A fresh unbound instance may restore a binding
    from a complete checkpoint, but an existing binding cannot be replaced.
    """

    architecture_version = 1
    # Implementation limits, not scientific hyperparameters. Pair interactions
    # use scalar matrices and matrix products, never [K,M,hidden] features.
    _slot_chunk = 128
    _target_chunk = 128

    def __init__(self, catalog, *, hidden, num_target_elements,
                 num_target_residues, coordinate_scale, length_eps, area_eps,
                 volume_eps):
        super().__init__()
        for value, name in ((hidden, 'hidden'), (num_target_elements, 'num_target_elements'),
                            (num_target_residues, 'num_target_residues')):
            if type(value) is not int or value <= 0:
                raise ValueError(f'{name} must be a positive integer')
        for value, name in ((coordinate_scale, 'coordinate_scale'), (length_eps, 'length_eps'),
                            (area_eps, 'area_eps'), (volume_eps, 'volume_eps')):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be positive and finite')
        if volume_eps >= 1:
            raise ValueError('volume_eps must be less than 1 for normalized geometry')
        self.catalog = catalog
        self.layout = catalog.layout
        self._layout_fingerprint = self.layout.fingerprint()
        self._catalog_sha256 = self.layout.catalog_sha256
        for value in (self._layout_fingerprint, self._catalog_sha256):
            if type(value) is not str or re.fullmatch('[0-9a-f]{64}', value) is None:
                raise ValueError('layout fingerprint and catalog_sha256 must be SHA256 hex strings')
        if not callable(catalog.current_chemistry):
            raise TypeError('catalog must expose current_chemistry')
        self.hidden = hidden
        self.num_target_elements = num_target_elements
        self.num_target_residues = num_target_residues
        self.coordinate_scale = float(coordinate_scale)
        self.length_eps = float(length_eps)
        self.area_eps = float(area_eps)
        self.volume_eps = float(volume_eps)
        self._target_encoding = None
        n = self.layout.max_residues
        a = len(self.layout.atom_keys)
        r = len(self.layout.residue_codes)
        c = len(self.layout.closure_choices)
        if not n or not a or not r or not c or self.layout.num_atom_slots != n * a:
            raise ValueError('layout must contain a nonempty fixed slot product')
        template_indices = [self.layout.residue_codes.index(code)
                            for code, _ in self.layout.atom_keys]
        # Nonpersistent indices derive solely from the fingerprinted layout.
        self.register_buffer('_slot_indices', torch.arange(a).repeat(n), persistent=False)
        self.register_buffer('_position_indices', torch.arange(n).repeat_interleave(a), persistent=False)
        self.register_buffer('_template_indices', torch.tensor(template_indices).repeat(n), persistent=False)
        self.slot_embedding = nn.Embedding(a, hidden)
        self.position_embedding = nn.Embedding(n, hidden)
        self.template_embedding = nn.Embedding(r, hidden)
        self.residue_embedding = nn.Embedding(r + 2, hidden)
        self.closure_embedding = nn.Embedding(c + 1, hidden)
        self.target_element_embedding = nn.Embedding(num_target_elements, hidden)
        self.target_residue_embedding = nn.Embedding(num_target_residues, hidden)
        self.node = _mlp(hidden + 6, hidden, hidden)
        self.target_message = _mlp(hidden + 3, hidden, hidden)
        self.bond_message = _mlp(2 * hidden + 2, hidden, hidden)
        self.chiral_feature = _mlp(hidden + 1, hidden, hidden)
        self.shared_trunk = _mlp(5 * hidden, hidden, hidden)
        self.residue_head = _mlp(2 * hidden, hidden, r + 1)
        self.closure_head = _mlp(hidden, hidden, c)
        self.center_weight = _mlp(hidden, hidden, 2)
        self.target_query = nn.Linear(hidden, hidden)
        self.target_radial = nn.Linear(3, 1)
        self.bond_weight = _mlp(2 * hidden + 2, hidden, 1)
        self.retained_weight = _mlp(hidden + 1, hidden, 1)
        self.chiral_weight = _mlp(hidden + 1, hidden, 1)

    def _check_catalog_binding(self):
        if (self.catalog.layout != self.layout or
                self.layout.fingerprint() != self._layout_fingerprint or
                self.layout.catalog_sha256 != self._catalog_sha256):
            raise ValueError('catalog/layout binding changed after model construction')

    def _validated_target_encoding(self, value):
        validate_target_encoding(value)
        if (len(value['target_elements']) != self.num_target_elements or
                len(value['target_residues']) != self.num_target_residues):
            raise ValueError('target encoding dimensions must exactly match model embeddings')
        result = {'target_elements': dict(value['target_elements']),
                  'target_residues': dict(value['target_residues']),
                  'coordinate_unit': value['coordinate_unit']}
        if self._target_encoding is not None and result != self._target_encoding:
            raise ValueError('target encoding differs from the frozen model binding')
        return result

    def bind_target_encoding(self, *, target_elements, target_residues, coordinate_unit='angstrom'):
        """Defensively freeze a complete declaration; identical rebinding is harmless."""
        self._target_encoding = self._validated_target_encoding(
            dict(target_elements=target_elements, target_residues=target_residues,
                 coordinate_unit=coordinate_unit))

    def get_extra_state(self):
        self._check_catalog_binding()
        return {'architecture': 'TorchJointFlow', 'architecture_version': self.architecture_version,
                'layout_fingerprint': self._layout_fingerprint, 'catalog_sha256': self._catalog_sha256,
                'target_encoding': None if self._target_encoding is None else
                self._validated_target_encoding(self._target_encoding),
                'config': {name: getattr(self, name) for name in
                           ('hidden', 'num_target_elements', 'num_target_residues',
                            'coordinate_scale', 'length_eps', 'area_eps', 'volume_eps')}}

    def _validate_extra_state(self, state):
        expected = self.get_extra_state()
        if (type(state) is not dict or set(state) != set(expected) or
                type(state.get('architecture_version')) is not int or
                any(state[key] != value for key, value in expected.items() if key != 'target_encoding') or
                type(state.get('config')) is not dict or
                any(type(state['config'][key]) is not type(value)
                    for key, value in expected['config'].items())):
            raise ValueError('incompatible joint model architecture, configuration or catalog metadata')
        encoding = state['target_encoding']
        if encoding is None:
            if self._target_encoding is not None:
                raise ValueError('cannot load an unbound target encoding into a bound model')
            return None
        return self._validated_target_encoding(encoding)

    def set_extra_state(self, state):
        self._target_encoding = self._validate_extra_state(state)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        if prefix + '_extra_state' not in state_dict:
            raise ValueError('joint checkpoint requires architecture and catalog metadata')
        self._validate_extra_state(state_dict[prefix + '_extra_state'])
        expected = self.state_dict()
        actual = {key for key in state_dict if key.startswith(prefix)}
        if actual != {prefix + key for key in expected}:
            raise ValueError('joint checkpoint must contain exactly the complete architecture weights')
        for key, value in expected.items():
            if key == '_extra_state':
                continue
            source = state_dict[prefix + key]
            if (not isinstance(source, torch.Tensor) or source.shape != value.shape or
                    not source.is_floating_point()):
                raise ValueError(f'invalid joint checkpoint tensor: {prefix + key}')
            _finite(source, f'checkpoint {prefix + key}')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def _distance2(self, delta):
        distance2 = (delta / self.coordinate_scale).square().sum(dim=-1, keepdim=True)
        _finite(distance2, 'normalized squared distance')
        return distance2

    @staticmethod
    def _radial(distance2):
        inverse = 1 / (1 + distance2)
        return torch.cat((1 - inverse, inverse, torch.exp(-distance2)), dim=-1)

    def _target_summary(self, x, target, target_h):
        summaries = []
        for i in range(0, x.shape[0], self._slot_chunk):
            points = x[i:i + self._slot_chunk]
            typed = x.new_zeros((points.shape[0], self.hidden))
            radial_sum = x.new_zeros((points.shape[0], 3))
            for j in range(0, target.shape[0], self._target_chunk):
                delta = target[None, j:j + self._target_chunk] - points[:, None]
                radial = self._radial(self._distance2(delta))
                typed = typed + radial[..., 1] @ target_h[j:j + self._target_chunk]
                radial_sum = radial_sum + radial.sum(dim=1)
            summaries.append(torch.cat((typed, radial_sum), dim=1) / target.shape[0])
        return self.target_message(torch.cat(summaries, dim=0))

    def _target_velocity(self, x, h, target, target_h):
        velocities = []
        query = self.target_query(h) / math.sqrt(self.hidden)
        for i in range(0, x.shape[0], self._slot_chunk):
            points = x[i:i + self._slot_chunk]
            result = torch.zeros_like(points)
            for j in range(0, target.shape[0], self._target_chunk):
                delta = target[None, j:j + self._target_chunk] - points[:, None]
                radial = self._radial(self._distance2(delta))
                scalar = (query[i:i + self._slot_chunk] @ target_h[j:j + self._target_chunk].T)
                scalar = torch.tanh(scalar + self.target_radial(radial).squeeze(-1))
                result = result + (scalar.unsqueeze(-1) * delta).sum(dim=1)
            velocities.append(result / target.shape[0])
        return torch.cat(velocities, dim=0)

    def _chemistry(self, tokens, x):
        current = self.catalog.current_chemistry(tokens)
        k = x.shape[0]
        seen = set()
        for row in current.bonds:
            if (len(row) != 3 or any(type(i) is not int or not 0 <= i < k for i in row[:2]) or
                    row[0] == row[1] or type(row[2]) not in (int, float) or row[2] not in (1, 1.5, 2, 3)):
                raise ValueError('invalid current catalog bond')
            edge = tuple(sorted(row[:2]))
            if edge in seen:
                raise ValueError('duplicate current catalog bond')
            seen.add(edge)
        if len(current.tetrahedra) != len(current.signs):
            raise ValueError('current catalog tetrahedra/signs mismatch')
        seen = set()
        for row, sign in zip(current.tetrahedra, current.signs):
            if (len(row) != 4 or any(type(i) is not int or not 0 <= i < k for i in row) or
                    len(set(row)) != 4 or row[0] in seen or type(sign) is not int or sign not in (-1, 1)):
                raise ValueError('invalid current catalog ordered stereo')
            seen.add(row[0])
        edges = torch.tensor([row[:2] for row in current.bonds], dtype=torch.long,
                             device=x.device).reshape(-1, 2)
        order = x.new_tensor([row[2] for row in current.bonds]).reshape(-1, 1)
        tetrahedra = torch.tensor(current.tetrahedra, dtype=torch.long, device=x.device).reshape(-1, 4)
        signs = x.new_tensor(current.signs)
        return edges, order, tetrahedra, signs

    def _stereo_geometry(self, x, tetrahedra, signs):
        count = tetrahedra.shape[0]
        valid = torch.zeros(count, dtype=torch.bool, device=x.device)
        chosen = torch.empty(0, dtype=torch.long, device=x.device)
        if not count:
            return valid, chosen, x.new_empty((0, 1)), x.new_empty((0, 3))

        def geometry(points):
            scale = points.abs().amax(dim=(1, 2))
            scale = torch.where(scale > 0, scale, torch.ones_like(scale))
            p = points / scale[:, None, None]
            r = p[:, 1:] - p[:, :1]
            relative_length = torch.linalg.vector_norm(r.flatten(1), dim=1) / math.sqrt(3)
            length = scale * relative_length
            safe = torch.where(relative_length > 0, relative_length, torch.ones_like(relative_length))
            u = r / safe[:, None, None]
            normal = torch.linalg.cross(u[:, 1] - u[:, 2], u[:, 0] - u[:, 2], dim=1)
            determinant = (u[:, 0] * torch.linalg.cross(u[:, 1], u[:, 2], dim=1)).sum(dim=1)
            return length, normal, determinant

        # Probe without autograd; recompute only safe rows so degenerate or
        # unrepresentable geometry cannot poison a nominally zero gradient.
        length, normal, determinant = geometry(x[tetrahedra].detach())
        area = torch.linalg.vector_norm(normal, dim=1)
        base = normal * length[:, None]
        valid = (torch.isfinite(length) & (length > self.length_eps) &
                 torch.isfinite(area) & (area > self.area_eps) &
                 torch.isfinite(determinant) & (determinant.abs() > self.volume_eps) &
                 torch.isfinite(base).all(dim=1))
        chosen = torch.nonzero(valid, as_tuple=True)[0]
        if not chosen.numel():
            return valid, chosen, x.new_empty((0, 1)), x.new_empty((0, 3))
        length, normal, determinant = geometry(x[tetrahedra[chosen]])
        return (valid, chosen, (signs[chosen] * determinant)[:, None],
                signs[chosen, None] * normal * length[:, None])

    def forward(self, *, tokens, x, t, target_coordinates, target_elements,
                target_residues, interface_mask, mode='glob', retained_positions=None,
                retained_mask=None):
        self._check_catalog_binding()
        _tensor(x, 'x')
        k = self.layout.num_atom_slots
        if not x.is_floating_point() or tuple(x.shape) != (k, 3):
            raise ValueError('x must be floating [num_atom_slots,3]')
        parameter = self.slot_embedding.weight
        if x.dtype != parameter.dtype or x.device != parameter.device:
            raise ValueError('x must match model dtype and device')
        _finite(x, 'x')
        _indices(tokens, 'tokens', x.device, (self.layout.num_tokens,),
                 max(self.layout.residue_mask_token, self.layout.closure_mask_token) + 1)
        if type(mode) is not str or mode not in ('glob', 'repair'):
            raise ValueError("mode must be 'glob' or 'repair'")
        token_tuple = tuple(tokens.detach().cpu().tolist())
        # Global sampling may reach a fully revealed but invalid joint state;
        # do not turn its final ODE segment into an implicit validity filter.
        self.layout.validate_tokens(token_tuple, allow_mask=(mode == 'glob'))
        _float_like(t, 't', x, ())
        if not 0 <= t.item() <= 1:
            raise ValueError('t must be in [0,1]')
        _tensor(target_coordinates, 'target_coordinates')
        if (not target_coordinates.is_floating_point() or target_coordinates.ndim != 2 or
                target_coordinates.shape[1] != 3 or target_coordinates.dtype != x.dtype or
                target_coordinates.device != x.device):
            raise ValueError('target_coordinates must be floating [M,3] matching x dtype/device')
        m = target_coordinates.shape[0]
        _tensor(interface_mask, 'interface_mask')
        if (interface_mask.dtype != torch.bool or interface_mask.device != x.device or
                tuple(interface_mask.shape) != (m,) or not interface_mask.any().item()):
            raise ValueError('interface_mask must be bool [M] selecting at least one row')
        for value, name in ((target_elements, 'target_elements'), (target_residues, 'target_residues')):
            _tensor(value, name)
            if value.dtype != torch.long or value.device != x.device or tuple(value.shape) != (m,):
                raise ValueError(f'{name} must be long [M] on the coordinates device')
        target = target_coordinates[interface_mask]
        elements = target_elements[interface_mask]
        residues = target_residues[interface_mask]
        _finite(target, 'selected target_coordinates')
        _indices(elements, 'selected target_elements', x.device, (target.shape[0],), self.num_target_elements)
        _indices(residues, 'selected target_residues', x.device, (target.shape[0],), self.num_target_residues)
        if (retained_positions is None) != (retained_mask is None):
            raise ValueError('retained_positions and retained_mask must be supplied together')
        if retained_positions is None:
            retained_positions = x
            retained_mask = torch.zeros(k, dtype=torch.bool, device=x.device)
        _tensor(retained_positions, 'retained_positions')
        if (not retained_positions.is_floating_point() or retained_positions.dtype != x.dtype or
                retained_positions.device != x.device or tuple(retained_positions.shape) != (k, 3)):
            raise ValueError('retained_positions must match x shape, dtype and device')
        _tensor(retained_mask, 'retained_mask')
        if (retained_mask.dtype != torch.bool or retained_mask.device != x.device or
                tuple(retained_mask.shape) != (k,)):
            raise ValueError('retained_mask must be bool [num_atom_slots] on the coordinates device')
        if mode == 'glob' and retained_mask.any().item():
            raise ValueError('glob does not accept nonempty retained conditions')
        _finite(retained_positions[retained_mask], 'selected retained_positions')

        n, a = self.layout.max_residues, len(self.layout.atom_keys)
        local_delta = x.reshape(n, a, 3).mean(dim=1)[self._position_indices] - x
        global_delta = x.mean(dim=0, keepdim=True) - x
        retained_delta = torch.where(retained_mask[:, None], retained_positions, x) - x
        local_d2, global_d2, retained_d2 = [self._distance2(delta)
                                          for delta in (local_delta, global_delta, retained_delta)]
        identity = (self.slot_embedding(self._slot_indices) + self.template_embedding(self._template_indices) +
                    self.position_embedding(self._position_indices) +
                    self.residue_embedding(tokens[:-1])[self._position_indices] +
                    self.closure_embedding(tokens[-1]).unsqueeze(0))
        scalars = torch.cat((t.expand(k, 1), x.new_full((k, 1), float(mode == 'repair')),
                             retained_mask.to(x.dtype)[:, None], local_d2 / (1 + local_d2),
                             global_d2 / (1 + global_d2), retained_d2 / (1 + retained_d2)), dim=1)
        h = self.node(torch.cat((identity, scalars), dim=1))
        edges, order, tetrahedra, signs = self._chemistry(token_tuple, x)
        valid, chosen, q, stereo_base = self._stereo_geometry(x, tetrahedra, signs)
        center = tetrahedra[chosen, 0]
        if chosen.numel():
            h = h.index_add(0, center, self.chiral_feature(torch.cat((h[center], q), dim=1)))
        src, dst = torch.cat((edges[:, 0], edges[:, 1])), torch.cat((edges[:, 1], edges[:, 0]))
        bond_delta = x[src] - x[dst]
        bond_d2 = self._distance2(bond_delta)
        bond_scalar = torch.cat((torch.cat((order, order)), bond_d2 / (1 + bond_d2)), dim=1)
        degree = x.new_zeros((k, 1)).index_add(0, dst, x.new_ones((dst.numel(), 1))).clamp_min(1)
        message = self.bond_message(torch.cat((h[dst], h[src], bond_scalar), dim=1))
        bond_h = torch.zeros_like(h).index_add(0, dst, message) / degree
        target_h = self.target_element_embedding(elements) + self.target_residue_embedding(residues)
        target_summary = self._target_summary(x, target, target_h)
        local_h = h.reshape(n, a, self.hidden).mean(dim=1)[self._position_indices]
        global_h = h.mean(dim=0, keepdim=True).expand(k, -1)
        h = self.shared_trunk(torch.cat((h, target_summary, bond_h, local_h, global_h), dim=1))
        _finite(h, 'shared geometry features')
        residue_h = h.reshape(n, a, self.hidden).mean(dim=1)
        global_h = h.mean(dim=0, keepdim=True)
        residue_logits = self.residue_head(torch.cat((residue_h, global_h.expand(n, -1)), dim=1))
        closure_logits = self.closure_head(global_h).squeeze(0)
        weight = self.center_weight(h)
        velocity = weight[:, :1] * local_delta + weight[:, 1:] * global_delta
        velocity = velocity + self._target_velocity(x, h, target, target_h)
        bond_v = self.bond_weight(torch.cat((h[dst], h[src], bond_scalar), dim=1)) * bond_delta
        velocity = velocity + x.new_zeros((k, 3)).index_add(0, dst, bond_v) / degree
        velocity = velocity + self.retained_weight(torch.cat((h, retained_d2 / (1 + retained_d2)), dim=1)) * retained_delta
        if chosen.numel():
            stereo_v = self.chiral_weight(torch.cat((h[center], q), dim=1)) * stereo_base
            velocity = velocity.index_add(0, center, stereo_v)
        for value, name in ((velocity, 'velocity'), (residue_logits, 'residue_logits'),
                            (closure_logits, 'closure_logits')):
            _finite(value, name)
        return JointPrediction(velocity, residue_logits, closure_logits, valid)
