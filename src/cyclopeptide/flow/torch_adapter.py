"""Explicit inference bridge from the torch velocity prototype to core.integrate.

The adapter accepts expanded AtomGraph labels and a repair_velocity-style
condition. It does not infer atom-type vocabularies, chemical stereochemistry,
training provenance or a valid interface. It runs without autograd and leaves
model train/eval state unchanged; training must use torch_velocity.cfm_loss.
"""
import torch

from .core import _coordinates
from .repair_velocity import _condition
from .torch_velocity import TorchAtomVelocity


class TorchVelocityAdapter:
    """Adapt one TorchAtomVelocity using explicit element and bond vocabularies."""

    def __init__(self, model, *, element_types, bond_types):
        if not isinstance(model, TorchAtomVelocity):
            raise ValueError('model must be a TorchAtomVelocity')
        self.model = model
        self.element_types = self._vocab(element_types, model.num_atom_types, 'element_types')
        self.bond_types = self._vocab(bond_types, model.num_bond_types, 'bond_types')

    @staticmethod
    def _vocab(value, limit, name):
        if not isinstance(value, dict) or not value:
            raise ValueError(f'{name} must be a nonempty dictionary')
        result = dict(value)
        if any(type(v) is not int or not 0 <= v < limit for v in result.values()):
            raise ValueError(f'{name} indices are invalid')
        if len(set(result.values())) != len(result):
            raise ValueError(f'{name} indices must be unique')
        return result

    def validate_start(self, coordinates, condition):
        x = _coordinates(coordinates, 'start')
        mode, retained, _ = _condition(x, condition)
        if mode == 'repair' and any(x[i] != point for i, point in retained.items()):
            raise ValueError('retained coordinates must match the corresponding start rows')

    def __call__(self, coordinates, time, condition):
        x = _coordinates(coordinates, 'coordinates')
        mode, retained, selected = _condition(x, condition)
        graph = selected.graph
        try:
            atom_ids = [self.element_types[atom.element] for atom in graph.atoms]
            bond_ids = [self.bond_types[bond.order] for bond in graph.bonds]
        except KeyError as error:
            raise ValueError(f'missing atom or bond vocabulary entry: {error.args[0]!r}') from None
        parameter = next(self.model.parameters())
        device, dtype = parameter.device, parameter.dtype
        positions = torch.tensor(x, device=device, dtype=dtype)
        types = torch.tensor(atom_ids, device=device, dtype=torch.long)
        edge_index = torch.tensor([(b.first, b.second) for b in graph.bonds],
                                  device=device, dtype=torch.long).reshape(-1, 2).T.contiguous()
        edge_types = torch.tensor(bond_ids, device=device, dtype=torch.long)
        interface = torch.tensor(selected.data['target_coordinates'], device=device, dtype=dtype)
        mask = torch.tensor([i in retained for i in range(len(x))], device=device, dtype=torch.bool)
        initial = torch.tensor([retained.get(i, (0.0, 0.0, 0.0)) for i in range(len(x))],
                               device=device, dtype=dtype)
        t = torch.tensor(time, device=device, dtype=dtype)
        with torch.no_grad():
            result = self.model(positions, types, edge_index, edge_types, interface,
                                t, mode, initial, mask)
        return tuple(tuple(float(value) for value in row) for row in result.cpu().tolist())
