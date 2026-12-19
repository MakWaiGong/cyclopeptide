import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'requires optional PyTorch')
class TorchAdapterTests(unittest.TestCase):
    def setUp(self):
        from cyclopeptide.chemistry.expansion import AtomTemplate, TemplateBond, UnitTemplate, expand_units
        from cyclopeptide.chemistry.subgraph import Unit, UnitGraph
        from cyclopeptide.flow.core import FlowCondition
        from cyclopeptide.flow.torch_velocity import TorchAtomVelocity
        from cyclopeptide.flow.torch_adapter import TorchVelocityAdapter
        template = UnitTemplate('T', (AtomTemplate('a', 'C'), AtomTemplate('b', 'N')),
                                (TemplateBond('a', 'b', 1),), (), '')
        self.graph = expand_units(UnitGraph((Unit('u', 'T', '', ()),), ()), {('T', ''): template}, {})
        self.start = ((0., 0., 0.), (1., 0., 0.))
        self.cond = FlowCondition(self.graph, {'mode': 'repair', 'target_coordinates': ((0., 2., 0.), (5., 0., 0.)),
                                               'interface_indices': (0,), 'retained_indices': (0,),
                                               'retained_coordinates': ((0., 0., 0.),)})
        torch.manual_seed(7)
        self.model = TorchAtomVelocity(2, 1, hidden=8).double()
        self.adapter = TorchVelocityAdapter(self.model, element_types={'C': 0, 'N': 1}, bond_types={1.0: 0})

    def test_direct_network_and_integrator_agree(self):
        from cyclopeptide.flow.core import integrate
        x = torch.tensor(self.start, dtype=torch.float64)
        expected = self.model(x, torch.tensor([0, 1]), torch.tensor([[0], [1]]), torch.tensor([0]),
                              torch.tensor([[0., 2., 0.]], dtype=torch.float64),
                              torch.tensor(.25, dtype=torch.float64), 'repair',
                              torch.tensor([[0., 0., 0.], [0., 0., 0.]], dtype=torch.float64),
                              torch.tensor([True, False]))
        actual = torch.tensor(self.adapter(self.start, .25, self.cond), dtype=torch.float64)
        self.assertTrue(torch.allclose(actual, expected))
        self.assertEqual(len(integrate(self.start, self.cond, self.adapter, 2)), 2)
        self.assertTrue(self.model.training)

    def test_rejects_missing_vocabulary_and_invalid_initial_hint(self):
        from cyclopeptide.flow.core import FlowCondition, integrate
        from cyclopeptide.flow.torch_adapter import TorchVelocityAdapter
        bad = TorchVelocityAdapter(self.model, element_types={'C': 0}, bond_types={1.: 0})
        with self.assertRaisesRegex(ValueError, 'bond_types keys'):
            TorchVelocityAdapter(self.model, element_types={'C': 0}, bond_types={True: 0})
        with self.assertRaisesRegex(ValueError, 'vocabulary'):
            bad(self.start, .5, self.cond)
        fields = dict(self.cond.data, retained_coordinates=((9., 0., 0.),))
        with self.assertRaisesRegex(ValueError, 'retained coordinates'):
            integrate(self.start, FlowCondition(self.graph, fields), self.adapter, 2)

    def test_bound_model_rejects_swapped_vocabulary_after_state_copy(self):
        from cyclopeptide.flow.torch_adapter import TorchVelocityAdapter
        from cyclopeptide.flow.torch_velocity import TorchAtomVelocity
        self.model.bind_vocabulary({'C': 0, 'N': 1}, {1.: 0})
        with self.assertRaisesRegex(ValueError, 'model binding'):
            TorchVelocityAdapter(self.model, element_types={'C': 1, 'N': 0}, bond_types={1.: 0})
        restored = TorchAtomVelocity(2, 1, hidden=8).double()
        restored.load_state_dict(self.model.state_dict())
        adapter = TorchVelocityAdapter(restored, element_types={'C': 0, 'N': 1}, bond_types={1.: 0})
        adapter.element_types['C'], adapter.element_types['N'] = 1, 0
        with self.assertRaisesRegex(ValueError, 'model binding'):
            adapter(self.start, .25, self.cond)
        with self.assertRaisesRegex(ValueError, 'model binding'):
            TorchVelocityAdapter(restored, element_types={'C': 1, 'N': 0}, bond_types={1.: 0})

    def test_checkpoint_vocabulary_preflight_before_weight_copy(self):
        from cyclopeptide.flow.torch_velocity import TorchAtomVelocity
        for nested in (False, True):
            for strict in (False, True):
                for kind in ('missing', 'conflict', 'invalid', 'unbound'):
                    with self.subTest(nested=nested, strict=strict, kind=kind):
                        target = TorchAtomVelocity(2, 1, hidden=8).double()
                        source = TorchAtomVelocity(2, 1, hidden=8).double()
                        target.bind_vocabulary({'C': 0, 'N': 1}, {1.: 0})
                        source.bind_vocabulary({'C': 1, 'N': 0}, {1.: 0})
                        holder = torch.nn.Module()
                        holder.add_module('velocity', target)
                        source_holder = torch.nn.Module()
                        source_holder.add_module('velocity', source)
                        owner = holder if nested else target
                        source_owner = source_holder if nested else source
                        state = copy.deepcopy(source_owner.state_dict())
                        key = 'velocity._extra_state' if nested else '_extra_state'
                        if kind == 'missing':
                            del state[key]
                        elif kind == 'invalid':
                            state[key] = {'version': 999, 'elements': {}, 'bonds': {}}
                        elif kind == 'unbound':
                            state[key] = {'version': 1, 'elements': None, 'bonds': None}
                        before = copy.deepcopy(target.state_dict())
                        with self.assertRaises(ValueError):
                            owner.load_state_dict(state, strict=strict)
                        after = target.state_dict()
                        for name, expected in before.items():
                            if isinstance(expected, torch.Tensor):
                                self.assertTrue(torch.equal(after[name], expected), name)
                            else:
                                self.assertEqual(after[name], expected, name)

    def test_nested_checkpoint_preserves_matching_binding(self):
        from cyclopeptide.flow.torch_velocity import TorchAtomVelocity
        source = torch.nn.Sequential(TorchAtomVelocity(2, 1, hidden=8).double())
        source[0].bind_vocabulary({'C': 0, 'N': 1}, {1.: 0})
        target = torch.nn.Sequential(TorchAtomVelocity(2, 1, hidden=8).double())
        target.load_state_dict(source.state_dict())
        self.assertEqual(target[0].get_extra_state(), source[0].get_extra_state())
        for expected, actual in zip(source.parameters(), target.parameters()):
            self.assertTrue(torch.equal(expected, actual))


if __name__ == '__main__':
    unittest.main()
