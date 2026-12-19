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
        with self.assertRaisesRegex(ValueError, 'vocabulary'):
            bad(self.start, .5, self.cond)
        fields = dict(self.cond.data, retained_coordinates=((9., 0., 0.),))
        with self.assertRaisesRegex(ValueError, 'retained coordinates'):
            integrate(self.start, FlowCondition(self.graph, fields), self.adapter, 2)


if __name__ == '__main__':
    unittest.main()
