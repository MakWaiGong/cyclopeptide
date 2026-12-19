import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from cyclopeptide.flow.torch_velocity import TorchAtomVelocity, cfm_loss


@unittest.skipIf(torch is None, 'PyTorch is not installed')
class TorchVelocityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(12)
        self.model = TorchAtomVelocity(5, 3, hidden=12).double()
        self.x = torch.tensor([[0.1, 0.3, 0.5], [1.2, -0.4, 0.2], [-0.3, 0.8, 1.1]], dtype=torch.double)
        self.args = dict(atom_types=torch.tensor([0, 1, 2]),
                         bond_index=torch.tensor([[0, 1], [1, 2]]),
                         bond_types=torch.tensor([0, 1]),
                         interface=torch.tensor([[1.5, 1.0, -0.8], [-0.7, 1.2, 0.4]], dtype=torch.double),
                         t=torch.tensor(0.37, dtype=torch.double), mode='repair',
                         retained_positions=self.x + torch.tensor([0.2, -0.1, 0.4], dtype=torch.double),
                         retained_mask=torch.tensor([True, False, True]))

    def test_equivariance_translation_rotation_and_permutation(self):
        y = self.model(self.x, **self.args)
        rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], dtype=torch.double)
        shift = torch.tensor([4., -2., 3.], dtype=torch.double)
        a = dict(self.args)
        a['interface'] = a['interface'] @ rotation.T + shift
        a['retained_positions'] = a['retained_positions'] @ rotation.T + shift
        out = self.model(self.x @ rotation.T + shift, **a)
        torch.testing.assert_close(out, y @ rotation.T, rtol=1e-10, atol=1e-10)
        perm = torch.tensor([2, 0, 1]); inv = torch.argsort(perm)
        a = dict(self.args)
        for key in ('atom_types', 'retained_positions', 'retained_mask'):
            a[key] = a[key][perm]
        a['bond_index'] = inv[a['bond_index']]
        a['interface'] = a['interface'].flip(0)
        torch.testing.assert_close(self.model(self.x[perm], **a), y[perm], rtol=1e-10, atol=1e-10)

    def test_coordinate_autograd_finite_difference_and_parameter_gradients(self):
        x = self.x.clone().requires_grad_()
        loss = self.model(x, **self.args).square().mean()
        gradient, = torch.autograd.grad(loss, x, retain_graph=True)
        eps = 1e-5
        plus = self.x.clone(); minus = self.x.clone()
        plus[1, 2] += eps; minus[1, 2] -= eps
        finite = (self.model(plus, **self.args).square().mean() -
                  self.model(minus, **self.args).square().mean()) / (2 * eps)
        torch.testing.assert_close(gradient[1, 2], finite, atol=1e-8, rtol=1e-5)
        loss.backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in self.model.parameters() if p.grad is not None), 0.)

    def test_conditions_and_retained_atoms_are_movable(self):
        base = self.model(self.x, **self.args)
        changes = [dict(retained_mask=torch.zeros(3, dtype=torch.bool)),
                   dict(interface=self.args['interface'] + 0.8),
                   dict(retained_positions=self.args['retained_positions'] + 0.7),
                   dict(atom_types=torch.tensor([2, 1, 0])),
                   dict(bond_types=torch.tensor([2, 1]))]
        for change in changes:
            with self.subTest(change=tuple(change)):
                self.assertGreater((base - self.model(self.x, **(self.args | change))).abs().max().item(), 1e-9)
        no_mask = self.args | dict(retained_mask=torch.zeros(3, dtype=torch.bool))
        self.assertGreater((self.model(self.x, **no_mask) - self.model(self.x, **(no_mask | dict(mode='glob')))).abs().max().item(), 1e-9)
        self.assertGreater(base[self.args['retained_mask']].abs().min().item(), 1e-9)
        changed_unmasked = self.args['retained_positions'].clone()
        changed_unmasked[1] += 10
        torch.testing.assert_close(base, self.model(self.x, **(self.args | dict(retained_positions=changed_unmasked))))

    def loss_args(self):
        return dict(start_global=self.x, start_repair=self.x + 0.1,
                    endpoint=self.x + torch.tensor([0.4, -0.2, 0.3], dtype=torch.double),
                    atom_types=self.args['atom_types'], bond_index=self.args['bond_index'],
                    bond_types=self.args['bond_types'], interface=self.args['interface'],
                    t_global=torch.tensor(0.25, dtype=torch.double), t_repair=torch.tensor(0.6, dtype=torch.double),
                    retained_mask=self.args['retained_mask'], alpha=0.4)

    def test_cfm_branches_no_endpoint_condition_and_training(self):
        args = self.loss_args()
        class RecordingModel(torch.nn.Module):
            def __init__(self, inner):
                super().__init__(); self.inner = inner; self.calls = []
            def forward(self, x, **kwargs):
                self.calls.append((x, kwargs.copy()))
                return self.inner(x, **kwargs)
        spy = RecordingModel(self.model)
        mixed = cfm_loss(spy, **args)
        self.assertEqual([x[1]['mode'] for x in spy.calls], ['glob', 'repair'])
        torch.testing.assert_close(spy.calls[1][1]['retained_positions'], args['start_repair'])
        self.assertFalse(torch.equal(spy.calls[1][1]['retained_positions'], args['endpoint']))
        for _, kw in spy.calls:
            self.assertNotIn('endpoint', kw)
        torch.testing.assert_close(spy.calls[0][0], (1 - args['t_global']) * args['start_global'] + args['t_global'] * args['endpoint'])
        torch.testing.assert_close(spy.calls[1][0], (1 - args['t_repair']) * args['start_repair'] + args['t_repair'] * args['endpoint'])
        # At t=0 even the interpolated inputs must be independent of the clean
        # endpoint; inspect every forwarded condition before and after changing it.
        zero = torch.tensor(0., dtype=torch.double)
        spy.calls.clear()
        zero_args = args | dict(t_global=zero, t_repair=zero)
        cfm_loss(spy, **zero_args)
        old_calls = spy.calls[:]
        spy.calls.clear()
        cfm_loss(spy, **(zero_args | dict(endpoint=args['endpoint'] + 5)))
        for (old_x, old_kw), (new_x, new_kw) in zip(old_calls, spy.calls):
            torch.testing.assert_close(old_x, new_x)
            for key in old_kw:
                if isinstance(old_kw[key], torch.Tensor):
                    torch.testing.assert_close(old_kw[key], new_kw[key])
                else:
                    self.assertEqual(old_kw[key], new_kw[key])
        spy.calls = old_calls
        expected_g = ((spy.calls[0][0] - args['start_global']) ** 2).sum()
        self.assertEqual(expected_g.item(), 0.)
        lg = cfm_loss(self.model, **(args | dict(alpha=0)))
        lr = cfm_loss(self.model, **(args | dict(alpha=1)))
        torch.testing.assert_close(mixed, .6 * lg + .4 * lr)
        for mask in (torch.zeros(3, dtype=torch.bool), torch.ones(3, dtype=torch.bool)):
            with self.subTest(mask=mask), self.assertRaisesRegex(ValueError, 'retained and new'):
                cfm_loss(self.model, **(args | dict(retained_mask=mask)))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=.01)
        initial = mixed.item()
        for _ in range(70):
            optimizer.zero_grad()
            loss = cfm_loss(self.model, **args)
            loss.backward(); optimizer.step()
        self.assertLess(cfm_loss(self.model, **args).item(), initial * .2)

    def test_bad_inputs(self):
        invalid = [dict(atom_types=torch.tensor([0., 1., 2.])),
                   dict(atom_types=torch.tensor([0, 1, 9])),
                   dict(bond_index=torch.tensor([[0, 1], [1, 0]])),
                   dict(bond_index=torch.tensor([[0], [3]]), bond_types=torch.tensor([0])),
                   dict(bond_types=torch.tensor([0.])),
                   dict(interface=torch.empty((0, 3), dtype=torch.double)),
                   dict(interface=self.args['interface'].float()),
                   dict(t=torch.tensor(float('nan'), dtype=torch.double)),
                   dict(t=torch.tensor(1.1, dtype=torch.double)),
                   dict(mode='other'), dict(retained_mask=torch.ones(3)),
                   dict(retained_positions=torch.full((3, 3), float('inf'), dtype=torch.double))]
        for change in invalid:
            with self.subTest(change=tuple(change)), self.assertRaises((TypeError, ValueError)):
                self.model(self.x, **(self.args | change))
        for alpha in (-.1, 1.1, float('nan'), 'bad'):
            with self.assertRaises((TypeError, ValueError)):
                cfm_loss(self.model, **(self.loss_args() | dict(alpha=alpha)))

    def test_empty_bonds_and_global_mask_validation(self):
        empty = dict(bond_index=torch.empty((2, 0), dtype=torch.long),
                     bond_types=torch.empty((0,), dtype=torch.long))
        self.assertTrue(torch.isfinite(self.model(self.x, **(self.args | empty))).all())
        with self.assertRaises(ValueError):
            self.model(self.x, **(self.args | dict(mode='glob')))

    def test_extreme_unretained_position_does_not_overflow(self):
        x = torch.tensor([[-1e308, 0., 0.]], dtype=torch.double)
        args = dict(atom_types=torch.tensor([0]), bond_index=torch.empty((2, 0), dtype=torch.long),
                    bond_types=torch.empty(0, dtype=torch.long), interface=x.clone(),
                    t=torch.tensor(0., dtype=torch.double), mode='glob',
                    retained_mask=torch.tensor([False]))
        a = self.model(x, **args, retained_positions=torch.tensor([[1e308, 0., 0.]], dtype=torch.double))
        b = self.model(x, **args, retained_positions=x.clone())
        torch.testing.assert_close(a, b)


if __name__ == '__main__':
    unittest.main()
