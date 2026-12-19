import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from cyclopeptide.flow.chiral_features import chiral_vector_field


@unittest.skipIf(torch is None, 'PyTorch is not installed')
class ChiralFeatureTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[0.1, -0.2, 0.3], [1.1, 0.0, 0.2],
                               [0.0, 1.2, -0.1], [0.3, 0.1, 1.4],
                               [-0.4, 0.5, 0.8]], dtype=torch.double)
        self.t = torch.tensor([[0, 1, 2, 3], [4, 1, 2, 3]])
        self.s = torch.tensor([1, -1])

    def test_formula_and_rigid_transform(self):
        y, valid = chiral_vector_field(self.x, self.t, self.s)
        a, b, c, d = self.x[self.t[0]]
        length = torch.sqrt(((self.x[self.t[0, 1:]] - a) ** 2).sum() / 3)
        expected = torch.linalg.cross((b-d)/length, (c-d)/length) * length
        torch.testing.assert_close(y[0], expected)
        self.assertEqual(valid.tolist(), [True, True])
        rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], dtype=self.x.dtype)
        shift = torch.tensor([3., -4., 2.], dtype=self.x.dtype)
        result, v = chiral_vector_field(self.x @ rotation.T + shift, self.t, self.s)
        torch.testing.assert_close(result, y @ rotation.T, atol=1e-12, rtol=1e-12)
        self.assertTrue(torch.equal(v, valid))

    def test_mirror_and_joint_reflection(self):
        ref = torch.diag(torch.tensor([-1., 1., 1.], dtype=self.x.dtype))
        base, valid = chiral_vector_field(self.x, self.t, self.s)
        fixed, _ = chiral_vector_field(self.x @ ref.T, self.t, self.s)
        joint, joint_valid = chiral_vector_field(self.x @ ref.T, self.t, -self.s)
        torch.testing.assert_close(fixed, -(base @ ref.T))
        self.assertGreater((fixed - base @ ref.T).abs().max().item(), 0.1)
        torch.testing.assert_close(joint, base @ ref.T)
        self.assertTrue(torch.equal(valid, joint_valid))

    def test_neighbor_and_atom_permutations(self):
        base, valid = chiral_vector_field(self.x, self.t, self.s)
        odd = self.t[:, [0, 2, 1, 3]]
        y, v = chiral_vector_field(self.x, odd, -self.s)
        torch.testing.assert_close(y, base)
        self.assertTrue(torch.equal(v, valid))
        even = self.t[:, [0, 2, 3, 1]]
        torch.testing.assert_close(chiral_vector_field(self.x, even, self.s)[0], base)
        perm = torch.tensor([4, 2, 0, 3, 1]); inv = torch.argsort(perm)
        y, v = chiral_vector_field(self.x[perm], inv[self.t], self.s)
        torch.testing.assert_close(y, base[perm])
        self.assertTrue(torch.equal(v, valid))
        y, v = chiral_vector_field(self.x, self.t.flip(0), self.s.flip(0))
        torch.testing.assert_close(y, base)
        self.assertTrue(torch.equal(v, valid.flip(0)))

    def test_empty_unlabelled_and_degenerate(self):
        x = torch.zeros((4, 3), dtype=torch.double, requires_grad=True)
        t = torch.tensor([[0, 1, 2, 3]])
        y, v = chiral_vector_field(x, t, torch.tensor([1]))
        self.assertFalse(v.item()); self.assertTrue(torch.equal(y, torch.zeros_like(y)))
        grad, = torch.autograd.grad(y.sum(), x)
        self.assertTrue(torch.isfinite(grad).all().item())
        line = torch.tensor([[0., 1., 0.], [0., 0., 0.], [1., 0., 0.], [2., 0., 0.]], dtype=torch.double)
        y, v = chiral_vector_field(line, t, torch.tensor([1]))
        self.assertFalse(v.item()); self.assertEqual(y.abs().sum().item(), 0.)
        small = self.x[:4] * 1e-10
        y, v = chiral_vector_field(small, t, torch.tensor([1]), eps=1e-8)
        self.assertFalse(v.item()); self.assertEqual(y.abs().sum().item(), 0.)
        extreme = torch.tensor([[1e308, 0., 0.], [-1e308, 0., 0.],
                                [0., 1e308, 0.], [0., 0., 1e308]], dtype=torch.double)
        y, v = chiral_vector_field(extreme, t, torch.tensor([0]))
        self.assertFalse(v.item()); self.assertTrue(torch.isfinite(y).all().item())
        y, v = chiral_vector_field(self.x, torch.empty((0, 4), dtype=torch.long), torch.empty(0, dtype=torch.long))
        self.assertEqual(v.shape, (0,)); self.assertEqual(y.abs().sum().item(), 0.)

    def test_gradient_finite_difference(self):
        x = self.x.clone().requires_grad_()
        weights = torch.tensor([[0.3, -1.1, 0.5], [0., 0., 0.], [0., 0., 0.],
                                [0., 0., 0.], [-0.7, 0.2, 0.1]], dtype=x.dtype)
        grad, = torch.autograd.grad((chiral_vector_field(x, self.t, self.s)[0] * weights).sum(), x)
        self.assertTrue(torch.isfinite(grad).all().item())
        h = 1e-6
        for i in range(x.shape[0]):
            for j in range(3):
                plus = self.x.clone(); minus = self.x.clone()
                plus[i, j] += h; minus[i, j] -= h
                fplus = (chiral_vector_field(plus, self.t, self.s)[0] * weights).sum()
                fminus = (chiral_vector_field(minus, self.t, self.s)[0] * weights).sum()
                torch.testing.assert_close(grad[i, j], (fplus-fminus)/(2*h), atol=2e-9, rtol=2e-6)

    def test_invalid_inputs(self):
        cases = [
            (self.x, torch.tensor([[0, 1, 2, 2]]), self.s[:1], 1e-8),
            (self.x, torch.tensor([[0, 1, 2, 3], [0, 1, 2, 4]]), self.s, 1e-8),
            (self.x, torch.tensor([[0, 1, 2, 5]]), self.s[:1], 1e-8),
            (self.x, torch.tensor([[-1, 1, 2, 3]]), self.s[:1], 1e-8),
            (self.x, self.t, torch.tensor([2, 0]), 1e-8),
            (self.x, self.t, self.s[:1], 1e-8),
            (self.x, self.t, self.s, 0),
            (self.x, self.t, self.s, math.inf),
            (self.x, self.t.int(), self.s, 1e-8),
            (self.x, self.t, self.s.float(), 1e-8),
            (self.x.int(), self.t, self.s, 1e-8),
            (torch.full_like(self.x, float('nan')), self.t, self.s, 1e-8),
            (self.x, self.t.to('meta'), self.s, 1e-8),
            (self.x, self.t, self.s.to('meta'), 1e-8),
        ]
        for args in cases:
            with self.subTest(args=str(args[1:])):
                with self.assertRaises((TypeError, ValueError)):
                    chiral_vector_field(*args)


if __name__ == '__main__':
    unittest.main()
