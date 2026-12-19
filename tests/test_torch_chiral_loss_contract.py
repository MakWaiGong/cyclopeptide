"""Contract tests for the experimental chiral loss; no training or data files."""

import sys
import unittest
from dataclasses import fields, replace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from cyclopeptide.flow.torch_chiral_loss import ChiralCondition, chiral_cfm_loss
    from cyclopeptide.flow.torch_chiral_velocity import TorchChiralAtomVelocity


@unittest.skipIf(torch is None, 'PyTorch is not installed')
class ChiralLossContractTests(unittest.TestCase):
    def setUp(self):
        rng_state = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng_state)
        torch.manual_seed(12)
        self.model = TorchChiralAtomVelocity(
            num_atom_types=3, num_bond_types=3, num_target_elements=3,
            num_target_residues=3, hidden=8, length_eps=1e-8,
            area_eps=1e-8, volume_eps=1e-8, coordinate_unit='angstrom',
        ).double()
        self.vocab = {
            'atoms': {'C': 0, 'N': 1},
            'bonds': {'single': 0, 'double': 1, 'other': 2},
            'target_elements': {'C': 0, 'N': 1},
            'target_residues': {'A': 0, 'B': 1},
        }
        self.categories = {1: 'single', 2: 'double'}
        self.model.bind_vocabularies(**self.vocab)
        self.model.bind_bond_categories(self.categories)
        self.x = torch.tensor([[0., 0., 0.], [1., 0., 0.],
                               [0., 1., 0.], [0., 0., 1.]], dtype=torch.double)
        self.condition = ChiralCondition(
            atom_types=torch.tensor([0, 1, 0, 1]),
            bond_index=torch.tensor([[0, 0, 0], [1, 2, 3]]),
            bond_types=torch.tensor([0, 1, 0]),
            target_coordinates=torch.tensor([[2., 1., 1.], [-1., 2., 1.]], dtype=torch.double),
            target_elements=torch.tensor([0, 1]),
            target_residues=torch.tensor([1, 0]),
            interface_mask=torch.tensor([True, False]),
            tetrahedra=torch.tensor([[0, 1, 2, 3]]),
            target_sign=torch.tensor([1]),
        )
        self.args = dict(
            condition=self.condition, vocabularies=self.vocab,
            bond_categories=self.categories,
            start_global=self.x, endpoint_global=self.x + torch.tensor([.2, -.1, .3]),
            t_global=torch.tensor(.25, dtype=torch.double),
            start_repair=self.x + torch.tensor([.3, .2, -.1]),
            endpoint_repair=self.x + torch.tensor([-.1, .1, .2]),
            t_repair=torch.tensor(.6, dtype=torch.double),
            retained_mask=torch.tensor([True, False, True, False]), alpha=.4,
        )

    def loss(self, **changes):
        args = self.args.copy()
        args.update(changes)
        return chiral_cfm_loss(self.model, **args)

    def test_branches_match_direct_public_model_calls_and_weighted_mse(self):
        result = self.loss()
        common = {field.name: getattr(self.condition, field.name)
                  for field in fields(ChiralCondition)}
        expected_losses = []
        for name, mode, mask in (
            ('global', 'glob', torch.zeros(4, dtype=torch.bool)),
            ('repair', 'repair', self.args['retained_mask']),
        ):
            start = self.args['start_' + name]
            endpoint = self.args['endpoint_' + name]
            time = self.args['t_' + name]
            position = (1 - time) * start + time * endpoint
            velocity, valid = self.model(position, t=time, mode=mode,
                                         retained_positions=start, retained_mask=mask,
                                         **common)
            expected_losses.append(((velocity - (endpoint - start)) ** 2).mean())
            self.assertEqual(valid.tolist(), [True])
            self.assertTrue(torch.equal(getattr(result, mode + '_valid'), valid))
        torch.testing.assert_close(result.glob, expected_losses[0])
        torch.testing.assert_close(result.repair, expected_losses[1])
        torch.testing.assert_close(result.total, .6 * result.glob + .4 * result.repair)
        for value in (result.glob, result.repair, result.total):
            self.assertEqual(value.shape, torch.Size([]))
            self.assertTrue(torch.isfinite(value).item())
            self.assertTrue(value.requires_grad)
        for alpha in (0, 1):
            edge = self.loss(alpha=alpha)
            torch.testing.assert_close(edge.total, edge.glob if alpha == 0 else edge.repair)

    def test_total_backward_produces_finite_parameter_gradients(self):
        result = self.loss()
        result.total.backward()
        gradients = [parameter.grad for parameter in self.model.parameters()
                     if parameter.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(gradient).all().item() for gradient in gradients))

    def test_bindings_required_and_wrong_mappings_rejected(self):
        unbound = TorchChiralAtomVelocity(
            num_atom_types=3, num_bond_types=3, num_target_elements=3,
            num_target_residues=3, hidden=8, length_eps=1e-8,
            area_eps=1e-8, volume_eps=1e-8, coordinate_unit='angstrom',
        ).double()
        with self.assertRaisesRegex(ValueError, 'vocabularies.*bound'):
            chiral_cfm_loss(unbound, **self.args)
        unbound.bind_vocabularies(**self.vocab)
        with self.assertRaisesRegex(ValueError, 'bond categories.*bound'):
            chiral_cfm_loss(unbound, **self.args)
        wrong_vocab = {key: dict(value) for key, value in self.vocab.items()}
        wrong_vocab['bonds'] = {'single': 1, 'double': 0, 'other': 2}
        with self.assertRaisesRegex(ValueError, 'vocabularies'):
            self.loss(vocabularies=wrong_vocab)
        with self.assertRaisesRegex(ValueError, 'vocabularies'):
            self.loss(vocabularies={'atoms': self.vocab['atoms']})
        for categories in ({1: 'double', 2: 'single'}, {1: 'missing'}, {4: 'single'}):
            with self.subTest(categories=categories), self.assertRaisesRegex(ValueError, 'bond categories'):
                self.loss(bond_categories=categories)

    def test_actual_bond_id_must_belong_to_category_mapping_image(self):
        # ID 2 is in the bound bond vocabulary and embedding range, but is not
        # represented by either numeric order in the bound category mapping.
        condition = replace(self.condition, bond_types=torch.tensor([0, 2, 1]))
        with self.assertRaisesRegex(ValueError, 'bond_types.*bond categories'):
            self.loss(condition=condition)
        # Conversely, an ID absent from the vocabulary is rejected separately.
        unknown = replace(self.condition, atom_types=torch.tensor([0, 1, 2, 1]))
        with self.assertRaisesRegex(ValueError, 'atoms.*bound vocabulary'):
            self.loss(condition=unknown)

    def test_interface_mask_ignores_unselected_rows_and_rejects_selected_invalid_id(self):
        reference = self.loss()
        masked = replace(
            self.condition,
            target_coordinates=torch.tensor([[2., 1., 1.], [float('nan'), float('inf'), 0.]], dtype=torch.double),
            target_elements=torch.tensor([0, -123]),
            target_residues=torch.tensor([1, -456]),
        )
        result = self.loss(condition=masked)
        for name in ('glob', 'repair', 'total'):
            torch.testing.assert_close(getattr(result, name), getattr(reference, name))
        self.assertTrue(torch.equal(result.glob_valid, reference.glob_valid))
        self.assertTrue(torch.equal(result.repair_valid, reference.repair_valid))
        invalid = replace(self.condition, target_elements=torch.tensor([2, 1]))
        with self.assertRaisesRegex(ValueError, 'target_elements.*bound vocabulary'):
            self.loss(condition=invalid)
        with self.assertRaisesRegex(ValueError, 'interface_mask'):
            replace(self.condition, interface_mask=torch.tensor([False, False]))

    def test_validity_masks_describe_intermediate_geometry(self):
        # A nondegenerate start and mirrored endpoint become planar at t=1/2.
        mirrored = self.x.clone()
        mirrored[3, 2] = -1.
        result = self.loss(start_repair=self.x, endpoint_repair=mirrored,
                           t_repair=torch.tensor(.5, dtype=torch.double))
        self.assertEqual(result.glob_valid.tolist(), [True])
        self.assertEqual(result.repair_valid.tolist(), [False])
        self.assertEqual(result.glob_valid.dtype, torch.bool)
        self.assertEqual(result.repair_valid.dtype, torch.bool)
        self.assertTrue(torch.isfinite(result.total).item())

    def test_invalid_times_alpha_shapes_and_repair_masks(self):
        for alpha in (-.1, 1.1, float('nan'), float('inf')):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                self.loss(alpha=alpha)
        for alpha in (True, '0.5'):
            with self.subTest(alpha=alpha), self.assertRaises(TypeError):
                self.loss(alpha=alpha)
        for time in (torch.tensor(-.1, dtype=torch.double),
                     torch.tensor(1.1, dtype=torch.double),
                     torch.tensor(float('nan'), dtype=torch.double),
                     torch.tensor([.5], dtype=torch.double)):
            for key in ('t_global', 't_repair'):
                with self.subTest(time=time, key=key), self.assertRaises(ValueError):
                    self.loss(**{key: time})
        for mask in (torch.zeros(4, dtype=torch.bool), torch.ones(4, dtype=torch.bool),
                     torch.tensor([True, False, True]), torch.ones(4)):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                self.loss(retained_mask=mask)
        with self.assertRaises(ValueError):
            self.loss(endpoint_global=torch.zeros((4, 2), dtype=torch.double))
        with self.assertRaises(ValueError):
            self.loss(endpoint_repair=self.x.float())

    def test_mutated_condition_is_revalidated_on_loss_call(self):
        self.condition.bond_types[0] = 2
        with self.assertRaisesRegex(ValueError, 'bond_types.*bond categories'):
            self.loss()

    def condition_with_target_rows(self, coordinates, mask=None):
        count = coordinates.shape[0]
        if mask is None:
            mask = torch.ones(count, dtype=torch.bool)
        return replace(
            self.condition, target_coordinates=coordinates,
            target_elements=torch.zeros(count, dtype=torch.long),
            target_residues=torch.zeros(count, dtype=torch.long),
            interface_mask=mask,
        )

    def test_each_endpoint_complete_reordered_inclusion_rejected_before_forward(self):
        for name in ('endpoint_global', 'endpoint_repair'):
            with self.subTest(endpoint=name):
                endpoint = self.args[name]
                # The selected target is a strict superset in a different order.
                target = torch.cat((endpoint[[2, 0, 3, 1]],
                                    torch.tensor([[9., 8., 7.]], dtype=torch.double)))
                condition = self.condition_with_target_rows(target)
                with patch.object(self.model, 'forward', wraps=self.model.forward) as forward:
                    with self.assertRaisesRegex(ValueError, name):
                        self.loss(condition=condition)
                    forward.assert_not_called()

    def test_endpoint_inclusion_counts_duplicate_rows(self):
        for name in ('endpoint_global', 'endpoint_repair'):
            with self.subTest(endpoint=name):
                endpoint = self.args[name].clone()
                endpoint[1] = endpoint[0]
                # One copy is insufficient even though the set of rows matches.
                unique_rows = endpoint[[2, 0, 3]]
                condition = self.condition_with_target_rows(unique_rows)
                with patch.object(self.model, 'forward', wraps=self.model.forward) as forward:
                    self.loss(condition=condition, **{name: endpoint})
                    self.assertEqual(forward.call_count, 2)
                # A second copy completes the multiset, irrespective of order.
                complete = torch.cat((unique_rows, endpoint[[1]]))
                condition = self.condition_with_target_rows(complete)
                with patch.object(self.model, 'forward', wraps=self.model.forward) as forward:
                    with self.assertRaisesRegex(ValueError, name):
                        self.loss(condition=condition, **{name: endpoint})
                    forward.assert_not_called()

    def test_unselected_endpoint_row_does_not_complete_visible_target(self):
        for name in ('endpoint_global', 'endpoint_repair'):
            with self.subTest(endpoint=name):
                endpoint = self.args[name]
                condition = self.condition_with_target_rows(
                    endpoint[[2, 0, 3, 1]],
                    mask=torch.tensor([True, True, True, False]),
                )
                with patch.object(self.model, 'forward', wraps=self.model.forward) as forward:
                    self.loss(condition=condition)
                    self.assertEqual(forward.call_count, 2)

    def test_tensor_values_are_compared_in_actual_model_dtype(self):
        endpoint = self.args['endpoint_global']
        target = endpoint.clone()
        # These existing double tensors differ, although narrowing them to
        # float32 produces identical values. They must not be treated as equal.
        target[0, 0] += 2 ** -30
        self.assertFalse(torch.equal(target, endpoint))
        self.assertTrue(torch.equal(target.float(), endpoint.float()))
        condition = self.condition_with_target_rows(target)
        with patch.object(self.model, 'forward', wraps=self.model.forward) as forward:
            self.loss(condition=condition)
            self.assertEqual(forward.call_count, 2)

        # Once the actual model and input tensors are float32, the rounded
        # collision is real and must be rejected before either model call.
        self.model.float()
        float_args = {
            key: value.float() if isinstance(value, torch.Tensor) and value.is_floating_point()
            else value for key, value in self.args.items()
        }
        float_condition = self.condition_with_target_rows(target.float())
        float_args['condition'] = float_condition
        with patch.object(self.model, 'forward', wraps=self.model.forward) as forward:
            with self.assertRaisesRegex(ValueError, 'endpoint_global'):
                chiral_cfm_loss(self.model, **float_args)
            forward.assert_not_called()
