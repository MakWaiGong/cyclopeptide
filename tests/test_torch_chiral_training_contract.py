"""Contract tests for experimental in-memory chiral training."""

import copy
import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from cyclopeptide.flow.split_scoped_loading import ManifestEntry
    from cyclopeptide.flow.torch_chiral_loss import ChiralCondition, chiral_cfm_loss
    from cyclopeptide.flow.torch_chiral_training import (
        PairedChiralSample, train_torch_chiral_velocity,
    )
    from cyclopeptide.flow.torch_chiral_velocity import TorchChiralAtomVelocity


@unittest.skipIf(torch is None, 'PyTorch is not installed')
class ChiralTrainingContractTests(unittest.TestCase):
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
        x = torch.tensor([[0., 0., 0.], [1., 0., 0.],
                          [0., 1., 0.], [0., 0., 1.]], dtype=torch.double)
        condition = ChiralCondition(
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
        common = dict(
            condition=condition,
            start_global=x,
            start_repair=x + torch.tensor([.3, .2, -.1], dtype=torch.double),
            t_global=torch.tensor(.25, dtype=torch.double),
            t_repair=torch.tensor(.6, dtype=torch.double),
            retained_mask=torch.tensor([True, False, True, False]),
        )
        self.samples = {
            'train-id': PairedChiralSample(
                'train-id', 'train-parent', endpoint=x + torch.tensor([.2, -.1, .3], dtype=torch.double),
                **common),
            'val-id': PairedChiralSample(
                'val-id', 'val-parent', endpoint=x + torch.tensor([-.2, .1, -.3], dtype=torch.double),
                **common),
        }
        self.manifest = (
            ManifestEntry('train-id', 'train-parent', 'train'),
            ManifestEntry('test-id', 'test-parent', 'test'),
            ManifestEntry('val-id', 'val-parent', 'val'),
        )
        self.calls = []

    def fetch(self, source_id):
        self.calls.append(source_id)
        return self.samples[source_id]

    def train(self, manifest=None, fetcher=None):
        return train_torch_chiral_velocity(
            self.manifest if manifest is None else manifest,
            fetcher=self.fetch if fetcher is None else fetcher,
            model=self.model, vocabularies=self.vocab,
            bond_categories=self.categories, epochs=2, learning_rate=.01, alpha=.4,
        )

    def test_train_val_only_histories_validation_selection_and_model_isolation(self):
        initial_state = copy.deepcopy(self.model.state_dict())
        initial_training = self.model.training
        result = self.train()

        # Test metadata is present but no request for its body is authorized.
        self.assertEqual(self.calls, ['train-id', 'val-id'])
        self.assertEqual(result.epochs, 2)
        self.assertEqual(result.learning_rate, .01)
        self.assertEqual(result.alpha, .4)
        self.assertEqual(result.vocabularies, self.vocab)
        self.assertEqual(result.bond_categories, self.categories)
        self.assertEqual(len(result.train), result.epochs + 1)
        self.assertEqual(len(result.val), result.epochs + 1)
        for history, source, parent in (
            (result.train, 'train-id', 'train-parent'),
            (result.val, 'val-id', 'val-parent'),
        ):
            for score in history:
                self.assertTrue(all(math.isfinite(value)
                                    for value in (score.glob, score.repair, score.total)))
                self.assertAlmostEqual(score.total, .6 * score.glob + .4 * score.repair)
                self.assertEqual(len(score.masks), 1)
                mask = score.masks[0]
                self.assertEqual((mask.source_id, mask.parent_id), (source, parent))
                self.assertEqual(mask.tetrahedra, ((0, 1, 2, 3),))
                self.assertEqual(mask.target_sign, (1,))
                self.assertEqual(len(mask.glob_valid), 1)
                self.assertEqual(len(mask.repair_valid), 1)
                self.assertIsInstance(mask.glob_valid[0], bool)
                self.assertIsInstance(mask.repair_valid[0], bool)

        # Derive the expected index from actual recorded values, including the
        # earliest-minimum tie rule, rather than assuming a loss trajectory.
        expected_epoch = min(range(len(result.val)), key=lambda i: result.val[i].total)
        self.assertEqual(result.best_epoch, expected_epoch)
        self.assertIsNot(result.best_model, self.model)
        sample = self.samples['val-id']
        with torch.no_grad():
            selected_loss = chiral_cfm_loss(
                result.best_model, condition=sample.condition,
                vocabularies=self.vocab, bond_categories=self.categories,
                start_global=sample.start_global, endpoint_global=sample.endpoint,
                t_global=sample.t_global, start_repair=sample.start_repair,
                endpoint_repair=sample.endpoint, t_repair=sample.t_repair,
                retained_mask=sample.retained_mask, alpha=result.alpha,
            )
        self.assertAlmostEqual(selected_loss.total.item(), result.val[expected_epoch].total)
        self.assertEqual(self.model.training, initial_training)
        for name, before in initial_state.items():
            after = self.model.state_dict()[name]
            if isinstance(before, torch.Tensor):
                self.assertTrue(torch.equal(after, before), name)
            else:
                self.assertEqual(after, before, name)
        input_parameter = next(self.model.parameters())
        returned_parameter = next(result.best_model.parameters())
        self.assertIsNot(input_parameter, returned_parameter)
        before = input_parameter.detach().clone()
        with torch.no_grad():
            returned_parameter.add_(1)
        self.assertTrue(torch.equal(input_parameter, before))

    def test_outer_no_grad_still_performs_training_steps(self):
        original_step = torch.optim.SGD.step
        steps = []

        def tracking_step(optimizer, *args, **kwargs):
            parameters = [p for group in optimizer.param_groups for p in group['params']]
            before = [p.detach().clone() for p in parameters]
            has_gradient = any(p.grad is not None for p in parameters)
            output = original_step(optimizer, *args, **kwargs)
            steps.append((has_gradient, any(not torch.equal(p, old)
                                           for p, old in zip(parameters, before))))
            return output

        with patch.object(torch.optim.SGD, 'step', tracking_step):
            with torch.no_grad():
                result = self.train()
                self.assertFalse(torch.is_grad_enabled())
        self.assertEqual(self.calls, ['train-id', 'val-id'])
        self.assertEqual(len(steps), result.epochs)
        self.assertTrue(all(has_gradient for has_gradient, _ in steps))
        self.assertTrue(any(changed for _, changed in steps))
        self.assertEqual(len(result.train), result.epochs + 1)
        self.assertEqual(len(result.val), result.epochs + 1)

    def test_inference_mode_is_rejected_before_fetch(self):
        with torch.inference_mode():
            with self.assertRaisesRegex(RuntimeError, 'inference_mode'):
                self.train()
        self.assertEqual(self.calls, [])

    def test_parent_conflicts_in_any_split_are_rejected_before_fetch(self):
        for split in ('val', 'test'):
            with self.subTest(split=split):
                conflicting = (
                    ManifestEntry('train-id', 'shared-parent', 'train'),
                    ManifestEntry('val-id', 'val-parent', 'val'),
                    ManifestEntry('conflicting-id', 'shared-parent', split),
                )
                with self.assertRaisesRegex(ValueError, 'parent.*overlaps'):
                    self.train(manifest=conflicting)
                self.assertEqual(self.calls, [])

    def test_both_train_and_val_are_required_before_fetch(self):
        for missing in ('train', 'val'):
            with self.subTest(missing=missing):
                manifest = tuple(entry for entry in self.manifest if entry.split != missing)
                with self.assertRaisesRegex(ValueError, 'train.*val'):
                    self.train(manifest=manifest)
                self.assertEqual(self.calls, [])

    def test_fetched_sample_source_and_parent_must_match_manifest(self):
        for source_id in ('train-id', 'val-id'):
            for field in ('source_id', 'parent_id'):
                with self.subTest(source_id=source_id, field=field):
                    self.calls.clear()

                    def mismatching_fetch(requested):
                        sample = self.fetch(requested)
                        return replace(sample, **{field: 'incorrect'}) if requested == source_id else sample

                    with self.assertRaisesRegex(ValueError, 'source/parent.*match'):
                        self.train(fetcher=mismatching_fetch)
                    self.assertIn(source_id, self.calls)
                    self.assertNotIn('test-id', self.calls)


if __name__ == '__main__':
    unittest.main()
