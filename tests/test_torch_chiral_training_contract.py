"""Contract tests for experimental in-memory chiral training."""

import copy
import math
import pickle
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
    from cyclopeptide.flow.chiral_encoding_binding import ChiralEncodingBinding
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
        self.binding = ChiralEncodingBinding(
            coordinate_unit='angstrom', vocabularies=self.vocab,
            bond_categories=self.categories,
        )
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
            encoding_binding=self.binding,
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

    def assert_sample_binding_rejected_before_execution(self, source_id, sample):
        self.calls.clear()

        def fetch(requested):
            original = self.fetch(requested)
            return sample if requested == source_id else original

        # The trainer deep-copies the input model, so patch the class method and
        # the optimizer class, not just self.model.forward. A step guard makes
        # the intended no-update boundary explicit even if construction changes.
        with patch.object(TorchChiralAtomVelocity, 'forward',
                          side_effect=AssertionError('forward was called')) as forward, \
             patch.object(torch.optim.SGD, 'step',
                          side_effect=AssertionError('optimizer step was called')) as step, \
             patch.object(torch.optim, 'SGD',
                          side_effect=AssertionError('optimizer was constructed')) as optimizer:
            with self.assertRaises((TypeError, ValueError)) as error:
                self.train(fetcher=fetch)
        self.assertRegex(str(error.exception).lower(), 'encoding|binding|vocabulary|indices')
        expected_calls = (['train-id'] if source_id == 'train-id'
                          else ['train-id', 'val-id'])
        self.assertEqual(self.calls, expected_calls)
        forward.assert_not_called()
        optimizer.assert_not_called()
        step.assert_not_called()

    def test_semantically_equal_bindings_ignore_mapping_insertion_order(self):
        reordered_vocabularies = {
            name: dict(reversed(tuple(mapping.items())))
            for name, mapping in reversed(tuple(self.vocab.items()))
        }
        reordered = ChiralEncodingBinding(
            coordinate_unit='angstrom', vocabularies=reordered_vocabularies,
            bond_categories=dict(reversed(tuple(self.categories.items()))),
        )
        self.assertEqual(reordered, self.binding)
        self.samples['train-id'] = replace(self.samples['train-id'], encoding_binding=reordered)
        result = self.train()
        self.assertEqual(self.calls, ['train-id', 'val-id'])
        self.assertEqual(len(result.train), result.epochs + 1)

    def test_model_metadata_equal_integral_float_bond_orders_are_accepted(self):
        self.model._bond_categories = {1.0: 'single', 2.0: 'double'}
        self.assertTrue(all(type(order) is float for order in self.model._bond_categories))
        self.assertEqual(self.model._bond_categories, self.categories)
        result = self.train()
        self.assertEqual(self.calls, ['train-id', 'val-id'])
        self.assertEqual(len(result.train), result.epochs + 1)

    def test_model_boolean_metadata_is_rejected_before_any_fetch(self):
        original_model = self.model
        for corruption in ('boolean-index', 'boolean-bond-order'):
            with self.subTest(corruption=corruption):
                self.model = copy.deepcopy(original_model)
                self.calls.clear()
                if corruption == 'boolean-index':
                    self.model._vocabularies['atoms']['N'] = True
                    self.assertIs(self.model._vocabularies['atoms']['N'], True)
                    self.assertEqual(self.model._vocabularies, self.vocab)
                else:
                    category = self.model._bond_categories.pop(1)
                    self.model._bond_categories[True] = category
                    self.assertTrue(any(type(order) is bool
                                        for order in self.model._bond_categories))
                    self.assertEqual(self.model._bond_categories, self.categories)

                with patch.object(TorchChiralAtomVelocity, 'forward',
                                  side_effect=AssertionError('forward was called')) as forward, \
                     patch.object(torch.optim.SGD, 'step',
                                  side_effect=AssertionError('optimizer step was called')) as step, \
                     patch.object(torch.optim, 'SGD',
                                  side_effect=AssertionError('optimizer was constructed')) as optimizer:
                    with self.assertRaises((TypeError, ValueError)) as error:
                        self.train()
                self.assertTrue(str(error.exception).strip())
                self.assertEqual(self.calls, [])
                forward.assert_not_called()
                optimizer.assert_not_called()
                step.assert_not_called()

    def test_fetch_time_input_metadata_mutation_does_not_change_expected_snapshot(self):
        original_vocab = copy.deepcopy(self.vocab)
        original_categories = dict(self.categories)

        def fetch_and_mutate(requested):
            sample = self.fetch(requested)
            if requested == 'train-id':
                # Mutate only caller-owned dictionaries after the trainer has
                # checked and captured them; no concurrent mutation is implied.
                self.vocab['atoms']['C'] = 2
                self.vocab['target_elements'].clear()
                self.categories[1] = 'changed'
            return sample

        result = self.train(fetcher=fetch_and_mutate)
        self.assertEqual(self.calls, ['train-id', 'val-id'])
        self.assertEqual(self.binding, ChiralEncodingBinding(
            coordinate_unit='angstrom', vocabularies=original_vocab,
            bond_categories=original_categories))
        self.assertEqual(result.vocabularies, original_vocab)
        self.assertEqual(result.bond_categories, original_categories)

    def test_each_encoding_mismatch_is_rejected_for_train_and_val(self):
        variants = {}
        for name in self.vocab:
            altered = copy.deepcopy(self.vocab)
            first, second = list(altered[name])[:2]
            altered[name][first], altered[name][second] = altered[name][second], altered[name][first]
            self.assertEqual(set(altered[name].values()), set(self.vocab[name].values()))
            variants[name] = ChiralEncodingBinding(
                coordinate_unit='angstrom', vocabularies=altered, bond_categories=self.categories)
        variants['bond_categories'] = ChiralEncodingBinding(
            coordinate_unit='angstrom', vocabularies=self.vocab,
            bond_categories={1: 'double', 2: 'single'})
        variants['coordinate_unit'] = ChiralEncodingBinding(
            coordinate_unit='nanometer', vocabularies=self.vocab, bond_categories=self.categories)

        for source_id in ('train-id', 'val-id'):
            for name, binding in variants.items():
                with self.subTest(source_id=source_id, mismatch=name):
                    sample = replace(self.samples[source_id], encoding_binding=binding)
                    self.assert_sample_binding_rejected_before_execution(source_id, sample)

    def test_missing_wrong_type_and_legacy_field_do_not_inherit_model_metadata(self):
        for source_id in ('train-id', 'val-id'):
            original = self.samples[source_id]
            legacy = replace(original)
            # PairedChiralSample is currently a non-slotted dataclass: removing
            # the instance entry simulates the field layout of an old pickle,
            # but is not a claim that an actual historical pickle was tested.
            object.__delattr__(legacy, 'encoding_binding')
            self.assertNotIn('encoding_binding', vars(legacy))
            legacy_round_trip = pickle.loads(pickle.dumps(legacy))
            self.assertNotIn('encoding_binding', vars(legacy_round_trip))
            self.assertIsNone(legacy_round_trip.encoding_binding)
            for name, sample in (
                ('none', replace(original, encoding_binding=None)),
                ('dict', replace(original, encoding_binding={'coordinate_unit': 'angstrom'})),
                ('tuple', replace(original, encoding_binding=(self.binding,))),
                ('legacy-layout', legacy),
                ('legacy-layout-round-trip', legacy_round_trip),
            ):
                with self.subTest(source_id=source_id, binding=name):
                    self.assert_sample_binding_rejected_before_execution(source_id, sample)

    def test_malformed_binding_snapshots_are_rejected_on_consumption(self):
        for source_id in ('train-id', 'val-id'):
            for corruption in ('bool-index', 'duplicate-label', 'bool-bond-order',
                               'duplicate-numeric-bond-order'):
                with self.subTest(source_id=source_id, corruption=corruption):
                    # Simulate corrupted deserialization or bypassed construction;
                    # this is not a claim of resistance to malicious objects.
                    binding = ChiralEncodingBinding(
                        coordinate_unit='angstrom', vocabularies=self.vocab,
                        bond_categories=self.categories)
                    if corruption in ('bool-index', 'duplicate-label'):
                        rows = list(binding.vocabularies)
                        name, entries = rows[0]
                        entries = list(entries)
                        if corruption == 'bool-index':
                            # Python considers True == 1: equality alone must not
                            # admit an invalid Boolean categorical index.
                            entries[1] = (entries[1][0], True)
                        else:
                            entries[1] = (entries[0][0], entries[1][1])
                        rows[0] = (name, tuple(entries))
                        object.__setattr__(binding, 'vocabularies', tuple(rows))
                    elif corruption == 'bool-bond-order':
                        rows = list(binding.bond_categories)
                        rows[0] = (True, rows[0][1])
                        object.__setattr__(binding, 'bond_categories', tuple(rows))
                    else:
                        # Direct dict construction would collapse equal 1 and
                        # 1.0 keys, so preserve both in the damaged tuple.
                        object.__setattr__(binding, 'bond_categories',
                                           ((1, 'single'), (1.0, 'double')))
                    if corruption in ('bool-index', 'bool-bond-order'):
                        self.assertEqual(binding, self.binding)
                    sample = replace(self.samples[source_id], encoding_binding=binding)
                    self.assert_sample_binding_rejected_before_execution(source_id, sample)

    def test_sample_pickle_round_trip_and_legacy_constructor(self):
        sample = self.samples['train-id']
        restored = pickle.loads(pickle.dumps(sample))
        self.assertEqual(restored.encoding_binding, self.binding)
        self.assertIsNot(restored.encoding_binding, self.binding)
        self.assertIsNot(restored.endpoint, sample.endpoint)
        self.assertTrue(torch.equal(restored.condition.atom_types, sample.condition.atom_types))
        self.assertTrue(torch.equal(restored.endpoint, sample.endpoint))
        self.samples['train-id'] = restored
        result = self.train()
        self.assertEqual(self.calls, ['train-id', 'val-id'])
        self.assertEqual(len(result.train), result.epochs + 1)
        # The old positional constructor remains valid, but its default binding
        # is not a substitute for a declaration when the trainer consumes it.
        legacy = PairedChiralSample(
            sample.source_id, sample.parent_id, sample.condition, sample.start_global,
            sample.start_repair, sample.endpoint, sample.t_global, sample.t_repair,
            sample.retained_mask)
        self.assertIsNone(legacy.encoding_binding)
        self.assert_sample_binding_rejected_before_execution('train-id', legacy)

    def test_different_tensor_values_do_not_authenticate_declarations(self):
        sample = self.samples['train-id']
        c = sample.condition
        changed = replace(c, atom_types=1 - c.atom_types, bond_types=1 - c.bond_types,
                          target_elements=1 - c.target_elements,
                          target_residues=1 - c.target_residues)
        for name in ('atom_types', 'bond_types', 'target_elements', 'target_residues'):
            self.assertFalse(torch.equal(getattr(changed, name), getattr(c, name)))
        self.samples['train-id'] = replace(sample, condition=changed)
        self.assertEqual(self.samples['train-id'].encoding_binding, self.binding)
        # A matching caller declaration is accepted, not proof of which encoder
        # really produced these in-range tensor values.
        result = self.train()
        self.assertEqual(self.calls, ['train-id', 'val-id'])
        self.assertEqual(len(result.train), result.epochs + 1)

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

    def test_source_and_parent_mismatch_precedes_missing_binding(self):
        for source_id in ('train-id', 'val-id'):
            for field in ('source_id', 'parent_id'):
                with self.subTest(source_id=source_id, field=field):
                    self.calls.clear()

                    def mismatching_fetch(requested):
                        sample = self.fetch(requested)
                        if requested == source_id:
                            return replace(sample, encoding_binding=None, **{field: 'incorrect'})
                        return sample

                    with patch.object(TorchChiralAtomVelocity, 'forward') as forward, \
                         patch.object(torch.optim, 'SGD') as optimizer:
                        with self.assertRaisesRegex(ValueError, 'source/parent.*match'):
                            self.train(fetcher=mismatching_fetch)
                    self.assertEqual(self.calls, ['train-id'] if source_id == 'train-id'
                                     else ['train-id', 'val-id'])
                    forward.assert_not_called()
                    optimizer.assert_not_called()
                    optimizer.return_value.step.assert_not_called()

    def test_invalid_sample_content_precedes_missing_binding(self):
        for source_id in ('train-id', 'val-id'):
            original = self.samples[source_id]
            cases = [('condition-type', replace(original, condition=None), TypeError,
                      'condition must be ChiralCondition')]
            for field in fields(ChiralCondition):
                condition = copy.deepcopy(original.condition)
                # Simulate an invalid stored tensor without invoking its
                # constructor, which correctly rejects invalid inputs itself.
                object.__setattr__(condition, field.name, None)
                cases.append((f'condition.{field.name}', replace(original, condition=condition),
                              TypeError, f'{field.name} must be a Tensor'))
            for name in ('start_global', 'start_repair', 'endpoint', 't_global', 't_repair',
                         'retained_mask'):
                cases.append((name, replace(original, **{name: None}), TypeError,
                              f'{name} must be a Tensor'))
            nonleaf = original.endpoint.detach().clone().requires_grad_() + 0
            self.assertFalse(nonleaf.is_leaf)
            cases.append(('nonleaf-endpoint', replace(original, endpoint=nonleaf), ValueError,
                          'endpoint must be a no-grad leaf Tensor'))
            for name, bad_sample, exception_type, message in cases:
                with self.subTest(source_id=source_id, invalid=name):
                    self.calls.clear()
                    bad_sample = replace(bad_sample, encoding_binding=None)

                    def fetch(requested):
                        sample = self.fetch(requested)
                        return bad_sample if requested == source_id else sample

                    with patch.object(TorchChiralAtomVelocity, 'forward') as forward, \
                         patch.object(torch.optim, 'SGD') as optimizer:
                        with self.assertRaisesRegex(exception_type, message):
                            self.train(fetcher=fetch)
                    self.assertEqual(self.calls, ['train-id'] if source_id == 'train-id'
                                     else ['train-id', 'val-id'])
                    forward.assert_not_called()
                    optimizer.assert_not_called()
                    optimizer.return_value.step.assert_not_called()


if __name__ == '__main__':
    unittest.main()
