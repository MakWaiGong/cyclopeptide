"""Unexecuted numerical contracts for the remote legacy model plus minibatches.

No hint architecture, empty-review sample fields, or wrapper modules are required.
These are synthetic tests, not evidence of training performance.
"""

import copy
import math
import random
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
    from cyclopeptide.flow import torch_chiral_training as training
    from cyclopeptide.flow.chiral_encoding_binding import ChiralEncodingBinding
    from cyclopeptide.flow.split_scoped_loading import ManifestEntry
    from cyclopeptide.flow.torch_chiral_loss import ChiralCondition, chiral_cfm_loss
    from cyclopeptide.flow.torch_chiral_training import (
        ChiralTrainingOptions, PairedChiralSample, train_torch_chiral_velocity,
    )
    from cyclopeptide.flow.torch_chiral_velocity import TorchChiralAtomVelocity


@unittest.skipIf(torch is None, 'PyTorch is not installed')
class ChiralMinibatchTrainingTests(unittest.TestCase):
    def setUp(self):
        # Initialize a reproducible fixture without changing caller CPU/CUDA RNGs.
        with torch.random.fork_rng(devices=[]):
            torch.random.set_rng_state(torch.Generator(device='cpu').manual_seed(12).get_state())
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
        binding = ChiralEncodingBinding(
            coordinate_unit='angstrom', vocabularies=self.vocab,
            bond_categories=self.categories,
        )
        coordinates = torch.tensor(
            [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
             [0., 0., 1.], [1., 1., .5], [-.5, 1., 1.]], dtype=torch.double,
        )
        self.train_ids = ('train-0', 'train-1', 'train-2')
        self.samples = {}
        for index, (source, n) in enumerate(zip((*self.train_ids, 'val-0'), (4, 5, 6, 4))):
            x = coordinates[:n].clone()
            condition = ChiralCondition(
                atom_types=torch.arange(n) % 2,
                bond_index=torch.stack((torch.zeros(n - 1, dtype=torch.long), torch.arange(1, n))),
                bond_types=torch.arange(n - 1) % 2,
                target_coordinates=torch.tensor([[2., 1., 1.], [-1., 2., 1.]], dtype=torch.double),
                target_elements=torch.tensor([0, 1]),
                target_residues=torch.tensor([1, 0]),
                interface_mask=torch.tensor([True, False]),
                tetrahedra=torch.tensor([[0, 1, 2, 3]]),
                target_sign=torch.tensor([1]),
            )
            shift = torch.tensor([.2 + .07 * index, -.1, .3 - .04 * index], dtype=torch.double)
            self.samples[source] = PairedChiralSample(
                source, source + '-parent', condition=condition, start_global=x,
                start_repair=x + torch.tensor([.3, .2, -.1], dtype=torch.double),
                endpoint=x * (1 + .03 * index) + shift,
                t_global=torch.tensor(.2 + .1 * index, dtype=torch.double),
                t_repair=torch.tensor(.65 - .05 * index, dtype=torch.double),
                retained_mask=torch.arange(n) % 2 == 0, encoding_binding=binding,
            )
        self.manifest = (
            ManifestEntry('train-0', 'train-0-parent', 'train'),
            ManifestEntry('test-only', 'test-parent', 'test'),
            ManifestEntry('train-1', 'train-1-parent', 'train'),
            ManifestEntry('val-0', 'val-0-parent', 'val'),
            ManifestEntry('train-2', 'train-2-parent', 'train'),
        )
        self.calls = []

    def fetch(self, source):
        self.calls.append(source)
        return self.samples[source]

    def train(self, options, *, epochs=2, fetcher=None):
        return train_torch_chiral_velocity(
            self.manifest, fetcher=self.fetch if fetcher is None else fetcher,
            model=self.model, vocabularies=self.vocab, bond_categories=self.categories,
            epochs=epochs, learning_rate=.005, alpha=.4, training_options=options,
        )

    def loss(self, model, sample):
        # Use the public loss, not the trainer's objective/accumulation helpers.
        return chiral_cfm_loss(
            model, condition=sample.condition, vocabularies=self.vocab,
            bond_categories=self.categories, start_global=sample.start_global,
            endpoint_global=sample.endpoint, t_global=sample.t_global,
            start_repair=sample.start_repair, endpoint_repair=sample.endpoint,
            t_repair=sample.t_repair, retained_mask=sample.retained_mask, alpha=.4,
        )

    @staticmethod
    def sample_tensors(sample):
        tensors = {field.name: getattr(sample, field.name) for field in fields(sample)
                   if isinstance(getattr(sample, field.name), torch.Tensor)}
        tensors.update({'condition.' + field.name: getattr(sample.condition, field.name)
                        for field in fields(ChiralCondition)})
        return tensors

    def assert_states_close(self, actual, expected, *, exact=False):
        self.assertEqual(set(actual), set(expected))
        for name, expected_value in expected.items():
            if isinstance(expected_value, torch.Tensor):
                if exact:
                    self.assertTrue(torch.equal(actual[name], expected_value), name)
                else:
                    torch.testing.assert_close(actual[name], expected_value, rtol=1e-9, atol=1e-11)
            else:
                self.assertEqual(actual[name], expected_value, name)

    def assert_histories_close(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for observed, reference in zip(actual, expected):
            self.assertEqual(observed.masks, reference.masks)
            for name in ('glob', 'repair', 'total'):
                self.assertAlmostEqual(getattr(observed, name), getattr(reference, name), places=10)

    def test_remainder_steps_single_cpu_snapshots_and_caller_isolation(self):
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.grad = torch.full_like(parameter, .125)
        before_state = copy.deepcopy(self.model.state_dict())
        before_grads = [parameter.grad.clone() for parameter in self.model.parameters()]
        before_samples = copy.deepcopy(self.samples)
        original_move, original_step = training._sample_on_device, torch.optim.SGD.step
        staged_samples, step_changes = {}, []

        def checked_move(stored, device):
            self.assertIs(staged_samples.setdefault(stored.source_id, stored), stored)
            originals = self.sample_tensors(self.samples[stored.source_id])
            for name, tensor in self.sample_tensors(stored).items():
                self.assertEqual(tensor.device.type, 'cpu')
                self.assertTrue(tensor.is_leaf)
                self.assertFalse(tensor.requires_grad)
                if tensor.numel():
                    self.assertNotEqual(tensor.data_ptr(), originals[name].data_ptr(), name)
            return original_move(stored, device)

        def checked_step(optimizer, *args, **kwargs):
            parameters = [p for group in optimizer.param_groups for p in group['params']]
            before = [p.detach().clone() for p in parameters]
            self.assertTrue(any(p.grad is not None for p in parameters))
            value = original_step(optimizer, *args, **kwargs)
            step_changes.append(any(not torch.equal(p, old) for p, old in zip(parameters, before)))
            return value

        options = ChiralTrainingOptions('cpu', 2, 41)
        with patch.object(training, '_sample_on_device', checked_move), \
             patch.object(torch.optim.SGD, 'step', checked_step):
            with torch.no_grad():
                result = self.train(options, epochs=3)
                self.assertFalse(torch.is_grad_enabled())

        expected_steps = result.epochs * math.ceil(len(self.train_ids) / options.batch_size)
        self.assertEqual(result.optimizer_steps, expected_steps)
        self.assertEqual(len(step_changes), expected_steps)
        self.assertTrue(all(step_changes))
        self.assertEqual(self.calls, ['train-0', 'train-1', 'val-0', 'train-2'])
        self.assertEqual(set(staged_samples), set(self.samples))
        self.assertNotIn('test-only', self.calls)
        self.assertEqual(result.training_options, options)
        self.assertFalse(self.model.training)
        self.assert_states_close(self.model.state_dict(), before_state, exact=True)
        for parameter, before in zip(self.model.parameters(), before_grads):
            self.assertTrue(torch.equal(parameter.grad, before))
        for source, sample in self.samples.items():
            old = self.sample_tensors(before_samples[source])
            for name, tensor in self.sample_tensors(sample).items():
                self.assertTrue(torch.equal(tensor, old[name]), (source, name))
            self.assertEqual(sample.encoding_binding, before_samples[source].encoding_binding)
        self.assertEqual(len(result.train), result.epochs + 1)
        self.assertEqual(len(result.val), result.epochs + 1)
        best_epoch = min(range(len(result.val)), key=lambda i: result.val[i].total)
        self.assertEqual(result.best_epoch, best_epoch)
        self.assertIsNot(result.best_model, self.model)
        self.assertFalse(result.best_model.training)
        self.assertTrue(all(p.device.type == 'cpu' for p in result.best_model.parameters()))
        with torch.no_grad():
            best_loss = self.loss(result.best_model, self.samples['val-0'])
        self.assertAlmostEqual(best_loss.total.item(), result.val[best_epoch].total, places=10)

    def test_remainder_matches_independent_batch_mean_updates_and_backward_is_immediate(self):
        # Heterogeneous graph sizes distinguish graph means from atom weighting;
        # three graphs with batch_size=2 force a singleton final batch every epoch.
        for max_grad_norm in (None, 1e-3):
            with self.subTest(max_grad_norm=max_grad_norm):
                reference = copy.deepcopy(self.model)
                optimizer = torch.optim.SGD(reference.parameters(), lr=.005)
                reference_steps, reference_scores = [], []
                for epoch in range(3):
                    reference.eval()
                    with torch.no_grad():
                        reference_scores.append(tuple(
                            math.fsum(self.loss(reference, self.samples[source]).total.item()
                                      for source in sources) / len(sources)
                            for sources in (self.train_ids, ('val-0',))
                        ))
                    if epoch == 2:
                        break
                    reference.train()
                    for sources in (self.train_ids[:2], self.train_ids[2:]):
                        optimizer.zero_grad(set_to_none=True)
                        losses = [self.loss(reference, self.samples[source]).total for source in sources]
                        torch.stack(losses).mean().backward()
                        if max_grad_norm is not None:
                            torch.nn.utils.clip_grad_norm_(reference.parameters(), max_grad_norm,
                                                           error_if_nonfinite=True)
                        optimizer.step()
                        reference_steps.append([p.detach().clone() for p in reference.parameters()])

                actual_steps, events = [], []
                original_step, original_loss = torch.optim.SGD.step, training._sample_loss

                def observed_step(optimizer, *args, **kwargs):
                    value = original_step(optimizer, *args, **kwargs)
                    actual_steps.append([p.detach().clone() for group in optimizer.param_groups
                                         for p in group['params']])
                    return value

                def observed_loss(model, sample, *args):
                    losses = original_loss(model, sample, *args)
                    if model.training and torch.is_grad_enabled():
                        events.append(('forward', sample.source_id))

                        def backward_seen(gradient):
                            events.append(('backward', sample.source_id))
                            return gradient

                        losses.total.register_hook(backward_seen)
                    return losses

                options = ChiralTrainingOptions('cpu', 2, 41, shuffle=False,
                                                resample_times=False, max_grad_norm=max_grad_norm)
                with patch.object(torch.optim.SGD, 'step', observed_step), \
                     patch.object(training, '_sample_loss', observed_loss):
                    result = self.train(options)
                self.assertEqual(result.optimizer_steps, 4)
                self.assertEqual(len(actual_steps), len(reference_steps))
                for actual, expected in zip(actual_steps, reference_steps):
                    self.assertEqual(len(actual), len(expected))
                    for a, e in zip(actual, expected):
                        torch.testing.assert_close(a, e, rtol=1e-9, atol=1e-11)
                self.assertTrue(any(not torch.equal(a, b)
                                    for a, b in zip(reference_steps[0], reference_steps[1])))
                self.assertEqual(events, [(phase, source) for _ in range(2)
                                          for source in self.train_ids
                                          for phase in ('forward', 'backward')])
                for epoch, (train_total, val_total) in enumerate(reference_scores):
                    self.assertAlmostEqual(result.train[epoch].total, train_total, places=10)
                    self.assertAlmostEqual(result.val[epoch].total, val_total, places=10)

    def test_large_fixed_batch_matches_legacy_full_batch(self):
        legacy = self.train(None)
        minibatch = self.train(ChiralTrainingOptions('cpu', 20, 41, shuffle=False,
                                                     resample_times=False))
        self.assertIsNone(legacy.training_options)
        self.assertEqual(legacy.optimizer_steps, legacy.epochs)
        self.assertEqual(minibatch.optimizer_steps, legacy.optimizer_steps)
        self.assert_histories_close(minibatch.train, legacy.train)
        self.assert_histories_close(minibatch.val, legacy.val)
        self.assertEqual(minibatch.best_epoch, legacy.best_epoch)
        self.assert_states_close(minibatch.best_model.state_dict(), legacy.best_model.state_dict())

    def test_seeded_cpu_runs_are_identical_and_leave_global_rngs_unchanged(self):
        options = ChiralTrainingOptions('cpu', 2, 73)
        cpu_before = torch.random.get_rng_state().clone()
        python_before = random.getstate()
        first = self.train(options)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), cpu_before))
        self.assertEqual(random.getstate(), python_before)
        second = self.train(options)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), cpu_before))
        self.assertEqual(random.getstate(), python_before)
        self.assertEqual(first.train, second.train)
        self.assertEqual(first.val, second.val)
        self.assertEqual(first.best_epoch, second.best_epoch)
        self.assert_states_close(first.best_model.state_dict(), second.best_model.state_dict(), exact=True)

    def test_only_optimization_resamples_times_and_order_rng_does_not_advance_time_rng(self):
        original_loss = training._sample_loss
        optimization_streams = []
        for shuffle in (False, True):
            optimized, evaluated = [], []
            order_rng = torch.Generator(device='cpu').manual_seed(73)

            def observed_loss(model, sample, *args):
                record = (sample.source_id, sample.t_global.item(), sample.t_repair.item())
                if model.training and torch.is_grad_enabled():
                    optimized.append(record)
                else:
                    evaluated.append(record)
                return original_loss(model, sample, *args)

            with patch.object(training, '_sample_loss', observed_loss):
                result = self.train(ChiralTrainingOptions('cpu', 2, 73, shuffle=shuffle))
            self.assertEqual(len(optimized), result.epochs * len(self.train_ids))
            self.assertEqual(len(evaluated), (result.epochs + 1) * len(self.samples))
            for source, tg, tr in evaluated:
                sample = self.samples[source]
                self.assertEqual((tg, tr), (sample.t_global.item(), sample.t_repair.item()))
            for source, tg, tr in optimized:
                sample = self.samples[source]
                self.assertTrue(0 <= tg < 1 and 0 <= tr < 1)
                self.assertNotEqual((tg, tr), (sample.t_global.item(), sample.t_repair.item()))
            for offset in range(0, len(optimized), len(self.train_ids)):
                order = [record[0] for record in optimized[offset:offset + len(self.train_ids)]]
                self.assertCountEqual(order, self.train_ids)
                if shuffle:
                    expected = torch.randperm(len(self.train_ids), generator=order_rng).tolist()
                    self.assertEqual(order, [self.train_ids[index] for index in expected])
                else:
                    self.assertEqual(order, list(self.train_ids))
            stream = [(tg, tr) for _, tg, tr in optimized]
            self.assertNotEqual(stream[:3], stream[3:])
            self.assertTrue(any(tg != tr for tg, tr in stream))
            optimization_streams.append(stream)
        # Compare by consumption order, not graph ID: shuffling deliberately
        # changes which graph receives each pair, but must not consume its RNG.
        self.assertEqual(optimization_streams[0], optimization_streams[1])

    def test_validation_ties_keep_epoch_zero_and_an_independent_model(self):
        # Freeze only the update to make a true, exactly tied validation history;
        # forward losses, backward calls and score computation remain real.
        with patch.object(torch.optim.SGD, 'step', return_value=None) as step:
            result = self.train(ChiralTrainingOptions('cpu', 2, 73))
        self.assertEqual(step.call_count, 4)
        self.assertEqual(result.best_epoch, 0)
        self.assertTrue(all(score == result.val[0] for score in result.val))
        self.assert_states_close(result.best_model.state_dict(), self.model.state_dict(), exact=True)
        original = next(self.model.parameters())
        selected = next(result.best_model.parameters())
        before = original.detach().clone()
        with torch.no_grad():
            selected.add_(1)
        self.assertTrue(torch.equal(original, before))

    def test_invalid_options_are_rejected_at_construction_and_again_before_fetch(self):
        cases = {
            'device': (None, 'mps', 'cpu:0', 'cuda:-1', 'cuda:abc'),
            'batch_size': (0, -1, True, 1.5),
            'seed': (-1, 2**63, True, 1.5),
            'shuffle': (1, None),
            'resample_times': (0, None),
            'max_grad_norm': (0, -1., True, float('nan'), float('inf')),
        }
        for name, values in cases.items():
            for value in values:
                with self.subTest(option=name, value=value):
                    kwargs = dict(device='cpu', batch_size=2, seed=73)
                    kwargs[name] = value
                    with self.assertRaises(ValueError):
                        ChiralTrainingOptions(**kwargs)
                    # Frozen dataclasses can still be corrupted via external
                    # deserialization; ingestion must validate its own snapshot.
                    options = ChiralTrainingOptions('cpu', 2, 73)
                    object.__setattr__(options, name, value)
                    with self.assertRaises(ValueError):
                        self.train(options)
                    self.assertEqual(self.calls, [])
        for value in ({'device': 'cpu', 'batch_size': 2, 'seed': 73}, False):
            with self.subTest(wrong_type=type(value)):
                with self.assertRaises(TypeError):
                    self.train(value)
                self.assertEqual(self.calls, [])

    def test_unavailable_cuda_and_out_of_range_index_fail_before_fetch(self):
        with patch.object(torch.cuda, 'is_available', return_value=False):
            with self.assertRaisesRegex(ValueError, 'CUDA.*not available'):
                self.train(ChiralTrainingOptions('cuda', 2, 73))
        self.assertEqual(self.calls, [])
        with patch.object(torch.cuda, 'is_available', return_value=True), \
             patch.object(torch.cuda, 'device_count', return_value=1):
            for device in ('cuda:1', 'cuda:999999999999999999999999999999'):
                with self.subTest(device=device):
                    with self.assertRaisesRegex(ValueError, 'CUDA device index.*unavailable'):
                        self.train(ChiralTrainingOptions(device, 2, 73))
        self.assertEqual(self.calls, [])

    def test_float32_and_float64_are_preserved_without_casting_indices(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                self.model.to(dtype=dtype)
                for source, sample in tuple(self.samples.items()):
                    condition = ChiralCondition(**{
                        field.name: (getattr(sample.condition, field.name).to(dtype=dtype)
                                     if getattr(sample.condition, field.name).is_floating_point()
                                     else getattr(sample.condition, field.name))
                        for field in fields(ChiralCondition)
                    })
                    self.samples[source] = replace(sample, condition=condition, **{
                        field.name: getattr(sample, field.name).to(dtype=dtype)
                        for field in fields(sample)
                        if isinstance(getattr(sample, field.name), torch.Tensor)
                        and getattr(sample, field.name).is_floating_point()
                    })
                result = self.train(ChiralTrainingOptions('cpu', 2, 73), epochs=1)
                self.assertTrue(all(p.dtype == dtype for p in result.best_model.parameters()))
                self.assertTrue(all(p.device.type == 'cpu' for p in result.best_model.parameters()))
                self.assertEqual(result.optimizer_steps, 2)
                for sample in self.samples.values():
                    self.assertEqual(sample.endpoint.dtype, dtype)
                    self.assertEqual(sample.condition.atom_types.dtype, torch.long)
                    self.assertEqual(sample.retained_mask.dtype, torch.bool)

    def test_half_and_mixed_model_dtypes_are_rejected_before_fetch(self):
        original = copy.deepcopy(self.model)
        for mode in ('half', 'mixed'):
            with self.subTest(mode=mode):
                self.model = copy.deepcopy(original)
                if mode == 'half':
                    self.model.half()
                else:
                    parameter = next(self.model.parameters())
                    parameter.data = parameter.data.float()
                with self.assertRaisesRegex(ValueError, 'float32 or float64'):
                    self.train(ChiralTrainingOptions('cpu', 2, 73))
                self.assertEqual(self.calls, [])

    def test_legacy_sample_schema_and_omitted_options_match_explicit_none(self):
        self.assertEqual(tuple(field.name for field in fields(PairedChiralSample)), (
            'source_id', 'parent_id', 'condition', 'start_global', 'start_repair',
            'endpoint', 't_global', 't_repair', 'retained_mask', 'encoding_binding',
        ))
        omitted = train_torch_chiral_velocity(
            self.manifest, fetcher=self.fetch, model=self.model, vocabularies=self.vocab,
            bond_categories=self.categories, epochs=2, learning_rate=.005, alpha=.4,
        )
        explicit = self.train(None)
        self.assertIsNone(omitted.training_options)
        self.assertEqual(omitted.optimizer_steps, omitted.epochs)
        self.assert_histories_close(omitted.train, explicit.train)
        self.assert_histories_close(omitted.val, explicit.val)
        self.assert_states_close(omitted.best_model.state_dict(),
                                 explicit.best_model.state_dict(), exact=True)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), 'CUDA is not available')
    def test_cuda_inputs_are_cpu_staged_and_selected_model_stays_on_cuda(self):
        device = torch.device('cuda', torch.cuda.current_device())
        self.model.to(device)
        for source, sample in tuple(self.samples.items()):
            condition = ChiralCondition(**{
                field.name: getattr(sample.condition, field.name).to(device)
                for field in fields(ChiralCondition)
            })
            self.samples[source] = replace(sample, condition=condition, **{
                field.name: getattr(sample, field.name).to(device) for field in fields(sample)
                if isinstance(getattr(sample, field.name), torch.Tensor)
            })
        original_move, staged_sources = training._sample_on_device, set()

        def checked_move(stored, destination):
            staged_sources.add(stored.source_id)
            self.assertTrue(all(t.device.type == 'cpu' for t in self.sample_tensors(stored).values()))
            moved = original_move(stored, destination)
            original_tensors = self.sample_tensors(self.samples[stored.source_id])
            for name, tensor in self.sample_tensors(moved).items():
                self.assertEqual(tensor.device, device)
                self.assertEqual(tensor.dtype, original_tensors[name].dtype)
            return moved

        cpu_rng = torch.random.get_rng_state().clone()
        cuda_rng = torch.cuda.get_rng_state(device).clone()
        with patch.object(training, '_sample_on_device', checked_move):
            result = self.train(ChiralTrainingOptions(str(device), 2, 73), epochs=1)
        self.assertEqual(result.optimizer_steps, 2)
        self.assertEqual(staged_sources, set(self.samples))
        self.assertEqual(self.calls, ['train-0', 'train-1', 'val-0', 'train-2'])
        self.assertTrue(all(p.device == device and p.dtype == torch.double
                            for p in result.best_model.parameters()))
        with torch.no_grad():
            selected = self.loss(result.best_model, self.samples['val-0'])
        self.assertAlmostEqual(selected.total.item(), result.val[result.best_epoch].total, places=8)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), cpu_rng))
        self.assertTrue(torch.equal(torch.cuda.get_rng_state(device), cuda_rng))


if __name__ == '__main__':
    unittest.main()
