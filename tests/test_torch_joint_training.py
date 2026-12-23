"""Synthetic trainer contracts only; no real-data optimization or quality claim."""

from copy import deepcopy
from dataclasses import fields, replace
import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_joint_catalog import synthetic_library
from cyclopeptide.data.joint_catalog import build_explicit_joint_catalog

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from cyclopeptide.data.chiral_loading import fixed_vocabularies
    from cyclopeptide.data.joint_loading import JointTrainingRecord, record_from_dict, record_to_dict
    from cyclopeptide.flow.split_scoped_loading import ManifestEntry
    from cyclopeptide.flow.torch_joint_flow import TorchJointFlow
    from cyclopeptide.flow import torch_joint_training as training


@unittest.skipIf(torch is None, 'PyTorch is not installed')
class JointTrainingTests(unittest.TestCase):
    def setUp(self):
        self.catalog = build_explicit_joint_catalog(
            synthetic_library(('ALA', 'CYS')), residue_codes=('ALA', 'CYS'),
            min_residues=2, max_residues=3)
        vocabulary = fixed_vocabularies()
        self.target_encoding = {'target_elements': vocabulary['target_elements'],
                                'target_residues': vocabulary['target_residues'],
                                'coordinate_unit': 'angstrom'}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(701)
            self.model = TorchJointFlow(
                self.catalog, hidden=8, num_target_elements=len(vocabulary['target_elements']),
                num_target_residues=len(vocabulary['target_residues']),
                coordinate_scale=2., length_eps=1e-8, area_eps=1e-8, volume_eps=1e-8).double()
        self.model.bind_target_encoding(**self.target_encoding)
        self.options = training.JointTrainingOptions(
            epochs=1, lr=.0001, batch_size=2, seed=319, device='cpu',
            coordinate_weight=.8, discrete_weight=.7, alpha=.35,
            noise_scale=1.2, ghost_scale=.9, repair_noise_scale=.2,
            retained_fraction=.5, max_grad_norm=10.,
            max_staging_records=10, max_staging_bytes=2_000_000)
        self.manifest = (
            ManifestEntry('train-1', 'parent-1', 'train'),
            ManifestEntry('test-1', 'parent-test', 'test'),
            ManifestEntry('val-1', 'parent-val', 'val'))
        self.records = {source: self.record(source, parent, offset) for source, parent, offset in
                        (('train-1', 'parent-1', 0.), ('val-1', 'parent-val', .3))}
        self.calls = []

    def record(self, source, parent, offset):
        tokens = (0, 1, self.catalog.layout.pad_token, 0)
        decoded = self.catalog.decode_endpoint(tokens)
        ideals = {(template.code, atom.name): atom.ideal
                  for template in self.catalog.templates for atom in template.atoms}
        coordinates = []
        for atom, slot in zip(decoded.graph.atoms, decoded.slot_indices):
            x, y, z = ideals[atom.unit_template, atom.name]
            coordinates.append((x + offset + 7. * (slot // len(self.catalog.atom_keys)), y, z))
        return JointTrainingRecord(
            source, parent, self.catalog.layout.fingerprint(), tokens,
            decoded.slot_indices, tuple(coordinates),
            ((2., -1., .5), (-2., .5, 1.), (100., 101., -100.)),
            (0, 1, 2), (0, 1, 3), (True, True, False),
            {'synthetic': True, 'notes': ['not chemical evidence'],
             'source_split': 'val' if source.startswith('val-') else 'train',
             'coordinate_unit': 'angstrom', 'coordinate_frame': 'synthetic-common-frame',
             'target_encoding': self.target_encoding})

    def fetch(self, source):
        self.calls.append(source)
        return self.records[source]

    def preflight(self, **updates):
        kwargs = dict(manifest=self.manifest, fetcher=self.fetch,
                      model=self.model, options=self.options)
        kwargs.update(updates)
        return training.preflight_joint_flow(**kwargs)

    def train(self, **updates):
        kwargs = dict(manifest=self.manifest, fetcher=self.fetch,
                      model=self.model, options=self.options)
        kwargs.update(updates)
        return training.train_joint_flow(**kwargs)

    def prepared(self):
        return training._prepare(self.manifest, self.fetch, self.model, self.options)

    def test_preflight_never_constructs_optimizer_and_two_objectives_have_shared_gradients(self):
        with patch.object(torch.optim, 'SGD', side_effect=AssertionError('SGD constructed')) as sgd:
            result = self.preflight()
        sgd.assert_not_called()
        self.assertEqual(result.optimizer_steps, 0)
        self.assertEqual(self.calls, ['train-1', 'val-1'])
        for name in ('coordinate', 'discrete', 'shared_coordinate', 'shared_discrete'):
            self.assertTrue(math.isfinite(result.gradient_norms[name]))
            self.assertGreater(result.gradient_norms[name], 0.)
        self.assertEqual(result.train.graphs, 1)
        self.assertIn('not endpoint quality', result.probe_description)
        self.assertTrue(result.parameters_unchanged and result.finite_gradients)

    def test_preflight_preserves_parameters_existing_gradients_modes_rng_and_threads(self):
        self.model.train()
        self.model.residue_head.eval()  # Preserve mixed module modes too.
        first = next(self.model.parameters())
        first.grad = torch.ones_like(first)
        before = training._model_snapshot(self.model)
        cpu, python = torch.random.get_rng_state().clone(), random.getstate()
        threads = (torch.get_num_threads(), torch.get_num_interop_threads())
        numpy = sys.modules.get('numpy')
        numpy_before = deepcopy(numpy.random.get_state()) if numpy is not None else None
        result = self.preflight()
        training._assert_snapshot(self.model, before)
        self.assertTrue(torch.equal(cpu, torch.random.get_rng_state()))
        self.assertEqual(python, random.getstate())
        self.assertEqual(threads, (torch.get_num_threads(), torch.get_num_interop_threads()))
        if numpy is not None:
            after = numpy.random.get_state()
            self.assertEqual(numpy_before[0], after[0])
            self.assertTrue((numpy_before[1] == after[1]).all())
            self.assertEqual(numpy_before[2:], after[2:])
        self.assertTrue(result.global_rng_preserved and result.threads_preserved and result.modes_preserved)

    def test_explicit_one_epoch_changes_only_working_model_and_counts_real_steps(self):
        before = training._model_snapshot(self.model)
        cpu = torch.random.get_rng_state().clone()
        old_step = torch.optim.SGD.step
        calls = []

        def step(optimizer, *args, **kwargs):
            calls.append(1)
            return old_step(optimizer, *args, **kwargs)

        with patch.object(torch.optim.SGD, 'step', step):
            result = self.train()
        self.assertEqual(len(calls), 1)
        self.assertEqual(result.optimizer_steps, 1)
        self.assertGreater(result.final_parameter_delta_linf, 0.)
        self.assertEqual(len(result.train), 2)
        self.assertEqual(len(result.val), 2)
        self.assertIn(result.best_epoch, (0, 1))
        self.assertIsNot(result.best_model, self.model)
        training._assert_snapshot(self.model, before)
        self.assertTrue(torch.equal(cpu, torch.random.get_rng_state()))

    def test_epoch_zero_is_a_valid_best_model_and_history_is_compact(self):
        scores = [training.JointSplitScore(1., 1., value, 1., 1., 1)
                  for value in (2., 1., 2., 3.)]
        with patch.object(training, '_score', side_effect=scores):
            result = self.train()
        self.assertEqual(result.best_epoch, 0)
        for left, right in zip(self.model.parameters(), result.best_model.parameters()):
            self.assertTrue(torch.equal(left, right))
        self.assertGreater(result.final_parameter_delta_linf, 0.)
        self.assertNotIn('masks', {field.name for field in fields(training.JointSplitScore)})
        self.assertEqual(len(result.corruption), 2)

    def test_validation_never_backpropagates_or_alters_training_update(self):
        first = self.train()
        old = self.records['val-1']
        self.records['val-1'] = replace(old, coordinates=tuple((x + 20, y, z) for x, y, z in old.coordinates))
        second = self.train()
        self.assertEqual(first.final_parameter_delta_linf, second.final_parameter_delta_linf)
        self.assertEqual(first.train, second.train)
        self.assertNotEqual(first.val, second.val)
        self.assertNotIn('test-1', self.calls)

    def test_partial_minibatch_normalizes_by_actual_graph_count_and_clips(self):
        for index in (2, 3):
            source, parent = f'train-{index}', f'parent-{index}'
            self.records[source] = self.record(source, parent, 0.)
            self.manifest += (ManifestEntry(source, parent, 'train'),)
        observed = []
        old_step = torch.optim.SGD.step

        def simple_pair(work, _sample, _options, _rng):
            # Every graph contributes gradient 20 at the same scalar. Averaging
            # by a configured batch size of 2 would incorrectly halve the last.
            loss = next(work.parameters()).reshape(-1)[0] * 20.
            branch = SimpleNamespace(total=loss)
            return branch, branch

        def step(optimizer, *args, **kwargs):
            gradients = [p.grad.detach() for group in optimizer.param_groups
                         for p in group['params'] if p.grad is not None]
            observed.append(math.hypot(*(float(torch.linalg.vector_norm(g)) for g in gradients)))
            return old_step(optimizer, *args, **kwargs)

        score = training.JointSplitScore(1., 1., 1., 1., 1., 1)
        with patch.object(training, '_pair', side_effect=simple_pair), \
                patch.object(training, '_score', return_value=score), \
                patch.object(torch.optim.SGD, 'step', step):
            result = self.train(options=replace(self.options, max_grad_norm=15.))
        self.assertEqual(result.optimizer_steps, 2)
        self.assertEqual(len(observed), 2)
        for norm in observed:
            self.assertAlmostEqual(norm, 15., places=5)

    def test_metadata_parent_overlap_invalid_labels_and_duplicate_sources_reject_before_fetch(self):
        variants = (
            (self.manifest[0], ManifestEntry('test-1', 'parent-1', 'test'), self.manifest[2]),
            (self.manifest[0], ManifestEntry('test-1', 'parent-test', 'invalid'), self.manifest[2]),
            (self.manifest[0], ManifestEntry('train-1', 'other', 'val')),
            (self.manifest[0],), list(self.manifest))
        for manifest in variants:
            with self.subTest(manifest=manifest):
                self.calls.clear()
                with self.assertRaises((ValueError, TypeError)):
                    self.preflight(manifest=manifest)
                self.assertEqual(self.calls, [])

    def test_layout_missing_slots_reordered_slots_and_no_actual_atoms_are_rejected(self):
        base = self.records['train-1']
        changes = (
            dict(layout_fingerprint='b' * 64),
            dict(slot_indices=base.slot_indices[:-1], coordinates=base.coordinates[:-1]),
            dict(slot_indices=tuple(reversed(base.slot_indices))),
            dict(slot_indices=(), coordinates=()),
            dict(source_id='different'),
            dict(target_elements=(0, 1, 1000)),
        )
        for change in changes:
            with self.subTest(change=change):
                # Bypass dataclass construction to exercise the trainer trust boundary.
                bad = deepcopy(base)
                for key, value in change.items():
                    object.__setattr__(bad, key, value)
                self.records['train-1'] = bad
                with patch.object(TorchJointFlow, 'forward', side_effect=AssertionError('forward')):
                    with self.assertRaises((ValueError, TypeError)):
                        self.preflight()
        self.records['train-1'] = base

    def test_record_budget_is_metadata_first_and_byte_budget_precedes_forward(self):
        with self.assertRaisesRegex(ValueError, 'record budget'):
            self.preflight(options=replace(self.options, max_staging_records=1))
        self.assertEqual(self.calls, [])
        with patch.object(TorchJointFlow, 'forward', side_effect=AssertionError('forward')):
            with self.assertRaisesRegex(ValueError, 'bytes budget'):
                self.preflight(options=replace(self.options, max_staging_bytes=1))
        self.assertEqual(self.calls, ['train-1'])

    def test_missing_or_mismatched_source_split_rejects_before_forward(self):
        for source in ('train-1', 'val-1'):
            original = self.records[source]
            for declared in (None, 'val' if source.startswith('train') else 'train', 'test'):
                with self.subTest(source=source, declared=declared):
                    bad = deepcopy(original)
                    if declared is None:
                        del bad.provenance['source_split']
                    else:
                        bad.provenance['source_split'] = declared
                    self.records[source] = bad
                    with patch.object(TorchJointFlow, 'forward', side_effect=AssertionError('forward')) as forward, \
                            patch.object(torch.optim, 'SGD', side_effect=AssertionError('SGD')) as optimizer:
                        with self.assertRaisesRegex(ValueError, 'source_split|split'):
                            self.preflight()
                    forward.assert_not_called()
                    optimizer.assert_not_called()
            self.records[source] = original

    def test_mirrored_json_endpoint_rejects_before_forward(self):
        serialized = record_to_dict(self.records['train-1'])
        serialized['coordinates'] = [[-x, y, z] for x, y, z in serialized['coordinates']]
        self.records['train-1'] = record_from_dict(serialized)
        with patch.object(TorchJointFlow, 'forward', side_effect=AssertionError('forward')) as forward, \
                patch.object(torch.optim, 'SGD', side_effect=AssertionError('SGD')) as optimizer:
            with self.assertRaisesRegex(ValueError, 'stereo|geometry'):
                self.preflight()
        forward.assert_not_called()
        optimizer.assert_not_called()

    def test_target_encoding_missing_or_permuted_rejects_before_forward(self):
        original = self.records['train-1']
        for kind in ('missing', 'permuted'):
            with self.subTest(kind=kind):
                bad = deepcopy(original)
                if kind == 'missing':
                    del bad.provenance['target_encoding']
                else:
                    mapping = bad.provenance['target_encoding']['target_elements']
                    first, second = list(mapping)[:2]
                    mapping[first], mapping[second] = mapping[second], mapping[first]
                self.records['train-1'] = bad
                with patch.object(TorchJointFlow, 'forward', side_effect=AssertionError('forward')) as forward:
                    with self.assertRaisesRegex(ValueError, 'target_encoding'):
                        self.preflight()
                forward.assert_not_called()
        self.records['train-1'] = original

    def test_unbound_target_encoding_rejects_before_fetch(self):
        with torch.random.fork_rng(devices=[]):
            model = TorchJointFlow(
                self.catalog, hidden=8, num_target_elements=self.model.num_target_elements,
                num_target_residues=self.model.num_target_residues,
                coordinate_scale=2., length_eps=1e-8, area_eps=1e-8, volume_eps=1e-8).double()
        with self.assertRaisesRegex(ValueError, 'target_encoding'):
            self.preflight(model=model)
        self.assertEqual(self.calls, [])

    def test_immediate_snapshot_prevents_later_fetch_mutation(self):
        def mutate(source):
            if source == 'val-1':
                self.records['train-1'].provenance['notes'].append('later caller mutation')
            return self.fetch(source)

        work, groups, _options, _bytes, _corruption = training._prepare(
            self.manifest, mutate, self.model, self.options)
        self.assertEqual(groups['train'][0].record.provenance['notes'], ['not chemical evidence'])
        self.assertIsNot(groups['train'][0].record, self.records['train-1'])
        self.assertIsNot(work, self.model)

    def test_cuda_request_never_falls_back_or_fetches(self):
        with patch.object(torch.cuda, 'is_available', return_value=False):
            with self.assertRaisesRegex(ValueError, 'CUDA.*no CPU fallback'):
                self.preflight(options=replace(self.options, device='cuda:0'))
        self.assertEqual(self.calls, [])

    @staticmethod
    def unpack_path(path):
        start = path.state.x - path.state.t * path.target_velocity
        endpoint = path.state.x + (1 - path.state.t) * path.target_velocity
        return start, endpoint

    def test_priors_ghosts_and_times_resample_but_probes_replay_exactly(self):
        work, groups, options, _bytes, _corruption = self.prepared()
        sample = groups['train'][0]
        rng = training._generator(400)
        first, _ = training._draw_path(sample, work, options, rng, mode='glob')
        second, _ = training._draw_path(sample, work, options, rng, mode='glob')
        first_start, first_endpoint = self.unpack_path(first)
        second_start, second_endpoint = self.unpack_path(second)
        self.assertFalse(torch.equal(first_start, second_start))
        self.assertNotEqual(first.state.t.item(), second.state.t.item())
        ghost = torch.ones(work.layout.num_atom_slots, dtype=torch.bool)
        ghost[sample.slot_indices] = False
        self.assertFalse(torch.equal(first_endpoint[ghost], second_endpoint[ghost]))
        torch.testing.assert_close(first_endpoint[sample.slot_indices], sample.coordinates)
        replay, _ = training._draw_path(sample, work, options, training._generator(400), mode='glob')
        self.assertTrue(torch.equal(first.state.x, replay.state.x))
        self.assertTrue(torch.equal(first.state.tokens, replay.state.tokens))
        self.assertTrue(torch.equal(first.target_velocity, replay.target_velocity))
        work.eval()
        a = training._score(work, groups['val'], options, 402)
        training._draw_path(sample, work, options, rng, mode='glob')
        b = training._score(work, groups['val'], options, 402)
        self.assertEqual(a, b)

    def test_global_prior_uses_only_interface_center_not_endpoint_or_other_target_rows(self):
        work, groups, options, _bytes, _corruption = self.prepared()
        sample = groups['train'][0]
        first, context = training._draw_path(sample, work, options, training._generator(2), mode='glob')
        altered_target = sample.target_coordinates.clone()
        altered_target[~sample.interface_mask] += 10000
        altered = replace(sample, coordinates=sample.coordinates + 50,
                          target_coordinates=altered_target)
        second, _ = training._draw_path(altered, work, options, training._generator(2), mode='glob')
        first_start, _ = self.unpack_path(first)
        second_start, _ = self.unpack_path(second)
        torch.testing.assert_close(first_start, second_start)
        self.assertEqual(set(context), {'target_coordinates', 'target_elements', 'target_residues',
                                        'interface_mask', 'mode'})

    def test_repair_has_fixed_tokens_noisy_references_and_every_slot_remains_movable(self):
        work, groups, options, _bytes, corruption = self.prepared()
        sample = groups['train'][0]
        path, context = training._draw_path(sample, work, options, training._generator(37), mode='repair')
        self.assertTrue(torch.equal(path.state.tokens, sample.tokens))
        start, endpoint = self.unpack_path(path)
        mask = context['retained_mask']
        expected = math.floor(len(sample.record.coordinates) * options.retained_fraction)
        self.assertEqual(int(mask.sum()), expected)
        self.assertEqual(corruption[0].retained_atom_count, expected)
        torch.testing.assert_close(start[mask], context['retained_positions'][mask])
        self.assertGreater((start[mask] - endpoint[mask]).abs().max().item(), 0.)
        self.assertGreater(path.target_velocity[mask].abs().max().item(), 0.)
        self.assertEqual(set(context), {'target_coordinates', 'target_elements', 'target_residues',
                                        'interface_mask', 'mode', 'retained_positions', 'retained_mask'})
        result = training._loss(work, path, context, options)
        self.assertGreater(result.prediction.velocity[mask].abs().max().item(), 0.)
        torch.testing.assert_close(result.coordinate,
                                   (result.prediction.velocity - path.target_velocity).square().mean())
        self.assertEqual(result.discrete.item(), 0.)

    def test_private_uniform_rejects_endpoints_with_bounded_retry_not_epsilon(self):
        def zero(shape, **kwargs):
            return torch.zeros(shape, dtype=kwargs['dtype'], device=kwargs['device'])

        with patch.object(torch, 'rand', side_effect=zero) as draw:
            with self.assertRaisesRegex(ValueError, 'repeatedly returned interval endpoints'):
                training._open_uniform((), torch.double, training._generator(0))
        self.assertEqual(draw.call_count, 33)

    def test_failures_do_not_report_success_or_fabricate_zero_step(self):
        before = training._model_snapshot(self.model)
        cpu = torch.random.get_rng_state().clone()
        with patch.object(torch.optim.SGD, 'step', side_effect=RuntimeError('injected step failure')):
            with self.assertRaisesRegex(RuntimeError, 'injected step failure'):
                self.train()
        training._assert_snapshot(self.model, before)
        self.assertTrue(torch.equal(cpu, torch.random.get_rng_state()))

    def test_options_reject_bool_nan_infinity_and_invalid_bounds(self):
        for key in ('lr', 'coordinate_weight', 'discrete_weight', 'noise_scale',
                    'ghost_scale', 'repair_noise_scale', 'max_grad_norm'):
            for value in (True, 0., -1., math.nan, math.inf):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    replace(self.options, **{key: value})
        for key in ('alpha', 'retained_fraction'):
            for value in (True, -.1, 1.1, math.nan, math.inf):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    replace(self.options, **{key: value})
        for key in ('epochs', 'batch_size', 'max_staging_records', 'max_staging_bytes'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replace(self.options, **{key: True})
        for value in ('cuda:-1', 'mps', 'CPU', '', None):
            with self.subTest(device=value), self.assertRaises(ValueError):
                replace(self.options, device=value)

    def test_no_grad_is_supported_but_inference_mode_is_rejected_before_fetch(self):
        with torch.no_grad():
            self.preflight()
        self.calls.clear()
        with torch.inference_mode():
            with self.assertRaisesRegex(RuntimeError, 'inference_mode'):
                self.preflight()
        self.assertEqual(self.calls, [])


if __name__ == '__main__':
    unittest.main()
