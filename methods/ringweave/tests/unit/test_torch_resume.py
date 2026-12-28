import copy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != 'torch':
        raise
    torch = None

try:
    import safetensors
except ModuleNotFoundError as error:
    if error.name != 'safetensors':
        raise
    safetensors = None

if torch is not None:
    from test_torch_training import records, ForbiddenTestRecord
    from ringweave.flow.torch_training import train_torch_velocity, TorchTrainingPaused
    from ringweave.flow.torch_velocity import TorchAtomVelocity


@unittest.skipIf(torch is None, 'optional torch required')
class TorchResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'state.safetensors'
        self.data = tuple(ForbiddenTestRecord(**r.__dict__) if r.split == 'test' else r
                          for r in records())
        self.options = dict(element_types={'C': 2, 'N': 0, 'O': 1}, bond_types={1.: 0},
                            alpha=.8, epochs=30, learning_rate=.02, seed=12, hidden=8)

    def run_train(self, **kwargs):
        opts = dict(self.options)
        opts.update(kwargs)
        data = opts.pop('data', self.data)
        return train_torch_velocity(data, **opts)

    def pause(self, epoch):
        result = self.run_train(pause_at=epoch, checkpoint_path=self.path, source_identity='trusted-source')
        self.assertIsInstance(result, TorchTrainingPaused)
        return result.sha256

    def resume(self, digest, **kwargs):
        return self.run_train(resume_sha256=digest, checkpoint_path=self.path,
                              source_identity=kwargs.pop('source_identity', 'trusted-source'), **kwargs)

    def assert_same(self, a, b):
        self.assertEqual(a.train, b.train)
        self.assertEqual(a.val, b.val)
        self.assertEqual(a.best_epoch, b.best_epoch)
        self.assertEqual(a.element_types, b.element_types)
        self.assertEqual(a.bond_types, b.bond_types)
        self.assertFalse(b.best_model.training)
        self.assertTrue(all(p.grad is None for p in b.best_model.parameters()))
        for x, y in zip(a.best_model.parameters(), b.best_model.parameters()):
            self.assertTrue(torch.equal(x, y))
            self.assertNotEqual(x.data_ptr(), y.data_ptr())

    @unittest.skipIf(safetensors is None, 'optional safetensors required')
    def test_zero_and_middle_match_full_and_skip_duplicate_validation(self):
        full = self.run_train()
        self.assertGreater(full.best_epoch, 0)
        self.assertLess(full.best_epoch, 30)
        for e in (0, 20):
            with self.subTest(epoch=e):
                self.path = Path(self.tmp.name) / str(e)
                digest = self.pause(e)
                before = torch.get_rng_state().clone()
                old = torch.are_deterministic_algorithms_enabled()
                warn = torch.is_deterministic_algorithms_warn_only_enabled()
                seen = []
                original = TorchAtomVelocity.forward
                def spy(model, *args, **kwargs):
                    seen.append(model.training)
                    return original(model, *args, **kwargs)
                with patch.object(TorchAtomVelocity, 'forward', spy):
                    resumed = self.resume(digest)
                # Two read-only checks cover all train/val samples for each
                # snapshot; the next forward is the first actual training step.
                validation_forwards = 2 * sum(r.split in ('train', 'val') for r in self.data)
                self.assertEqual(seen[:validation_forwards], [False] * validation_forwards)
                self.assertTrue(seen[validation_forwards])
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
                self.assertEqual((old, warn), (torch.are_deterministic_algorithms_enabled(),
                                               torch.is_deterministic_algorithms_warn_only_enabled()))
                self.assert_same(full, resumed)

    @unittest.skipIf(safetensors is None, 'optional safetensors required')
    def test_early_stop_and_best_history(self):
        self.options.update(epochs=100, learning_rate=1e-12, patience=3)
        full = self.run_train()
        digest = self.pause(1)
        resumed = self.resume(digest)
        self.assertEqual(full.best_epoch, 0)
        self.assertEqual(len(full.val), 4)
        self.assert_same(full, resumed)
        other = Path(self.tmp.name) / 'unreached'
        result = self.run_train(pause_at=9, checkpoint_path=other, source_identity='trusted-source')
        self.assertEqual(result.val, full.val)
        self.assertFalse(other.exists())

    @unittest.skipIf(safetensors is None, 'optional safetensors required')
    def test_changes_and_no_overwrite(self):
        digest = self.pause(1)
        original = self.path.read_bytes()
        with self.assertRaises(FileExistsError):
            self.pause(1)
        self.assertEqual(original, self.path.read_bytes())
        for opts in ({'epochs': 31}, {'learning_rate': .021}, {'seed': 2},
                     {'source_identity': 'another'}, {'hidden': 9}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                self.resume(digest, **opts)
        data = list(self.data)
        index = next(i for i, r in enumerate(data) if r.split == 'train')
        r = data[index]
        sample = copy.deepcopy(r.sample)
        sample = replace(sample, endpoint=tuple(tuple(v + .01 for v in row) for row in sample.endpoint))
        data[index] = replace(r, _sample=sample)
        with self.assertRaises(ValueError):
            self.resume(digest, data=data)
        data = list(self.data)
        pair = [i for i, r in enumerate(data) if r.split == 'train' and r.mode == 'glob']
        left, right = (data[i] for i in pair)
        data[pair[0]] = replace(left, _sample=right.sample)
        data[pair[1]] = replace(right, _sample=left.sample)
        with self.assertRaises(ValueError):
            self.resume(digest, data=data)
        data = list(self.data)
        index = next(i for i, r in enumerate(data) if r.split == 'val')
        data[index] = replace(data[index], seed=data[index].seed + 1000)
        with self.assertRaises(ValueError):
            self.resume(digest, data=data)
        data = list(self.data)
        index = next(i for i, r in enumerate(data) if r.split == 'val')
        r = data[index]
        sample = copy.deepcopy(r.sample)
        sample = replace(sample, endpoint=tuple(tuple(v + .02 for v in row) for row in sample.endpoint))
        data[index] = replace(r, _sample=sample)
        with self.assertRaises(ValueError):
            self.resume(digest, data=data)
        real_read = Path.read_bytes
        def changed_source(path):
            contents = real_read(path)
            return contents + b'# source changed' if path.name == 'torch_training.py' else contents
        with patch.object(Path, 'read_bytes', changed_source):
            with self.assertRaises(ValueError):
                self.resume(digest)
        self.path.write_bytes(original + b'tampered')
        before = torch.get_rng_state().clone()
        old = (torch.are_deterministic_algorithms_enabled(),
               torch.is_deterministic_algorithms_warn_only_enabled())
        with self.assertRaises(ValueError):
            self.resume(digest)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(old, (torch.are_deterministic_algorithms_enabled(),
                               torch.is_deterministic_algorithms_warn_only_enabled()))

    @unittest.skipIf(safetensors is None, 'optional safetensors required')
    def test_resume_current_work_weights_match_each_subsequent_step(self):
        original_step = torch.optim.SGD.step
        runs = []
        def capture(opt, *args, **kwargs):
            result = original_step(opt, *args, **kwargs)
            runs[-1].append([p.detach().clone() for group in opt.param_groups for p in group['params']])
            return result
        with patch.object(torch.optim.SGD, 'step', capture):
            runs.append([])
            self.run_train()
            runs.append([])
            digest = self.pause(13)
            runs.append([])
            self.resume(digest)
        self.assertEqual(len(runs[1]), 13)
        self.assertEqual(len(runs[2]), 17)
        for expected, actual in zip(runs[0], runs[1] + runs[2]):
            for left, right in zip(expected, actual):
                self.assertTrue(torch.equal(left, right))

    @unittest.skipIf(safetensors is None, 'optional safetensors required')
    def test_checkpoint_captures_independent_best_at_eval_boundary(self):
        import ringweave.training.checkpoint as checkpoint
        original = checkpoint.save_checkpoint
        captured = []
        def inspect_save(path, **kwargs):
            model = kwargs['model']
            best = kwargs['training_state']['best']
            self.assertTrue(all(not m.training for m in model.modules()))
            self.assertTrue(all(p.grad is None for p in model.parameters()))
            for name, param in model.named_parameters():
                self.assertNotEqual(param.data_ptr(), best[name].data_ptr())
            captured.append(kwargs['training_state']['best_epoch'])
            return original(path, **kwargs)
        with patch.object(checkpoint, 'save_checkpoint', inspect_save):
            digest = self.pause(20)
        self.assertEqual(len(captured), 1)
        self.assertLess(captured[0], 20)
        self.assert_same(self.run_train(), self.resume(digest))

    @unittest.skipIf(safetensors is None, 'optional safetensors required')
    def test_semantically_forged_checkpoints_rejected(self):
        # Simulate a dishonest producer and a separately trusted matching digest:
        # no byte-tampering/digest mismatch is involved in these checks.
        import ringweave.training.checkpoint as checkpoint
        save = checkpoint.save_checkpoint
        for case in ('best', 'current', 'weighted', 'current_history', 'early_prefix',
                     'same_epoch_best'):
            with self.subTest(case=case):
                self.path = Path(self.tmp.name) / ('forged-' + case)
                self.options['patience'] = 2 if case == 'early_prefix' else None
                self.options['learning_rate'] = .0001 if case == 'early_prefix' else .02
                pause_epoch = 0 if case == 'same_epoch_best' else 3 if case == 'early_prefix' else 20
                def forge(path, **kwargs):
                    state = kwargs['training_state']
                    if case in ('best', 'same_epoch_best'):
                        name = next(k for k, v in state['best'].items() if isinstance(v, torch.Tensor))
                        state['best'][name].add_(5)
                    elif case == 'current':
                        with torch.no_grad():
                            next(kwargs['model'].parameters()).add_(5)
                    elif case == 'weighted':
                        state['train'][0][2] += 1.0
                    elif case == 'current_history':
                        state['train'][-1] = [0.0, 0.0, 0.0]
                    elif case == 'early_prefix':
                        state['val'][0:3] = [[10.0, 10.0, 10.0] for _ in range(3)]
                        state['val'][3] = [0.0, 0.0, 0.0]
                        state['best_epoch'], state['stale'] = 3, 0
                    return save(path, **kwargs)
                with patch.object(checkpoint, 'save_checkpoint', forge):
                    digest = self.pause(pause_epoch)
                rng = torch.get_rng_state().clone()
                old = (torch.are_deterministic_algorithms_enabled(),
                       torch.is_deterministic_algorithms_warn_only_enabled())
                messages = {'best': 'snapshot and history mismatch',
                            'current': 'snapshot and history mismatch',
                            'weighted': 'weighted loss',
                            'current_history': 'snapshot and history mismatch',
                            'early_prefix': 'already reached early stop',
                            'same_epoch_best': 'snapshots disagree'}
                with self.assertRaisesRegex(ValueError, messages[case]):
                    self.resume(digest)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertEqual(old, (torch.are_deterministic_algorithms_enabled(),
                                       torch.is_deterministic_algorithms_warn_only_enabled()))

    @unittest.skipIf(safetensors is None, 'optional safetensors required')
    def test_extra_eval_rng_is_isolated_and_dtype_exact(self):
        saved_dtype = torch.get_default_dtype()
        self.addCleanup(torch.set_default_dtype, saved_dtype)
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                torch.set_default_dtype(dtype)
                self.path = Path(self.tmp.name) / ('dtype-' + str(dtype))
                expected = self.run_train(epochs=3, learning_rate=.0001)
                self.options['learning_rate'] = .0001
                old_epochs = self.options['epochs']
                self.options['epochs'] = 3
                self.addCleanup(self.options.__setitem__, 'epochs', old_epochs)
                digest = self.pause(1)
                original = TorchAtomVelocity.forward
                draws = []
                def consume_on_eval(model, *args, **kwargs):
                    if not model.training:
                        draws.append(torch.rand(()).item())
                    return original(model, *args, **kwargs)
                before = torch.get_rng_state().clone()
                with patch.object(TorchAtomVelocity, 'forward', consume_on_eval):
                    resumed = self.resume(digest)
                self.assertTrue(draws)
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
                self.assert_same(expected, resumed)
                self.options['epochs'] = old_epochs
                self.options['learning_rate'] = .02

    def test_legacy_path_does_not_import_safetensors(self):
        import builtins
        original_import = builtins.__import__
        def restricted(name, *args, **kwargs):
            if name.startswith('safetensors') or name == 'ringweave.training.checkpoint':
                raise AssertionError('optional checkpoint dependency imported')
            return original_import(name, *args, **kwargs)
        with patch.object(builtins, '__import__', restricted):
            self.assertEqual(len(self.run_train(epochs=1).train), 2)

    @unittest.skipIf(safetensors is None, 'optional safetensors required')
    def test_contract_arguments_and_legacy(self):
        with self.assertRaises(ValueError):
            self.run_train(pause_at=0, checkpoint_path=self.path, source_identity='x',
                           model=TorchAtomVelocity(3, 1, hidden=8))
        with self.assertRaises(ValueError):
            self.run_train(pause_at=30, checkpoint_path=self.path, source_identity='x')
        with self.assertRaises(ValueError):
            self.run_train(pause_at=0, checkpoint_path=self.path)
        self.assertFalse(self.path.exists())
        result = self.run_train(epochs=1)
        self.assertEqual(len(result.train), 2)


if __name__ == '__main__':
    unittest.main()
