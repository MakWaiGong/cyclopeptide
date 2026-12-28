import copy
import concurrent.futures
import hashlib
import importlib.util
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))

AVAILABLE = (importlib.util.find_spec('torch') is not None and
             importlib.util.find_spec('safetensors') is not None)
if AVAILABLE:
    import torch
    from safetensors.torch import load as load_tensors
    from ringweave.flow.torch_training import Losses, TorchTrainingResult, train_torch_velocity
    from ringweave.flow.torch_velocity import TorchAtomVelocity
    from ringweave.training import checkpoint
    from ringweave.training import model_artifact as artifact
    from test_torch_training import records


@unittest.skipUnless(AVAILABLE, 'optional torch and safetensors required')

class ModelArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.options = dict(element_types={'C': 2, 'N': 0, 'O': 4}, bond_types={1.0: 2},
                           alpha=.8, epochs=2, learning_rate=.01, seed=12, hidden=8)
        cls.result = train_torch_velocity(records(), **cls.options)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'model.safetensors'
        self.manifest = {'source': 'synthetic-only', 'purpose': 'inference', 'version': 1}
        self.result = copy.deepcopy(type(self).result)

    def save(self):
        return artifact.export_trained_velocity(self.path, result=self.result, manifest=self.manifest)

    def load(self, digest, manifest=None):
        return artifact.load_trained_velocity(self.path, sha256=digest,
                                              expected_manifest=self.manifest if manifest is None else manifest)

    def payload(self, digest):
        tensors = load_tensors(artifact._read(self.path, digest))
        tree = __import__('json').loads(tensors.pop('__metadata_json__').numpy().tobytes())
        return checkpoint._unpack(tree, tensors, set())

    def write_forged(self, payload):
        data = artifact._encode(payload)
        path = Path(self.tmp.name) / ('forged-' + hashlib.sha256(data).hexdigest())
        path.write_bytes(data)
        return path, hashlib.sha256(data).hexdigest()

    def assert_rejected_forgery(self, payload):
        path, digest = self.write_forged(payload)
        with self.assertRaises((ValueError, TypeError, RuntimeError)):
            artifact.load_trained_velocity(path, sha256=digest, expected_manifest=self.manifest)

    def test_completed_training_roundtrip_sparse_vocab_and_ignored_grad(self):
        model = self.result.best_model
        for p in model.parameters():
            p.grad = torch.full_like(p, 7)
        grads = [p.grad.clone() for p in model.parameters()]
        rng = torch.get_rng_state().clone()
        digest = self.save()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(digest, hashlib.sha256(self.path.read_bytes()).hexdigest())
        restored = self.load(digest)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(restored.element_types, self.result.element_types)
        self.assertEqual(restored.bond_types, self.result.bond_types)
        self.assertEqual(restored.best_epoch, self.result.best_epoch)
        self.assertEqual(restored.manifest, self.manifest)
        self.assertFalse(restored.model.training)
        for x, y, grad in zip(model.parameters(), restored.model.parameters(), grads):
            self.assertTrue(torch.equal(x, y))
            self.assertTrue(torch.equal(x.grad, grad))
            self.assertIsNone(y.grad)
            self.assertNotEqual(x.data_ptr(), y.data_ptr())
        self.assertEqual(model.get_extra_state(), restored.model.get_extra_state())
        x = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        atom_ids = torch.tensor([2, 0, 4])
        edge_index = torch.tensor([[0, 1], [1, 2]])
        edge_ids = torch.tensor([2, 2])
        interface = torch.tensor([[5., 0., 0.]])
        for mode, mask in [('glob', torch.tensor([False, False, False])),
                           ('repair', torch.tensor([True, False, False]))]:
            args = (x, atom_ids, edge_index, edge_ids, interface, torch.tensor(.5), mode, x, mask)
            with torch.no_grad():
                self.assertTrue(torch.equal(model(*args), restored.model(*args)))

    def test_independent_digest_and_manifest_rejected_before_return(self):
        digest = self.save()
        for bad in ['0' * 64, digest.upper(), '', 4]:
            with self.subTest(bad=bad), self.assertRaises(ValueError): self.load(bad)
        with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
            self.load(digest, dict(self.manifest, version=True))
        self.path.write_bytes(self.path.read_bytes() + b'x')
        with self.assertRaisesRegex(ValueError, 'digest mismatch'): self.load(digest)

    def test_model_and_vocab_validation(self):
        for case in ('wrong_vocab', 'nan', 'train', 'dtype', 'bad_history', 'best', 'oversized'):
            with self.subTest(case=case):
                self.setUp()
                r = self.result
                if case == 'wrong_vocab':
                    r = TorchTrainingResult(r.train, r.val, r.best_epoch, r.best_model,
                                            (('C', 0), ('N', 2), ('O', 4)), r.bond_types)
                elif case == 'nan':
                    with torch.no_grad(): next(r.best_model.parameters()).fill_(float('nan'))
                elif case == 'train': r.best_model.train()
                elif case == 'dtype': next(r.best_model.parameters()).data = next(r.best_model.parameters()).double().data
                elif case == 'bad_history': r = TorchTrainingResult(r.train, (Losses(0., 0., float('nan')),), 0, r.best_model, r.element_types, r.bond_types)
                elif case == 'best': r = TorchTrainingResult(r.train, r.val, len(r.val), r.best_model, r.element_types, r.bond_types)
                elif case == 'oversized': r.best_model.num_atom_types = artifact._MAX_TYPES + 1
                with self.assertRaises((ValueError, TypeError)):
                    artifact.export_trained_velocity(self.path, result=r, manifest=self.manifest)
                self.assertFalse(self.path.exists())

    def test_forged_payloads_with_matching_digest(self):
        digest = self.save()
        original = self.payload(digest)
        for case in ('oversized', 'boolean_size', 'wrong_vocab', 'nan', 'extra_key', 'shape', 'dtype', 'metadata'):
            with self.subTest(case=case):
                payload = copy.deepcopy(original)
                if case == 'oversized': payload['hidden'] = artifact._MAX_HIDDEN + 1
                elif case == 'boolean_size': payload['atom_types'] = True
                elif case == 'wrong_vocab': payload['elements'][0][1] = 1
                elif case == 'nan': next(v for v in payload['state'].values() if isinstance(v, torch.Tensor)).fill_(float('nan'))
                elif case == 'extra_key': payload['unrecognized'] = 1
                elif case == 'shape': payload['state']['atom_embedding.weight'] = torch.zeros(1)
                elif case == 'dtype': payload['dtype'] = 'float64'
                elif case == 'metadata': payload['metadata'] = {}
                self.assert_rejected_forgery(payload)

    def test_duplicate_sparse_and_invalid_vocab_pairs(self):
        digest = self.save()
        original = self.payload(digest)
        for pairs in [[['C', 0], ['C', 1]], [['C', 0], ['N', 0]], [['C', True]], [['C', -1]]]:
            payload = copy.deepcopy(original)
            payload['elements'] = pairs
            self.assert_rejected_forgery(payload)
        for pairs in [[[True, 2]], [[1., 2], [1, 1]], [[4, 0]], [[1., True]]]:
            payload = copy.deepcopy(original)
            payload['bonds'] = pairs
            self.assert_rejected_forgery(payload)

    def test_float64_is_preserved_without_default_dtype_dependence(self):
        self.result.best_model.double()
        digest = self.save()
        before = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float32)
            restored = self.load(digest)
            self.assertTrue(all(p.dtype == torch.float64 for p in restored.model.parameters()))
        finally:
            torch.set_default_dtype(before)

    def test_no_overwrite_symlink_and_parser_not_used_on_digest_mismatch(self):
        digest = self.save()
        with self.assertRaises(FileExistsError): self.save()
        self.assertEqual(digest, hashlib.sha256(self.path.read_bytes()).hexdigest())
        link = Path(self.tmp.name) / 'link'
        link.symlink_to(self.path)
        with self.assertRaises(OSError):
            artifact.load_trained_velocity(link, sha256=digest, expected_manifest=self.manifest)
        with patch.object(artifact, 'load_tensors') as parse:
            with self.assertRaises(ValueError): self.load('0' * 64)
            parse.assert_not_called()

    def test_publish_failure_and_uncertain_publish(self):
        with patch.object(artifact.os, 'link', side_effect=OSError('link failed')):
            with self.assertRaisesRegex(OSError, 'link failed'): self.save()
        self.assertFalse(self.path.exists())
        self.assertEqual(list(Path(self.tmp.name).glob('.model-artifact-*')), [])
        real_fsync = os.fsync
        def fsync(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode): raise OSError('directory fsync failed')
            return real_fsync(fd)
        with patch.object(artifact.os, 'fsync', side_effect=fsync):
            with self.assertRaisesRegex(OSError, 'directory fsync failed'): self.save()
        self.assertTrue(self.path.is_file())
        self.assertEqual(list(Path(self.tmp.name).glob('.model-artifact-*')), [])

    def test_limits_and_invalid_expected_manifest(self):
        with patch.object(artifact, '_MAX_FILE', 1):
            with self.assertRaisesRegex(ValueError, 'too large'): self.save()
        self.assertFalse(self.path.exists())
        digest = self.save()
        for value in ({}, {'bad': float('nan')}, {'bad': (1, 2)}, {'bad': object()}):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                self.load(digest, value)


    def test_nonfinal_best_snapshot_not_final_step(self):
        options = dict(self.options, epochs=30, learning_rate=.02,
                       element_types={'C': 2, 'N': 0, 'O': 1}, bond_types={1.: 0})
        steps = []
        step = torch.optim.SGD.step
        def capture(optimizer, *args, **kwargs):
            out = step(optimizer, *args, **kwargs)
            steps.append([p.detach().clone() for group in optimizer.param_groups for p in group['params']])
            return out
        with patch.object(torch.optim.SGD, 'step', capture):
            result = train_torch_velocity(records(), **options)
        self.assertGreater(result.best_epoch, 0)
        self.assertLess(result.best_epoch, len(steps))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(result.best_model.parameters(), steps[-1])))
        digest = artifact.export_trained_velocity(self.path, result=result, manifest=self.manifest)
        restored = self.load(digest)
        self.assertEqual(restored.best_epoch, result.best_epoch)
        for expected, actual in zip(result.best_model.parameters(), restored.model.parameters()):
            self.assertTrue(torch.equal(expected, actual))

    def test_only_one_concurrent_publication_wins(self):
        data = b'publication-only'
        def publish(_):
            try:
                return artifact._publish(self.path, data)
            except FileExistsError:
                return None
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(publish, range(2)))
        self.assertEqual(results.count(hashlib.sha256(data).hexdigest()), 1)
        self.assertEqual(results.count(None), 1)
        self.assertEqual(self.path.read_bytes(), data)

    def test_publish_primary_error_survives_cleanup_failure(self):
        primary = OSError('link primary')
        with patch.object(artifact.os, 'link', side_effect=primary), \
             patch.object(artifact.os, 'unlink', side_effect=OSError('cleanup')):
            with self.assertRaises(OSError) as caught:
                self.save()
        self.assertIs(caught.exception, primary)
        self.assertFalse(self.path.exists())

    def test_directory_sync_and_close_combination_preserves_cause(self):
        class ObservationFailure(BaseException):
            def __setattr__(self, key, value): raise RuntimeError('observation')
        original_fsync, original_close, original_unlink = os.fsync, os.close, os.unlink
        for bad_observer in (False, True):
            for cleanup_fails in (False, True):
                with self.subTest(bad_observer=bad_observer, cleanup_fails=cleanup_fails):
                    path = Path(self.tmp.name) / ('dir-fault-' + str(bad_observer) + str(cleanup_fails))
                    sync_error = ObservationFailure('sync') if bad_observer else OSError('sync')
                    close_error, cleanup_error = OSError('close'), OSError('unlink')
                    context, cause = ValueError('prior context'), LookupError('prior cause')
                    counts = {'link': 0, 'close': 0, 'unlink': 0}
                    original_link = os.link
                    def fsync(fd):
                        if stat.S_ISDIR(os.fstat(fd).st_mode):
                            try: raise context
                            except ValueError: raise sync_error from cause
                        return original_fsync(fd)
                    def close(fd):
                        is_dir = stat.S_ISDIR(os.fstat(fd).st_mode)
                        original_close(fd)
                        if is_dir:
                            counts['close'] += 1
                            raise close_error
                    def unlink(name):
                        counts['unlink'] += 1
                        if cleanup_fails: raise cleanup_error
                        return original_unlink(name)
                    def link(src, dst):
                        counts['link'] += 1
                        return original_link(src, dst)
                    with patch.object(artifact.os, 'fsync', side_effect=fsync), \
                         patch.object(artifact.os, 'close', side_effect=close), \
                         patch.object(artifact.os, 'unlink', side_effect=unlink), \
                         patch.object(artifact.os, 'link', side_effect=link):
                        try:
                            artifact._publish(path, b'published')
                        except BaseException as error:
                            caught = error
                            frames = [frame.name for frame in __import__('traceback').extract_tb(error.__traceback__)]
                        else:
                            self.fail('sync failure must not return digest')
                    self.assertIs(caught, sync_error)
                    self.assertIs(caught.__cause__, cause)
                    self.assertIs(caught.__context__, context)
                    self.assertIn('fsync', frames)
                    if not bad_observer:
                        self.assertIs(caught._artifact_close_error, close_error)
                        if cleanup_fails:
                            self.assertIs(caught._artifact_cleanup_error, cleanup_error)
                    self.assertEqual(counts, {'link': 1, 'close': 1, 'unlink': 1})
                    self.assertEqual(path.read_bytes(), b'published')
                    # The caller received no digest: existence is an uncertain
                    # publication, not authorization to retry or trust new hash.

    def test_dimension_rejected_before_model_construction(self):
        digest = self.save()
        payload = self.payload(digest)
        payload['atom_types'] = artifact._MAX_TYPES + 1
        path, digest = self.write_forged(payload)
        with patch.object(artifact, '_fresh') as fresh:
            with self.assertRaisesRegex(ValueError, 'dimensions'):
                artifact.load_trained_velocity(path, sha256=digest, expected_manifest=self.manifest)
            fresh.assert_not_called()

    def test_failed_strict_load_does_not_change_rng(self):
        digest = self.save()
        before = torch.get_rng_state().clone()
        with patch.object(TorchAtomVelocity, 'load_state_dict', side_effect=ValueError('load failure')):
            with self.assertRaisesRegex(ValueError, 'load failure'): self.load(digest)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_stream_failures_preserve_primary_chain_and_close_observation(self):
        class ObservationFailure(BaseException):
            def __setattr__(self, key, value):
                raise RuntimeError('observation failed')
        real_fdopen, real_fstat, real_fsync = os.fdopen, os.fstat, os.fsync
        cases = [(op, observer, cleanup) for op in ('write', 'flush', 'fsync', 'fstat', 'read')
                 for observer in (False, True) for cleanup in (False, True)]
        for operation, bad_observer, cleanup_fails in cases:
                with self.subTest(operation=operation, bad_observer=bad_observer, cleanup=cleanup_fails):
                    target = Path(self.tmp.name) / ('stream-' + operation + str(bad_observer))
                    data = b'test bytes'
                    digest = hashlib.sha256(data).hexdigest()
                    if operation in ('fstat', 'read'):
                        target.write_bytes(data)
                    primary = ObservationFailure('primary') if bad_observer else OSError('primary')
                    context, cause, close_error = ValueError('context'), LookupError('cause'), OSError('close')
                    cleanup_error = OSError('unlink')
                    real_unlink = os.unlink
                    seen = []
                    def fail_primary():
                        try:
                            raise context
                        except ValueError:
                            raise primary from cause
                    class Proxy:
                        def __init__(self, stream): self.stream = stream
                        def fileno(self): return self.stream.fileno()
                        def write(self, value):
                            if operation == 'write': fail_primary()
                            return self.stream.write(value)
                        def flush(self):
                            if operation == 'flush': fail_primary()
                            return self.stream.flush()
                        def read(self, size):
                            if operation == 'read': fail_primary()
                            return self.stream.read(size)
                        def close(self):
                            self.stream.close()
                            seen.append('close')
                            raise close_error
                    def fake_fdopen(fd, mode): return Proxy(real_fdopen(fd, mode))
                    def fake_fsync(fd):
                        if operation == 'fsync': fail_primary()
                        return real_fsync(fd)
                    def fake_fstat(fd):
                        if operation == 'fstat': fail_primary()
                        return real_fstat(fd)
                    def fake_unlink(path):
                        if cleanup_fails: raise cleanup_error
                        return real_unlink(path)
                    with patch.object(artifact.os, 'unlink', side_effect=fake_unlink), \
                         patch.object(artifact.os, 'fdopen', side_effect=fake_fdopen), \
                         patch.object(artifact.os, 'fsync', side_effect=fake_fsync), \
                         patch.object(artifact.os, 'fstat', side_effect=fake_fstat), \
                         patch.object(artifact.os, 'link') as link:
                        try:
                            if operation in ('fstat', 'read'): artifact._read(target, digest)
                            else: artifact._publish(target, data)
                        except BaseException as error:
                            actual = error
                            frames = [frame.name for frame in __import__('traceback').extract_tb(error.__traceback__)]
                        else:
                            self.fail('expected injected error')
                    self.assertIs(actual, primary)
                    self.assertIs(primary.__cause__, cause)
                    self.assertIs(primary.__context__, context)
                    self.assertEqual(seen, ['close'])
                    if not bad_observer:
                        self.assertIs(primary._artifact_close_error, close_error)
                        if cleanup_fails and operation in ('write', 'flush', 'fsync'):
                            self.assertIs(primary._artifact_cleanup_error, cleanup_error)
                    self.assertIn('fail_primary', frames)
                    link.assert_not_called()
                    if operation not in ('fstat', 'read'): self.assertFalse(target.exists())

    def test_stream_close_failure_alone_blocks_publish_and_read(self):
        real_fdopen = os.fdopen
        close_error = OSError('close only')
        class Proxy:
            def __init__(self, stream): self.stream = stream
            def fileno(self): return self.stream.fileno()
            def write(self, data): return self.stream.write(data)
            def flush(self): return self.stream.flush()
            def read(self, size): return self.stream.read(size)
            def close(self): self.stream.close(); raise close_error
        def wrapped(fd, mode): return Proxy(real_fdopen(fd, mode))
        for mode in ('write', 'read'):
            with self.subTest(mode=mode):
                path = Path(self.tmp.name) / mode
                if mode == 'read': path.write_bytes(b'x')
                with patch.object(artifact.os, 'fdopen', side_effect=wrapped), \
                     patch.object(artifact.os, 'link') as link:
                    with self.assertRaises(OSError) as caught:
                        if mode == 'write': artifact._publish(path, b'x')
                        else: artifact._read(path, hashlib.sha256(b'x').hexdigest())
                self.assertIs(caught.exception, close_error)
                link.assert_not_called()
                if mode == 'write': self.assertFalse(path.exists())

    def test_fdopen_failure_closes_raw_descriptor_and_preserves_secondary(self):
        real_close, real_fdopen = os.close, os.fdopen
        for mode in ('write', 'read'):
            for cleanup_fails in (False, True):
                with self.subTest(mode=mode, cleanup_fails=cleanup_fails):
                    path = Path(self.tmp.name) / (mode + str(cleanup_fails))
                    if mode == 'read': path.write_bytes(b'x')
                    primary, secondary, cleanup = OSError('fdopen'), OSError('close'), OSError('unlink')
                    cause, context = LookupError('cause'), ValueError('context')
                    fds = []
                    def fdopen(fd, name):
                        fds.append(fd)
                        try: raise context
                        except ValueError: raise primary from cause
                    def close(fd):
                        real_close(fd)
                        if fd in fds: raise secondary
                    def unlink(path):
                        if cleanup_fails: raise cleanup
                        return real_unlink(path)
                    real_unlink = os.unlink
                    with patch.object(artifact.os, 'fdopen', side_effect=fdopen), \
                         patch.object(artifact.os, 'close', side_effect=close), \
                         patch.object(artifact.os, 'unlink', side_effect=unlink), \
                         patch.object(artifact.os, 'link') as link:
                        with self.assertRaises(OSError) as caught:
                            if mode == 'write': artifact._publish(path, b'x')
                            else: artifact._read(path, hashlib.sha256(b'x').hexdigest())
                    self.assertIs(caught.exception, primary)
                    self.assertIs(primary.__cause__, cause)
                    self.assertIs(primary.__context__, context)
                    self.assertIs(primary._artifact_close_error, secondary)
                    if mode == 'write' and cleanup_fails:
                        self.assertIs(primary._artifact_cleanup_error, cleanup)
                    with self.assertRaises(OSError): os.fstat(fds[0])
                    link.assert_not_called()
                    if mode == 'write': self.assertFalse(path.exists())

    def test_checkpoint_and_inference_artifact_cross_rejected(self):
        digest = self.save()
        options = dict(self.options, epochs=2)
        with self.assertRaises((ValueError, TypeError, RuntimeError, KeyError)):
            train_torch_velocity(records(), **options, checkpoint_path=self.path,
                                 resume_sha256=digest, source_identity='synthetic')
        checkpoint_path = Path(self.tmp.name) / 'resume'
        paused = train_torch_velocity(records(), **options, checkpoint_path=checkpoint_path,
                                      pause_at=1, source_identity='synthetic')
        with self.assertRaises((ValueError, TypeError, RuntimeError, KeyError)):
            artifact.load_trained_velocity(checkpoint_path, sha256=paused.sha256,
                                           expected_manifest=self.manifest)

if __name__ == '__main__':
    unittest.main()