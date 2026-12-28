"""Synthetic CPU resume only. Byte declarations and parser code are not
implicitly checkpoint source_identity; equal prepared records may resume."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

_WORKER = __name__ == '__main__' and sys.argv[1:] == ['--synthetic-worker']
_MISSING_EXIT = 77
_MARKER = 'CYCLOPEPTIDE_RESUME_OPTIONAL_MISSING_V1:'
if _WORKER:
    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name != 'torch':
            raise
        print(_MARKER + 'torch')
        raise SystemExit(_MISSING_EXIT)
    try:
        import safetensors
    except ModuleNotFoundError as error:
        if error.name != 'safetensors':
            raise
        print(_MARKER + 'safetensors')
        raise SystemExit(_MISSING_EXIT)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
    from ringweave.chemistry.expansion import Atom, AtomGraph, Bond
    import ringweave.flow.scoped_training as scoped
    from ringweave.flow.scoped_verified_bytes import ByteDeclaration
    from ringweave.flow.scoped_verified_training import train_verified_scoped_torch_velocity
    from ringweave.flow.split_scoped_loading import ManifestEntry
    from ringweave.flow.training_data import LabeledStructure
    from ringweave.flow.torch_training import TorchTrainingPaused, TorchTrainingResult


def payload(source, parent, offset):
    return {'source': source, 'parent': parent,
            'atoms': [[0, 'u', 'a', 'C', 0, '', '', 'T'],
                      [1, 'u', 'b', 'N', 0, '', '', 'T'],
                      [2, 'u', 'c', 'O', 0, '', '', 'T']],
            'bonds': [[0, 1, 1.0, 'unit', 'unit'], [1, 2, 1.0, 'unit', 'unit']],
            'target': [[10.0, 1.0, 0.0], [12.0, 3.0, 0.0]], 'interface': [0, 1],
            'endpoint': [[offset, 0.0, 0.0], [offset + 1, 2.0, 3.0],
                         [offset + 4, 5.0, 6.0]], 'retained': [0, 2]}


def structure(raw):
    data = json.loads(raw.decode('utf-8'))
    graph = AtomGraph(tuple(Atom(*x) for x in data['atoms']),
                      tuple(Bond(*x) for x in data['bonds']))
    return LabeledStructure(data['source'], data['parent'], graph, data['target'],
                            data['interface'], data['endpoint'], data['retained'])


class VerifiedSyntheticResumeTests(unittest.TestCase):
    def test_pause_resume_matches_continuous_cpu(self):
        if not _WORKER:
            env = os.environ.copy()
            env.pop('PYTHONPATH', None)
            env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
                       PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1')
            try:
                result = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()),
                                         '--synthetic-worker'], env=env, capture_output=True,
                                        text=True, encoding='utf-8', errors='replace',
                                        timeout=120, check=False)
            except subprocess.TimeoutExpired as error:
                self.fail(f'worker timed out: {error}; stdout={error.stdout!r}; stderr={error.stderr!r}')
            for dependency in ('torch', 'safetensors'):
                if (result.returncode == _MISSING_EXIT and
                        result.stdout == _MARKER + dependency + chr(10)):
                    self.skipTest('optional ' + dependency + ' is not installed')
            if result.returncode:
                self.fail(f'worker exited {result.returncode} stdout={result.stdout!r} stderr={result.stderr!r}')
            return

        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            self.assertEqual(os.environ[key], '1')
        self.assertEqual((torch.get_num_threads(), torch.get_num_interop_threads()), (1, 1))
        manifest = (ManifestEntry('tr', 'p1', 'train'), ManifestEntry('hidden', 'p3', 'test'),
                    ManifestEntry('va', 'p2', 'val'))
        raw = {key: json.dumps(item, sort_keys=True, separators=(',', ':')).encode('utf-8')
               for key, item in {'tr': payload('tr', 'p1', 0.0),
                                 'va': payload('va', 'p2', 0.5)}.items()}
        declarations = (ByteDeclaration('tr', len(raw['tr']), hashlib.sha256(raw['tr']).hexdigest()),
                        ByteDeclaration('hidden', 9, '0' * 64),
                        ByteDeclaration('va', len(raw['va']), hashlib.sha256(raw['va']).hexdigest()))
        # Both expected declarations are independently prepared from this test's
        # synthetic fixtures before callbacks run, not from fetch results. These
        # are self-declared test data, not third-party provenance evidence.
        spaced_raw = dict(raw)
        spaced_raw['va'] = raw['va'] + b'  \n'
        spaced_declarations = (declarations[0], declarations[1],
                               ByteDeclaration('va', len(spaced_raw['va']),
                                   hashlib.sha256(spaced_raw['va']).hexdigest()))
        self.assertNotEqual(raw['va'], spaced_raw['va'])
        self.assertNotEqual(declarations[2].sha256, spaced_declarations[2].sha256)
        self.assertEqual(structure(raw['va']), structure(spaced_raw['va']))
        events = []
        def fetch(source):
            events.append(('fetch', source))
            if source == 'hidden':
                raise AssertionError('test body must never be fetched')
            return raw[source]
        def parse(content):
            events.append(('parse', content))
            return structure(content)
        options = dict(max_sources=3, max_one=4096, max_total=8192, fetch_bytes=fetch,
                       parse_bytes=parse, pair_seed=17, element_types={'C': 0, 'N': 1, 'O': 2},
                       bond_types={1.0: 0}, alpha=0.5, epochs=2, learning_rate=0.01,
                       seed=12, hidden=8, replicas=1)
        def invoke(**kwargs):
            events.clear()
            return train_verified_scoped_torch_velocity(manifest, declarations, **options, **kwargs)
        def assert_selected_events():
            self.assertEqual(events, [('fetch', 'tr'), ('fetch', 'va'),
                                      ('parse', raw['tr']), ('parse', raw['va'])])

        with tempfile.TemporaryDirectory(prefix='cyclopeptide-resume-synthetic-') as directory:
            checkpoint = Path(directory) / 'new-checkpoint.safetensors'
            self.assertFalse(os.path.lexists(checkpoint))
            full = invoke()
            assert_selected_events()
            self.assertIs(type(full), TorchTrainingResult)
            paused = invoke(pause_at=1, checkpoint_path=checkpoint, source_identity='synthetic-v1')
            assert_selected_events()
            self.assertIs(type(paused), TorchTrainingPaused)
            self.assertEqual(paused.epoch, 1)
            self.assertRegex(paused.sha256, r'^[0-9a-f]{64}$')
            original = checkpoint.read_bytes()
            self.assertEqual(hashlib.sha256(original).hexdigest(), paused.sha256)
            resumed = invoke(checkpoint_path=checkpoint, source_identity='synthetic-v1',
                             resume_sha256=paused.sha256)
            assert_selected_events()
            self.assertIs(type(resumed), TorchTrainingResult)
            self.assertEqual(len(full.train), 3)
            self.assertEqual(len(full.val), 3)
            def assert_matches(reference, actual):
                self.assertIs(type(actual), TorchTrainingResult)
                for field in ('train', 'val', 'best_epoch', 'element_types', 'bond_types'):
                    with self.subTest(field=field):
                        self.assertEqual(getattr(reference, field), getattr(actual, field))
                for model in (reference.best_model, actual.best_model):
                    self.assertTrue(all(not module.training for module in model.modules()))
                    self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
                a, b = reference.best_model.state_dict(), actual.best_model.state_dict()
                self.assertTrue(a)
                self.assertEqual(tuple(a), tuple(b))
                for name in a:
                    with self.subTest(state=name):
                        self.assertIs(type(a[name]), type(b[name]))
                        if isinstance(a[name], torch.Tensor):
                            self.assertEqual(a[name].device.type, 'cpu')
                            self.assertEqual(b[name].device.type, 'cpu')
                            self.assertEqual(a[name].dtype, b[name].dtype)
                            self.assertEqual(a[name].shape, b[name].shape)
                            self.assertTrue(torch.equal(a[name], b[name]), name)
                        else:
                            self.assertEqual(name, '_extra_state')
                            self.assertEqual(a[name], b[name])
            assert_matches(full, resumed)
            self.assertEqual(checkpoint.read_bytes(), original)

            # Whitespace changes declared raw bytes but not the parsed structure.
            # Resume demonstrates that this byte-level identity is not bound by
            # the checkpoint when the caller keeps source_identity unchanged.
            original_raw, original_declarations = raw, declarations
            raw, declarations = spaced_raw, spaced_declarations
            try:
                spaced_resumed = invoke(checkpoint_path=checkpoint,
                                        source_identity='synthetic-v1',
                                        resume_sha256=paused.sha256)
                assert_selected_events()
                assert_matches(resumed, spaced_resumed)
                self.assertEqual(checkpoint.read_bytes(), original)
            finally:
                raw, declarations = original_raw, original_declarations

            # A different explicit source_identity fails only after fetch/parse;
            # failure must propagate before any optimizer step.
            with patch.object(scoped, 'train_torch_velocity', wraps=scoped.train_torch_velocity) as trainer:
                with patch.object(torch.optim.SGD, 'step', side_effect=AssertionError('unexpected step')):
                    with self.assertRaisesRegex(ValueError, 'checkpoint schema, context or model binding mismatch'):
                        invoke(checkpoint_path=checkpoint, source_identity='synthetic-other',
                               resume_sha256=paused.sha256)
                trainer.assert_called_once()
            assert_selected_events()
            self.assertEqual(checkpoint.read_bytes(), original)
            # No SGD step on this rejection; existing checkpoint must survive.
            with patch.object(torch.optim.SGD, 'step', side_effect=AssertionError('unexpected step')):
                with self.assertRaises(FileExistsError):
                    invoke(pause_at=0, checkpoint_path=checkpoint, source_identity='synthetic-v1')
            assert_selected_events()
            self.assertEqual(checkpoint.read_bytes(), original)
            old = raw['va']
            raw['va'] = old[:-1] + bytes([old[-1] ^ 1])
            try:
                with patch.object(scoped, 'train_torch_velocity') as trainer:
                    with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                        invoke(checkpoint_path=checkpoint, source_identity='synthetic-v1',
                               resume_sha256=paused.sha256)
                    trainer.assert_not_called()
                self.assertEqual(events, [('fetch', 'tr'), ('fetch', 'va')])
            finally:
                raw['va'] = old
            self.assertEqual(checkpoint.read_bytes(), original)
            # Wrong checkpoint digest is rejected after data fetch and parsing.
            wrong = ('0' if paused.sha256[0] != '0' else '1') + paused.sha256[1:]
            with patch.object(scoped, 'train_torch_velocity', wraps=scoped.train_torch_velocity) as trainer:
                with patch.object(torch.optim.SGD, 'step', side_effect=AssertionError('unexpected step')):
                    with self.assertRaisesRegex(ValueError, 'checkpoint digest mismatch'):
                        invoke(checkpoint_path=checkpoint, source_identity='synthetic-v1',
                               resume_sha256=wrong)
                trainer.assert_called_once()
            assert_selected_events()
            self.assertEqual(checkpoint.read_bytes(), original)


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0]] if _WORKER else None)
