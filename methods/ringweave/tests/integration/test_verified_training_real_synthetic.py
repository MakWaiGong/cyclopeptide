"""Real CPU integration over hand-built synthetic supervision only.

This checks one deterministic reconstruction path, not real data provenance,
blind generalization, molecular validity, or real-world model performance.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest
import subprocess

# The parent test process neither imports torch nor changes its global settings.
_WORKER = __name__ == '__main__' and sys.argv[1:] == ['--synthetic-worker']
_TORCH_MISSING_EXIT = 77
_TORCH_MISSING_MARKER = 'CYCLOPEPTIDE_OPTIONAL_TORCH_MISSING_V1'
if _WORKER:
    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name != 'torch':
            raise
        print(_TORCH_MISSING_MARKER)
        raise SystemExit(_TORCH_MISSING_EXIT)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
    from ringweave.chemistry.expansion import Atom, AtomGraph, Bond
    from ringweave.flow.scoped_training import train_scoped_torch_velocity
    from ringweave.flow.scoped_verified_bytes import ByteDeclaration
    from ringweave.flow.scoped_verified_training import train_verified_scoped_torch_velocity
    from ringweave.flow.split_scoped_loading import ManifestEntry
    from ringweave.flow.training_data import LabeledStructure
    from ringweave.flow.torch_training import TorchTrainingResult
    from ringweave.flow.torch_velocity import TorchAtomVelocity


def synthetic_payload(source, parent, offset):
    return {
        'source': source, 'parent': parent,
        'atoms': [[0, 'u', 'a', 'C', 0, '', '', 'T'],
                  [1, 'u', 'b', 'N', 0, '', '', 'T'],
                  [2, 'u', 'c', 'O', 0, '', '', 'T']],
        'bonds': [[0, 1, 1.0, 'unit', 'unit'], [1, 2, 1.0, 'unit', 'unit']],
        'target': [[10.0, 1.0, 0.0], [12.0, 3.0, 0.0]],
        'interface': [0, 1],
        'endpoint': [[offset, 0.0, 0.0], [offset + 1.0, 2.0, 3.0],
                     [offset + 4.0, 5.0, 6.0]],
        'retained': [0, 2],
    }


def structure_from_payload(data):
    graph = AtomGraph(tuple(Atom(*row) for row in data['atoms']),
                      tuple(Bond(*row) for row in data['bonds']))
    return LabeledStructure(data['source'], data['parent'], graph, data['target'],
                            data['interface'], data['endpoint'], data['retained'])


class RealSyntheticVerifiedTrainingTests(unittest.TestCase):
    def test_verified_matches_direct_scoped_real_cpu_training(self):
        if not _WORKER:
            environment = os.environ.copy()
            environment.pop('PYTHONPATH', None)
            environment.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                               NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
                               PYTHONNOUSERSITE='1')
            command = [sys.executable, '-B', str(Path(__file__).resolve()),
                       '--synthetic-worker']
            try:
                result = subprocess.run(command, env=environment, capture_output=True,
                                        text=True, encoding='utf-8', errors='replace',
                                        timeout=120, check=False)
            except subprocess.TimeoutExpired as error:
                self.fail(f'synthetic worker timed out after {error.timeout}s; '
                          f'stdout={error.stdout!r}; stderr={error.stderr!r}')
            if (result.returncode == _TORCH_MISSING_EXIT and
                    result.stdout == _TORCH_MISSING_MARKER + '\n'):
                self.skipTest('optional PyTorch is not installed')
            if result.returncode != 0:
                self.fail(f'synthetic worker exited {result.returncode}\n'
                          f'stdout:\n{result.stdout}\nstderr:\n{result.stderr}')
            return

        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'), '')
        for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                    'NUMEXPR_NUM_THREADS'):
            self.assertEqual(os.environ.get(key), '1')
        self.assertEqual(torch.get_num_threads(), 1)
        self.assertEqual(torch.get_num_interop_threads(), 1)

        manifest = (ManifestEntry('tr', 'p1', 'train'),
                    ManifestEntry('hidden', 'p3', 'test'),
                    ManifestEntry('va', 'p2', 'val'))
        payloads = {'tr': synthetic_payload('tr', 'p1', 0.0),
                    'va': synthetic_payload('va', 'p2', 0.5)}
        raw = {key: json.dumps(value, sort_keys=True, separators=(',', ':')).encode('utf-8')
               for key, value in payloads.items()}
        # Test has declaration metadata only: no test body is constructed.
        declarations = (ByteDeclaration('tr', len(raw['tr']), hashlib.sha256(raw['tr']).hexdigest()),
                        ByteDeclaration('hidden', 9, '0' * 64),
                        ByteDeclaration('va', len(raw['va']), hashlib.sha256(raw['va']).hexdigest()))
        events = []
        def fetch_bytes(source):
            events.append(('fetch', source))
            if source == 'hidden':
                raise AssertionError('test body must not be requested')
            return raw[source]

        def parse_bytes(content):
            # The parser derives its structure exclusively from the supplied bytes.
            events.append(('parse', content))
            return structure_from_payload(json.loads(content.decode('utf-8')))

        options = dict(pair_seed=17, element_types={'C': 0, 'N': 1, 'O': 2},
                       bond_types={1.0: 0}, alpha=0.5, epochs=2,
                       learning_rate=0.01, seed=12, hidden=8, replicas=1)
        verified = train_verified_scoped_torch_velocity(
            manifest, declarations, max_sources=3, max_one=4096, max_total=8192,
            fetch_bytes=fetch_bytes, parse_bytes=parse_bytes, **options)
        self.assertEqual(events[:2], [('fetch', 'tr'), ('fetch', 'va')])
        self.assertEqual(len(events), 4)
        self.assertEqual(events[2][0], 'parse')
        self.assertEqual(events[3][0], 'parse')
        self.assertIs(events[2][1], raw['tr'])
        self.assertIs(events[3][1], raw['va'])

        direct_events = []
        def direct_fetch(source):
            direct_events.append(source)
            if source == 'hidden':
                raise AssertionError('test body must not be requested')
            return structure_from_payload(payloads[source])

        direct = train_scoped_torch_velocity(manifest, fetcher=direct_fetch, **options)
        self.assertEqual(direct_events, ['tr', 'va'])
        self.assertIs(type(verified), TorchTrainingResult)
        self.assertIs(type(direct), TorchTrainingResult)
        self.assertIs(type(verified.best_model), TorchAtomVelocity)
        self.assertEqual(len(verified.train), 3)  # epoch 0 plus two SGD steps
        self.assertEqual(len(verified.val), 3)
        self.assertNotEqual(verified.train[0], verified.train[-1])
        self.assertEqual(verified.train, direct.train)  # all glob/repair/total fields
        self.assertEqual(verified.val, direct.val)
        self.assertEqual(verified.best_epoch, direct.best_epoch)
        self.assertEqual(verified.val[verified.best_epoch].total,
                         min(score.total for score in verified.val))
        self.assertEqual(verified.element_types, direct.element_types)
        self.assertEqual(verified.bond_types, direct.bond_types)
        actual = verified.best_model.state_dict()
        expected = direct.best_model.state_dict()
        self.assertTrue(actual)
        self.assertEqual(tuple(actual), tuple(expected))
        for name in actual:
            with self.subTest(parameter=name):
                self.assertIs(type(actual[name]), type(expected[name]))
                if isinstance(actual[name], torch.Tensor):
                    self.assertEqual(actual[name].device.type, 'cpu')
                    self.assertEqual(expected[name].device.type, 'cpu')
                    self.assertTrue(torch.equal(actual[name], expected[name]), name)
                else:
                    self.assertEqual(name, '_extra_state')
                    fixed_state = {'version': 1, 'elements': {'C': 0, 'N': 1, 'O': 2},
                                   'bonds': {1.0: 0}}
                    self.assertEqual(actual[name], fixed_state)
                    self.assertEqual(expected[name], fixed_state)


if __name__ == '__main__':
    # Consume the private worker flag; run just this file, never discovery.
    unittest.main(argv=[sys.argv[0]] if _WORKER else None)
