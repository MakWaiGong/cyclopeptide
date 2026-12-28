import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != 'torch':
        raise
    torch = None

from ringweave.flow.split_scoped_loading import ManifestEntry
from ringweave.flow.scoped_pair_loading import load_scoped_pairs
from test_torch_training import example

if torch is not None:
    from ringweave.flow.scoped_training import train_scoped_torch_velocity
    from ringweave.flow.torch_training import train_torch_velocity, TorchTrainingPaused
    from ringweave.flow.torch_velocity import TorchAtomVelocity


@unittest.skipIf(torch is None, 'optional torch required')
class ScopedTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.manifest = (ManifestEntry('t2', 'p1', 'train'),
                         ManifestEntry('holdout', 'p3', 'test'),
                         ManifestEntry('v1', 'p2', 'val'),
                         ManifestEntry('t1', 'p1', 'train'))
        self.examples = {'t1': example('t1', 'p1', .1),
                         't2': example('t2', 'p1', .2),
                         'v1': example('v1', 'p2', .3)}
        self.calls = []
        self.pair_options = dict(pair_seed=17, replicas=2, global_sigma=1.3,
                                 retained_sigma=.2, fragment_sigma=.8)
        self.train_options = dict(element_types={'C': 2, 'N': 0, 'O': 1},
                                  bond_types={1.: 0}, alpha=.8, epochs=2,
                                  learning_rate=.02, seed=12, patience=2, hidden=8)

    def fetch(self, source):
        self.calls.append(source)
        if source == 'holdout':
            raise AssertionError('test body requested')
        return self.examples[source]

    def run_scoped(self, manifest=None, fetcher=None, **updates):
        options = dict(self.pair_options, **self.train_options)
        options.update(updates)
        return train_scoped_torch_velocity(
            self.manifest if manifest is None else manifest,
            fetcher=self.fetch if fetcher is None else fetcher, **options)

    def assert_same_result(self, left, right):
        self.assertEqual(left.train, right.train)
        self.assertEqual(left.val, right.val)
        self.assertEqual(left.best_epoch, right.best_epoch)
        self.assertEqual(left.element_types, right.element_types)
        self.assertEqual(left.bond_types, right.bond_types)
        self.assertTrue(all(torch.equal(x, y) for x, y in
                            zip(left.best_model.parameters(), right.best_model.parameters())))

    def test_real_scoped_matches_direct_loader_and_trainer(self):
        actual = self.run_scoped()
        self.assertEqual(self.calls, ['t2', 'v1', 't1'])
        self.calls.clear()
        records = load_scoped_pairs(
            self.manifest, fetcher=self.fetch, seed=17, replicas=2,
            global_sigma=1.3, retained_sigma=.2, fragment_sigma=.8)
        self.assertEqual(self.calls, ['t2', 'v1', 't1'])
        direct = train_torch_velocity(records, **self.train_options)
        self.assert_same_result(actual, direct)

    def test_model_receives_only_trainer_documented_inputs(self):
        original = TorchAtomVelocity.forward
        observed = []
        def spy(model, *args, **kwargs):
            observed.append((args, kwargs))
            return original(model, *args, **kwargs)
        with patch.object(TorchAtomVelocity, 'forward', spy):
            self.run_scoped()
        self.assertTrue(observed)
        for args, kwargs in observed:
            # Position is the trainer's endpoint-interpolated CFM state, not
            # a raw endpoint/audit argument. The existing model has nine inputs.
            self.assertEqual(len(args), 9)
            self.assertEqual(kwargs, {})
            self.assertIn(args[6], ('glob', 'repair'))

    def test_real_pause_resume_matches_uninterrupted(self):
        try:
            import safetensors  # noqa: F401
        except ModuleNotFoundError as error:
            if error.name != 'safetensors':
                raise
            self.skipTest('optional safetensors required')
        full = self.run_scoped()
        self.calls.clear()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'state.safetensors'
            paused = self.run_scoped(pause_at=1, checkpoint_path=checkpoint,
                                     source_identity='synthetic-source')
            self.assertIsInstance(paused, TorchTrainingPaused)
            self.assertEqual(self.calls, ['t2', 'v1', 't1'])
            self.calls.clear()
            resumed = self.run_scoped(resume_sha256=paused.sha256,
                                      checkpoint_path=checkpoint,
                                      source_identity='synthetic-source')
            self.assertEqual(self.calls, ['t2', 'v1', 't1'])
        self.assert_same_result(full, resumed)

    def test_exact_same_loader_result_and_all_options_pass_through(self):
        sentinel_records = object()
        sentinel_result = object()
        checkpoint = object()
        with patch('ringweave.flow.scoped_training.load_scoped_pairs',
                   return_value=sentinel_records) as load, patch(
                   'ringweave.flow.scoped_training.train_torch_velocity',
                   return_value=sentinel_result) as train:
            result = self.run_scoped(pause_at=1, checkpoint_path=checkpoint,
                                     source_identity='source')
        self.assertIs(result, sentinel_result)
        load.assert_called_once_with(self.manifest, fetcher=self.fetch, seed=17,
                                     replicas=2, global_sigma=1.3, retained_sigma=.2,
                                     fragment_sigma=.8)
        args, kwargs = train.call_args
        self.assertEqual(len(args), 1)
        self.assertIs(args[0], sentinel_records)
        self.assertEqual(kwargs, dict(self.train_options, model=None,
                                      pause_at=1, checkpoint_path=checkpoint,
                                      resume_sha256=None, source_identity='source'))
        train.assert_called_once()
        self.assertEqual(self.calls, [])

    def test_invalid_training_config_fails_before_fetch_like_direct_trainer(self):
        cases = (
            {'alpha': -1}, {'alpha': float('nan')}, {'alpha': True}, {'alpha': 'bad'},
            {'alpha': 1j}, {'alpha': []}, {'alpha': {}},
            {'learning_rate': 0}, {'learning_rate': float('inf')},
            {'epochs': 0}, {'epochs': True}, {'seed': -1},
            {'patience': 0}, {'patience': True}, {'hidden': 0},
            {'element_types': {}}, {'bond_types': {4.: 0}},
            {'element_types': None}, {'element_types': []},
            {'bond_types': None}, {'bond_types': []},
            {'alpha': 1j, 'element_types': None},
            {'learning_rate': [], 'bond_types': []},
            {'alpha': -1, 'element_types': []},
            {'pause_at': 0},
            {'checkpoint_path': 'unused', 'source_identity': 'x'},
            {'checkpoint_path': 'unused', 'source_identity': 'x',
             'pause_at': 0, 'resume_sha256': 'digest'},
            {'checkpoint_path': 'unused', 'source_identity': 'x', 'pause_at': 2},
            {'checkpoint_path': 'unused', 'source_identity': 'x', 'pause_at': 0,
             'model': object()},
        )
        for changes in cases:
            with self.subTest(changes=changes):
                options = dict(self.train_options)
                options.update(changes)
                with self.assertRaises(Exception) as direct:
                    train_torch_velocity((), **options)
                with patch('ringweave.flow.scoped_training.train_torch_velocity') as trainer:
                    with self.assertRaises(type(direct.exception)) as scoped:
                        self.run_scoped(**changes)
                    self.assertEqual(str(scoped.exception), str(direct.exception))
                    trainer.assert_not_called()
                self.assertEqual(self.calls, [])

    def test_nested_untrusted_values_are_not_inspected_by_preflight(self):
        class Bomb:
            def __iter__(self):
                raise AssertionError('unexpected iteration')
            def __bool__(self):
                raise AssertionError('unexpected boolean conversion')
            def __float__(self):
                raise AssertionError('unexpected conversion')
        bomb = Bomb()
        for changes in ({'alpha': [bomb]}, {'element_types': [bomb]},
                        {'bond_types': [bomb]}, {'element_types': {bomb: bomb}},
                        {'bond_types': {bomb: bomb}}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.run_scoped(**changes)
            self.assertEqual(self.calls, [])

    def test_mixed_custom_value_defers_even_invalid_builtin(self):
        events = []
        class Number(float):
            def __float__(self):
                events.append('convert')
                return super().__float__()
        def fetch(source):
            events.append('fetch')
            return self.fetch(source)
        with self.assertRaisesRegex(ValueError, 'bond_types'):
            self.run_scoped(fetcher=fetch, alpha=Number(.8), bond_types=[])
        self.assertEqual(events, ['fetch', 'fetch', 'fetch', 'convert'])
        self.assertEqual(self.calls, ['t2', 'v1', 't1'])

    def test_invalid_vocabulary_indices_fail_before_fetch(self):
        class Bomb:
            def __lt__(self, other):
                raise AssertionError('custom comparison invoked')
            def __int__(self):
                raise AssertionError('custom conversion invoked')
            def __bool__(self):
                raise AssertionError('custom truth invoked')
        class IntSubclass(int):
            def __lt__(self, other):
                raise AssertionError('custom int comparison invoked')
        for changes in ({'element_types': {'C': -1}},
                        {'element_types': {'C': True}},
                        {'element_types': {'C': Bomb()}},
                        {'element_types': {'C': IntSubclass(1)}},
                        {'bond_types': {1.: -1}},
                        {'bond_types': {1.: False}},
                        {'bond_types': {1.: Bomb()}}):
            with self.subTest(changes=changes), patch(
                    'ringweave.flow.scoped_training.train_torch_velocity') as trainer:
                with self.assertRaisesRegex(ValueError, 'vocabulary indices'):
                    self.run_scoped(**changes)
                trainer.assert_not_called()
                self.assertEqual(self.calls, [])

    def test_value_preflight_can_precede_direct_record_error(self):
        bad_vocab = {'C': -1}
        with self.assertRaises(ValueError) as direct:
            train_torch_velocity((), **dict(self.train_options, element_types=bad_vocab))
        self.assertNotIn('vocabulary indices', str(direct.exception))
        with self.assertRaisesRegex(ValueError, 'vocabulary indices'):
            self.run_scoped(manifest=(), element_types=bad_vocab)
        self.assertEqual(self.calls, [])

    def test_custom_numeric_defers_invalid_vocabulary_value(self):
        events = []
        class Number(float):
            def __float__(self):
                events.append('convert')
                return super().__float__()
        def fetch(source):
            events.append('fetch')
            return self.fetch(source)
        with self.assertRaisesRegex(ValueError, 'vocabulary indices'):
            self.run_scoped(fetcher=fetch, alpha=Number(.8), element_types={'C': -1})
        self.assertEqual(events, ['fetch', 'fetch', 'fetch', 'convert'])

    def test_missing_checkpoint_dependency_precedes_scalars_and_fetch(self):
        import builtins
        original = builtins.__import__
        def blocked(name, *args, **kwargs):
            if name == 'ringweave.training.checkpoint':
                raise ModuleNotFoundError('checkpoint unavailable', name=name)
            return original(name, *args, **kwargs)
        opts = {'pause_at': 0, 'checkpoint_path': 'unused',
                'source_identity': 'x', 'alpha': -1}
        with patch.object(builtins, '__import__', blocked):
            with self.assertRaisesRegex(ModuleNotFoundError, 'checkpoint unavailable'):
                self.run_scoped(**opts)
            with self.assertRaisesRegex(ModuleNotFoundError, 'checkpoint unavailable'):
                train_torch_velocity((), **dict(self.train_options, **opts))
        self.assertEqual(self.calls, [])

    def test_custom_real_is_not_converted_twice(self):
        class CountingFloat(float):
            count = 0
            def __float__(self):
                self.count += 1
                return super().__float__()
        value = CountingFloat(.8)
        self.run_scoped(alpha=value)
        self.assertEqual(value.count, 1)
        self.assertEqual(self.calls, ['t2', 'v1', 't1'])

    def test_custom_mapping_is_not_read_by_preflight(self):
        class CountingDict(dict):
            def __bool__(self):
                events.append('bool')
                return len(self) != 0
        events = []
        vocab = CountingDict(self.train_options['element_types'])
        def fetch(source):
            events.append('fetch')
            return self.fetch(source)
        self.run_scoped(fetcher=fetch, element_types=vocab)
        self.assertEqual(events[0], 'fetch')
        self.assertIn('bool', events)

    def test_invalid_entire_manifest_and_ids_fail_before_fetch(self):
        bad = ((), self.manifest + (ManifestEntry('t1', 'other', 'test'),),
               self.manifest + (ManifestEntry('bad', 'p1', 'test'),),
               self.manifest + (ManifestEntry(' ', 'p4', 'test'),),
               self.manifest + (ManifestEntry('new', ' ', 'test'),),
               self.manifest + (ManifestEntry('new', 'p4', 'unknown'),),
               tuple(e for e in self.manifest if e.split != 'val'))
        for manifest in bad:
            with self.subTest(manifest=manifest), patch(
                    'ringweave.flow.scoped_training.train_torch_velocity') as train:
                with self.assertRaises(ValueError):
                    self.run_scoped(manifest=manifest)
                self.assertEqual(self.calls, [])
                train.assert_not_called()

    def test_fetched_identity_failure_prevents_training(self):
        def wrong(source):
            value = self.fetch(source)
            return replace(value, parent_id='wrong') if source == 'v1' else value
        with patch('ringweave.flow.scoped_training.train_torch_velocity') as train:
            with self.assertRaisesRegex(ValueError, 'source/parent'):
                self.run_scoped(fetcher=wrong)
            train.assert_not_called()
        self.assertEqual(self.calls, ['t2', 'v1'])

    def test_fetch_and_trainer_errors_propagate_without_success(self):
        class Failure(Exception):
            pass
        error = Failure('fetch failed')
        def broken(source):
            self.calls.append(source)
            if source == 'v1':
                raise error
            return self.examples[source]
        with patch('ringweave.flow.scoped_training.train_torch_velocity') as train:
            with self.assertRaises(Failure) as caught:
                self.run_scoped(fetcher=broken)
            self.assertIs(caught.exception, error)
            train.assert_not_called()
        self.assertEqual(self.calls, ['t2', 'v1'])
        self.calls.clear()
        error = Failure('trainer failed')
        with patch('ringweave.flow.scoped_training.train_torch_velocity',
                   side_effect=error) as train:
            with self.assertRaises(Failure) as caught:
                self.run_scoped()
            self.assertIs(caught.exception, error)
            train.assert_called_once()
        self.assertEqual(self.calls, ['t2', 'v1', 't1'])


if __name__ == '__main__':
    unittest.main()
