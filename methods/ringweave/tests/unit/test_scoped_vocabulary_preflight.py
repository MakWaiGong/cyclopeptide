"""Scoped vocabulary preflight checks using synthetic in-memory callbacks."""
import unittest
from unittest.mock import patch

import test_scoped_training as scoped_fixtures
import test_scoped_verified_training as verified_fixtures


class VocabularyPreflightTests(unittest.TestCase):
    def setUp(self):
        self.scoped = scoped_fixtures.ScopedTrainingTests(methodName='test_invalid_vocabulary_indices_fail_before_fetch')
        self.scoped.setUp()
        self.verified = verified_fixtures.VerifiedTrainingTests(methodName='test_vocabulary_semantics_and_actual_equal_key_type')
        self.verified.setUp()

    def test_invalid_builtin_vocabularies_rejected_before_callbacks(self):
        cases = [({'element_types': {' ': 0}}, 'keys must be nonempty'),
                 ({'element_types': {'C': 0, 'N': 0}}, 'indices must be unique'),
                 ({'bond_types': {1: 0, 2: 0}}, 'indices must be unique')]
        for options, message in cases:
            with self.subTest(options=options), patch(
                    'ringweave.flow.scoped_training.train_torch_velocity') as trainer:
                with self.assertRaisesRegex(ValueError, message):
                    self.scoped.run_scoped(**options)
                self.assertEqual(self.scoped.calls, [])
                with self.assertRaisesRegex(ValueError, message):
                    self.verified.run_entry(**options)
                self.assertEqual(self.verified.events, [])
                trainer.assert_not_called()

    def test_sparse_indices_and_separate_domains_remain_valid(self):
        options = dict(element_types={'C': 4, 'N': 0, 'O': 8}, bond_types={1: 0, 2: 4})
        with patch('ringweave.flow.scoped_training.train_torch_velocity', return_value='ok') as trainer:
            self.assertEqual(self.scoped.run_scoped(**options), 'ok')
            self.assertEqual(self.scoped.calls, ['t2', 'v1', 't1'])
            self.assertEqual(self.verified.run_entry(**options), 'ok')
            self.assertEqual(self.verified.events, [('fetch', 'tr'), ('fetch', 'va'),
                                                    ('parse', 'tr'), ('parse', 'va')])
            self.assertEqual(trainer.call_count, 2)

    def test_adapter_and_model_agree_on_representative_vocabularies(self):
        import torch
        from ringweave.flow.torch_adapter import TorchVelocityAdapter
        from ringweave.flow.torch_velocity import TorchAtomVelocity
        cases = [({'C': 4, 'N': 0}, {1: 0, 2: 4}),
                 ({' ': 0}, {1: 0}),
                 ({'C': 0, 'N': 0}, {1: 0}),
                 ({'C': 0}, {1: 0, 2: 0})]
        for elements, bonds in cases:
            with self.subTest(elements=elements, bonds=bonds), torch.random.fork_rng(devices=[]):
                model = TorchAtomVelocity(9, 9, hidden=2)
                try:
                    TorchVelocityAdapter._vocab(elements, max(elements.values()) + 1, 'element_types')
                    TorchVelocityAdapter._vocab(bonds, max(bonds.values()) + 1, 'bond_types')
                except ValueError:
                    adapter_accepts = False
                else:
                    adapter_accepts = True
                try:
                    model.bind_vocabulary(elements, bonds)
                except ValueError:
                    model_accepts = False
                else:
                    model_accepts = True
                self.assertEqual(adapter_accepts, model_accepts)
                self.assertEqual(adapter_accepts, elements == {'C': 4, 'N': 0})

    def test_actual_model_dimension_remains_a_post_fetch_check(self):
        import torch
        from ringweave.flow.torch_velocity import TorchAtomVelocity
        with torch.random.fork_rng(devices=[]):
            model = TorchAtomVelocity(1, 1, hidden=8)
            with self.assertRaisesRegex(ValueError, 'vocabulary indices are invalid'):
                self.scoped.run_scoped(model=model)
        self.assertEqual(self.scoped.calls, ['t2', 'v1', 't1'])

    def test_custom_numeric_and_duplicate_indices_fail_after_fetch(self):
        import torch
        events = []
        class CustomFloat(float):
            def __float__(self):
                events.append('convert')
                return super().__float__()
        def fetch(source):
            events.append('fetch')
            return self.scoped.fetch(source)
        with torch.random.fork_rng(devices=[]):
            with self.assertRaisesRegex(ValueError, 'vocabulary indices must be unique'):
                self.scoped.run_scoped(fetcher=fetch, alpha=CustomFloat(.5),
                                       element_types={'C': 0, 'N': 0})
        self.assertEqual(events, ['fetch', 'fetch', 'fetch', 'convert'])

    def test_custom_numeric_keeps_entire_preflight_deferred(self):
        class CustomFloat(float):
            pass
        with patch('ringweave.flow.scoped_training.train_torch_velocity', return_value='ok') as trainer:
            self.assertEqual(self.scoped.run_scoped(alpha=CustomFloat(.5),
                                                    element_types={'C': 0, 'N': 0}), 'ok')
            self.assertEqual(self.scoped.calls, ['t2', 'v1', 't1'])
            trainer.assert_called_once()


if __name__ == '__main__':
    unittest.main()
