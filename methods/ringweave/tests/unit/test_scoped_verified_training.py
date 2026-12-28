import sys
import unittest
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from test_scoped_verified_bytes import example, declaration
from ringweave.flow.split_scoped_loading import ManifestEntry
from ringweave.flow.scoped_verified_bytes import ByteDeclaration
from ringweave.flow.scoped_verified_training import train_verified_scoped_torch_velocity
from ringweave.flow.torch_velocity import TorchAtomVelocity


class VerifiedTrainingTests(unittest.TestCase):
    def setUp(self):
        self.manifest = (ManifestEntry('tr', 'p1', 'train'),
                         ManifestEntry('hidden', 'p3', 'test'),
                         ManifestEntry('va', 'p2', 'val'))
        self.raw = {'tr': b'train-content', 'va': b'valid-content', 'hidden': b'test-secret'}
        self.declarations = tuple(declaration(e.source_id, self.raw[e.source_id]) for e in self.manifest)
        self.objects = {'tr': example('tr', 'p1'), 'va': example('va', 'p2')}
        self.events = []
        self.options = dict(max_sources=3, max_one=100, max_total=200,
                            pair_seed=17, element_types={'C': 0, 'N': 1, 'O': 2},
                            bond_types={1.0: 0}, alpha=.5, epochs=2,
                            learning_rate=.01, seed=12)

    def fetch(self, source):
        self.events.append(('fetch', source))
        if source == 'hidden':
            raise AssertionError('test request')
        return self.raw[source]

    def parse(self, raw):
        source = next(k for k in ('tr', 'va') if self.raw[k] is raw)
        self.events.append(('parse', source))
        return self.objects[source]

    def run_entry(self, **changes):
        opts = dict(self.options, manifest=self.manifest, declarations=self.declarations,
                    fetch_bytes=self.fetch, parse_bytes=self.parse)
        opts.update(changes)
        return train_verified_scoped_torch_velocity(**opts)

    def test_success_and_model_options_forwarded(self):
        model = TorchAtomVelocity(3, 1, hidden=8)
        result = object()
        with patch('ringweave.flow.scoped_training.train_torch_velocity', return_value=result) as trainer:
            got = self.run_entry(model=model, replicas=2, global_sigma=1.3,
                                 retained_sigma=.2, fragment_sigma=.8, patience=2, hidden=8)
        self.assertIs(got, result)
        self.assertEqual(self.events, [('fetch', 'tr'), ('fetch', 'va'), ('parse', 'tr'), ('parse', 'va')])
        records, = trainer.call_args.args
        self.assertEqual(len(records), 8)
        self.assertEqual({r.source_id for r in records}, {'tr', 'va'})
        self.assertIs(trainer.call_args.kwargs['model'], model)
        expected = {k: self.options[k] for k in ('element_types', 'bond_types', 'alpha', 'epochs', 'learning_rate', 'seed')}
        expected.update(model=model, patience=2, hidden=8, pause_at=None,
                        checkpoint_path=None, resume_sha256=None, source_identity=None)
        self.assertEqual(trainer.call_args.kwargs, expected)

    def test_original_objects_mutated_by_fetch_are_isolated(self):
        original = self.fetch
        def fetch(source):
            if source == 'tr':
                object.__setattr__(self.manifest[0], 'source_id', 'tampered')
                object.__setattr__(self.manifest[2], 'parent_id', 'tampered')
                object.__setattr__(self.declarations[0], 'sha256', '0' * 64)
                object.__setattr__(self.declarations[2], 'byte_length', 0)
                object.__setattr__(self.declarations[2], 'sha256', '0' * 64)
            return original(source)
        with patch('ringweave.flow.scoped_training.train_torch_velocity', return_value='ok') as trainer:
            self.assertEqual(self.run_entry(fetch_bytes=fetch), 'ok')
            trainer.assert_called_once()
        self.assertEqual(self.events, [('fetch', 'tr'), ('fetch', 'va'), ('parse', 'tr'), ('parse', 'va')])

    def test_corrupt_bytes_never_parse_or_train(self):
        for bad in (self.raw['tr'], b'wrong', b'x' * len(self.raw['va']), bytearray(self.raw['va'])):
            self.events.clear()
            def fetch(source):
                raw = self.fetch(source)
                return bad if source == 'va' else raw
            result = None
            with self.subTest(bad=bad), patch('ringweave.flow.scoped_training.train_torch_velocity') as trainer:
                with self.assertRaises(ValueError):
                    result = self.run_entry(fetch_bytes=fetch)
                self.assertIsNone(result)
                trainer.assert_not_called()
                self.assertEqual(self.events, [('fetch', 'tr'), ('fetch', 'va')])

    def test_bad_metadata_options_and_limits_are_side_effect_free(self):
        d, m = self.declarations, self.manifest
        cases = [dict(manifest=list(m)), dict(declarations=list(d)), dict(max_sources=2),
                 dict(declarations=d + (object(),)), dict(max_one=0), dict(max_total=1),
                 dict(declarations=d[:-1]), dict(declarations=(d[0], d[1], replace(d[2], sha256='bad'))),
                 dict(declarations=(d[0], d[1], replace(d[2], byte_length=True))),
                 dict(manifest=(m[0], m[1], replace(m[2], split='test'))),
                 dict(manifest=(m[0], m[1], replace(m[2], parent_id='p1'))),
                 dict(alpha=-1), dict(alpha=True), dict(alpha=float('nan')),
                 dict(learning_rate=0), dict(epochs=0), dict(seed=-1), dict(hidden=0),
                 dict(element_types={'C': -1}), dict(bond_types={4: 0}),
                 dict(pair_seed=True), dict(replicas=0), dict(global_sigma=0),
                 dict(fetch_bytes=None), dict(parse_bytes=None), dict(pause_at=0)]
        class Number(float):
            def __float__(self):
                raise AssertionError('conversion called')
        cases.extend([dict(alpha=Number(.5)), dict(global_sigma=Number(1)),
                      dict(element_types=type('Mapping', (dict,), {})({'C': 0}))])
        for changes in cases:
            with self.subTest(changes=changes), patch('ringweave.flow.scoped_training.train_torch_velocity') as trainer:
                with self.assertRaises(ValueError):
                    self.run_entry(**changes)
                trainer.assert_not_called()
                self.assertEqual(self.events, [])

    def test_identity_parse_pair_and_trainer_failures(self):
        def wrong(raw):
            obj = self.parse(raw)
            return replace(obj, parent_id='wrong') if obj.source_id == 'va' else obj
        cases = [
            ('parse identity', {'parse_bytes': wrong}, None, ValueError,
             [('fetch', 'tr'), ('fetch', 'va'), ('parse', 'tr'), ('parse', 'va')]),
            ('fetch exception', {'fetch_bytes': lambda s: (_ for _ in ()).throw(RuntimeError('fetch'))},
             None, RuntimeError, []),
        ]
        for name, opts, _, error, events in cases:
            self.events.clear()
            result = None
            with self.subTest(name=name), patch('ringweave.flow.scoped_training.train_torch_velocity') as trainer:
                with self.assertRaises(error): result = self.run_entry(**opts)
                self.assertIsNone(result)
                trainer.assert_not_called()
                self.assertEqual(self.events, events)
        self.events.clear()
        error = RuntimeError('pair')
        with patch('ringweave.flow.scoped_pair_loading.build_training_pairs', side_effect=error), patch('ringweave.flow.scoped_training.train_torch_velocity') as trainer:
            result = None
            with self.assertRaises(RuntimeError) as caught: result = self.run_entry()
            self.assertIs(caught.exception, error)
            self.assertIsNone(result)
            trainer.assert_not_called()
        self.assertEqual([e[0] for e in self.events], ['fetch', 'fetch', 'parse', 'parse'])
        self.events.clear()
        error = RuntimeError('trainer')
        with patch('ringweave.flow.scoped_training.train_torch_velocity', side_effect=error) as trainer:
            result = None
            with self.assertRaises(RuntimeError) as caught: result = self.run_entry()
            self.assertIs(caught.exception, error)
            self.assertIsNone(result)
            trainer.assert_called_once()
        self.assertEqual([e[0] for e in self.events], ['fetch', 'fetch', 'parse', 'parse'])

    def test_parser_exception_side_effects_propagate(self):
        error = RuntimeError('parse')
        def parse(raw):
            obj = self.parse(raw)
            if obj.source_id == 'va': raise error
            return obj
        with patch('ringweave.flow.scoped_training.train_torch_velocity') as trainer:
            result = None
            with self.assertRaises(RuntimeError) as caught: result = self.run_entry(parse_bytes=parse)
            self.assertIs(caught.exception, error)
            self.assertIsNone(result)
            trainer.assert_not_called()
        self.assertEqual(self.events, [('fetch', 'tr'), ('fetch', 'va'), ('parse', 'tr'), ('parse', 'va')])


    def test_all_resume_options_forwarded_without_checkpoint_io(self):
        checkpoint = object()
        with patch('ringweave.flow.scoped_training.train_torch_velocity', return_value='paused') as trainer:
            self.assertEqual(self.run_entry(pause_at=1, checkpoint_path=checkpoint,
                                            source_identity='synthetic', patience=1, hidden=4), 'paused')
            kw = trainer.call_args.kwargs
            self.assertEqual(kw['pause_at'], 1)
            self.assertIs(kw['checkpoint_path'], checkpoint)
            self.assertEqual(kw['source_identity'], 'synthetic')
            self.assertIsNone(kw['resume_sha256'])
        self.events.clear()
        with patch('ringweave.flow.scoped_training.train_torch_velocity', return_value='resumed') as trainer:
            self.assertEqual(self.run_entry(resume_sha256='synthetic', checkpoint_path=checkpoint,
                                            source_identity='synthetic'), 'resumed')
            self.assertEqual(trainer.call_args.kwargs['resume_sha256'], 'synthetic')
            self.assertIsNone(trainer.call_args.kwargs['pause_at'])
            self.assertIs(trainer.call_args.kwargs['checkpoint_path'], checkpoint)

    def test_mutation_during_parser_does_not_change_snapshot(self):
        def parse(raw):
            obj = self.parse(raw)
            if obj.source_id == 'tr':
                object.__setattr__(self.manifest[2], 'source_id', 'fake')
                object.__setattr__(self.declarations[2], 'source_id', 'fake')
                object.__setattr__(self.declarations[2], 'sha256', '0' * 64)
            return obj
        with patch('ringweave.flow.scoped_training.train_torch_velocity', return_value='ok') as trainer:
            self.assertEqual(self.run_entry(parse_bytes=parse), 'ok')
            trainer.assert_called_once()
        self.assertEqual(self.events, [('fetch', 'tr'), ('fetch', 'va'), ('parse', 'tr'), ('parse', 'va')])

    def test_first_fetch_failure_and_early_type_checks(self):
        error = RuntimeError('fetch')
        def broken(source):
            self.events.append(('fetch', source))
            if source == 'va': raise error
            return self.raw[source]
        with patch('ringweave.flow.scoped_training.train_torch_velocity') as trainer:
            result = None
            with self.assertRaises(RuntimeError) as caught: result = self.run_entry(fetch_bytes=broken)
            self.assertIsNone(result)
            self.assertIs(caught.exception, error)
            trainer.assert_not_called()
        self.assertEqual(self.events, [('fetch', 'tr'), ('fetch', 'va')])
        self.events.clear()
        class EvilString(str):
            def strip(self): raise AssertionError('must not execute')
        for changes in (
            {'manifest': (replace(self.manifest[0], source_id=EvilString('tr')), *self.manifest[1:])},
            {'declarations': (replace(self.declarations[0], source_id=EvilString('tr')), *self.declarations[1:])},
            {'declarations': (replace(self.declarations[0], sha256=EvilString('a' * 64)), *self.declarations[1:])},
            {'declarations': (self.declarations[0], self.declarations[0], self.declarations[2])},
            {'manifest': (self.manifest[0], self.manifest[0], self.manifest[2])},
            {'manifest': tuple(replace(e, split='val') if e.split == 'train' else e for e in self.manifest)},
            {'pair_seed': type('Int', (int,), {})(1)},
        ):
            with self.subTest(changes=changes), patch('ringweave.flow.scoped_training.train_torch_velocity') as trainer:
                with self.assertRaises(ValueError): self.run_entry(**changes)
                trainer.assert_not_called()
                self.assertEqual(self.events, [])


    def test_vocabulary_snapshots_survive_fetch_and_parser_mutation(self):
        for phase in ('fetch', 'parse'):
            with self.subTest(phase=phase):
                self.events.clear()
                elements = {'O': 2, 'C': 0, 'N': 1}
                bonds = {1.0: 0, 2: 1}
                expected_elements = list(elements.items())
                expected_bonds = list(bonds.items())
                def mutate():
                    elements.clear()
                    elements['malicious'] = -1
                    bonds.clear()
                    bonds[4] = -1
                def fetch(source):
                    if phase == 'fetch' and source == 'tr': mutate()
                    return self.fetch(source)
                def parse(raw):
                    if phase == 'parse' and raw is self.raw['tr']: mutate()
                    return self.parse(raw)
                with patch('ringweave.flow.scoped_training.train_torch_velocity', return_value='ok') as trainer:
                    self.assertEqual(self.run_entry(fetch_bytes=fetch, parse_bytes=parse,
                                                   element_types=elements, bond_types=bonds), 'ok')
                    trainer.assert_called_once()
                    received = trainer.call_args.kwargs
                    self.assertIsNot(received['element_types'], elements)
                    self.assertIsNot(received['bond_types'], bonds)
                    self.assertEqual(list(received['element_types'].items()), expected_elements)
                    self.assertEqual(list(received['bond_types'].items()), expected_bonds)
                    self.assertEqual([type(k) for k in received['bond_types']], [float, int])
                self.assertEqual(self.events, [('fetch', 'tr'), ('fetch', 'va'), ('parse', 'tr'), ('parse', 'va')])
                self.assertEqual(elements, {'malicious': -1})
                self.assertEqual(bonds, {4: -1})

    def test_untrusted_vocabulary_fields_rejected_without_methods(self):
        events = []
        class Evil:
            def __hash__(self):
                events.append('hash')
                return 7
            def __eq__(self, other):
                events.append('eq')
                return False
            def __float__(self):
                events.append('float')
                return 1.0
            def __lt__(self, other):
                events.append('lt')
                return False
            def __bool__(self):
                events.append('bool')
                return True
        class EvilString(str):
            def __hash__(self):
                events.append('str-hash')
                return super().__hash__()
        class EvilFloat(float):
            def __hash__(self):
                events.append('float-hash')
                return super().__hash__()
            def __float__(self):
                events.append('float-convert')
                return 1.0
        class EvilInt(int):
            def __lt__(self, other):
                events.append('int-lt')
                return False
        bad = [
            {'element_types': {Evil(): 0}},
            {'element_types': {EvilString('C'): 0}},
            {'element_types': {'C': Evil()}},
            {'element_types': {'C': EvilInt(0)}},
            {'element_types': {'C': True}},
            {'bond_types': {Evil(): 0}},
            {'bond_types': {EvilFloat(1): 0}},
            {'bond_types': {True: 0}},
            {'bond_types': {1: Evil()}},
            {'bond_types': {1: EvilInt(0)}},
            {'bond_types': {1: False}},
        ]
        for changes in bad:
            events.clear()
            with self.subTest(changes=list(changes)), patch('ringweave.flow.scoped_training.train_torch_velocity') as trainer:
                with self.assertRaises(ValueError): self.run_entry(**changes)
                self.assertEqual(events, [])
                self.assertEqual(self.events, [])
                trainer.assert_not_called()

    def test_vocabulary_semantics_and_actual_equal_key_type(self):
        for changes in ({'element_types': {}}, {'element_types': {'C': -1}},
                        {'element_types': {'': 0}}, {'bond_types': {}},
                        {'bond_types': {4: 0}}, {'bond_types': {float('nan'): 0}},
                        {'bond_types': {float('inf'): 0}}, {'bond_types': {1: -1}}):
            with self.subTest(changes=changes), patch('ringweave.flow.scoped_training.train_torch_velocity') as trainer:
                with self.assertRaises(ValueError): self.run_entry(**changes)
                self.assertEqual(self.events, [])
                trainer.assert_not_called()
        # Python retains the original equal key object, not the replacement's type.
        bonds = {1: 0}
        bonds[1.0] = 1
        with patch('ringweave.flow.scoped_training.train_torch_velocity', return_value='ok') as trainer:
            self.assertEqual(self.run_entry(bond_types=bonds), 'ok')
            received = trainer.call_args.kwargs['bond_types']
            self.assertIsNot(received, bonds)
            self.assertEqual(list(received.items()), [(1, 1)])
            self.assertIs(type(next(iter(received))), int)

    def test_vocabulary_type_precedes_existing_resume_preflight(self):
        with patch('ringweave.flow.scoped_training.train_torch_velocity') as trainer:
            with self.assertRaisesRegex(ValueError, 'element vocabulary'):
                self.run_entry(element_types={'C': True}, pause_at=0)
            self.assertEqual(self.events, [])
            trainer.assert_not_called()


if __name__ == '__main__': unittest.main()
