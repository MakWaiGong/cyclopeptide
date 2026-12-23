"""Bounded CLI acceptance with synthetic JSON/mocks, not training/data admission."""
import contextlib
from dataclasses import dataclass
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
SPEC = importlib.util.spec_from_file_location('train_joint_entry', ROOT / 'scripts/train_joint.py')
ENTRY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ENTRY)
try:
    import torch
except ImportError:
    torch = None


def target_encoding():
    return dict(target_elements={'C': 0}, target_residues={'GLY': 0}, coordinate_unit='angstrom')


def record(source='a', parent='parent-a', split='train'):
    return dict(schema='joint-training-record-v1', source_id=source, parent_id=parent,
                layout_fingerprint='a' * 64, tokens=[0, 0, 0], slot_indices=[0],
                coordinates=[[0., 0., 0.]], target_coordinates=[[1., 2., 3.]],
                target_elements=[0], target_residues=[0], interface_mask=[True],
                provenance=dict(scope='synthetic-entry-test-only', coordinate_unit='angstrom',
                                coordinate_frame='synthetic-common-frame', source_split=split,
                                target_encoding=target_encoding()))


class FilesFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.manifest = self.directory / 'manifest.json'
        self.out = self.directory / 'run'
        self.rows = []
        for source, split in (('a', 'train'), ('b', 'val')):
            path = self.directory / f'{source}.json'
            raw = json.dumps(record(source, 'parent-' + source, split)).encode()
            path.write_bytes(raw)
            self.rows.append(dict(source_id=source, parent_id='parent-' + source, split=split,
                                 path=path.name, sha256=hashlib.sha256(raw).hexdigest()))
        self.rows.append(dict(source_id='never', parent_id='parent-test', split='test',
                              path='missing-test.json', sha256='0' * 64))
        self.write_manifest()

    def write_manifest(self):
        self.manifest.write_text(json.dumps(dict(schema=ENTRY.MANIFEST_SCHEMA, records=self.rows)), encoding='utf8')

    def argv(self, *extra):
        return ['--manifest', str(self.manifest), '--ccd-library', str(self.directory / 'ccd'),
                '--min-residues', '2', '--max-residues', '4', '--noise-scale', '5',
                '--output-dir', str(self.out), '--trust-local-inputs', *extra]

    def load_manifest(self):
        return ENTRY.load_manifest(self.manifest, max_bytes=100000, max_records=100)


class OptionsTests(FilesFixture):
    def test_help_does_not_import_torch(self):
        result = subprocess.run([sys.executable, '-B', '-S', str(ROOT / 'scripts/train_joint.py'), '--help'],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('preflight,train,sample', result.stdout)

    def test_default_and_explicit_optimization_modes(self):
        for extra, mode in (((), 'preflight'), (('preflight',), 'preflight'),
                            (('--train',), 'train'), (('train',), 'train')):
            args = ENTRY.parser().parse_args(self.argv(*extra))
            ENTRY.validate_options(args)
            self.assertEqual(args.mode, mode)
        for extra in (('preflight', '--train'), ('sample', '--train')):
            with self.assertRaises(ValueError):
                ENTRY.validate_options(ENTRY.parser().parse_args(self.argv(*extra)))

    def test_required_explicit_bounds_noise_and_trust(self):
        args = ENTRY.parser().parse_args(self.argv())
        args.noise_scale = None
        with self.assertRaises(ValueError):
            ENTRY.validate_options(args)
        args.noise_scale = 1
        args.trust_local_inputs = False
        with self.assertRaises(ValueError):
            ENTRY.validate_options(args)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            ENTRY.parser().parse_args(['--ccd-library', 'x', '--output-dir', 'y'])

    def test_invalid_values_do_not_create_output(self):
        for flag, value in (('--lr', 'nan'), ('--hidden', '0'), ('--noise-scale', 'inf'),
                            ('--seed', '-1'), ('--device', 'auto'), ('--min-residues', '0'),
                            ('--max-staging-bytes', '0'), ('--volume-eps', '1')):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(ENTRY.entrypoint(self.argv(flag, value)), 2)
                self.assertFalse(self.out.exists())

    def test_existing_output_is_never_overwritten(self):
        self.out.mkdir()
        marker = self.out / 'keep.txt'
        marker.write_text('keep', encoding='utf8')
        with self.assertRaises(FileExistsError):
            ENTRY.main(self.argv())
        self.assertEqual(marker.read_text(encoding='utf8'), 'keep')
        self.assertEqual(list(self.out.iterdir()), [marker])

    def test_sample_cannot_mix_training_sources(self):
        args = ENTRY.parser().parse_args(self.argv('sample', '--target', 'target.json',
                '--checkpoint', 'best.pt', '--trust-local-checkpoint'))
        with self.assertRaisesRegex(ValueError, 'forbids --manifest'):
            ENTRY.validate_options(args)

    def test_cuda_failure_never_falls_back(self):
        fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        with self.assertRaisesRegex(RuntimeError, 'fallback'):
            ENTRY._validate_device(fake, 'cuda:0')


class ManifestTests(FilesFixture):
    def test_complete_metadata_is_audited_before_fetch_and_test_never_opened(self):
        from cyclopeptide.flow.split_scoped_loading import fetch_authorized
        original = ENTRY._read_bytes
        opened = []

        def observed(path, *args, **kwargs):
            opened.append(Path(path).name)
            return original(path, *args, **kwargs)

        with patch.object(ENTRY, '_read_bytes', side_effect=observed):
            manifest, report = self.load_manifest()
            self.assertEqual(opened, ['manifest.json'])
            fetch = ENTRY.make_fetcher(self.manifest, report, max_bytes=10000, state={})
            loaded = fetch_authorized(manifest, authorized_splits=('train', 'val'), fetcher=fetch)
            self.assertEqual([row.value.source_id for row in loaded], ['a', 'b'])
            self.assertEqual(opened, ['manifest.json', 'a.json', 'b.json'])
            with self.assertRaisesRegex(ValueError, 'outside authorized'):
                fetch('never')
        self.assertEqual(report['counts'], dict(train=1, val=1, test=1))

    def test_parent_overlap_and_duplicate_source_fail_before_record_io(self):
        for key, value in (('parent_id', 'parent-a'), ('source_id', 'a')):
            with self.subTest(key=key):
                old = self.rows[-1][key]
                self.rows[-1][key] = value
                self.write_manifest()
                with patch.object(ENTRY, '_read_bytes', wraps=ENTRY._read_bytes) as read:
                    with self.assertRaises(ValueError):
                        self.load_manifest()
                    self.assertEqual(read.call_count, 1)
                self.rows[-1][key] = old

    def test_manifest_unknown_fields_and_bad_hash_or_paths_fail(self):
        for key, value in (('extra', True), ('sha256', 'x' * 64), ('path', '../outside.json'),
                            ('path', '/outside.json'), ('path', 'a\\b.json'), ('path', 'data.pkl'),
                            ('path', 'a//b.json'), ('path', 'C:/b.json')):
            with self.subTest(key=key, value=value):
                old = self.rows[0].copy()
                self.rows[0][key] = value
                self.write_manifest()
                with self.assertRaises(ValueError):
                    self.load_manifest()
                self.rows[0] = old

    def test_hash_mismatch_identity_mismatch_and_unknown_record_fields(self):
        for mutation in ('hash', 'parent', 'source', 'unknown'):
            with self.subTest(mutation=mutation):
                value = record()
                if mutation in ('parent', 'source'):
                    value[mutation + '_id'] = 'wrong'
                elif mutation == 'unknown':
                    value['endpoint_hint'] = True
                raw = json.dumps(value).encode()
                (self.directory / 'a.json').write_bytes(raw)
                self.rows[0]['sha256'] = '0' * 64 if mutation == 'hash' else hashlib.sha256(raw).hexdigest()
                self.write_manifest()
                _, report = self.load_manifest()
                state = {}
                fetch = ENTRY.make_fetcher(self.manifest, report, max_bytes=10000, state=state)
                with self.assertRaises(ValueError):
                    fetch('a')
                self.assertEqual((state['source_id'], state['parent_id']), ('a', 'parent-a'))

    def test_duplicate_json_keys_nan_overflow_and_limits(self):
        for raw in (b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":Infinity}', b'{"a":1e999}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                ENTRY._decode_json(raw)
        with self.assertRaisesRegex(ValueError, 'bytes'):
            ENTRY._read_bytes(self.manifest, 1)
        with self.assertRaisesRegex(ValueError, 'metadata budget'):
            ENTRY.load_manifest(self.manifest, max_bytes=10000, max_records=1)
        _, report = self.load_manifest()
        with self.assertRaisesRegex(ValueError, 'bytes'):
            ENTRY.make_fetcher(self.manifest, report, max_bytes=1, state={})('a')
        with patch.object(ENTRY.os, 'open', side_effect=AssertionError('must reject before open')):
            with self.assertRaisesRegex(ValueError, 'regular'):
                ENTRY._read_bytes(self.directory, 10000)

    def test_symlink_record_is_rejected(self):
        link = self.directory / 'alias.json'
        try:
            link.symlink_to(self.directory / 'a.json')
        except (OSError, NotImplementedError):
            self.skipTest('platform does not permit unprivileged symlink creation')
        self.rows[0]['path'] = link.name
        self.write_manifest()
        _, report = self.load_manifest()
        with self.assertRaisesRegex(ValueError, 'symlink'):
            ENTRY.make_fetcher(self.manifest, report, max_bytes=10000, state={})('a')


class TargetTests(FilesFixture):
    def test_only_pure_target_is_accepted(self):
        target = dict(schema=ENTRY.TARGET_SCHEMA, source='declared-target', target_coordinates=[[0., 1., 2.]],
                      target_elements=[0], target_residues=[0], interface_mask=[True],
                      target_encoding=target_encoding(), coordinate_unit='angstrom', coordinate_frame='fixture')
        path = self.directory / 'target.json'
        vocab = target_encoding()

        def load(value):
            path.write_text(json.dumps(value), encoding='utf8')
            return ENTRY.load_target(path, max_bytes=10000, max_atoms=10, vocabularies=vocab)

        value, digest = load(target)
        self.assertEqual(value, target)
        self.assertEqual(len(digest), 64)
        for name in ('endpoint', 'tokens', 'coordinates', 'graph', 'retained_positions', 'initial_x'):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'forbidden'):
                load(dict(target, **{name: []}))
        for key, bad in (('target_elements', ['C']), ('target_elements', [True]),
                         ('target_residues', [1]), ('interface_mask', [False]),
                         ('target_coordinates', [[True, 0, 0]]), ('coordinate_unit', 'nm'),
                         ('coordinate_frame', ''),
                         ('target_encoding', dict(vocab, target_elements={'N': 0}))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                load(dict(target, **{key: bad}))

    def test_decode_invalid_preserves_raw_tokens_coordinates_and_events(self):
        from cyclopeptide.data.joint_catalog import InvalidJointEndpoint
        class Tensor:
            def __init__(self, values):
                self.values = values

            def detach(self):
                return self

            def cpu(self):
                return self

            def tolist(self):
                return self.values

            def __getitem__(self, indices):
                return Tensor([self.values[index] for index in indices])

        @dataclass
        class Sample:
            tokens: object
            x: object
            events: tuple
            steps: tuple
            model_calls: int

        sample = Sample(Tensor([0, 1, 0]), Tensor([[1., 2., 3.], [4., 5., 6.]]),
                        ({'time': .5, 'token_index': 1, 'token': 1},), (), 4)
        catalog = SimpleNamespace(decode_endpoint=Mock(side_effect=InvalidJointEndpoint('invalid PAD prefix')))
        kwargs = dict(target_hash='a' * 64, checkpoint_hash='b' * 64,
                      prior_seed=1, event_seed=2, noise_scale=5.)
        result = ENTRY._sample_report(sample, catalog, **kwargs)
        self.assertEqual(result['status'], 'invalid-endpoint')
        self.assertFalse(result['repaired'])
        self.assertEqual(result['raw']['tokens'], [0, 1, 0])
        self.assertEqual(result['raw']['x'], [[1., 2., 3.], [4., 5., 6.]])
        self.assertEqual(result['raw']['events'][0]['time'], .5)
        catalog.decode_endpoint.assert_called_once_with((0, 1, 0))
        catalog.decode_endpoint = Mock(return_value=SimpleNamespace(graph={'fixture': True},
                        slot_indices=(1,), residue_codes=('GLY',), closure=('HT', -1, -1)))
        result = ENTRY._sample_report(sample, catalog, **kwargs)
        self.assertEqual(result['status'], 'decoded-unvalidated')
        self.assertEqual(result['atom_coordinates'], [[4., 5., 6.]])
        self.assertEqual(result['slot_indices'], [1])
        self.assertEqual(result['independent_acceptance'], 'not-performed')
        catalog.decode_endpoint = Mock(side_effect=ValueError('catalog corruption is not endpoint invalidity'))
        with self.assertRaisesRegex(ValueError, 'catalog corruption'):
            ENTRY._sample_report(sample, catalog, **kwargs)


@dataclass
class FakeProbe:
    optimizer_steps: int = 0
    parameters_unchanged: bool = True
    finite_gradients: bool = True


class ExecutionTests(FilesFixture):
    def setUp(self):
        super().setUp()
        from test_joint_catalog import synthetic_library
        from cyclopeptide.data.joint_catalog import build_explicit_joint_catalog
        from cyclopeptide.flow.split_scoped_loading import fetch_authorized
        self.catalog = build_explicit_joint_catalog(synthetic_library(('ALA', 'GLY')),
            residue_codes=('ALA', 'GLY'), min_residues=2, max_residues=4)
        decoded = self.catalog.decode_endpoint((0, 1, 2, 2, 0))
        templates = {template.code: template for template in self.catalog.templates}
        points = []
        for atom, slot in zip(decoded.graph.atoms, decoded.slot_indices):
            ideal = next(ref.ideal for ref in templates[atom.unit_template].atoms if ref.name == atom.name)
            points.append([ideal[0] + 7 * (slot // len(self.catalog.layout.atom_keys)), ideal[1], ideal[2]])
        for row in self.rows[:2]:
            value = record(row['source_id'], row['parent_id'], row['split'])
            value.update(layout_fingerprint=self.catalog.layout.fingerprint(), tokens=[0, 1, 2, 2, 0],
                         slot_indices=list(decoded.slot_indices), coordinates=points)
            raw = json.dumps(value).encode()
            (self.directory / row['path']).write_bytes(raw)
            row['sha256'] = hashlib.sha256(raw).hexdigest()
        self.write_manifest()
        self.fetched = []

        def preflight(manifest, *, fetcher, **kwargs):
            loaded = fetch_authorized(manifest, authorized_splits=('train', 'val'), fetcher=fetcher)
            self.fetched.extend(row.metadata.source_id for row in loaded)
            return FakeProbe()

        trainer = ModuleType('cyclopeptide.flow.torch_joint_training')
        trainer.JointTrainingOptions = lambda **kwargs: SimpleNamespace(**kwargs)
        trainer.preflight_joint_flow = Mock(side_effect=preflight)
        trainer.train_joint_flow = Mock(side_effect=RuntimeError('synthetic training interruption'))
        self.trainer = trainer
        self.fake_torch = SimpleNamespace(get_num_threads=lambda: 7, set_num_threads=Mock())
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        for value in (patch.dict(sys.modules, {'torch': self.fake_torch,
                         'cyclopeptide.flow.torch_joint_training': trainer}),
                      patch.object(ENTRY, '_load_catalog', return_value=self.catalog),
                      patch.object(ENTRY, '_target_encoding', return_value=target_encoding()),
                      patch.object(ENTRY, '_new_model', return_value=object()),
                      patch.object(ENTRY, '_source_hashes', return_value={'fixture.py': '0' * 64}),
                      contextlib.redirect_stdout(io.StringIO())):
            self.stack.enter_context(value)

    def test_default_preflight_outputs_only_success_metadata_and_zero_steps(self):
        self.assertEqual(ENTRY.main(self.argv()), 0)
        self.assertEqual(self.fetched, ['a', 'b'])
        self.trainer.train_joint_flow.assert_not_called()
        self.assertEqual({path.name for path in self.out.iterdir()}, {'config.json', 'manifest.json', 'preflight.json'})
        report = json.loads((self.out / 'preflight.json').read_text())
        self.assertEqual(report['optimizer_steps'], 0)
        self.assertFalse(report['training_started'])
        self.assertTrue(report['parameters_unchanged'])
        self.assertEqual(self.fake_torch.set_num_threads.call_args.args, (7,))

    def test_bad_record_stops_first_and_writes_no_success_metadata(self):
        self.rows[0]['sha256'] = '0' * 64
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            ENTRY.main(self.argv())
        self.trainer.train_joint_flow.assert_not_called()
        self.assertEqual({path.name for path in self.out.iterdir()}, {'failure.json'})
        failure = json.loads((self.out / 'failure.json').read_text())
        self.assertEqual((failure['stage'], failure['source_id'], failure['parent_id']),
                         ('preflight', 'a', 'parent-a'))

    def test_partial_training_error_never_claims_zero_updates(self):
        with self.assertRaisesRegex(RuntimeError, 'interruption'):
            ENTRY.main(self.argv('--train'))
        self.trainer.train_joint_flow.assert_called_once()
        failure = json.loads((self.out / 'failure.json').read_text())
        self.assertEqual(failure['stage'], 'training')
        self.assertTrue(failure['training_started'])
        self.assertIsNone(failure['optimizer_steps'])

    def test_record_provenance_and_real_catalog_geometry_cannot_be_bypassed(self):
        for mutation in ('unit', 'frame', 'split', 'encoding', 'mirror'):
            with self.subTest(mutation=mutation):
                value = json.loads((self.directory / 'a.json').read_text())
                if mutation == 'unit':
                    value['provenance']['coordinate_unit'] = 'nm'
                elif mutation == 'frame':
                    value['provenance']['coordinate_frame'] = ''
                elif mutation == 'split':
                    value['provenance']['source_split'] = 'val'
                elif mutation == 'encoding':
                    value['provenance']['target_encoding'] = {'target_elements': {'C': True}}
                else:
                    value['coordinates'] = [[-x, y, z] for x, y, z in value['coordinates']]
                original = (self.directory / 'a.json').read_bytes()
                raw = json.dumps(value).encode()
                (self.directory / 'a.json').write_bytes(raw)
                self.rows[0]['sha256'] = hashlib.sha256(raw).hexdigest()
                self.write_manifest()
                _, report = self.load_manifest()
                fetch = ENTRY.make_fetcher(self.manifest, report, max_bytes=10000, state={}, catalog=self.catalog)
                with self.assertRaises(ValueError):
                    fetch('a')
                (self.directory / 'a.json').write_bytes(original)


class ArtifactTests(FilesFixture):
    def setup_artifact(self):
        from cyclopeptide.flow.joint_schema import JointLayout
        layout = JointLayout(2, 2, ('GLY',), (('GLY', 'N'), ('GLY', 'C')), 'b' * 64)
        catalog = SimpleNamespace(layout=layout, current_chemistry=lambda tokens: None)
        encoding = target_encoding()
        args = dict(hidden=2, num_target_elements=1, num_target_residues=1,
                    coordinate_scale=10., length_eps=1e-6, area_eps=1e-6, volume_eps=1e-4)
        metadata = ENTRY._metadata(catalog, args, encoding, {'fixture.py': '0' * 64},
                                   {'best_epoch': 0, 'optimizer_steps': 0})
        return catalog, encoding, args, metadata

    def test_controlled_loader_uses_weights_only_and_strict_bindings(self):
        catalog, encoding, args, metadata = self.setup_artifact()
        path = self.directory / 'best.pt'
        path.write_bytes(b'fake serialized bytes')
        payload = dict(schema=ENTRY.WEIGHTS_SCHEMA, artifact_kind='state-only-inference',
                       metadata=metadata, state_dict={'_extra_state': 'mock'})
        fake = SimpleNamespace(load=Mock(return_value=payload))
        model = Mock()
        with patch.object(ENTRY, '_new_model', return_value=model):
            got, meta, _ = ENTRY.load_checkpoint(path, torch=fake, catalog=catalog,
                        encoding=encoding, max_bytes=1000, seed=3)
        self.assertIs(got, model)
        self.assertEqual(fake.load.call_args.kwargs, dict(map_location='cpu', weights_only=True))
        model.load_state_dict.assert_called_once_with(payload['state_dict'], strict=True)
        metadata['layout_fingerprint'] = 'c' * 64
        with self.assertRaisesRegex(ValueError, 'does not match'):
            ENTRY.load_checkpoint(path, torch=fake, catalog=catalog, encoding=encoding, max_bytes=1000, seed=3)

    def test_checkpoint_binding_rejects_bool_integer_aliases_and_unknown_fields(self):
        catalog, encoding, args, metadata = self.setup_artifact()
        metadata['layout']['min_residues'] = True
        with self.assertRaises(ValueError):
            ENTRY._validate_metadata(metadata, catalog, encoding)
        catalog, encoding, args, metadata = self.setup_artifact()
        metadata['target_encoding'] = dict(encoding, target_elements={'C': False})
        with self.assertRaises(ValueError):
            ENTRY._validate_metadata(metadata, catalog, encoding)
        metadata['target_encoding'] = encoding
        metadata['optimizer'] = {}
        with self.assertRaisesRegex(ValueError, 'unknown'):
            ENTRY._validate_metadata(metadata, catalog, encoding)

    @unittest.skipIf(torch is None, 'PyTorch unavailable: controlled real state-only roundtrip is deferred')
    def test_real_state_only_roundtrip_and_private_initialization(self):
        catalog, encoding, args, metadata = self.setup_artifact()
        rng_before = torch.random.get_rng_state().clone()
        model = ENTRY._new_model(torch, catalog, args, 11, encoding)
        self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))
        path = self.directory / 'best.pt'
        digest = ENTRY.export_checkpoint(path, torch=torch, model=model, metadata=metadata)
        restored, meta, loaded_digest = ENTRY.load_checkpoint(path, torch=torch, catalog=catalog,
                    encoding=encoding, max_bytes=1000000, seed=12)
        self.assertEqual((meta, loaded_digest), (metadata, digest))
        for name, tensor in model.state_dict().items():
            if isinstance(tensor, torch.Tensor):
                self.assertTrue(torch.equal(tensor, restored.state_dict()[name]), name)
        self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))
        with self.assertRaises(FileExistsError):
            ENTRY.export_checkpoint(path, torch=torch, model=model, metadata=metadata)
        altered = model.state_dict()
        altered['_extra_state']['target_encoding']['target_elements'] = {'N': 0}
        altered_path = self.directory / 'wrong-encoding.pt'
        torch.save(dict(schema=ENTRY.WEIGHTS_SCHEMA, artifact_kind='state-only-inference',
                        metadata=metadata, state_dict=altered), altered_path)
        with self.assertRaises(ValueError):
            ENTRY.load_checkpoint(altered_path, torch=torch, catalog=catalog,
                                  encoding=encoding, max_bytes=1000000, seed=12)

    @unittest.skipIf(torch is None, 'PyTorch unavailable: tensor-backed sample CLI mock is deferred')
    def test_sample_runner_passes_only_target_and_private_all_slot_prior(self):
        from cyclopeptide.data.joint_catalog import InvalidJointEndpoint
        catalog, encoding, model_args, metadata = self.setup_artifact()
        catalog.decode_endpoint = Mock(side_effect=InvalidJointEndpoint('synthetic invalid endpoint'))
        target = self.directory / 'target.json'
        target.write_text(json.dumps(dict(schema=ENTRY.TARGET_SCHEMA,
            target_coordinates=[[2., 4., 6.], [99., 99., 99.]], target_elements=[0, 0],
            target_residues=[0, 0], interface_mask=[True, False], target_encoding=encoding,
            coordinate_unit='angstrom', coordinate_frame='fixture')), encoding='utf8')

        @dataclass
        class Sample:
            tokens: object
            x: object
            events: tuple
            steps: tuple
            model_calls: int

        calls = []

        def sampler(model, context, **kwargs):
            self.assertEqual(set(context), ENTRY.TARGET_FIELDS | {'mode'})
            self.assertEqual(context['mode'], 'glob')
            self.assertEqual(set(kwargs), {'initial_x', 'seed', 'max_step', 'max_model_calls'})
            self.assertEqual(tuple(kwargs['initial_x'].shape), (catalog.layout.num_atom_slots, 3))
            private_seed = int(hashlib.sha256(b'joint-prior-v1:20261224').hexdigest()[:15], 16)
            expected = torch.tensor([2., 4., 6.]) + 5 * torch.randn(
                (catalog.layout.num_atom_slots, 3), generator=torch.Generator().manual_seed(private_seed))
            self.assertTrue(torch.equal(expected, kwargs['initial_x']))
            calls.append(kwargs)
            return Sample(torch.tensor([0, 0, 0]), kwargs['initial_x'], (), (), 3)

        module = ModuleType('cyclopeptide.flow.joint_dynamics')
        module.sample_joint_flow = sampler
        model = Mock()
        model.to.return_value = model
        model.eval.return_value = model
        argv = ['sample', '--target', str(target), '--checkpoint', str(self.directory / 'best.pt'),
                '--trust-local-checkpoint', '--trust-local-inputs', '--ccd-library', 'unused',
                '--min-residues', '2', '--max-residues', '2', '--noise-scale', '5',
                '--output-dir', str(self.out)]
        before = torch.random.get_rng_state().clone()
        with patch.dict(sys.modules, {'cyclopeptide.flow.joint_dynamics': module}), \
             patch.object(ENTRY, '_load_catalog', return_value=catalog), \
             patch.object(ENTRY, '_target_encoding', return_value=encoding), \
             patch.object(ENTRY, '_source_hashes', return_value={}), \
             patch.object(ENTRY, 'load_checkpoint', return_value=(model, metadata, 'b' * 64)), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ENTRY.main(argv), 0)
        self.assertEqual(len(calls), 1)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        report = json.loads((self.out / 'sample.json').read_text())
        self.assertEqual(report['status'], 'invalid-endpoint')
        self.assertEqual(len(report['raw']['x']), catalog.layout.num_atom_slots)
        self.assertFalse((self.out / 'history.json').exists())


if __name__ == '__main__':
    unittest.main()
