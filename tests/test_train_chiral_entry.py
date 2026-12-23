"""CLI engineering acceptance with synthetic chemistry, not corpus admission."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
SPEC = importlib.util.spec_from_file_location('train_chiral_entry', ROOT / 'scripts/train_chiral.py')
ENTRY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ENTRY)
try:
    import torch
except ImportError:
    torch = None


class EntryOptionsTests(unittest.TestCase):
    def args(self, *extra):
        return ENTRY.parser().parse_args(['--dataset', 'pepbench', '--output-dir', 'unused-new-output', *extra])

    def test_defaults_require_explicit_training_and_chemistry(self):
        args = self.args()
        self.assertFalse(args.train)
        self.assertFalse(args.accept_polymer_backbone)
        self.assertFalse(args.allow_terminal_oxt_absence)
        self.assertFalse(args.allow_asp_lys_lactam)
        self.assertEqual((args.max_train, args.max_val, args.epochs, args.hidden), (4, 2, 3, 16))
        self.assertEqual((args.device, args.threads, args.lr, args.batch_size), ('cpu', 1, 1e-6, 2))
        self.assertEqual((args.alpha, args.noise_scale, args.retained_fraction), (.5, 5., .5))
        self.assertIsNone(args.integrity_cache)

    def test_finite_bounded_parameters_and_explicit_roles(self):
        for flag, value in (('--max-train', '0'), ('--max-val', '-1'), ('--epochs', '1001'),
                            ('--hidden', '257'), ('--batch-size', '0'), ('--threads', '0'),
                            ('--lr', 'nan'), ('--lr', '0'), ('--noise-scale', 'inf'),
                            ('--max-grad-norm', '-1'), ('--alpha', '1.1'),
                            ('--retained-fraction', '1'), ('--retained-fraction', 'nan'),
                            ('--t-global', '-.01'), ('--t-repair', 'inf'), ('--seed', str(2**63)),
                            ('--device', 'auto'), ('--device', 'cuda:-1'),
                            ('--max-staged-bytes', '0'), ('--max-ligand-atoms', '0')):
            with self.subTest(flag=flag, value=value), self.assertRaises(ValueError):
                ENTRY.validate_options(self.args(flag, value))
        for extra in (('--all',), ('--dataset', 'cpcore'), ('--receptor-chain', 'AA'),
                      ('--receptor-chain', 'R', '--peptide-chain', 'R')):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                ENTRY.validate_options(self.args(*extra))
        ENTRY.validate_options(self.args('--dataset', 'cpcore', '--receptor-chain', 'R', '--peptide-chain', 'L'))

    def test_help_works_without_site_packages(self):
        result = subprocess.run([sys.executable, '-S', str(ROOT / 'scripts/train_chiral.py'), '--help'],
                                text=True, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--train', result.stdout)

    def test_output_not_created_for_invalid_options_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'run'
            args = ['--dataset', 'pepbench', '--output-dir', str(out)]
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(ENTRY.entrypoint(args + ['--lr', 'nan']), 2)
            self.assertFalse(out.exists())
            out.mkdir()
            marker = out / 'keep.txt'
            marker.write_text('unchanged', encoding='utf8')
            with self.assertRaises(FileExistsError):
                ENTRY.main(args)
            self.assertEqual(marker.read_text(encoding='utf8'), 'unchanged')
            self.assertEqual(list(out.iterdir()), [marker])

    def test_parent_parsing_is_strict_and_cross_dataset_namespace_not_prefixed(self):
        self.assertEqual(ENTRY.parent_id('pepbench', 'A_B_pdb4WJV'), 'pdb:4wjv')
        self.assertEqual(ENTRY.parent_id('cpcore', 'AF-A0A256CPX8-F1_0_289'), 'uniprot:A0A256CPX8')
        for dataset, sid in (('pepbench', 'pdb4wjv_extra'), ('pepbench', 'A_B_pdb12345'),
                             ('cpcore', 'AF-lower-F1_123'), ('cpcore', 'not-an-accession')):
            with self.subTest(sid=sid), self.assertRaisesRegex(ValueError, 'unknown parent'):
                ENTRY.parent_id(dataset, sid)

    def test_parent_map_rejects_duplicate_keys_and_non_strings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'parents.json'
            for text in ('{"x":"p","x":"q"}', '{"x":null}', '[]', '{"x":" "}'):
                path.write_text(text, encoding='utf8')
                with self.subTest(text=text), self.assertRaises(ValueError):
                    ENTRY.read_parent_map(path)

    def test_incomplete_or_unsupported_dataset_not_exposed(self):
        for dataset in ('cpsea', 'protfrag'):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.args('--dataset', dataset)


@unittest.skipIf(torch is None, 'PyTorch is not installed')
class EntryExecutionTests(unittest.TestCase):
    def setUp(self):
        from cyclopeptide.chemistry.coordinates import AtomCoordinate, bind_atom_coordinates
        from cyclopeptide.chemistry.expansion import Atom, AtomGraph, Bond
        from cyclopeptide.data import chemical_bridge, chiral_loading, loading
        from cyclopeptide.data.records import IndexEntry
        from cyclopeptide.flow import torch_chiral_training as training
        from cyclopeptide.flow.stereo_condition import StereoCenterDeclaration, StereoCondition
        from cyclopeptide.flow.torch_chiral_adapter import DIRECTION_SEMANTICS
        from cyclopeptide.flow.typed_target import TypedTarget
        self.bridge, self.loading, self.chiral, self.training = chemical_bridge, loading, chiral_loading, training
        graph = AtomGraph(tuple(Atom(i, 'peptide:1', name, element, 0, '', '', 'ALA')
            for i, (name, element) in enumerate((('CA', 'C'), ('N', 'N'), ('C', 'C'), ('CB', 'C')))),
            tuple(Bond(0, i, 1., 'fixture', 'template') for i in (1, 2, 3)))
        points = ((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
        endpoint = bind_atom_coordinates(graph, tuple(AtomCoordinate(a, x) for a, x in zip(graph.atoms, points)))
        stereo = StereoCondition(4, 'synthetic graph', 'bound atom order', (StereoCenterDeclaration(
            0, (1, 2, 3), 1, DIRECTION_SEMANTICS, 'synthetic reference', 'verified', 'fixture only'),))
        target = TypedTarget(coordinates=((3., 2., 1.), (5., 2., 3.)), coordinate_unit='angstrom',
            coordinate_frame='fixture-frame', elements=('C', 'O'), residue_types=('ALA', 'ARG'),
            interface_mask=(True, True), interface_source='user-declared', atom_ids=None,
            residue_ids=None, main_side_chain=None, bonds=None, formal_charges=None,
            aromatic=None, hydrogen_bond_donor=None, hydrogen_bond_acceptor=None)
        self.chemical = chemical_bridge.ChemicalComplex(graph, endpoint, stereo, target,
            {'source': 'synthetic-only'}, 'angstrom', 'fixture-frame')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name) / 'run'
        self.ids = {'train': ['A_K_pdb4wjv', 'D_J_pdb4wjv', 'A_B_pdb5yay', 'B_D_pdb5ybv'],
                    'val': ['A_Q_pdb4f27', 'A_B_pdb3at0']}
        self.datasets = {}
        self.records = {}
        for split, ids in self.ids.items():
            entries = tuple(IndexEntry(sid, 'R', 'L', None) for sid in ids)
            self.datasets[split] = SimpleNamespace(entries=entries, archive=object(), source='pepbench',
                split=split, index_path=f'fixture/{split}.txt', index_sha256='0' * 64,
                provenance={'source': 'synthetic-only', 'split': split})
            for sid in ids:
                self.records[sid] = SimpleNamespace(sample_id=sid, source='pepbench', split=split,
                    peptide=SimpleNamespace(atoms=(None,) * 4), receptor=SimpleNamespace(atoms=(None,) * 2),
                    archive_member=f'fixture/{sid}.pdb', pdb_sha256='a' * 64, source_md5='b' * 32, model=1)
        self.fetched, self.exhausted = [], []
        self.after_yield_error = False
        owner = self

        class Subset:
            def __init__(self, archive, entries, **options):
                self.entries, self.split = tuple(entries), options['split']

            def __iter__(self):
                # Deliberately opposite author-index order to catch positional fetchers.
                for entry in reversed(self.entries):
                    owner.fetched.append(entry.sample_id)
                    yield owner.records[entry.sample_id]
                if owner.after_yield_error:
                    raise ValueError('archive exhaustion integrity failure')
                owner.exhausted.append(self.split)

        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(loading, 'build_dataset', side_effect=lambda root, name, split, **kw: self.datasets[split]))
        self.stack.enter_context(patch.object(loading, 'StructureIterableDataset', Subset))
        self.stack.enter_context(patch.object(chemical_bridge, 'load_reference_library', return_value=SimpleNamespace(manifest_sha256='c' * 64)))
        self.build = self.stack.enter_context(patch.object(chemical_bridge, 'build_chemical_complex', return_value=self.chemical))
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def argv(self, *extra):
        return ['--dataset', 'pepbench', '--output-dir', str(self.out), '--hidden', '8', *extra]

    def report(self, name):
        return json.loads((self.out / name).read_text(encoding='utf8'))

    def test_default_preflight_has_no_trainer_or_optimizer_and_no_parameter_changes(self):
        models = []
        original = self.chiral.bind_chemical_model
        def bind(model):
            result = original(model)
            models.append((model, [p.detach().clone() for p in model.parameters()]))
            return result
        rng, threads = torch.random.get_rng_state().clone(), torch.get_num_threads()
        with patch.object(self.training, 'train_torch_chiral_velocity') as trainer, \
             patch.object(torch.optim, 'SGD', side_effect=AssertionError('optimizer forbidden')), \
             patch.object(self.chiral, 'bind_chemical_model', side_effect=bind):
            self.assertEqual(ENTRY.main(self.argv()), 0)
        trainer.assert_not_called()
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual(threads, torch.get_num_threads())
        for model, initial in models:
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(initial, model.parameters())))
            self.assertTrue(all(p.grad is None for p in model.parameters()))
        report = self.report('preflight.json')
        self.assertTrue(report['model_parameters_unchanged'])
        self.assertEqual(report['optimizer_steps'], 0)
        self.assertFalse(report['training_started'])
        self.assertEqual(len(report['samples']), 6)
        self.assertEqual(self.exhausted, ['train', 'val'])
        self.assertFalse((self.out / 'best.pt').exists())
        self.assertFalse((self.out / 'history.json').exists())

    def test_fixed_index_prefix_not_archive_order_and_exhaustion_check(self):
        self.assertEqual(ENTRY.main(self.argv('--max-train', '2', '--max-val', '1')), 0)
        self.assertEqual(self.fetched, [self.ids['train'][1], self.ids['train'][0], self.ids['val'][0]])
        rows = self.report('manifest.json')['selected']
        self.assertEqual([r['sample_id'] for r in rows], self.ids['train'][:2] + self.ids['val'][:1])
        self.assertEqual(self.exhausted, ['train', 'val'])

    def test_late_archive_error_is_not_ignored_after_selected_samples(self):
        self.after_yield_error = True
        with self.assertRaisesRegex(ValueError, 'exhaustion integrity'):
            ENTRY.main(self.argv('--max-train', '1', '--max-val', '1'))
        self.assertEqual(self.report('failure.json')['completed_samples'], 1)
        self.assertFalse((self.out / 'preflight.json').exists())

    def test_first_chemical_error_records_source_and_never_skips(self):
        self.build.side_effect = ValueError('unsupported synthetic chemistry')
        with self.assertRaisesRegex(ValueError, 'unsupported synthetic'):
            ENTRY.main(self.argv())
        failure = self.report('failure.json')
        self.assertEqual(failure['source_id'], f"pepbench:{self.ids['train'][-1]}")
        self.assertFalse(failure['training_started'])
        self.assertEqual(failure['completed_samples'], 0)
        self.assertEqual(self.build.call_count, 1)
        self.assertEqual(len(self.fetched), 1)
        self.assertFalse((self.out / 'best.pt').exists())

    def test_staging_budget_fails_before_forward_or_optimizer(self):
        with patch.object(ENTRY, '_probe') as probe, self.assertRaisesRegex(ValueError, 'staging budget'):
            ENTRY.main(self.argv('--max-staged-bytes', '1', '--train'))
        probe.assert_not_called()
        self.assertFalse(self.report('failure.json')['training_started'])

    def add_overlap(self):
        from cyclopeptide.data.records import IndexEntry
        entry = IndexEntry('X_Y_pdb4wjv', 'R', 'L', None)
        self.datasets['val'].entries += (entry,)
        self.records[entry.sample_id] = SimpleNamespace(**{**vars(self.records[self.ids['val'][0]]),
                                                          'sample_id': entry.sample_id})

    def test_full_parent_overlap_reported_but_disjoint_pilot_preflight_allowed(self):
        self.add_overlap()
        self.assertEqual(ENTRY.main(self.argv()), 0)
        report = self.report('manifest.json')
        self.assertEqual(report['full_parent_audit']['parent_overlap_count'], 1)
        self.assertEqual(report['selected_parent_audit']['parent_overlap_count'], 0)

    def test_selected_overlap_blocks_before_archive_or_reference_fetch(self):
        self.add_overlap()
        with self.assertRaisesRegex(ValueError, 'parent identity overlaps'):
            ENTRY.main(self.argv('--max-val', '3'))
        self.assertEqual(self.fetched, [])
        self.assertEqual(self.report('manifest.json')['selected_parent_audit']['parent_overlap_count'], 1)

    def test_all_preflight_reports_overlap_but_all_train_refuses(self):
        self.add_overlap()
        args = ('--all', '--max-staged-bytes', str(2**20))
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ENTRY.main(self.argv(*args)), 0)
        self.out = Path(self.temp.name) / 'train-attempt'
        self.fetched.clear()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaisesRegex(ValueError, 'parent identity overlaps'):
            ENTRY.main(self.argv(*args, '--train'))
        self.assertEqual(self.fetched, [])
        self.assertFalse(self.report('failure.json')['training_started'])

    def test_explicit_parent_map_missing_unknown_and_duplicate_sources_rejected(self):
        args = ENTRY.parser().parse_args(self.argv())
        mapping = {f'pepbench:{sid}': ENTRY.parent_id('pepbench', sid) for ids in self.ids.values() for sid in ids}
        incomplete = dict(mapping)
        incomplete.pop(next(iter(incomplete)))
        for parents in (incomplete, {**mapping, 'pepbench:unknown': 'pdb:xxxx'}):
            with self.assertRaises(ValueError):
                ENTRY.select_scope(self.datasets, args, parents)
        manifest, _, _ = ENTRY.select_scope(self.datasets, args, mapping)
        self.assertEqual(len(manifest), 6)
        self.datasets['val'].entries = self.datasets['train'].entries[:2]
        with self.assertRaisesRegex(ValueError, 'duplicate source'):
            ENTRY.select_scope(self.datasets, args)

    def test_unavailable_cuda_never_falls_back(self):
        with patch.object(torch.cuda, 'is_available', return_value=False), self.assertRaisesRegex(ValueError, 'no CPU fallback'):
            ENTRY.main(self.argv('--device', 'cuda'))
        self.assertEqual(self.fetched, [])

    def test_one_epoch_real_cpu_optimizer_changes_weights_and_exports_roundtrip(self):
        updates = []
        real_step = torch.optim.SGD.step
        def step(optimizer, *args, **kwargs):
            parameters = [p for group in optimizer.param_groups for p in group['params']]
            before = [p.detach().clone() for p in parameters]
            result = real_step(optimizer, *args, **kwargs)
            updates.append(any(not torch.equal(a, b) for a, b in zip(before, parameters)))
            return result
        with patch.object(torch.optim.SGD, 'step', step):
            self.assertEqual(ENTRY.main(self.argv('--train', '--epochs', '1', '--max-train', '2',
                                                 '--max-val', '1', '--batch-size', '1', '--lr', '0.0001')), 0)
        self.assertEqual(updates, [True, True])
        history = self.report('history.json')
        self.assertTrue(history['training_started'])
        self.assertEqual(history['optimizer_steps'], 2)
        self.assertEqual(len(history['train']), 2)
        self.assertIn(history['best_epoch'], (0, 1))
        self.assertFalse(history['test_evaluated'])
        # Only this test-created local file is loaded; no arbitrary checkpoint CLI.
        payload = torch.load(self.out / 'best.pt', map_location='cpu', weights_only=True)
        from cyclopeptide.flow.torch_chiral_velocity import TorchChiralAtomVelocity
        with torch.random.fork_rng(devices=[]):
            restored = TorchChiralAtomVelocity(**payload['model_args'])
        restored.load_state_dict(payload['state_dict'], strict=True)
        self.assertEqual(restored.get_extra_state(), payload['extra_state'])
        self.assertEqual(payload['extra_state']['bond_categories'], self.chiral.fixed_bond_categories())
        self.assertFalse(payload['optimizer_state_present'])
        self.assertEqual(payload['artifact_kind'], 'trusted-local-inference-only')
        self.assertTrue(all(p.device.type == 'cpu' and torch.isfinite(p).all() for p in restored.parameters()))
        self.assertEqual(payload['selected_manifest_sha256'], self.report('manifest.json')['selected_manifest_sha256'])

    def test_optimizer_exception_does_not_claim_zero_steps_or_completion(self):
        with patch.object(self.training, 'train_torch_chiral_velocity', side_effect=RuntimeError('interrupted optimizer')):
            with self.assertRaisesRegex(RuntimeError, 'interrupted optimizer'):
                ENTRY.main(self.argv('--train', '--max-train', '1', '--max-val', '1'))
        failure = self.report('failure.json')
        self.assertTrue(failure['training_started'])
        self.assertIsNone(failure['optimizer_steps'])
        self.assertFalse((self.out / 'best.pt').exists())


if __name__ == '__main__':
    unittest.main()
