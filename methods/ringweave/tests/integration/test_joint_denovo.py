"""Bounded synthetic contracts. Optional real sampler test performs ZERO training."""
from copy import deepcopy
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from unit.test_joint_endpoint import catalog_fixture, policy_fixture, sample_fixture
from ringweave.scoring.joint_denovo import (
    validate_manifest, validate_target_context, recipe_identity, plan_attempts,
    summarize_attempts, training_reference_keys,
)

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('evaluate_joint_test', ROOT/'scripts/evaluate_joint.py')
CLI = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CLI)


def write_json(path, value):
    raw = json.dumps(value, allow_nan=False).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


class Fixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        (self.directory/'ccd').mkdir()
        self.catalog = catalog_fixture()
        self.encoding = CLI.ENTRY._target_encoding()
        self.target = dict(schema='joint-target-v1', target_coordinates=[[100.,100.,100.]],
            target_elements=[self.encoding['target_elements']['C']],
            target_residues=[self.encoding['target_residues']['GLY']], interface_mask=[True],
            target_encoding=self.encoding, coordinate_unit='angstrom', coordinate_frame='synthetic-target-frame')
        self.target_hash = write_json(self.directory/'target.json', self.target)
        self.context = dict(schema='joint-denovo-target-context-v1', target_sha256=self.target_hash,
            coordinate_unit='angstrom', coordinate_frame='synthetic-target-frame',
            atoms=[dict(row_id='receptor/0', element='C', coordinates=[100.,100.,100.])],
            model_to_full_rows=[0], scope=dict(kind='SYNTHETIC TEST ONLY'))
        self.context_hash = write_json(self.directory/'context.json', self.context)
        self.manifest = dict(schema='joint-denovo-target-manifest-v1', interface_policy='all-receptor-heavy-atoms',
            targets=[dict(target_id='target-a', parent_id='parent-a', split='test',
                          target=dict(path='target.json', sha256=self.target_hash),
                          diagnostics=dict(path='context.json', sha256=self.context_hash))])
        self.manifest_path = self.directory/'manifest.json'
        write_json(self.manifest_path, self.manifest)
        self.policy = policy_fixture(self.catalog)
        write_json(self.directory/'policy.json', self.policy)
        self.checkpoint = self.directory/'best.pt'
        self.checkpoint.write_bytes(b'synthetic mock checkpoint bytes')

    def argv(self, *extra):
        return ['--manifest',str(self.manifest_path), '--policy',str(self.directory/'policy.json'),
                '--ccd-library',str(self.directory/'ccd'), '--min-residues','2', '--max-residues','4',
                '--seeds','7','9', '--noise-scale','1', '--max-step','.5', '--max-model-calls','100',
                '--output-dir',str(self.directory/'out'), '--trust-local-inputs', *extra]

    def prepare(self, *extra):
        args = CLI.parser().parse_args(self.argv(*extra))
        CLI.validate_options(args)
        with patch.object(CLI.ENTRY, '_load_catalog', return_value=self.catalog), \
             patch.object(CLI.ENTRY, '_source_hashes', return_value={'fixture':'0'*64}), \
             patch.object(CLI.ENTRY, 'load_checkpoint', return_value=(object(), {'training': {}},
                 hashlib.sha256(self.checkpoint.read_bytes()).hexdigest())):
            prepared = CLI.prepare(args)
        return args, prepared


class AdmissionTests(Fixture):
    def test_help_without_optional_dependencies(self):
        result = subprocess.run([sys.executable,'-B','-S',str(ROOT/'scripts/evaluate_joint.py'),'--help'],
                                capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('preflight,run',result.stdout)

    def test_default_preflight_has_zero_sampler_calls_and_missing_checkpoint(self):
        args, prepared = self.prepare()
        self.assertFalse(prepared['config']['sampling_ready'])
        self.assertEqual(args.mode, 'preflight')
        args.output_dir.mkdir()
        with patch.object(CLI, '_run_subprocess', side_effect=AssertionError('must not sample')):
            summary = CLI.execute(args, prepared)
        self.assertEqual(summary['counts']['planned'], 2)
        self.assertEqual(summary['counts']['started'], 0)
        self.assertIsNone(summary['rates']['qualified_per_started']['value'])
        self.assertFalse((args.output_dir/'attempts').exists())

    def test_no_checkpoint_run_is_rejected_before_output(self):
        args = CLI.parser().parse_args(self.argv('run'))
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            CLI.validate_options(args)
        self.assertFalse(args.output_dir.exists())

    def test_manifest_strict_fields_traversal_duplicates_and_split(self):
        for mutation in ('unknown','duplicate','split','traversal','hash'):
            with self.subTest(mutation=mutation):
                manifest = deepcopy(self.manifest)
                if mutation == 'unknown': manifest['extra'] = True
                elif mutation == 'duplicate': manifest['targets'] *= 2
                elif mutation == 'split': manifest['targets'][0]['split'] = 'train'
                elif mutation == 'traversal': manifest['targets'][0]['target']['path'] = '../target.json'
                elif mutation == 'hash': manifest['targets'][0]['target']['sha256'] = '0'*64
                write_json(self.manifest_path, manifest)
                with self.assertRaises(ValueError): self.prepare()
        write_json(self.manifest_path, self.manifest)

    def test_manifest_rejects_symlink(self):
        link = self.directory / 'link.json'
        try:
            link.symlink_to(self.directory / 'target.json')
        except OSError as exc:
            if getattr(exc, 'winerror', None) != 1314:
                raise
            self.skipTest('Windows did not grant symlink creation privilege')
        manifest = deepcopy(self.manifest)
        manifest['targets'][0]['target']['path'] = link.name
        write_json(self.manifest_path, manifest)
        with self.assertRaises(ValueError):
            self.prepare()

    def test_context_binding_rejects_row_alias_unit_frame_and_mask(self):
        for mutation in ('frame','unit','hash','coords','element','id','mapping','mask','scope'):
            context, target = deepcopy(self.context), deepcopy(self.target)
            if mutation == 'frame': context['coordinate_frame'] = 'wrong'
            elif mutation == 'unit': context['coordinate_unit'] = 'nm'
            elif mutation == 'hash': context['target_sha256'] = '0'*64
            elif mutation == 'coords': context['atoms'][0]['coordinates'] = [0,0,0]
            elif mutation == 'element': context['atoms'][0]['element'] = 'N'
            elif mutation == 'id': context['atoms'][0]['row_id'] = ''
            elif mutation == 'mapping': context['model_to_full_rows'] = [True]
            elif mutation == 'mask': target['interface_mask'] = [False]
            else: context['scope'] = {'bad':float('nan')}
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_target_context(context, target, self.target_hash)

    def test_context_bijection_can_reorder_full_rows_without_reordering_model(self):
        target = deepcopy(self.target)
        target['target_coordinates'] += [[1.,2.,3.]]
        target['target_elements'] += [self.encoding['target_elements']['N']]
        target['target_residues'] *= 2
        target['interface_mask'] *= 2
        context = deepcopy(self.context)
        context['atoms'] = [dict(row_id='new', element='N',coordinates=[1.,2.,3.]),context['atoms'][0]]
        context['model_to_full_rows'] = [1,0]
        validate_target_context(context,target,self.target_hash)
        context['model_to_full_rows'] = [0,0]
        with self.assertRaises(ValueError): validate_target_context(context,target,self.target_hash)

    def test_training_reference_reads_only_verified_train_bytes(self):
        from types import SimpleNamespace
        sample = sample_fixture(self.catalog)
        record = dict(schema='joint-training-record-v1', source_id='train-a',parent_id='train-parent',
            layout_fingerprint=self.catalog.layout.fingerprint(),tokens=sample['raw']['tokens'],
            slot_indices=sample['slot_indices'],coordinates=sample['atom_coordinates'],
            target_coordinates=self.target['target_coordinates'],target_elements=self.target['target_elements'],
            target_residues=self.target['target_residues'],interface_mask=[True],
            provenance=dict(coordinate_unit='angstrom',coordinate_frame='synthetic-target-frame',
                            source_split='train',target_encoding=self.encoding))
        record_hash=write_json(self.directory/'train-record.json',record)
        manifest=[dict(source_id='train-a',parent_id='train-parent',split='train',path='train-record.json',sha256=record_hash),
                  dict(source_id='test-never',parent_id='test-parent',split='test',path='MISSING-TEST.json',sha256='f'*64)]
        row=dict(source_id='train-a',parent_id='train-parent',split='train',record_sha256=record_hash,
                 residue_codes=sample['residue_codes'],closure=sample['closure'])
        reference=dict(manifest_records=manifest,records=[row])
        path=self.directory/'reference.json';write_json(path,reference)
        args=SimpleNamespace(training_reference=path,max_record_bytes=100000)
        key=recipe_identity(row['residue_codes'],row['closure'],catalog_sha256=self.catalog.layout.catalog_sha256)['key']
        keys,status=CLI.verify_training_reference_records(args,reference,self.catalog,{key})
        self.assertEqual(keys,{key});self.assertEqual(status['status'],'available')
        self.assertEqual(status['val_test_records_opened'],0)
        reference['records'][0]['residue_codes']=['GLY','GLY']
        self.assertEqual(CLI.verify_training_reference_records(args,reference,self.catalog,{key})[1]['status'],'unavailable')

    def test_post_plan_checkpoint_environment_failure_preserves_not_started_ledger(self):
        argv=self.argv('run','--checkpoint',str(self.checkpoint),'--trust-local-checkpoint')
        errors=io.StringIO()
        with patch.object(CLI.ENTRY,'_load_catalog',return_value=self.catalog), \
             patch.object(CLI.ENTRY,'_source_hashes',return_value={'fixture':'0'*64}), \
             patch.object(CLI.ENTRY,'load_checkpoint',side_effect=ImportError('synthetic missing runtime')), \
             patch.object(CLI,'_run_subprocess',side_effect=AssertionError('must not sample')), \
             contextlib.redirect_stderr(errors):
            self.assertEqual(CLI.entrypoint(argv),2)
        out=self.directory/'out'
        ledger=json.loads((out/'attempts.json').read_text())
        failure=json.loads((out/'preflight_failure.json').read_text())
        summary=json.loads((out/'summary.json').read_text())
        self.assertEqual(len(ledger['attempts']),2)
        self.assertTrue(all(a['status']=='not_started' and not a['started'] for a in ledger['attempts']))
        self.assertEqual(failure['error_type'],'ImportError')
        self.assertEqual(summary['counts']['started'],0)
        self.assertEqual(summary['status'],'preflight_failed')
        self.assertTrue((out/'admission.json').exists())
        self.assertTrue((out/'plan.json').exists())

    def test_invalid_input_before_admission_creates_no_plan(self):
        bad=deepcopy(self.manifest);bad['targets'][0]['target']['path']='../escape.json'
        write_json(self.manifest_path,bad)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(CLI.entrypoint(self.argv()),2)
        self.assertFalse((self.directory/'out').exists())

    def test_parent_overlap_with_checkpoint_bound_train_or_val_is_rejected(self):
        sample=sample_fixture(self.catalog)
        checkpoint_hash=hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        for split in ('train','val'):
            with self.subTest(split=split):
                manifest=[dict(source_id='train-a',parent_id='parent-a' if split=='train' else 'other',
                               split='train',path='not-read-train.json',sha256='c'*64),
                          dict(source_id='val-b',parent_id='parent-a' if split=='val' else 'other',
                               split='val',path='not-read-val.json',sha256='d'*64)]
                digest=CLI.ENTRY._digest(manifest)
                reference=dict(schema='joint-denovo-training-reference-v1',identity_schema='joint-recipe-identity-v1',
                    catalog_sha256=self.catalog.layout.catalog_sha256,checkpoint_sha256=checkpoint_hash,
                    training_dataset_sha256=digest,manifest_records=manifest,
                    records=[dict(source_id='train-a',parent_id=manifest[0]['parent_id'],split='train',record_sha256='c'*64,
                                  residue_codes=sample['residue_codes'],closure=sample['closure'])])
                path=self.directory/'reference.json';write_json(path,reference)
                args=CLI.parser().parse_args(self.argv('run','--checkpoint',str(self.checkpoint),
                    '--trust-local-checkpoint','--training-reference',str(path)))
                CLI.validate_options(args)
                with patch.object(CLI.ENTRY,'_load_catalog',return_value=self.catalog), \
                     patch.object(CLI.ENTRY,'_source_hashes',return_value={'fixture':'0'*64}), \
                     patch.object(CLI.ENTRY,'load_checkpoint',return_value=(object(),{'training':{'dataset_sha256':digest}},checkpoint_hash)), \
                     patch.object(CLI,'verify_training_reference_records',side_effect=AssertionError('overlap must gate record reads')):
                    with self.assertRaisesRegex(ValueError,'parent overlaps'):
                        CLI.prepare(args)
                    reference['records']=[]  # Missing novelty must not bypass known exposure.
                    write_json(path,reference)
                    with self.assertRaisesRegex(ValueError,'parent overlaps'):
                        CLI.prepare(args)

    def test_missing_reference_explicitly_leaves_target_independence_not_audited(self):
        args,prepared=self.prepare('run','--checkpoint',str(self.checkpoint),'--trust-local-checkpoint')
        self.assertTrue(prepared['config']['sampling_ready'])
        self.assertEqual(prepared['config']['independence_status'],'not_audited')
        self.assertFalse(prepared['config']['heldout_evaluation_ready'])
        self.assertIn('engineering readiness only',prepared['config']['sampling_readiness_reason'])

    def test_plan_limits_duplicate_seeds_and_output_overwrite(self):
        for flag, value in (('--max-total-model-calls','1'),('--max-diagnostic-pairs','1')):
            with self.subTest(flag=flag), self.assertRaises(ValueError): self.prepare(flag,value)
        with self.assertRaises(ValueError): plan_attempts(self.manifest['targets'],[7,7])
        (self.directory/'out').mkdir()
        with self.assertRaises(FileExistsError): self.prepare()


class IdentityTests(unittest.TestCase):
    def key(self,codes,closure=('HT',-1,-1)):
        return recipe_identity(codes,closure,catalog_sha256='a'*64)['key']

    def test_ht_rotation_not_reversal_and_ss_is_anchored(self):
        self.assertEqual(self.key(['ALA','GLY','CYS']),self.key(['GLY','CYS','ALA']))
        self.assertNotEqual(self.key(['ALA','GLY','CYS']),self.key(['CYS','GLY','ALA']))
        self.assertNotEqual(self.key(['CYS','CYS','ALA'],('SS',0,1)),
                            self.key(['ALA','CYS','CYS'],('SS',1,2)))
        with self.assertRaises(ValueError): self.key(['ALA','CYS'],('SS',0,1))

    def test_train_index_requires_complete_checkpoint_manifest_binding(self):
        manifest = [dict(source_id='a',parent_id='p',split='train',path='a.json',sha256='c'*64),
                    dict(source_id='b',parent_id='q',split='val',path='b.json',sha256='d'*64)]
        digest = CLI.ENTRY._digest(manifest)
        ref = dict(schema='joint-denovo-training-reference-v1',identity_schema='joint-recipe-identity-v1',
            catalog_sha256='a'*64,checkpoint_sha256='b'*64,training_dataset_sha256=digest,
            manifest_records=manifest,records=[dict(source_id='a',parent_id='p',split='train',
                record_sha256='c'*64,residue_codes=['ALA','GLY'],closure=['HT',-1,-1])])
        kwargs = dict(catalog_sha256='a'*64,checkpoint_sha256='b'*64,dataset_sha256=digest)
        keys,status = training_reference_keys(ref,**kwargs)
        self.assertEqual(keys,{self.key(['GLY','ALA'])})
        self.assertEqual(status['status'],'metadata_bound')
        bad=deepcopy(ref); bad['records'][0]['record_sha256']='e'*64
        self.assertEqual(training_reference_keys(bad,**kwargs)[1]['status'],'unavailable')
        self.assertEqual(training_reference_keys(ref,**dict(kwargs,dataset_sha256=None))[1]['status'],'unavailable')
        self.assertEqual(training_reference_keys(None,**kwargs)[1]['status'],'unavailable')


class RunnerTests(Fixture):
    def ready(self):
        args, prepared = self.prepare('run','--checkpoint',str(self.checkpoint),'--trust-local-checkpoint')
        args.output_dir.mkdir()
        return args,prepared

    def launcher(self,args,prepared,*,invalid=False):
        def launch(command,directory,timeout):
            self.assertEqual(command[command.index('--device')+1],'cpu')
            self.assertEqual(command[command.index('--threads')+1],'1')
            seed = int(command[command.index('--seed')+1])
            sample = sample_fixture(self.catalog,seed=seed)
            sample.update(target_sha256=self.target_hash,checkpoint_sha256=prepared['config']['checkpoint_sha256'],
                event_seed=seed,prior_seed=int(hashlib.sha256(f'joint-prior-v1:{seed}'.encode()).hexdigest()[:15],16),
                noise_scale=1.)
            if invalid:
                sample.update(status='invalid-endpoint',decode_error='synthetic invalid PAD',repaired=False)
                sample['raw']['tokens']=[self.catalog.layout.pad_token]*4+[0]
                for key in ('graph','slot_indices','residue_codes','closure','atom_coordinates'):
                    del sample[key]
            target = Path(command[command.index('--output-dir')+1]); target.mkdir()
            write_json(target/'sample.json',sample)
            return 0
        return launch

    def execute(self,args,prepared,launcher):
        with patch.object(CLI.ENTRY,'_load_catalog',return_value=self.catalog):
            return CLI.execute(args,prepared,launcher=launcher)

    def test_every_invalid_attempt_remains_denominator_and_no_resampling(self):
        args,prepared=self.ready(); calls=[]
        underlying=self.launcher(args,prepared,invalid=True)
        def launch(*a): calls.append(a); return underlying(*a)
        report=self.execute(args,prepared,launch)
        self.assertEqual(len(calls),2)
        self.assertEqual(report['statuses'],{'invalid_endpoint':2})
        self.assertEqual(report['counts']['started'],2)
        self.assertEqual(report['rates']['qualified_per_started']['value'],0.)
        self.assertTrue((args.output_dir/'attempts/a000000/sampling/sample.json').exists())

    def test_raw_precedes_diagnostics_and_unavailable_novelty(self):
        args,prepared=self.ready()
        original=CLI.diagnose_joint_endpoint
        def diagnose(sample,*rest):
            self.assertTrue((args.output_dir/'attempts/a000000/sampling/sample.json').exists())
            return original(sample,*rest)
        with patch.object(CLI,'diagnose_joint_endpoint',side_effect=diagnose):
            report=self.execute(args,prepared,self.launcher(args,prepared))
        self.assertEqual(report['counts']['sampled'],2)
        self.assertEqual(report['counts']['diagnosed'],2)
        self.assertEqual(report['diversity']['unique_recipes'],1)
        self.assertEqual(report['novelty']['reference']['status'],'unavailable')
        self.assertIsNone(report['rates']['novel_unique_per_assessed_unique']['value'])
        self.assertIsNone(report['rates']['qualified_and_novel_per_started']['value'])

    def test_diagnostic_failure_aborts_without_losing_raw_or_future_rows(self):
        args,prepared=self.ready()
        with patch.object(CLI,'diagnose_joint_endpoint',side_effect=RuntimeError('synthetic environment failure')):
            report=self.execute(args,prepared,self.launcher(args,prepared))
        self.assertEqual(report['status'],'aborted')
        self.assertEqual(report['counts']['planned'],2)
        self.assertEqual(report['counts']['started'],1)
        self.assertEqual(report['counts']['sampled'],1)
        self.assertEqual(report['statuses']['not_started'],1)
        self.assertEqual(prepared['attempts'][0]['failure']['stage'],'diagnostics')
        self.assertTrue(prepared['attempts'][0]['raw_artifact']['sha256'])

    def test_timeout_and_target_mutation_abort_without_retry(self):
        args,prepared=self.ready()
        report=self.execute(args,prepared,lambda *a: (_ for _ in ()).throw(subprocess.TimeoutExpired('sample',1)))
        self.assertEqual(report['failures'],{'timeout':1})
        self.assertEqual(report['model_calls']['unknown_attempts'],1)
        self.assertEqual(report['statuses']['not_started'],1)

    def test_changed_target_is_rejected_before_dispatch(self):
        args,prepared=self.ready()
        write_json(self.directory/'target.json',dict(self.target,source='changed'))
        with patch.object(CLI,'_run_subprocess',side_effect=AssertionError('must not dispatch')):
            report=self.execute(args,prepared,CLI._run_subprocess)
        self.assertEqual(report['status'],'aborted')
        self.assertEqual(prepared['attempts'][0]['failure']['stage'],'input-recheck')
        self.assertEqual(report['counts']['started'],1)

    def test_raw_written_then_nonzero_is_hashed_not_counted_completed(self):
        args,prepared=self.ready()
        launch=self.launcher(args,prepared)
        def late_fail(*values):
            launch(*values)
            return 2
        report=self.execute(args,prepared,late_fail)
        attempt=prepared['attempts'][0]
        raw=args.output_dir/'attempts/a000000/sampling/sample.json'
        self.assertTrue(attempt['artifact_present'])
        self.assertTrue(attempt['raw_present'])
        self.assertEqual(attempt['raw_artifact']['sha256'],hashlib.sha256(raw.read_bytes()).hexdigest())
        self.assertFalse(attempt['sample_contract_verified'])
        self.assertFalse(attempt['sampling_completed'])
        self.assertEqual(report['counts']['raw_artifacts'],1)
        self.assertEqual(report['counts']['sampled'],0)
        self.assertEqual(report['counts']['decoded'],0)
        self.assertEqual(report['statuses']['not_started'],1)

    def test_raw_written_then_timeout_is_preserved_not_counted_completed(self):
        args,prepared=self.ready()
        launch=self.launcher(args,prepared)
        def late_timeout(*values):
            launch(*values)
            raise subprocess.TimeoutExpired('sample',1)
        report=self.execute(args,prepared,late_timeout)
        attempt=prepared['attempts'][0]
        self.assertTrue(attempt['artifact_present'])
        self.assertEqual(attempt['raw_artifact']['hash_status'],'verified')
        self.assertFalse(attempt['sample_contract_verified'])
        self.assertEqual(report['counts']['raw_artifacts'],1)
        self.assertEqual(report['counts']['sampled'],0)
        self.assertEqual(report['failures'],{'timeout':1})

    def test_malformed_raw_on_success_exit_preserves_hash_without_decode(self):
        args,prepared=self.ready()
        def malformed(command,directory,timeout):
            d=directory/'sampling';d.mkdir()
            (d/'sample.json').write_bytes(b'{broken json')
            return 0
        report=self.execute(args,prepared,malformed)
        self.assertTrue(prepared['attempts'][0]['raw_present'])
        self.assertEqual(prepared['attempts'][0]['raw_artifact']['hash_status'],'verified')
        self.assertEqual(report['counts']['sampled'],0)
        self.assertEqual(report['counts']['decoded'],0)

    def test_nonzero_child_retains_failure_report_and_call_count(self):
        args,prepared=self.ready()
        def fail(command,directory,timeout):
            d=directory/'sampling';d.mkdir()
            write_json(d/'failure.json',dict(error_type='ModelCallBudgetExceeded',model_calls=100))
            return 2
        report=self.execute(args,prepared,fail)
        self.assertEqual(report['model_calls']['known_sum'],100)
        self.assertEqual(report['statuses']['not_started'],1)
        self.assertEqual(prepared['attempts'][0]['subprocess_failure']['report']['error_type'],'ModelCallBudgetExceeded')


@unittest.skipUnless(os.environ.get('JOINT_TEST_CCD_LIBRARY'), 'opt-in local CCD for synthetic-weight real sampler only')
class RealSamplerTests(Fixture):
    def test_real_state_only_checkpoint_and_subprocess_sampler_no_training(self):
        import torch
        from ringweave.data.chemical_bridge import load_reference_library
        from ringweave.data.joint_catalog import build_joint_catalog
        ccd=Path(os.environ['JOINT_TEST_CCD_LIBRARY'])
        catalog=build_joint_catalog(load_reference_library(ccd),min_residues=2,max_residues=2)
        encoding=CLI.ENTRY._target_encoding()
        model_args=dict(hidden=2,num_target_elements=len(encoding['target_elements']),
            num_target_residues=len(encoding['target_residues']),coordinate_scale=10.,
            length_eps=1e-6,area_eps=1e-6,volume_eps=1e-4)
        old_threads=torch.get_num_threads();torch.set_num_threads(1)
        try:
            model=CLI.ENTRY._new_model(torch,catalog,model_args,10,encoding)
            with torch.no_grad():
                for parameter in model.parameters(): parameter.zero_()
                model.residue_head[-1].bias[catalog.layout.residue_codes.index('GLY')]=100.
                model.closure_head[-1].bias[0]=100.
            checkpoint=self.directory/'synthetic-only.pt'
            metadata=CLI.ENTRY._metadata(catalog,model_args,encoding,{},dict(
                optimizer_steps=0,best_epoch=0,scope='SYNTHETIC TEST WEIGHTS - NO TRAINING'))
            CLI.ENTRY.export_checkpoint(checkpoint,torch=torch,model=model,metadata=metadata)
        finally:
            torch.set_num_threads(old_threads)
        write_json(self.directory/'policy.json',policy_fixture(catalog))
        argv=self.argv('run','--checkpoint',str(checkpoint),'--trust-local-checkpoint',
            '--ccd-library',str(ccd),'--max-residues','2','--seeds','7','7')
        # Unique seeds are required. Repeat runs use independent directories, not duplicate plan IDs.
        argv=argv[:-2]+['7']
        args=CLI.parser().parse_args(argv)
        CLI.validate_options(args)
        prepared=CLI.prepare(args)
        args.output_dir.mkdir()
        report=CLI.execute(args,prepared)
        self.assertEqual(report['status'],'completed')
        self.assertEqual(report['counts']['sampled'],1)
        self.assertEqual(report['counts']['decoded'],1)
        saved=json.loads((args.output_dir/'attempts/a000000/sampling/sample.json').read_text())
        self.assertEqual(saved['residue_codes'],['GLY','GLY'])
        self.assertEqual(saved['raw']['final_time'],1.)
        self.assertEqual(prepared['config']['checkpoint_metadata']['training']['optimizer_steps'],0)
        self.assertFalse((args.output_dir/'history.json').exists())
        replay_args=CLI.parser().parse_args(argv+['--output-dir',str(self.directory/'replay')])
        CLI.validate_options(replay_args)
        replay=CLI.prepare(replay_args)
        replay_args.output_dir.mkdir()
        replay_report=CLI.execute(replay_args,replay)
        self.assertEqual(replay_report['status'],'completed')
        again=json.loads((replay_args.output_dir/'attempts/a000000/sampling/sample.json').read_text())
        self.assertEqual(saved['raw'],again['raw'])


if __name__ == '__main__':
    unittest.main()
