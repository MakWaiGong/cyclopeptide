"""Receipt wrapper tests; no real-data optimization and no scientific admission."""
import contextlib
import hashlib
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
sys.path.insert(0, str(ROOT / 'scripts'))
SPEC = importlib.util.spec_from_file_location('train_joint_denovo_entry', ROOT / 'scripts/train_joint_denovo.py')
ENTRY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ENTRY)


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Admission(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ccd = self.root / 'ccd'
        self.ccd.mkdir()
        self.ccd_raw = b'{"scope":"synthetic-only CCD fixture"}'
        (self.ccd / 'verification-manifest.json').write_bytes(self.ccd_raw)
        self.out = self.root / 'output'
        self.rows = []
        self.sources = {}
        self.observation_refs = {}
        for source, split in (('a', 'train'), ('b', 'val')):
            self.sources[source] = dict(path='/synthetic/'+source+'.pdb',sha256=source*64,format='pdb',
                                       dataset='synthetic-fixture',license='test-only',origin='unit-test')
            observation_raw=json.dumps({'schema':'joint-source-observation-v1','synthetic_fixture':source}).encode()
            observation_path='observation-'+source+'.json'
            (self.root/observation_path).write_bytes(observation_raw)
            self.observation_refs[source]=dict(path=observation_path,sha256=digest(observation_raw))
            raw = json.dumps({'source_id': source, 'parent_id': 'parent-' + source,
                              'interface_mask': [True, True],
                              'target_coordinates': [[0., 0., 0.], [1., 2., 3.]],
                              'provenance':dict(pdb_sha256=source*64,source_observation_ref=self.observation_refs[source],
                                  source_observation=dict(source=self.sources[source],source_format='pdb'))}).encode()
            (self.root / (source + '.json')).write_bytes(raw)
            self.rows.append(dict(source_id=source, parent_id='parent-' + source,
                                  split=split, path=source + '.json', sha256=digest(raw)))
        self.manifest = dict(schema='joint-training-manifest-v1', records=self.rows)
        self.receipt = dict(schema=ENTRY.RECEIPT_SCHEMA, mode='build',
            source_manifest_sha256='a'*64, ccd_manifest_sha256=digest(self.ccd_raw),
            min_residues=2, max_residues=4, interface_policy=ENTRY.POLICY,
            training_ready=False, readiness_reasons=['homology audit pending'],
            homology_status='not-performed', artifacts={},
            counts=dict(candidates=2, endpoint_passed=2, endpoint_rejected=0,
                        train=1, val=1, test=0, targets=0),
            training_started=False, optimizer_steps=0)
        self.receipt_path = self.root / 'receipt.json'
        self.write_artifacts()
        self.catalog = SimpleNamespace(layout=SimpleNamespace(num_atom_slots=20))
        self.patch = patch.object(ENTRY.base, '_load_catalog', return_value=self.catalog)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def write_artifacts(self):
        audit=dict(schema='joint-denovo-data-audit-v1',mode='build',
            source_manifest_sha256=self.receipt['source_manifest_sha256'],
            ccd_manifest_sha256=self.receipt['ccd_manifest_sha256'],interface_policy=ENTRY.POLICY,
            candidates=2,candidate_split_counts={'train':1,'val':1,'test':0},
            records=[dict(source_id=s,parent_id='parent-'+s,split=t,source=self.sources[s],
                          status='passed',endpoint_status='passed',reasons=[],target_status='passed',
                           receptor_sequences=[dict(chain='R',residue_codes=[s.upper()],exact_sequence_sha256=digest(s.upper().encode()),
                               standard_residues_only=False,residue_identities=[],observed_residue_codes=[s.upper()],
                               observed_sequence_sha256=digest(s.upper().encode()),sequence_scope='synthetic fixture only')],
                           source_bytes=1000,homology_group='group-'+s,source_observation_ref=self.observation_refs[s]) for s,t in (('a','train'),('b','val'))],
            accepted_length_distribution={},declared_length_bounds={'min_residues':2,'max_residues':4},
            budget={},split_conflicts=[],heldout_registry=dict(source_datasets=[],parent_ids=[],source_ids=[]),
            homology_evidence=dict(status='provided' if self.receipt['homology_status']=='declared-groups-not-independently-verified' else 'not-performed',
                method='synthetic-only',provenance='test fixture, not independent evidence',
                summary=dict(evidence_path='synthetic-evidence.json',evidence_sha256='d'*64) if self.receipt['homology_status']=='declared-groups-not-independently-verified' else {}),
            independent_homology_verification=False,training_ready=self.receipt['training_ready'],
            readiness_reasons=self.receipt['readiness_reasons'],training_started=False,optimizer_steps=0,scope={})
        for field, filename, value in (
                ('training_manifest', 'training-manifest.json', self.manifest),
                ('target_manifest', 'target-manifest.json', {'schema':'joint-denovo-target-manifest-v1',
                    'interface_policy':ENTRY.POLICY,'targets':[]}),
                ('audit', 'audit.json', audit)):
            raw = json.dumps(value).encode()
            (self.root / filename).write_bytes(raw)
            self.receipt['artifacts'][field] = dict(path=filename, sha256=digest(raw))
        self.save_receipt()

    def save_receipt(self):
        self.receipt_path.write_text(json.dumps(self.receipt), encoding='utf8')

    def argv(self, *extra):
        return ['--data-receipt',str(self.receipt_path),'--ccd-library',str(self.ccd),
                '--min-residues','2','--max-residues','4','--noise-scale','5',
                '--max-slot-target-pairs','100','--output-dir',str(self.out),
                '--trust-local-inputs',*extra]

    def args(self, *extra):
        parser = ENTRY.base.parser()
        parser.add_argument('--data-receipt', type=Path, required=True)
        parser.add_argument('--max-slot-target-pairs', type=int, required=True)
        return parser.parse_args(self.argv(*extra))

    def fail_main(self, *extra):
        with patch.object(ENTRY.base, 'entrypoint') as trainer, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ENTRY.entrypoint(self.argv(*extra)), 2)
            trainer.assert_not_called()

    def test_preflight_can_report_unready_without_authorizing_optimization(self):
        manifest, report = ENTRY.admission(self.args())
        self.assertEqual(manifest, self.root/'training-manifest.json')
        self.assertFalse(report['training_requested'])
        self.assertFalse(report['training_ready'])
        self.assertEqual(report['test_records_opened'], 0)
        self.assertEqual(report['largest_graph_slot_target_pairs'], 40)
        self.assertFalse(self.out.exists())

    def test_optimization_blocked_for_unready_receipt_both_modes(self):
        for extra in (('train',),('--train',)):
            with self.subTest(extra=extra): self.fail_main(*extra)

    def test_no_manifest_does_not_create_fake_train_data(self):
        self.receipt['artifacts']['training_manifest'] = None
        self.save_receipt()
        self.fail_main()

    def test_ready_receipt_forwards_only_existing_cli_arguments(self):
        self.receipt.update(training_ready=True,readiness_reasons=[],
                            homology_status='declared-groups-not-independently-verified')
        self.write_artifacts()
        with patch.object(ENTRY.base, 'entrypoint', return_value=0) as trainer:
            self.assertEqual(ENTRY.main(self.argv('train')),0)
            forwarded = trainer.call_args.args[0]
            self.assertIn('train',forwarded)
            self.assertNotIn('--data-receipt',forwarded)
            self.assertNotIn('--max-slot-target-pairs',forwarded)
            self.assertEqual(forwarded[-2:],['--manifest',str(self.root/'training-manifest.json')])

    def test_every_target_row_must_be_selected(self):
        p = self.root/'a.json'; value=json.loads(p.read_text()); value['interface_mask']=[True,False]
        raw=json.dumps(value).encode();p.write_bytes(raw);self.rows[0]['sha256']=digest(raw)
        self.write_artifacts()
        self.fail_main()

    def test_no_bool_integer_masks(self):
        p=self.root/'a.json';value=json.loads(p.read_text());value['interface_mask']=[1,1]
        raw=json.dumps(value).encode();p.write_bytes(raw);self.rows[0]['sha256']=digest(raw)
        self.write_artifacts();self.fail_main()

    def test_records_and_receipts_are_hash_bound(self):
        (self.root/'a.json').write_bytes(b'{}')
        self.fail_main()

    def test_source_observation_sidecar_is_hash_bound(self):
        (self.root/'observation-a.json').write_bytes(b'{}')
        self.fail_main()

    def test_source_observation_sidecar_must_match_audit(self):
        self.change_audit(lambda v: v['records'][0].update(source_observation_ref=self.observation_refs['b']))
        self.fail_main()

    def test_declared_heldout_artifact_aliases_rejected_without_reading(self):
        for role in ('target','diagnostics','source_observation_ref','target_observation_ref'):
            with self.subTest(role=role):
                train_ref=self.observation_refs['a']
                test_row=dict(target_id='test-c',parent_id='parent-c',split='test',
                    target=dict(path='unopened-target.json',sha256='c'*64),
                    diagnostics=dict(path='unopened-context.json',sha256='d'*64))
                test_audit=dict(source_id='test-c',split='test')
                if role in ('target','diagnostics'):test_row[role]=train_ref
                else:test_audit[role]=train_ref
                audit={'records':[dict(source_id='a',split='train',status='passed',source_observation_ref=train_ref),test_audit]}
                with patch.object(ENTRY.base,'_read_bytes') as read:
                    with self.assertRaisesRegex(ValueError,'aliases a declared heldout'):
                        ENTRY._check_artifact_roles(self.root,audit,{'targets':[test_row]},{'records':self.rows})
                    read.assert_not_called()

    def test_heldout_hardlink_alias_rejected_without_reading(self):
        import os
        target=self.root/'heldout-linked.json'
        try:os.link(self.root/'observation-a.json',target)
        except OSError:self.skipTest('hard links unavailable')
        test_row=dict(target=dict(path=target.name,sha256=self.observation_refs['a']['sha256']),
                      diagnostics=dict(path='missing-test-context.json',sha256='d'*64))
        audit={'records':[dict(split='train',status='passed',source_observation_ref=self.observation_refs['a'])]}
        with patch.object(ENTRY.base,'_read_bytes') as read:
            with self.assertRaisesRegex(ValueError,'aliases a declared heldout'):
                ENTRY._check_artifact_roles(self.root,audit,{'targets':[test_row]},{'records':self.rows})
            read.assert_not_called()

    def test_record_alias_uses_each_manifest_directory(self):
        shared=self.root/'shared';shared.mkdir()
        ref=dict(path='same.json',sha256='e'*64)
        with patch.object(ENTRY.base,'_read_bytes') as read:
            with self.assertRaisesRegex(ValueError,'aliases a declared heldout'):
                ENTRY._check_artifact_roles(self.root,{'records':[]},{'targets':[dict(target=ref,diagnostics=dict(path='other.json',sha256='d'*64))]},
                    {'records':[ref]},training_root=shared,target_root=shared)
            read.assert_not_called()

    def test_ccd_must_match_build(self):
        (self.ccd/'verification-manifest.json').write_bytes(b'{}')
        self.fail_main()

    def test_lengths_cannot_change_after_build(self):
        self.fail_main('--max-residues','5')

    def test_resource_guard_is_explicit_and_never_crops(self):
        self.fail_main('--max-slot-target-pairs','39')
        self.assertEqual(json.loads((self.root/'a.json').read_text())['interface_mask'],[True,True])

    def test_invalid_numeric_options_rejected_before_catalog_work(self):
        with patch.object(ENTRY.base,'_load_catalog') as catalog:
            self.fail_main('--max-residues','1000000000')
            catalog.assert_not_called()

    def test_receipt_counts_cannot_contradict_their_denominators(self):
        self.receipt['counts'].update(candidates=0,endpoint_passed=0,endpoint_rejected=987,test=99,targets=88)
        self.save_receipt();self.fail_main()

    def test_end_of_options_separator_survives_argument_forwarding(self):
        with patch.object(ENTRY.base,'entrypoint',return_value=0) as trainer:
            self.assertEqual(ENTRY.main(self.argv('--','preflight')),0)
        forwarded=trainer.call_args.args[0]
        parsed=ENTRY.base.parser().parse_args(forwarded)
        self.assertEqual(parsed.mode,'preflight')
        self.assertEqual(parsed.manifest,self.root/'training-manifest.json')

    def test_existing_output_is_not_touched_even_with_config(self):
        self.out.mkdir();(self.out/'config.json').write_text('{}')
        self.fail_main()
        self.assertEqual([p.name for p in self.out.iterdir()],['config.json'])

    def test_other_creator_racing_output_is_not_given_a_sidecar(self):
        def competing_creator(argv):
            self.out.mkdir()
            (self.out/'config.json').write_text('{"owner":"other-job"}')
            return 2
        with patch.object(ENTRY.base,'entrypoint',side_effect=competing_creator):
            self.assertEqual(ENTRY.main(self.argv()),2)
        self.assertEqual([p.name for p in self.out.iterdir()],['config.json'])

    def test_hashed_but_contradictory_audit_rejected(self):
        value=json.loads((self.root/'audit.json').read_text())
        value['training_ready']=True
        raw=json.dumps(value).encode();(self.root/'audit.json').write_bytes(raw)
        self.receipt['artifacts']['audit']['sha256']=digest(raw)
        self.save_receipt();self.fail_main()

    def test_hashed_but_unrelated_target_manifest_rejected(self):
        raw=b'{"schema":"another-schema","targets":[]}'
        (self.root/'target-manifest.json').write_bytes(raw)
        self.receipt['artifacts']['target_manifest']['sha256']=digest(raw)
        self.save_receipt();self.fail_main()

    def change_audit(self, change):
        value=json.loads((self.root/'audit.json').read_text())
        change(value)
        raw=json.dumps(value).encode();(self.root/'audit.json').write_bytes(raw)
        self.receipt['artifacts']['audit']['sha256']=digest(raw)
        self.save_receipt()

    def test_false_empty_conflicts_cannot_hide_cross_split_source_bytes(self):
        self.change_audit(lambda v: v['records'][1]['source'].update(sha256='a'*64))
        self.fail_main()

    def test_false_empty_conflicts_cannot_hide_homology_overlap(self):
        self.change_audit(lambda v: v['records'][1].update(homology_group='group-a'))
        self.fail_main()

    def test_audited_sequence_digest_must_match_codes(self):
        self.change_audit(lambda v: v['records'][1]['receptor_sequences'][0].update(exact_sequence_sha256='0'*64))
        self.fail_main()

    def test_false_empty_conflicts_cannot_hide_exact_sequence_overlap(self):
        self.change_audit(lambda v: v['records'][1].update(receptor_sequences=v['records'][0]['receptor_sequences']))
        self.fail_main()

    def test_false_empty_conflicts_cannot_hide_observed_sequence_overlap(self):
        self.change_audit(lambda v: v['records'][1]['receptor_sequences'][0].update(
            observed_residue_codes=['A'],observed_sequence_sha256=digest(b'A')))
        self.fail_main()

    def test_false_empty_conflicts_cannot_hide_test_parent_overlap(self):
        def add_test(v):
            row=dict(v['records'][0]);row.update(source_id='test-c',split='test',status='rejected',
                endpoint_status='rejected',target_status='rejected',homology_group='group-c',source=dict(row['source'],sha256='c'*64))
            v['records'].append(row);v['candidates']=3;v['candidate_split_counts']['test']=1
        self.receipt['counts'].update(candidates=3,endpoint_rejected=1,test=1)
        self.change_audit(add_test);self.fail_main()

    def test_ready_homology_declaration_cannot_contradict_receipt(self):
        self.receipt.update(training_ready=True,readiness_reasons=[],homology_status='declared-groups-not-independently-verified')
        self.write_artifacts()
        self.change_audit(lambda v: v['homology_evidence'].update(status='not-performed',summary={}))
        self.fail_main('train')

    def test_heldout_registry_cannot_include_a_training_parent(self):
        self.change_audit(lambda v: v['heldout_registry'].update(parent_ids=['parent-a']))
        self.fail_main()

    def test_ready_receipt_cannot_hide_rejected_training_candidate(self):
        self.receipt.update(training_ready=True,readiness_reasons=[],homology_status='declared-groups-not-independently-verified')
        self.receipt['counts'].update(candidates=3,endpoint_rejected=1)
        self.write_artifacts()
        def add_rejected(v):
            row=dict(v['records'][0]);row.update(source_id='bad-c',parent_id='parent-c',status='rejected',
                endpoint_status='rejected',target_status='rejected',homology_group='group-c',source=dict(row['source'],sha256='c'*64))
            v['records'].append(row);v['candidates']=3;v['candidate_split_counts']['train']=2
        self.change_audit(add_rejected);self.fail_main('train')

    def test_parent_overlap_rejected_by_shared_manifest_auditor(self):
        self.rows[1]['parent_id']=self.rows[0]['parent_id']
        self.write_artifacts();self.fail_main()

    def test_test_manifest_entry_is_not_read_or_trained(self):
        self.rows.append(dict(source_id='test',parent_id='parent-test',split='test',path='absent-native.json',sha256='0'*64))
        self.write_artifacts();self.fail_main()
        self.assertFalse((self.root/'absent-native.json').exists())

    def test_receipt_cannot_escape_directory(self):
        self.receipt['artifacts']['audit']['path']='../audit.json'
        self.save_receipt();self.fail_main()

    def test_symlink_receipt_rejected(self):
        link=self.root/'linked.json'
        try: link.symlink_to(self.receipt_path)
        except OSError: self.skipTest('symlink creation unsupported in this environment')
        self.fail_main('--data-receipt',str(link))

    def test_unknown_receipt_fields_and_lying_ready_state_rejected(self):
        self.receipt['unreviewed_override']=True;self.save_receipt();self.fail_main()
        del self.receipt['unreviewed_override'];self.receipt['training_ready']=True
        self.save_receipt();self.fail_main()

    def test_manifest_override_and_sample_mode_forbidden(self):
        self.fail_main('--manifest',str(self.root/'audit.json'))
        self.fail_main('sample')

    def test_help_works_without_torch_import(self):
        result=subprocess.run([sys.executable,'-B','-S',str(ROOT/'scripts/train_joint_denovo.py'),'--help'],capture_output=True,text=True,timeout=20)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('--max-slot-target-pairs',result.stdout)


if __name__=='__main__': unittest.main()
