"""Synthetic filesystem/denominator/heldout contract tests; no training."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from test_joint_loading import synthetic_library
from test_joint_sources import cif_fixture,source_row
from cyclopeptide.data.joint_catalog import build_explicit_joint_catalog
from cyclopeptide.data.joint_dataset import prepare_dataset,load_source_manifest,read_bounded,safe_path,split_conflicts


def manifest(rows):
    return dict(schema='joint-denovo-source-manifest-v1',interface_policy='all-receptor-heavy-atoms',
        heldout_registry=dict(source_datasets=[],parent_ids=[],source_ids=[]),
        homology_evidence=dict(status='not-performed',method='none',provenance='not run',summary={}),records=rows)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.lib=synthetic_library()
        # Pipeline orchestration tests intentionally use the 3-template synthetic
        # catalog; the production compiler is not modified or weakened.
        self.mock=patch('cyclopeptide.data.joint_dataset.build_joint_catalog',side_effect=lambda library,**k:
            build_explicit_joint_catalog(library,residue_codes=('ALA','CYS','GLY'),**k))
        self.mock.start();self.addCleanup(self.mock.stop)

    def source(self,raw=None,split='test',index=0):
        raw=cif_fixture() if raw is None else raw
        p=self.root/f'source-{index}.cif';p.write_bytes(raw);r=source_row(raw,split=split)
        r['source']['path']=p.name;r['source_id']=f'source:{index}';r['parent_id']=f'parent:{index}'
        return r

    def run_case(self,d,mode='audit',**kw):
        p=self.root/'sources.json';p.write_text(json.dumps(d))
        out=self.root/'out'
        receipt=prepare_dataset(p,self.lib,out,mode=mode,trust_local_inputs=True,**kw)
        return receipt,json.loads((out/'audit.json').read_text()),out

    def test_default_audit_no_training_or_target_artifacts(self):
        receipt,a,out=self.run_case(manifest([self.source()]))
        self.assertEqual(receipt['schema'],'joint-denovo-audit-receipt-v1')
        self.assertEqual(receipt['counts']['endpoint_passed'],1)
        self.assertEqual(a['accepted_length_distribution'],{'3':1})
        self.assertFalse(receipt['training_ready']);self.assertIsNone(receipt['artifacts']['training_manifest'])
        self.assertFalse((out/'target-manifest.json').exists());self.assertEqual(receipt['optimizer_steps'],0)

    def test_build_test_only_target_receipt_hash_and_no_training(self):
        receipt,a,out=self.run_case(manifest([self.source()]),mode='build',min_residues=2,max_residues=4)
        self.assertFalse(receipt['training_ready']);self.assertIsNone(receipt['artifacts']['training_manifest'])
        self.assertEqual(receipt['counts']['targets'],1)
        m=json.loads((out/'target-manifest.json').read_text());entry=m['targets'][0]
        self.assertEqual(set(entry),{'target_id','parent_id','split','target','diagnostics'})
        t=json.loads((out/entry['target']['path']).read_text());c=json.loads((out/entry['diagnostics']['path']).read_text())
        self.assertEqual(c['target_sha256'],entry['target']['sha256'])
        self.assertEqual(hashlib.sha256((out/entry['target']['path']).read_bytes()).hexdigest(),entry['target']['sha256'])
        self.assertEqual(c['model_to_full_rows'],list(range(len(c['atoms']))))
        self.assertEqual([x['coordinates'] for x in c['atoms']],t['target_coordinates'])
        self.assertTrue(all(t['interface_mask']))
        ref=a['records'][0]['target_observation_ref']
        self.assertEqual(hashlib.sha256((out/ref['path']).read_bytes()).hexdigest(),ref['sha256'])
        observation=json.loads((out/ref['path']).read_text())
        self.assertEqual(observation['schema'],'joint-source-observation-v1')
        self.assertEqual(observation['atom_mapping']['schema'],'joint-source-atom-map-v1')
        self.assertEqual(c['scope']['target_observation_ref'],ref)

    def test_ligand_reject_kept_and_target_still_exported(self):
        receipt,a,out=self.run_case(manifest([self.source(cif_fixture(mirror=True))]),mode='build',min_residues=2,max_residues=4)
        self.assertEqual(receipt['counts']['endpoint_rejected'],1);self.assertEqual(receipt['counts']['targets'],1)
        self.assertEqual(len(a['records']),1);self.assertEqual(a['records'][0]['target_status'],'passed')

    def test_heldout_cannot_be_relabelled_to_train(self):
        r=self.source(split='train');r['source']['dataset']='PRETZEL-paper285'
        receipt,a,out=self.run_case(manifest([r]),mode='build',min_residues=2,max_residues=4)
        self.assertIn('heldout-registry-violation',receipt['readiness_reasons'])
        self.assertIsNone(receipt['artifacts']['training_manifest'])
        self.assertIn('heldout-source-cannot-be-relabelled-train-val',a['records'][0]['reasons'])

    def test_explicit_parent_heldout_registry_blocks(self):
        r=self.source(split='train');d=manifest([r]);d['heldout_registry']['parent_ids']=[r['parent_id']]
        receipt,a,out=self.run_case(d,mode='build',min_residues=2,max_residues=4)
        self.assertIn('heldout-registry-violation',receipt['readiness_reasons'])

    def test_cross_split_exact_receptor_sequence_rejects_training_manifest(self):
        a=self.source(split='train',index=0);b=self.source(cif_fixture(ligand_shift=500.),split='val',index=1)
        receipt,report,out=self.run_case(manifest([a,b]),mode='build',min_residues=2,max_residues=4)
        self.assertIsNone(receipt['artifacts']['training_manifest'])
        self.assertTrue(any(c['kind']=='receptor-exact-sequence' for c in report['split_conflicts']))
        self.assertEqual(report['candidates'],2)

    def test_training_artifact_retains_split_and_not_ready_without_homology(self):
        receipt,a,out=self.run_case(manifest([self.source(split='train')]),mode='build',min_residues=2,max_residues=4)
        self.assertFalse(receipt['training_ready'])
        self.assertIn('homology-evidence-or-group-coverage-incomplete',receipt['readiness_reasons'])
        m=json.loads((out/'training-manifest.json').read_text());self.assertEqual(m['records'][0]['split'],'train')
        rec=json.loads((out/m['records'][0]['path']).read_text())
        self.assertEqual(rec['provenance']['source_split'],'train')
        self.assertTrue(all(rec['interface_mask']))
        ref=rec['provenance']['source_observation_ref']
        self.assertEqual(ref,a['records'][0]['source_observation_ref'])
        self.assertEqual(hashlib.sha256((out/ref['path']).read_bytes()).hexdigest(),ref['sha256'])

    def test_all_candidates_retained_in_audit(self):
        rows=[self.source(index=0),self.source(cif_fixture(closure=None),index=1),self.source(cif_fixture(alt=True),index=2)]
        receipt,a,out=self.run_case(manifest(rows))
        self.assertEqual(a['candidates'],3);self.assertEqual(receipt['counts']['endpoint_rejected'],2)
        self.assertEqual([x['source_id'] for x in a['records']],[x['source_id'] for x in rows])

    def test_hash_failure_aborts_not_chemical_rejection(self):
        row=self.source();row['source']['sha256']='0'*64
        with self.assertRaisesRegex(RuntimeError,'integrity mismatch'):self.run_case(manifest([row]))
        failure=json.loads((self.root/'out/failure.json').read_text())
        self.assertEqual(failure['status'],'aborted-infrastructure-or-configuration')
        self.assertFalse((self.root/'out/receipt.json').exists())

    def test_budget_checked_before_output_creation(self):
        with self.assertRaisesRegex(ValueError,'budget'):self.run_case(manifest([self.source()]),max_total_bytes=10)
        self.assertFalse((self.root/'out').exists())

    def test_audit_disallows_scientific_length_freeze(self):
        with self.assertRaisesRegex(ValueError,'does not freeze'):self.run_case(manifest([self.source()]),min_residues=2,max_residues=4)

    def test_build_requires_lengths_and_fresh_output(self):
        d=manifest([self.source()])
        with self.assertRaisesRegex(ValueError,'explicit'):self.run_case(d,mode='build')
        (self.root/'out').mkdir()
        with self.assertRaises(FileExistsError):self.run_case(d)

    def test_symlink_source_and_traversal_rejected(self):
        r=self.source();link=self.root/'alias.cif'
        try:link.symlink_to(self.root/r['source']['path'])
        except OSError:self.skipTest('symlink unsupported')
        r['source']['path']='alias.cif'
        with self.assertRaisesRegex(ValueError,'symlink'):self.run_case(manifest([r]))
        r['source']['path']='../escape.cif'
        with self.assertRaisesRegex(ValueError,'unsafe'):self.run_case(manifest([r]))

    def test_manifest_exact_fields_duplicates_and_unknown_split(self):
        r=self.source();p=self.root/'manifest.json'
        for mutate in (lambda d:d.update(extra=1),lambda d:d['records'][0].update(split='unknown'),
                       lambda d:d['records'][0]['source'].update(license=''),lambda d:d['records'].append(deepcopy(d['records'][0]))):
            d=manifest([deepcopy(r)]);mutate(d);p.write_text(json.dumps(d))
            with self.assertRaises(ValueError):load_source_manifest(p)
        p.write_text('{"schema":"x","schema":"y"}')
        with self.assertRaisesRegex(ValueError,'duplicate JSON'):load_source_manifest(p)

    def test_parent_and_homology_conflicts_detected_across_all_candidates(self):
        a=self.source(split='train',index=0);b=deepcopy(a);b.update(source_id='two',split='test')
        a['homology_group']=b['homology_group']='family'
        conflicts=split_conflicts([a,b],{})
        self.assertEqual({x['kind'] for x in conflicts},{'parent','source-bytes','homology-group'})

    def test_provided_homology_binds_every_source_and_group(self):
        from cyclopeptide.data.joint_dataset import validate_homology
        r=self.source();r['homology_group']='group1';d=manifest([r])
        artifact=dict(schema='joint-denovo-homology-evidence-v1',method='external-test-method',parameters={},
            source_bindings=[dict(source_id=r['source_id'],source_sha256=r['source']['sha256'],group_id='group1')],scope={})
        p=self.root/'homology.json';raw=json.dumps(artifact).encode();p.write_bytes(raw)
        d['homology_evidence']=dict(status='provided',method='external-test-method',provenance='synthetic test evidence',
            summary=dict(evidence_path=p.name,evidence_sha256=hashlib.sha256(raw).hexdigest()))
        self.assertTrue(validate_homology(d,self.root))
        wrong=deepcopy(d);wrong['records'][0]['homology_group']='other'
        with self.assertRaisesRegex(ValueError,'binding'):validate_homology(wrong,self.root)
        wrong=deepcopy(d);wrong['homology_evidence']['summary']['evidence_sha256']='0'*64
        with self.assertRaisesRegex(RuntimeError,'integrity'):validate_homology(wrong,self.root)
        artifact['source_bindings']=[];raw=json.dumps(artifact).encode();p.write_bytes(raw)
        d['homology_evidence']['summary']['evidence_sha256']=hashlib.sha256(raw).hexdigest()
        with self.assertRaisesRegex(ValueError,'every source'):validate_homology(d,self.root)

    def test_provided_string_group_without_external_evidence_aborts(self):
        d=manifest([self.source()]);d['records'][0]['homology_group']='made-up'
        d['homology_evidence']['status']='provided'
        with self.assertRaisesRegex(ValueError,'homology summary'):self.run_case(d)

    def test_build_readiness_requires_fully_bound_external_groups(self):
        a=self.source(split='train',index=0)
        b=self.source(cif_fixture(receptor_codes=('CYS','ARG')),split='val',index=1)
        a['homology_group']='family-one';b['homology_group']='family-two';d=manifest([a,b])
        artifact=dict(schema='joint-denovo-homology-evidence-v1',method='synthetic-evidence',parameters={},scope={},
            source_bindings=[dict(source_id=r['source_id'],source_sha256=r['source']['sha256'],group_id=r['homology_group']) for r in (a,b)])
        p=self.root/'homology.json';raw=json.dumps(artifact).encode();p.write_bytes(raw)
        d['homology_evidence']=dict(status='provided',method='synthetic-evidence',provenance='synthetic only',
            summary=dict(evidence_path=p.name,evidence_sha256=hashlib.sha256(raw).hexdigest()))
        receipt,audit,out=self.run_case(d,mode='build',min_residues=2,max_residues=4)
        self.assertTrue(receipt['training_ready']);self.assertEqual(receipt['readiness_reasons'],[])
        self.assertFalse(audit['independent_homology_verification'])
        self.assertEqual([r['homology_group'] for r in audit['records']],['family-one','family-two'])
        self.assertEqual(receipt['counts'],dict(candidates=2,endpoint_passed=2,endpoint_rejected=0,train=1,val=1,test=0,targets=0))
        self.assertEqual(audit['candidate_split_counts'],dict(train=1,val=1,test=0))
        self.assertEqual(audit['declared_length_bounds'],dict(min_residues=2,max_residues=4))

    def test_audit_can_export_test_targets_without_length_freeze_or_training(self):
        receipt,a,out=self.run_case(manifest([self.source()]),export_test_targets=True)
        self.assertEqual(receipt['schema'],'joint-denovo-audit-receipt-v1')
        self.assertEqual(receipt['counts']['targets'],1)
        self.assertIsNone(receipt['min_residues']);self.assertIsNone(receipt['max_residues'])
        self.assertIsNone(a['declared_length_bounds'])
        self.assertFalse(receipt['training_ready']);self.assertIsNone(receipt['artifacts']['training_manifest'])
        self.assertTrue((out/'target-manifest.json').exists())

    def test_build_refuses_audit_only_export_flag(self):
        with self.assertRaisesRegex(ValueError,'audit-only'):
            self.run_case(manifest([self.source()]),mode='build',min_residues=2,max_residues=4,export_test_targets=True)

    def test_observed_sequence_overlap_cannot_be_hidden_by_declaration(self):
        a=self.source(split='train',index=0);b=self.source(cif_fixture(ligand_shift=500.),split='val',index=1)
        seqs={a['source_id']:[dict(exact_sequence_sha256='a'*64,observed_sequence_sha256='c'*64)],
              b['source_id']:[dict(exact_sequence_sha256='b'*64,observed_sequence_sha256='c'*64)]}
        self.assertEqual([c['kind'] for c in split_conflicts([a,b],seqs)],['receptor-observed-sequence'])

    def test_provenance_serialization_budget_failure_is_not_chemical_rejection(self):
        with patch('cyclopeptide.data.joint_dataset._write',side_effect=RuntimeError('artifact serialization byte budget exceeded')):
            with self.assertRaisesRegex(RuntimeError,'serialization byte budget'):
                self.run_case(manifest([self.source()]))
        self.assertFalse((self.root/'out/receipt.json').exists())

    def test_trust_required(self):
        with self.assertRaisesRegex(ValueError,'trusted local'):prepare_dataset('not-opened',self.lib,self.root/'x')


if __name__=='__main__':unittest.main()
