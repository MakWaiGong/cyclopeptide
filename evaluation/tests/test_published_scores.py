import copy
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'evaluation/scripts/audit_published_scores.py'
HAS_INPUTS = all((ROOT / item['path']).is_file() for item in json.loads(
    (ROOT / 'data/manifests/cyclic_evidence_v1.json').read_text(encoding='utf-8'))['inputs'].values())
HAS_LIBS = all(importlib.util.find_spec(m) is not None for m in ('docx','openpyxl'))
if HAS_LIBS:
    spec = importlib.util.spec_from_file_location('audit_published_scores', SCRIPT)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)


@unittest.skipUnless(HAS_LIBS, 'requires python-docx and openpyxl')
class StatisticsChecks(unittest.TestCase):
    def setUp(self):
        self.tables = json.loads(audit.PUBLISHED.read_text(encoding='utf-8'))

    def test_numeric_conventions(self):
        self.assertIsNone(audit.number('-'))
        self.assertIsNone(audit.number('no contacts predicted'))
        self.assertEqual(audit.number('8,04'), 8.04)
        self.assertEqual(audit.number('0'), 0)
        for bad in ('NA', 'nan', '-1', 'inf'):
            with self.assertRaises(ValueError):
                audit.number(bad)

    def test_intersection_not_independent_dropping(self):
        rows={'x':(False,False,{'a':1, 'b':2}), 'y':(True,False,{'a':9, 'b':None})}
        s=audit.summarize(rows,['a','b'])
        self.assertEqual((s['n_common'],s['n_eligible']),(1,2))
        self.assertEqual((s['methods']['a']['mean_common'],s['methods']['a']['mean_observed']),(1,5))
        with self.assertRaises(ValueError):
            audit.summarize(rows,['a','b'],lambda entry:entry[0])

    def test_substituting_another_denominator_fails(self):
        self.tables['DC-Flow']['cofold']['final_per_target'] = 31
        with self.assertRaisesRegex(ValueError,'strict hit'):
            audit.table_checks(self.tables)

    def test_paired_difference_is_not_difference_of_medians(self):
        rows={i:(False,False,{'x':x,'y':y}) for i,(x,y) in enumerate([(0,1),(2,2),(3,10),(None,7)])}
        stats=audit.paired_diagnostic(rows,'x','y')
        self.assertEqual((stats['n'],stats['ties'],stats['left_lower']),(3,1,2))
        self.assertEqual(stats['median_difference'],-1)
        self.assertEqual(stats['delete_one_mean_range'],[-4.0,-0.5])

    def test_one_candidate_not_two_different_winners(self):
        checks=audit.table_checks(self.tables)
        self.assertEqual(checks['Geo_joint_difference_pp']['Head-to-tail'],5.38)
        self.tables['GeoCycler']['rows'][0][-1] = 99
        with self.assertRaisesRegex(ValueError,'joint event'):
            audit.table_checks(self.tables)

    def test_groups_not_pooled_as_independent(self):
        checks=audit.table_checks(self.tables)
        self.assertAlmostEqual(checks['RF_PepTune_parent_weighted_difference_pp'],8700/334,places=4)
        self.assertAlmostEqual(checks['RF_PepTune_target_weighted_difference_pp'],100*(10/26+4/17+73/291)/3,places=4)
        self.assertFalse(checks['DC_direct_outside_rounding_envelope'])
        self.assertEqual(len(checks['DC_cofold_recomputed_method_guide_post_hits_denominator_pct']),10)


@unittest.skipUnless(HAS_INPUTS and HAS_LIBS, 'requires the two archived inputs and Office readers')
class SourceTableChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report=audit.run()

    def test_digest_guard(self):
        spec=copy.copy(json.loads(audit.MANIFEST.read_text(encoding='utf-8'))['inputs']['cabs'])
        spec['sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'input changed'):
            audit.verify_source(spec)

    def test_case_reuse_and_overlap(self):
        c=self.report['cabs']
        self.assertEqual((c['S12_flagged'],c['S13_flagged'],c['S13_alt'],c['S13_overlap_with_S12']),(18,15,4,21))
        self.assertEqual([g['n_common'] for g in c['groups'].values()],[32,28,10,18,24,21,17,3])
        self.assertEqual(self.report['model_runs'],0)

    def test_manual_audit_of_footers(self):
        c=self.report['cabs']
        self.assertAlmostEqual(c['S12_contacts_published_fallback_mean'],4.06,places=2)
        self.assertEqual([x['method'] for x in c['footer_differences']],['CABS-flex contacts','MODPEP2.0'])
        self.assertAlmostEqual(c['groups']['S13_nine']['methods']['MODPEP2.0']['mean_common'],7.378095)

    def test_original_study_top100(self):
        t=self.report['tao']['Table S3']
        v=t['budget_rows']['Top100']
        self.assertEqual((v['n'],v['within_cutoff'],v['on_cutoff']),(193,157,0))
        self.assertAlmostEqual(v['mean_cRMSD'],1.66,places=2)
        self.assertAlmostEqual(v['pct'],81.35,places=2)
        self.assertEqual(t['shared_accessions_with_cabs'],4)
        self.assertEqual(self.report['tao']['Table S4']['budget_rows']['Top100']['within_cutoff'],7)


if __name__ == '__main__':
    unittest.main()
