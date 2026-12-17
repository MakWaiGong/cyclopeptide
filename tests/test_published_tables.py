import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cyclopeptide.evaluation.assets import inventory
from cyclopeptide.evaluation.published import published
from cyclopeptide.evaluation.reported import check_tables, reported

HAS_TABLES = all((ROOT / v['path']).is_file() for v in inventory(ROOT)['tables'].values())
HAS_READERS = all(importlib.util.find_spec(m) for m in ('docx', 'openpyxl'))


class ReportedTables(unittest.TestCase):
    def test_aggregation_is_explicit(self):
        checks = reported(ROOT)['checks']
        parents = checks['RF-PepTune']
        self.assertAlmostEqual(parents['parent_weighted_diff_pp'], 26.0479, places=4)
        self.assertAlmostEqual(parents['group_weighted_diff_pp'], 29.02562, places=4)
        self.assertEqual(checks['DC-Flow']['direct_per_setting'], 2976)
        self.assertEqual(checks['DC-Flow']['cofold_final_per_setting'], 384)
        self.assertEqual(len(checks['DC-Flow']['cofold_hit_fraction']), 10)
        self.assertAlmostEqual(checks['GeoCycler_joint_diff_pp']['Head-to-tail'], 5.38)
        self.assertEqual(checks['nominal_raw_per_method_not_pooled'], {'CPSea':5600, 'FAR-DPO':5600})

    def test_corrupt_count_or_joint_rate_cannot_pass(self):
        data = (ROOT / 'data/manifests/reported-v1.json').read_bytes()
        for mutation in [lambda d: d['DC-Flow']['cofold'].update(final_per_target=31),
                         lambda d: d['DC-Flow']['direct']['rows'].pop(),
                         lambda d: d['FAR-DPO']['jq'].clear(),
                         lambda d: d['GeoCycler']['rows'].clear(),
                         lambda d: d['GeoCycler']['rows'][0].__setitem__(-1, 99),
                         lambda d: d['RF-PepTune']['pooled'].__setitem__(0, 333)]:
            table = json.loads(data)
            mutation(table)
            with self.assertRaises(ValueError):
                check_tables(table)


@unittest.skipUnless(HAS_TABLES and HAS_READERS, 'requires verified supplements plus tables extra')
class PublishedTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        result = published(ROOT)
        cls.series, cls.audit = result['series'], result['audit']

    def test_highfold_common_63_not_two_independent_cohorts(self):
        self.assertEqual(self.audit['highfold']['same_ids_2024_2025'], 63)
        self.assertEqual(self.audit['highfold']['2024_HighFold_rank1_below_1.5'], 37)
        self.assertEqual(self.audit['highfold']['2025_HighFold3_S5_below_1.5'], 44)
        scores = self.series['hf25.S5_S6']['methods']
        for m, value in [('HighFold3',1.338),('HelixFold',2.643),('ESMFold',2.982)]:
            self.assertAlmostEqual(scores[m]['common']['mean'], value, places=3)

    def test_confidence_and_oracle_not_pooled(self):
        first = self.series['hf24.rank1']['methods']['HighFold']['common']
        best = self.series['hf24.oracle5']['methods']['HighFold']['common']
        self.assertAlmostEqual(first['mean'],1.478,places=3)
        self.assertAlmostEqual(first['median'],1.058,places=3)
        self.assertAlmostEqual(best['mean'],1.376,places=3)

    def test_s4_is_diagnostic(self):
        self.assertEqual(self.audit['highfold']['S4_equal_cabs_contact_values_after_alias_mapping'],21)
        self.assertEqual(self.series['hf25.S4_diagnostic']['selection'],'audit_only')
        self.assertNotIn('paired', self.series['hf25.S4_diagnostic'])

    def test_cabs_known_training_overlap_and_missing(self):
        self.assertEqual(self.audit['cabs']['S12_APPTEST_training_flags'],18)
        self.assertEqual(self.series['cabs.S11']['n_common'],32)
        self.assertEqual(self.series['cabs.S12_six']['n_common'],24)
        self.assertEqual(self.series['cabs.S13_filtered']['n_common'],3)
        self.assertAlmostEqual(self.audit['cabs']['S12_contacts_with_author_fallback'],4.06,places=2)
        paired = self.series['cabs.S12_unflagged']['paired']
        self.assertEqual((paired['left_lower'],paired['right_lower']),(5,5))
        self.assertAlmostEqual(paired['median'],.03)

    def test_tao_thresholds_and_budgets(self):
        stats = self.series['tao.S3']['methods']['Top100']
        self.assertEqual(stats['n_within'],157)
        self.assertAlmostEqual(stats['common']['mean'],1.66,places=2)
        self.assertAlmostEqual(stats['within_fraction']*100,81.35,places=2)
        self.assertEqual(self.series['tao.S4']['methods']['Top100']['n_within'],7)
