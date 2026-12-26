import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data_pipeline.src.deduplication.split_audit import audit_splits


class SplitAuditTests(unittest.TestCase):
    def test_disjoint_groups_and_duplicates(self):
        report = audit_splits({'train': ['a', 'a', 'b'],
                               'validation': ['c'], 'test': ['d']})
        self.assertEqual(report['status'], 'verified_disjoint')
        self.assertEqual(report['splits']['train']['record_count'], 3)
        self.assertEqual(report['splits']['train']['unique_group_count'], 2)
        self.assertEqual(report['splits']['train']['duplicate_record_count'], 1)
        self.assertEqual(report['splits']['train']['duplicate_groups'], {'a': 2})
        self.assertEqual(report['pairs']['train__test']['by_split']['train']['observed_record_fraction'], 0)
        json.dumps(report)

    def test_pair_and_three_way_overlap_with_record_and_group_denominators(self):
        report = audit_splits({'train': ['a', 'a', 'b', 'c'],
                               'validation': ['a', 'x', 'x'], 'test': ['a', 'c', 'z']})
        self.assertEqual(report['status'], 'leakage_detected')
        self.assertEqual(report['three_way_overlapping_group_ids'], ['a'])
        self.assertEqual(report['any_pair_overlapping_group_ids'], ['a', 'c'])
        pair = report['pairs']['train__validation']
        self.assertEqual(pair['overlapping_group_ids'], ['a'])
        self.assertEqual(pair['by_split']['train']['overlapping_records'], 2)
        self.assertEqual(pair['by_split']['train']['known_id_records_denominator'], 4)
        self.assertEqual(pair['by_split']['train']['observed_record_fraction'], 0.5)
        self.assertEqual(pair['by_split']['train']['observed_group_fraction'], 1 / 3)
        self.assertEqual(report['any_pair_by_split']['train']['overlapping_records'], 3)
        self.assertEqual(report['any_pair_by_split']['validation']['overlapping_records'], 1)
        test_overlap = report['test_vs_train_validation']
        self.assertEqual(test_overlap['overlapping_group_ids'], ['a', 'c'])
        self.assertEqual(test_overlap['test_known_group_count'], 3)
        self.assertEqual(test_overlap['observed_test_group_fraction'], 2 / 3)

    def test_missing_empty_and_unprovided_do_not_claim_clean(self):
        report = audit_splits({'train': ['a', None, '', '  '], 'validation': [], 'test': None})
        self.assertEqual(report['status'], 'unverifiable')
        self.assertEqual(report['splits']['train']['missing_id_count'], 3)
        self.assertTrue(report['splits']['validation']['provided'])
        self.assertFalse(report['splits']['test']['provided'])
        self.assertIsNone(report['pairs']['train__validation']['by_split']['validation']['observed_record_fraction'])
        self.assertEqual(audit_splits({})['status'], 'unverifiable')

    def test_partial_observed_leak_is_not_hidden(self):
        report = audit_splits({'train': ['a', None], 'validation': ['a'], 'test': []})
        self.assertEqual(report['status'], 'leakage_detected')
        self.assertEqual(report['pairs']['train__validation']['status'], 'leakage_detected')
        self.assertEqual(report['pairs']['validation__test']['status'], 'unverifiable')
        self.assertEqual(report['fraction_scope'], 'observed_known_ids_only')
        self.assertFalse(report['splits']['train']['complete'])
        self.assertIsNone(report['test_vs_train_validation']['observed_test_group_fraction'])

    def test_test_union_counts_unique_groups_and_incomplete_status(self):
        report = audit_splits({'train': ['a'], 'validation': ['a'],
                               'test': ['a', 'a', 'b', None]})
        result = report['test_vs_train_validation']
        self.assertEqual(result['overlapping_group_count'], 1)
        self.assertEqual(result['test_known_group_count'], 2)
        self.assertEqual(result['observed_test_group_fraction'], .5)
        self.assertEqual(result['status'], 'leakage_detected')
        self.assertEqual(result['fraction_scope'], 'observed_known_test_groups_only')
        result = audit_splits({'train': ['x'], 'validation': ['y'],
                               'test': ['a', None]})['test_vs_train_validation']
        self.assertEqual(result['observed_test_group_fraction'], 0)
        self.assertEqual(result['status'], 'unverifiable')

    def test_literal_identity_only_and_no_filename_heuristic(self):
        report = audit_splits({'train': ['foo.pdb', ' A'],
                               'validation': ['foo.cif', 'A'], 'test': ['a']})
        self.assertEqual(report['status'], 'verified_disjoint')

    def test_invalid_inputs_fail_instead_of_coercion(self):
        for splits in (None, [], 'train'):
            with self.subTest(splits=splits), self.assertRaises(TypeError):
                audit_splits(splits)
        for bad in ('abc', b'abc', {'a': 1}, [1], [True], [float('nan')]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                audit_splits({'train': bad})
        with self.assertRaises(ValueError):
            audit_splits({'val': ['a']})

    def test_generator_is_consumed_once(self):
        report = audit_splits({name: iter([name]) for name in ('train', 'validation', 'test')})
        self.assertEqual(report['status'], 'verified_disjoint')
        self.assertEqual(report['splits']['train']['record_count'], 1)


if __name__ == '__main__':
    unittest.main()
