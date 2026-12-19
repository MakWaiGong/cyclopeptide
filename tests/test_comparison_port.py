import copy
import csv
import io
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cyclopeptide.evaluation.comparison import canonical, compare, digest, report_files, task_id
from cyclopeptide.evaluation.metrics import paired_difference, paired_difference_v2
from cyclopeptide.evaluation.protocol import evaluate, plan_id


def task(kind='errors', cases=None, **extra):
    common = dict(schema='cycle-task/v2', benchmark='demo', split='test',
                  cases=cases or ['c1', 'c2', 'c3', 'c4'], evidence='synthetic', kind=kind,
                  input_policy='blind', selection='fixed', metric_version='v1',
                  reference_sha256='a'*64, split_sha256='b'*64,
                  budget=dict(count=1, unit='samples', seconds_per_case=10), primary='mean')
    if kind in ('errors', 'prediction'):
        common.update(metric='absolute_error', unit='u', below={'one': 1})
    elif kind == 'scalar':
        common.update(metric='score', unit='u', direction='higher')
    elif kind == 'events':
        common.update(primary='joint_all', attempts=2, k=[1, 2], gates=['a', 'b', 'c'],
                      budget=dict(count=2, unit='samples', seconds_per_case=10))
    else:
        common.update(metric='distance', unit='u', threshold=1, sizes=[[2, 2] for _ in common['cases']],
                      primary='cov_r', budget=dict(count=2, unit='samples', seconds_per_case=10))
    common.update(extra)
    return common


def submission(t, method, values):
    field = {'events': 'checks', 'prediction': 'prediction', 'ensemble': 'distances'}.get(t['kind'], 'value')
    rows = []
    for case, value in zip(t['cases'], values, strict=True):
        for i, v in enumerate(value if t['kind'] == 'events' else [value], 1):
            row = dict(case=case, status='no_output' if v is None else 'ok', elapsed_s=1, **{field: v})
            if t['kind'] == 'events':
                row['attempt'] = i
            rows.append(row)
    return dict(schema='cycle-submission/v2', task_id=task_id(t), method=method, version='v1', rows=rows,
                exposure='unknown', run_sha256='c'*64, weights_sha256=None, config_sha256='d'*64)


class ComparisonPortTests(unittest.TestCase):
    def test_threshold_full_denominator_pairing_and_report(self):
        t = task(primary='below_one')
        subs = [submission(t, m, values) for m, values in
                [('A', [.5, None, 3, None]), ('B', [None, .2, 2, None]), ('C', [1, 2, None, None])]]
        r = compare(t, subs, 'A')
        self.assertEqual((r['scoring'], r['truth_independence']), ('measured_inputs', 'not_applicable'))
        self.assertEqual(r['measurement_coverage'], dict(definition='all_planned_slots_ok',
            methods={'A': 2, 'B': 2, 'C': 2}, all_methods=0, paired_vs_baseline={'B': 1, 'C': 1}))
        threshold = r['endpoints']['below_one']
        self.assertEqual((threshold['n_common'], threshold['methods']['A']['observed']['mean']), (4, .25))
        self.assertEqual(threshold['denominator_semantics'], 'planned_cases_failures_zero')
        self.assertEqual(r['paired'][0]['n'], 4)
        self.assertEqual(r['endpoints']['mean']['n_common'], 0)
        self.assertEqual(r['endpoints']['mean']['methods']['A']['observed']['n'], 2)
        files = report_files(r)
        row = next(x for x in csv.DictReader(io.StringIO(files['comparison.csv'].decode('utf-8-sig')))
                   if x['method'] == 'B' and x['endpoint'] == 'below_one')
        self.assertEqual((row['statistical_paired_n'], row['paired_fully_measured_cases']), ('4', '1'))
        self.assertIn('这些统计数不是实际有值数', files['report.md'].decode('utf8'))
        self.assertNotIn('c1', json.dumps(r))
        self.assertNotIn(b'c1', b''.join(files.values()))
        self.assertEqual(r, compare(t, list(reversed(subs)), 'A'))

    def test_failed_threshold_and_disjoint_continuous_pairs(self):
        t = task(cases=['x', 'y'], primary='below_one')
        r = compare(t, [submission(t, 'A', [None, None]), submission(t, 'B', [None, None])], 'A')
        self.assertEqual(r['endpoints']['below_one']['methods']['A']['observed']['mean'], 0)
        self.assertEqual((r['paired'][0]['n'], r['measurement_coverage']['all_methods']), (2, 0))
        self.assertEqual((r['paired'][0]['estimate'], r['paired'][0]['ci95']), (0, [0, 0]))
        self.assertEqual(r['endpoints']['below_one']['methods']['A']['coverage'], 1)
        self.assertEqual(r['measurement_coverage']['paired_vs_baseline']['B'], 0)
        self.assertIn('即使差值和区间均为零，也不能说明已测效果相同', report_files(r)['report.md'].decode('utf8'))
        self.assertIsNone(r['accounting']['A']['cutoffs']['one']['rate_observed'])
        t['primary'] = 'mean'
        r = compare(t, [submission(t, 'A', [1, None]), submission(t, 'B', [None, 2])], 'A')
        self.assertEqual(r['paired'][0]['n'], 0)
        self.assertIsNone(r['paired'][0]['estimate'])

    def test_events_all_slots_coverage_and_joint_same_attempt(self):
        t = task(kind='events', cases=['x', 'y'])
        yes, no = dict(a=True, b=True, c=True), dict(a=True, b=False, c=True)
        a = submission(t, 'A', [[yes, None], [no, yes]])
        b = submission(t, 'B', [[None, yes], [None, None]])
        r = compare(t, [a, b], 'A')
        self.assertEqual(r['endpoints']['joint_all']['methods']['A']['observed']['mean'], .5)
        self.assertEqual(r['accounting']['A']['covered_cases'], 2)
        self.assertEqual(r['measurement_coverage']['methods'], {'A': 1, 'B': 0})
        self.assertEqual(r['paired'][0]['n'], 2)
        self.assertEqual(r['measurement_coverage']['paired_vs_baseline']['B'], 0)
        self.assertEqual(r['endpoints']['joint_all']['methods']['B']['coverage'], 1)
        self.assertEqual(r['endpoints']['first_2']['methods']['B']['observed']['mean'], .5)
        self.assertEqual(r['endpoints']['first_2']['methods']['B']['observed']['n'], 2)
        text = report_files(r)['report.md'].decode('utf8')
        self.assertIn('失败槽记作未达标，不把部分失败的整个案例归零', text)
        self.assertIn('coverage 反映统计值覆盖，不是测量覆盖', text)

    def test_signed_prediction_and_ensemble(self):
        t = task(kind='scalar', cases=['x', 'y'])
        r = compare(t, [submission(t, 'A', [-3, -1]), submission(t, 'B', [0, 2])], 'A')
        self.assertEqual(r['paired'][0]['ci95'], [3, 3])
        truth = dict(schema='cycle-truth/v2', values={'x': 10, 'y': -4})
        t = task(kind='prediction', cases=['x', 'y'], reference_sha256=digest(canonical(truth)))
        subs = [submission(t, 'A', [9, -1]), submission(t, 'B', [10, -2])]
        r = compare(t, subs, 'A', truth=truth)
        self.assertEqual((r['scoring'], r['truth_independence']), ('separate_numeric_truth', 'not_verified'))
        files = report_files(r)
        self.assertIn('真值独立性未核验', files['report.md'].decode('utf8'))
        csv_rows = list(csv.DictReader(io.StringIO(files['comparison.csv'].decode('utf-8-sig'))))
        self.assertTrue(csv_rows)
        self.assertTrue(all(row['truth_independence'] == 'not_verified' for row in csv_rows))
        self.assertEqual(r['endpoints']['mean']['methods']['A']['observed']['mean'], 2)
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            compare(t, subs, 'A', truth=dict(truth, values={'x': 0, 'y': -4}))
        t = task(kind='ensemble', cases=['x'])
        matrix = [[0, 2], [1, 3]]
        r = compare(t, [submission(t, 'A', [matrix]), submission(t, 'B', [matrix])], 'A')
        self.assertEqual(r['endpoints']['cov_p']['methods']['A']['observed']['mean'], .5)
        with self.assertRaisesRegex(ValueError, 'matrix budget'):
            compare(t, [submission(t, 'A', [matrix]), submission(t, 'B', [[[0]]])], 'A')

    def test_rejections_and_fingerprints(self):
        t = task(cases=['x'])
        subs = [submission(t, 'A', [1]), submission(t, 'B', [2])]
        self.assertNotEqual(task_id(t), task_id(dict(t, split='other')))
        with self.assertRaisesRegex(ValueError, 'does not match'):
            compare(dict(t, split='other'), subs, 'A')
        for change in ({'elapsed_s': 11}, {'value': -1}, {'case': 'unknown'}, {'value': True}):
            invalid = copy.deepcopy(subs)
            invalid[0]['rows'][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(t, invalid, 'A')
        with self.assertRaisesRegex(ValueError, "published.*not supported"):
            compare(dict(t, evidence='published'), subs, 'A', _archive=True)
        with self.assertRaisesRegex(ValueError, 'archive replay is not supported'):
            compare(t, subs, 'A', _archive=True)
        p = paired_difference([{'A': x, 'B': 0} for x in [1e18, 1, 3]], 'A', 'B')
        self.assertEqual(p['delete_one_range'][0], 0)

    def test_v1_legacy_range_and_v2_stable_range(self):
        rows = [{'A': x, 'B': 0} for x in [1e18, 1, 3]]
        self.assertEqual(paired_difference(rows, 'A', 'B')['delete_one_range'][0], 0)
        self.assertEqual(paired_difference_v2(rows, 'A', 'B')['delete_one_range'][0], 2)
        t = task(cases=['x', 'y', 'z'])
        result = compare(t, [submission(t, 'A', [0, 0, 0]),
                             submission(t, 'B', [1e18, 1, 3])], 'A')
        self.assertEqual(result['paired'][0]['delete_one_range'][0], 2)

    def test_observed_unsealed_rows_are_always_rejected(self):
        t = task(cases=['x'])
        subs = [submission(t, 'A', [1]), submission(t, 'B', [2])]
        t['evidence'] = 'observed'
        # Reproduce the v2 task digest an external producer could have made;
        # neither this digest nor the claimed run digest seals row contents.
        for sub in subs:
            sub['task_id'] = digest(canonical(t))
        altered = copy.deepcopy(subs)
        altered[1]['rows'][0]['value'] = 99
        self.assertEqual(altered[1]['run_sha256'], subs[1]['run_sha256'])
        self.assertEqual(altered[1]['task_id'], subs[1]['task_id'])
        self.assertEqual({k: v for k, v in altered[1].items() if k != 'rows'},
                         {k: v for k, v in subs[1].items() if k != 'rows'})
        with self.assertRaisesRegex(ValueError, 'observed.*not supported'):
            task_id(t)
        for records in (subs, altered):
            for archive in (False, True):
                with self.subTest(altered=records is altered, archive=archive), \
                        self.assertRaisesRegex(ValueError, 'observed.*not supported'):
                    compare(t, records, 'A', _archive=archive)
        for archive in (False, True):
            with self.assertRaisesRegex(ValueError, 'published.*not supported'):
                compare(dict(t, evidence='published'), subs, 'A', _archive=archive)

    def test_v1_api_keeps_strict_gate_and_elapsed_contract(self):
        p = dict(schema='cycle-eval/v1', kind='events', benchmark='demo', split='test',
                 evidence='synthetic', methods={'A': 'v1'}, cases=['x'], attempts=1, k=[1], gates=['a', 'b'])
        row = dict(method='A', case='x', status='ok', attempt=1, elapsed_s=1, checks={'a': True, 'b': True})
        out = evaluate(p, dict(plan_id=plan_id(p), rows=[row]))
        self.assertEqual(out['methods']['A']['joint_all'], 1)
        with self.assertRaises(ValueError):
            plan_id(dict(p, gates=['a']))
        with self.assertRaises(ValueError):
            evaluate(p, dict(plan_id=plan_id(p), rows=[dict(row, elapsed_s=None)]))


if __name__ == '__main__':
    unittest.main()
