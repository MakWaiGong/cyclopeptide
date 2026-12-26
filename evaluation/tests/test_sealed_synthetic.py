import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.src.aggregation.comparison import canonical, digest, task_id
from evaluation.src.validators.sealed_synthetic import _preflight, batch_id, build, verify


def encode(value):
    return json.dumps(value, sort_keys=True).encode('utf-8')


class SealedSyntheticTests(unittest.TestCase):
    def setUp(self):
        self.truth = {'schema': 'cycle-truth/v2', 'values': {'case1': 10, 'case2': 5}}
        self.task = dict(schema='cycle-task/v2', benchmark='demo', split='test',
                         cases=['case1', 'case2'], evidence='synthetic', kind='prediction',
                         input_policy='blind', selection='fixed', metric_version='v1',
                         reference_sha256=digest(canonical(self.truth)), split_sha256='b' * 64,
                         budget=dict(count=1, unit='samples', seconds_per_case=10),
                         primary='mean', metric='absolute_error', unit='u', below={'one': 1})
        self.task_bytes = encode(self.task)
        self.task_stamp = task_id(self.task)
        self.subs = []
        for method, values in [('A', [9, 5]), ('B', [10, 4])]:
            rows = [dict(case=c, status='ok', prediction=v, elapsed_s=1)
                    for c, v in zip(self.task['cases'], values)]
            self.subs.append(dict(schema='cycle-submission/v2', task_id=self.task_stamp,
                                  method=method, version='v1', rows=rows, exposure='unknown',
                                  run_sha256='c' * 64, weights_sha256=None, config_sha256='d' * 64))
        self.raw = [encode(s) for s in self.subs]
        self.kw = dict(expected_task=self.task_stamp,
                       expected_batch=batch_id(self.task_bytes, self.raw, 'A', expected_task=self.task_stamp),
                       truth_bytes=encode(self.truth))

    def make(self, task=None, subs=None, baseline='A', **kw):
        return build(self.task_bytes if task is None else task, self.raw if subs is None else subs,
                     baseline, **dict(self.kw, **kw))

    def test_build_and_verify_all_bytes(self):
        files = self.make()
        self.assertEqual(set(files), {'comparison.csv', 'report.md', 'result.json'})
        result = json.loads(files['result.json'])
        self.assertEqual(result['truth_independence'], 'not_verified')
        self.assertEqual(result['scoring'], 'separate_numeric_truth')
        self.assertIn('ordering not verified', result['integrity_scope'])
        self.assertEqual(result['outputs'], {k: digest(v) for k, v in files.items() if k != 'result.json'})
        self.assertTrue(verify(files, self.task_bytes, self.raw, 'A',
                               expected_result=digest(files['result.json']), **self.kw))
        for name in files:
            altered = dict(files, **{name: files[name] + b' '})
            with self.subTest(name=name), self.assertRaises(ValueError):
                verify(altered, self.task_bytes, self.raw, 'A',
                       expected_result=digest(files['result.json']), **self.kw)
        with self.assertRaises(ValueError):
            verify(files, self.task_bytes, self.raw, 'A', expected_result='0' * 64, **self.kw)
        with self.assertRaises(ValueError):
            verify(dict(files, extra=b''), self.task_bytes, self.raw, 'A',
                   expected_result=digest(files['result.json']), **self.kw)

    def test_changed_task_submission_baseline_and_truth_fail(self):
        changed_task = dict(self.task, selection='changed')
        altered = copy.deepcopy(self.subs)
        altered[1]['rows'][0]['prediction'] = 99
        for kwargs in (dict(task=encode(changed_task)), dict(subs=[self.raw[0], encode(altered[1])]),
                       dict(subs=[self.raw[0] + b' ', self.raw[1]]), dict(baseline='B'),
                       dict(truth_bytes=encode(dict(self.truth, values={'case1': 9, 'case2': 5})))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.make(**kwargs)

    def test_duplicate_keys_methods_and_missing_digest_fail(self):
        duplicate = b'{"method":"A","method":"B"}'
        for subs in ([duplicate, self.raw[1]], [self.raw[0], self.raw[0]]):
            with self.assertRaises(ValueError):
                self.make(subs=subs)
        with self.assertRaises(ValueError):
            self.make(expected_batch='')
        with self.assertRaises(ValueError):
            self.make(expected_task='0' * 64)
        with self.assertRaises(ValueError):
            self.make(task=self.task_bytes.replace(b'"schema":', b'"schema":"duplicate","schema":'))

    def test_only_synthetic_and_no_archive_bypass(self):
        for evidence in ('observed', 'published'):
            t = dict(self.task, evidence=evidence)
            with self.subTest(evidence=evidence), self.assertRaisesRegex(ValueError, 'only synthetic'):
                batch_id(encode(t), self.raw, 'A', expected_task=digest(canonical(t)))

    def test_own_gate_rejects_observed_with_permissive_task_id(self):
        observed = dict(self.task, evidence='observed')
        stamp = digest(canonical(observed))
        with patch('evaluation.src.validators.sealed_synthetic.task_id', return_value=stamp) as permissive:
            with self.assertRaisesRegex(ValueError, 'only synthetic evidence'):
                batch_id(encode(observed), self.raw, 'A', expected_task=stamp)
            permissive.assert_not_called()
            with self.assertRaisesRegex(ValueError, 'only synthetic evidence'):
                self.make(task=encode(observed), expected_task=stamp)
            permissive.assert_not_called()

    def test_batch_excludes_truth_and_order_of_submissions(self):
        self.assertEqual(self.kw['expected_batch'], batch_id(self.task_bytes, list(reversed(self.raw)),
                                                             'A', expected_task=self.task_stamp))
        self.assertEqual(self.make(), self.make(subs=list(reversed(self.raw))))
        # Byte representation of truth may differ, but its canonical semantic hash must match.
        different_bytes = json.dumps(self.truth, separators=(',', ':')).encode('utf-8')
        self.assertNotEqual(different_bytes, self.kw['truth_bytes'])
        self.assertNotEqual(self.make(), self.make(truth_bytes=different_bytes))

    def test_incomplete_batch_rejected_before_truth(self):
        incomplete = copy.deepcopy(self.subs)
        incomplete[1]['rows'] = []
        raw = [encode(s) for s in incomplete]
        with patch('evaluation.src.validators.sealed_synthetic.report_files') as report:
            with self.assertRaisesRegex(ValueError, 'incomplete ledger'):
                batch_id(self.task_bytes, raw, 'A', expected_task=self.task_stamp)
        report.assert_not_called()

    def test_prediction_envelopes_rows_and_budget_are_preflighted(self):
        bad = []
        def add(change):
            subs = copy.deepcopy(self.subs)
            change(subs[1])
            bad.append(subs)
        add(lambda s: s.update(schema='wrong'))
        add(lambda s: s.update(version=''))
        add(lambda s: s.update(exposure='unverified'))
        add(lambda s: s.update(config_sha256=None))
        add(lambda s: s.update(extra='unexpected'))
        add(lambda s: s['rows'].append(copy.deepcopy(s['rows'][0])))
        add(lambda s: s['rows'][0].update(case='unplanned'))
        add(lambda s: s['rows'][0].update(status='unknown'))
        add(lambda s: s['rows'][0].update(status='error'))
        add(lambda s: s['rows'][0].update(prediction=True))
        add(lambda s: s['rows'][0].update(prediction=1e101))
        add(lambda s: s['rows'][0].update(elapsed_s=-1))
        add(lambda s: s['rows'][0].update(elapsed_s=11))
        add(lambda s: s['rows'][0].update(extra=1))
        for subs in bad:
            with self.subTest(submission=subs[1]), self.assertRaises(ValueError):
                batch_id(self.task_bytes, [encode(s) for s in subs], 'A', expected_task=self.task_stamp)

    def test_prediction_preflight_does_not_guarantee_actual_error(self):
        task = dict(self.task, metric='squared_error')
        task_bytes = encode(task)
        stamp = task_id(task)
        subs = copy.deepcopy(self.subs)
        for sub in subs:
            sub['task_id'] = stamp
            sub['rows'][0]['prediction'] = 1e100
        raw = [encode(s) for s in subs]
        sealed = batch_id(task_bytes, raw, 'A', expected_task=stamp)
        with self.assertRaises(ValueError):
            build(task_bytes, raw, 'A', expected_task=stamp, expected_batch=sealed,
                  truth_bytes=encode(self.truth))

    def test_preflight_does_not_mutate_parsed_inputs(self):
        task, subs = copy.deepcopy(self.task), copy.deepcopy(self.subs)
        before = copy.deepcopy((task, subs))
        _preflight(task, subs, 'A')
        self.assertEqual((task, subs), before)
        subs[1]['rows'].append(copy.deepcopy(subs[1]['rows'][0]))
        before = copy.deepcopy((task, subs))
        with self.assertRaises(ValueError):
            _preflight(task, subs, 'A')
        self.assertEqual((task, subs), before)

    def test_nonprediction_validation_including_ensemble_matrix_and_budget(self):
        base = {k: v for k, v in self.task.items() if k not in ('metric', 'unit', 'below')}
        examples = [
            (dict(base, kind='errors', metric='err', unit='u', below={}),
             [dict(case=c, status='ok', value=1, elapsed_s=1) for c in self.task['cases']]),
            (dict(base, kind='scalar', metric='val', unit='u', direction='higher'),
             [dict(case=c, status='ok', value=-1, elapsed_s=1) for c in self.task['cases']]),
            (dict(base, kind='events', primary='joint_all', gates=['g'], k=[1], attempts=1),
             [dict(case=c, status='ok', attempt=1, checks={'g': True}, elapsed_s=1)
              for c in self.task['cases']]),
            (dict(base, kind='ensemble', primary='cov_r', metric='distance', unit='u', threshold=1,
                  sizes=[[1, 1], [1, 1]]),
             [dict(case=c, status='ok', distances=[[1]], elapsed_s=1) for c in self.task['cases']]),
        ]
        for task, rows in examples:
            stamp = task_id(task)
            subs = [dict(s, task_id=stamp, rows=copy.deepcopy(rows)) for s in self.subs]
            before = copy.deepcopy((task, subs))
            _preflight(task, subs, 'A')
            self.assertEqual((task, subs), before)
            self.assertEqual(len(batch_id(encode(task), [encode(s) for s in subs], 'A',
                                          expected_task=stamp)), 64)
            broken = copy.deepcopy(subs)
            broken[1]['rows'].append(copy.deepcopy(broken[1]['rows'][0]))
            with self.subTest(kind=task['kind']), self.assertRaisesRegex(ValueError, 'duplicate planned slot'):
                batch_id(encode(task), [encode(s) for s in broken], 'A', expected_task=stamp)
            if task['kind'] == 'ensemble':
                for matrix in ([], [[1], [2, 3]], [[-1]], [[1, 2]]):
                    broken = copy.deepcopy(subs)
                    broken[1]['rows'][0]['distances'] = matrix
                    with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                        batch_id(encode(task), [encode(s) for s in broken], 'A', expected_task=stamp)

    def test_nonimmutable_and_nonfinite_inputs_rejected(self):
        with self.assertRaises(ValueError):
            self.make(task=bytearray(self.task_bytes))
        with self.assertRaises(ValueError):
            self.make(truth_bytes=b'{"x":NaN}')


if __name__ == '__main__':
    unittest.main()
