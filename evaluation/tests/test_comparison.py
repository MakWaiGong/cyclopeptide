import contextlib
import copy
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.src.validators.assets import inventory
from evaluation.src.cli import main
from evaluation.src.aggregation.diagnostic_comparison import canonical, compare, digest, highfold_replay, report_files, task_id
from evaluation.src.metrics.diagnostic_metrics import paired_difference
from evaluation.src.validators.diagnostic_protocol import evaluate, plan_id
from evaluation.src.aggregation.comparison import compare as upstream_compare, task_id as upstream_task_id
from evaluation.src.metrics.metrics import paired_difference as upstream_paired_difference

TASK = ROOT / 'evaluation/protocols/examples/comparison.example.json'
SUBS = [ROOT / f'evaluation/tests/fixtures/compare-{m}.json' for m in 'AB']
STAMP = '5277079c6a03817bd8e487d31dbcdee4b7c4bf16adc1dc146415de9cdbb88b36'


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.task = json.loads(TASK.read_bytes())
        self.subs = [json.loads(p.read_bytes()) for p in SUBS]

    def test_diagnostic_observed_never_changes_upstream_admission(self):
        task = dict(self.task, evidence='observed')
        stamp = task_id(task)
        submissions = [dict(sub, task_id=stamp) for sub in self.subs]
        result = compare(task, submissions, 'A')
        self.assertEqual(result['evaluation_scope'], 'diagnostic_only_not_formal_admission')
        self.assertIn('仅供诊断', report_files(result)['report.md'].decode('utf-8'))
        with self.assertRaisesRegex(ValueError, 'observed.*not supported'):
            upstream_task_id(task)
        with self.assertRaisesRegex(ValueError, 'observed.*not supported'):
            upstream_compare(task, submissions, 'A')
        rows = [dict(A=v, B=0) for v in [1e18, 1, 3]]
        self.assertNotEqual(upstream_paired_difference(rows, 'A', 'B')['delete_one_range'][0],
                            paired_difference(rows, 'A', 'B')['delete_one_range'][0])

    def test_published_replay_is_diagnostic_and_isolated(self):
        table = {'AfCycDesign': {'case-a': [1.0], 'case-b': [2.0]},
                 'HighFold': {'case-a': [0.8], 'case-b': [1.5]}}
        fake_docx = types.SimpleNamespace(Document=lambda stream: object())
        with patch.dict(sys.modules, {'docx': fake_docx}), \
             patch('evaluation.src.reporting.benchmark._checked', return_value={'tables': {'hf24': {'paper': 'source'}}}), \
             patch('evaluation.src.validators.assets.local_bytes', return_value=b'published-table'), \
             patch('evaluation.src.reporting.diagnostic_published.highfold_columns', return_value=table):
            result = highfold_replay(ROOT)
        self.assertEqual(result['evidence'], 'published')
        self.assertEqual(result['evaluation_scope'], 'diagnostic_only_not_formal_admission')
        self.assertEqual(result['n_cases'], 2)
        self.assertIsNone(result['accounting']['HighFold']['elapsed_s'])
        with self.assertRaisesRegex(ValueError, 'published.*not supported'):
            upstream_task_id(dict(self.task, evidence='published'))

    def test_v1_ledger_cli_and_published_keep_legacy_arithmetic(self):
        from evaluation.src.reporting.published import _series as legacy_series
        from evaluation.src.reporting.diagnostic_published import _series as diagnostic_series
        rows = [dict(A=value, B=0) for value in (1e18, 1, 3)]
        self.assertEqual(legacy_series(rows, 'error', 'test', ('A', 'B'))['paired']
                         ['delete_one_range'][0], 0)
        self.assertEqual(diagnostic_series(rows, 'error', 'test', ('A', 'B'))['paired']
                         ['delete_one_range'][0], 2)
        plan = dict(schema='cycle-eval/v1', kind='errors', benchmark='test', split='test',
                    evidence='observed', methods={'A': 'v1', 'B': 'v1'}, cases=['c1', 'c2', 'c3'],
                    metric='error', unit='unit', baseline='B')
        ledger = {'plan_id': plan_id(plan), 'rows': [
            dict(case=case, method=method, status='ok', elapsed_s=1, value=value)
            for case, row in zip(plan['cases'], rows, strict=True) for method, value in row.items()]}
        with tempfile.TemporaryDirectory() as tmp:
            plan_file, ledger_file = Path(tmp) / 'plan.json', Path(tmp) / 'ledger.json'
            plan_file.write_bytes(canonical(plan))
            ledger_file.write_bytes(canonical(ledger))
            args = ['--plan', str(plan_file), '--records', str(ledger_file)]
            outputs = []
            for command in ('ledger', 'diagnostic-ledger'):
                with contextlib.redirect_stdout(io.StringIO()) as stream:
                    self.assertEqual(main([command, *args]), 0)
                outputs.append(json.loads(stream.getvalue()))
        self.assertEqual(outputs[0]['paired_vs_baseline'][0]['delete_one_range'][0], 0)
        self.assertEqual(outputs[1]['paired_vs_baseline'][0]['delete_one_range'][0], 2)
        self.assertEqual(outputs[1]['evaluation_scope'], 'diagnostic_only_not_formal_admission')
        self.assertIn('diagnostic_metrics.py', outputs[1]['evaluator_sha256'])

    def numeric(self, values, *, kind='errors', **extra):
        task = {k: v for k, v in self.task.items() if k not in ('attempts', 'gates', 'k')}
        task.update(kind=kind, metric='demo', unit='units', primary='mean',
                    cases=[f'id{i}' for i in range(len(values[0]))])
        if kind == 'errors':
            task['below'] = {'one': 1}
        task.update(extra)
        files = []
        for i, vals in enumerate(values):
            rows = [dict(case=c, status='ok' if v is not None else 'no_output', elapsed_s=1,
                         **{'distances' if kind == 'ensemble' else 'value': v})
                    for c, v in zip(task['cases'], vals, strict=True)]
            files.append(dict(self.subs[0], method=chr(65+i), task_id=task_id(task), rows=rows))
        return compare(task, files, 'A')

    def test_old_and_new_ledger_agree_and_the_method_list_is_extensible(self):
        plan = json.loads((ROOT / 'evaluation/protocols/examples/example.plan.json').read_bytes())
        records = json.loads((ROOT / 'evaluation/tests/fixtures/example.records.json').read_bytes())
        self.assertEqual(task_id(self.task), STAMP)
        out = compare(self.task, self.subs, 'A')
        self.assertEqual(out['accounting'], evaluate(plan, records)['methods'])
        self.assertEqual(out['paired'][0]['estimate'], 0)
        self.assertEqual(out['paired'][0]['ci95'], [-.5, .5])
        self.assertEqual(out['endpoints']['first_1']['methods']['B']['common']['mean'], .5)
        third = dict(self.subs[1], method='new', version='v2')
        extended = compare(self.task, [third, *self.subs], 'A')
        self.assertEqual(extended['task_id'], STAMP)
        self.assertEqual(extended['paired'][0], out['paired'][0])
        self.assertEqual(out, compare(self.task, list(reversed(self.subs)), 'A'))
        self.assertNotIn('case1', json.dumps(out))
        for data in report_files(out).values():
            self.assertNotIn(b'case1', data)

    def test_single_and_three_gates_are_not_marginal_products(self):
        for gates in (['a'], ['a', 'b', 'c']):
            task = dict(self.task, gates=gates)
            files = copy.deepcopy(self.subs)
            for sub in files:
                sub['task_id'] = task_id(task)
                for row in sub['rows']:
                    if row['checks'] is not None:
                        row['checks'] = {g: row['checks'].get(g, False) for g in gates}
            out = compare(task, files, 'A')
            self.assertEqual(out['accounting']['A']['joint_count'], 2 if len(gates) == 1 else 0)
        old = json.loads((ROOT / 'evaluation/protocols/examples/example.plan.json').read_bytes())
        with self.assertRaises(ValueError):
            plan_id(dict(old, gates=['a']))

    def test_binding_and_no_synthetic_to_observed_relabel(self):
        for change in ({'input_policy': 'different'}, {'selection': 'other'}, {'metric_version': 'other'},
                       {'reference_sha256': 'a'*64}, {'split_sha256': 'b'*64}, {'cases': ['case2', 'case1']},
                       {'evidence': 'observed'}, {'budget': dict(self.task['budget'], seconds_per_case=4)}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'does not match'):
                compare(dict(self.task, **change), self.subs, 'A')
        with self.assertRaisesRegex(ValueError, 'archive replay'):
            compare(dict(self.task, evidence='published'), self.subs, 'A')
        for change in ({'method': 'A'}, {'exposure': 'maybe'}, {'version': ''}, {'run_sha256': 'bad'},
                       {'config_sha256': None}, {'weights_sha256': False}, {'extra': 3}, {'rows': []}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(self.task, [self.subs[0], dict(self.subs[1], **change)], 'A')
        with self.assertRaises(ValueError):
            compare(self.task, self.subs, 'absent')

    def test_strict_slots_budget_and_schema(self):
        for change in ({'primary': 'unknown'}, {'gates': []}, {'reference_sha256': 'invalid'},
                       {'budget': dict(self.task['budget'], count=3)}, {'unexpected': 'value'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                task_id(dict(self.task, **change))
        for change in ({'case': 'foreign'}, {'method': 'B'}, {'status': 'timeout'}, {'elapsed_s': None},
                       {'elapsed_s': 3}, {'elapsed_s': float('inf')}, {'attempt': 2}, {'coordinates': [1]}):
            files = copy.deepcopy(self.subs)
            files[0]['rows'][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(self.task, files, 'A')

    def test_common_pair_and_observed_denominators_are_distinct(self):
        result = self.numeric([[1, 3, 7, None], [0, 4, None, 1], [None, 3, 5, 8]])
        stats = result['endpoints']['mean']
        self.assertEqual((stats['n_common'], stats['methods']['A']['observed']['n']), (1, 3))
        self.assertEqual([p['n'] for p in result['paired']], [2, 2])
        self.assertEqual(result['paired'][0]['estimate'], 0)
        self.assertEqual(result['endpoints']['below_one']['methods']['B']['common']['mean'], .25)
        self.assertEqual(result['accounting']['B']['cutoffs']['one']['rate_observed'], 1/3)
        self.assertEqual(result['accounting']['A']['cutoffs']['one']['hits'], 0)
        self.assertEqual(result['endpoints']['mean']['direction'], 'lower')
        self.assertEqual(result['endpoints']['below_one']['direction'], 'higher')

    def test_threshold_failure_denominators_and_measurement_coverage_are_distinct(self):
        result = self.numeric([[.5, None, 3, None], [None, .2, 2, None], [1, 2, None, None]],
                              primary='below_one')
        stats = result['endpoints']['below_one']
        self.assertEqual(stats['denominator_semantics'], 'planned_cases_failures_zero')
        self.assertEqual((stats['n_common'], stats['methods']['A']['observed']['n']), (4, 4))
        self.assertEqual(stats['methods']['A']['observed']['mean'], .25)
        self.assertEqual(result['paired'][0]['n'], 4)
        self.assertEqual(result['measurement_coverage'], {
            'definition': 'all_planned_slots_ok', 'methods': {'A': 2, 'B': 2, 'C': 2},
            'all_methods': 0, 'paired_vs_baseline': {'B': 1, 'C': 1}})
        self.assertEqual(result['endpoints']['mean']['denominator_semantics'],
                         'successfully_measured_cases')
        self.assertEqual(result['endpoints']['mean']['n_common'], 0)

        files = report_files(result)
        rows = list(csv.DictReader(io.StringIO(files['comparison.csv'].decode('utf-8-sig'))))
        b = next(r for r in rows if r['method'] == 'B' and r['endpoint'] == 'below_one')
        self.assertEqual((b['observed_n'], b['common_n'], b['paired_n']), ('4', '4', '4'))
        self.assertEqual((b['statistical_n'], b['statistical_common_n'], b['statistical_paired_n']),
                         ('4', '4', '4'))
        self.assertEqual((b['fully_measured_cases'], b['all_methods_fully_measured_cases'],
                          b['paired_fully_measured_cases']), ('2', '0', '1'))
        self.assertEqual(b['denominator_semantics'], 'planned_cases_failures_zero')
        text = files['report.md'].decode('utf-8')
        self.assertIn('统计例数', text)
        self.assertIn('全部槽完成例数', text)
        self.assertIn('这些统计数不是实际有值数', text)
        self.assertNotIn('| 有值例数 |', text)
        self.assertNotIn('B 与参照没有双方全部槽完成的配对案例', text)

    def test_all_failed_threshold_is_zero_but_has_no_measured_cases(self):
        result = self.numeric([[None, None], [None, None]], primary='below_one')
        stats = result['endpoints']['below_one']
        self.assertEqual(stats['methods']['A']['observed']['mean'], 0)
        self.assertEqual(result['paired'][0]['n'], 2)
        self.assertEqual(result['measurement_coverage']['methods'], {'A': 0, 'B': 0})
        self.assertEqual(result['measurement_coverage']['all_methods'], 0)
        self.assertEqual(result['measurement_coverage']['paired_vs_baseline']['B'], 0)
        self.assertIsNone(result['accounting']['A']['cutoffs']['one']['rate_observed'])

    def test_event_coverage_requires_all_attempts_not_only_one_success(self):
        result = compare(self.task, self.subs, 'A')
        self.assertEqual(result['endpoints']['joint_all']['denominator_semantics'],
                         'planned_cases_failures_zero')
        self.assertEqual(result['measurement_coverage']['methods']['A'], 1)
        self.assertEqual(result['accounting']['A']['covered_cases'], 2)
        self.assertEqual(result['endpoints']['joint_all']['methods']['A']['observed']['n'], 2)
        self.assertEqual(result['endpoints']['joint_all']['methods']['A']['observed']['mean'], .25)

    def test_partial_event_failure_scores_slots_but_not_full_coverage(self):
        task = dict(self.task, cases=['case1'], primary='first_1')
        files = copy.deepcopy(self.subs)
        for sub in files:
            sub['task_id'] = task_id(task)
            sub['rows'] = [dict(case='case1', attempt=a, elapsed_s=.1,
                                status='ok' if sub['method'] == 'A' and a == 1 else 'timeout',
                                checks={'a': True, 'b': True} if sub['method'] == 'A' and a == 1 else None)
                           for a in (1, 2)]
        result = compare(task, files, 'A')
        self.assertEqual(result['endpoints']['joint_all']['methods']['A']['observed']['mean'], .5)
        self.assertEqual(result['endpoints']['random_1']['methods']['A']['observed']['mean'], .5)
        self.assertEqual(result['endpoints']['first_1']['methods']['A']['observed']['mean'], 1)
        self.assertEqual(result['endpoints']['first_1']['methods']['B']['coverage'], 1)
        self.assertEqual(result['measurement_coverage']['methods'], {'A': 0, 'B': 0})
        self.assertEqual(result['measurement_coverage']['paired_vs_baseline']['B'], 0)
        self.assertEqual((result['paired'][0]['n'], result['paired'][0]['estimate']), (1, -1))
        outputs = report_files(result)
        rows = list(csv.DictReader(io.StringIO(outputs['comparison.csv'].decode('utf-8-sig'))))
        row = next(r for r in rows if r['method'] == 'B' and r['endpoint'] == 'first_1')
        self.assertEqual((row['statistical_paired_n'], row['paired_fully_measured_cases']), ('1', '0'))
        text = outputs['report.md'].decode('utf-8')
        self.assertIn('每个失败槽记作未达标', text)
        self.assertIn('coverage 是可统计案例占比，不是实际测量覆盖', text)
        self.assertIn('B 与参照没有双方全部槽完成的配对案例', text)
        self.assertIn('失败计零的操作性终点，不能作为已测效果等同的证据', text)

    def test_all_failed_events_zero_interval_does_not_imply_measured_equality(self):
        task = dict(self.task, primary='first_1')
        files = copy.deepcopy(self.subs)
        for sub in files:
            sub['task_id'] = task_id(task)
            for row in sub['rows']:
                row.update(status='timeout', checks=None, elapsed_s=.1)
        result = compare(task, files, 'A')
        self.assertEqual(result['endpoints']['first_1']['methods']['B']['coverage'], 1)
        self.assertEqual(result['measurement_coverage']['all_methods'], 0)
        self.assertEqual(result['measurement_coverage']['paired_vs_baseline']['B'], 0)
        self.assertEqual((result['paired'][0]['n'], result['paired'][0]['estimate'], result['paired'][0]['ci95']),
                         (2, 0, [0, 0]))
        outputs = report_files(result)
        rows = list(csv.DictReader(io.StringIO(outputs['comparison.csv'].decode('utf-8-sig'))))
        row = next(r for r in rows if r['method'] == 'B' and r['endpoint'] == 'first_1')
        self.assertEqual((row['paired_n'], row['paired_delta'], row['ci95_low'], row['ci95_high'],
                          row['paired_fully_measured_cases']), ('2', '0.0', '0.0', '0.0', '0'))
        text = outputs['report.md'].decode('utf-8')
        self.assertIn('不能说明已测量表现相同', text)
        self.assertIn('B 与参照没有双方全部槽完成的配对案例', text)
        self.assertIn('失败计零的操作性终点，不能作为已测效果等同的证据', text)

    def test_difference_of_medians_is_not_median_of_differences(self):
        p = self.numeric([[0, 9, 10], [1, 2, 20]], primary='median')['paired'][0]
        self.assertEqual(p['estimate'], -7)
        self.assertEqual(p['median'], 1)
        self.assertEqual(p['n'], 3)

    def test_delete_one_range_does_not_lose_the_small_observations(self):
        rows = [dict(A=v, B=0) for v in [1e18, 1, 3]]
        for order in (rows, rows[::-1]):
            self.assertEqual(paired_difference(order, 'A', 'B')['delete_one_range'][0], 2.0)

    def test_empty_pairs_are_null_and_one_pair_has_no_interval(self):
        result = self.numeric([[None, 1], [1, None], [None, 0]])
        a, b = result['paired']
        self.assertEqual((a['n'], a['estimate'], a['ci95']), (0, None, None))
        self.assertEqual((b['n'], b['estimate'], b['ci95']), (1, -1, None))
        self.assertIsNone(result['endpoints']['mean']['methods']['A']['common']['mean'])

    def test_signed_measurements_and_bad_values(self):
        result = self.numeric([[-3, -1], [0, 2]], kind='scalar', direction='higher')
        self.assertEqual(result['paired'][0]['ci95'], [3, 3])
        for bad in (float('nan'), -float('inf'), True, '1', [0]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.numeric([[-1], [bad]], kind='scalar', direction='lower')
        with self.assertRaises(ValueError):
            self.numeric([[1], [-1]])

    def test_private_truth_is_required_not_submitted_or_echoed(self):
        truth = dict(schema='cycle-truth/v2', values={'case1': 753, 'case2': -7})
        task = {k: v for k, v in self.task.items() if k not in ('attempts', 'gates', 'k')}
        task.update(kind='prediction', primary='mean', metric='absolute_error', unit='u', below={},
                    reference_sha256=digest(canonical(truth)))
        for metric, expected in [('absolute_error', 2), ('squared_error', 5)]:
            task['metric'] = metric
            subs = [dict(s, task_id=task_id(task), rows=[
                dict(case='case1', elapsed_s=0, status='ok', prediction=752+i),
                dict(case='case2', elapsed_s=0, status='ok', prediction=-4-i)]) for i, s in enumerate(self.subs)]
            out = compare(task, subs, 'A', truth=truth)
            self.assertEqual(out['endpoints']['mean']['methods']['A']['common']['mean'], expected)
            self.assertEqual(out['scoring'], 'independent_numeric_truth')
            self.assertNotIn('case1', json.dumps(out))
            for bad in (None, dict(truth, values={'case1': 0, 'case2': -7})):
                with self.assertRaises(ValueError):
                    compare(task, subs, 'A', truth=bad)
            subs[0]['rows'][0]['value'] = 0
            with self.assertRaisesRegex(ValueError, 'not a score'):
                compare(task, subs, 'A', truth=truth)
        with self.assertRaises(ValueError):
            compare(self.task, self.subs, 'A', truth=truth)

    def test_matrix_axes_and_sizes_are_frozen(self):
        matrix = [[0, 2], [1, 3], [1, 4]]
        args = dict(kind='ensemble', threshold=1, primary='mat_p', sizes=[[3, 2]])
        result = self.numeric([[matrix], [matrix]], **args)
        self.assertEqual([s['methods']['A']['common']['mean'] for s in result['endpoints'].values()],
                         [1, .5, 2/3, 1])
        for bad in ([[0, 2]], [[0], [1], [2]], [[0, 1], [0], [1, 2]]):
            with self.assertRaises(ValueError):
                self.numeric([[matrix], [bad]], **args)
        with self.assertRaises(ValueError):
            self.numeric([[matrix], [matrix]], **dict(args, sizes=[[3,3]]))

    def test_cli_seals_predictions_before_opening_truth(self):
        truth = dict(schema='cycle-truth/v2', values={'case1': 3, 'case2': -1})
        task = {k: v for k, v in self.task.items() if k not in ('attempts', 'gates', 'k')}
        task.update(kind='prediction', primary='mean', metric='absolute_error', unit='u', below={},
                    reference_sha256=digest(canonical(truth)))
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            root = Path(tmp)
            label = root / 'truth.json'
            config = root / 'task.json'
            config.write_bytes(canonical(task))
            stamp = task_id(task)
            args = ['--task', str(config), '--task-id', stamp, '--baseline', 'A']
            for i, sub in enumerate(self.subs):
                rows = [dict(case='case1', prediction=i, status='ok', elapsed_s=1),
                        dict(case='case2', prediction=None, status='timeout', elapsed_s=1)]
                path = root / (sub['method']+'.json')
                path.write_bytes(canonical(dict(sub, rows=rows, task_id=stamp)))
                args += ['--submission', str(path)]
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(['batch-id', *args]), 0)
            pin = output.getvalue().strip()
            self.assertFalse(label.exists())
            label.write_bytes(canonical(truth))
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(['truth-id', '--truth', str(label)]), 0)
            self.assertEqual(output.getvalue().strip(), task['reference_sha256'])
            cmd = ['compare', *args, '--batch-id', pin, '--truth', str(label)]
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(cmd), 0)
            result = json.loads(output.getvalue())
            self.assertEqual(result['paired'][0]['estimate'], -1)
            self.assertEqual(result['batch_id'], digest(canonical(result['inputs'])))
            self.assertEqual(result['truth_bytes_sha256'], digest(label.read_bytes()))
            label.write_bytes(canonical(dict(truth, values={'case1': 2, 'case2': -1})))
            self.assertEqual(main(cmd), 2)

    def test_cli_independent_replay_and_mutations(self):
        args = ['compare', '--task', str(TASK), '--task-id', STAMP, '--baseline', 'A']
        for p in SUBS:
            args.extend(['--submission', str(p)])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()), patch('evaluation.src.validators.assets.urlopen') as net:
            out = Path(tmp) / 'out'
            self.assertEqual(main(args + ['--out', str(out)]), 0)
            result = (out / 'result.json').read_bytes()
            trust = digest(result)
            check_args = args + ['--verify-out', str(out), '--sha256', trust]
            self.assertEqual(main(check_args), 0)
            self.assertEqual(main(check_args[:-1]+['0'*64]), 2)
            self.assertEqual(main(args + ['--out', str(out)]), 2)
            self.assertEqual(main(args + ['--verify-out', str(out)]), 2)
            self.assertEqual(main(args + ['--task-id', 'a'*64]), 2)
            self.assertEqual(main(args + ['--submission', str(SUBS[0])]), 2)
            self.assertEqual(main(args + ['--out', 'data/unwanted']), 2)
            with (out / 'comparison.csv').open(encoding='utf-8-sig', newline='') as stream:
                records = list(csv.DictReader(stream))
            self.assertEqual(len(records), 10)
            self.assertEqual(sum(int(r['primary']) for r in records), 2)
            for name in [*json.loads(result)['outputs'], 'result.json']:
                f = out / name
                data = f.read_bytes()
                f.write_bytes(data + b' ')
                self.assertEqual(main(check_args), 2)
                f.write_bytes(data)
            net.assert_not_called()

    def test_observed_batch_requires_independent_digest_and_catches_method_drift(self):
        task = dict(self.task, evidence='observed')
        stamp = task_id(task)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            path = Path(tmp) / 'task.json'
            path.write_text(json.dumps(task), encoding='utf-8')
            args = ['--task', str(path), '--task-id', stamp, '--baseline', 'A']
            for sub in self.subs:
                file = Path(tmp) / (sub['method']+'.json')
                file.write_text(json.dumps(dict(sub, task_id=stamp)), encoding='utf-8')
                args.extend(['--submission', str(file)])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(['task-id', '--task', str(path)]), 2)
                self.assertEqual(main(['batch-id', *args]), 2)
            args.append('--diagnostic-observed')
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(['task-id', '--task', str(path), '--diagnostic-observed']), 0)
            self.assertEqual(output.getvalue().strip(), stamp)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(['batch-id', *args]), 0)
            pin = output.getvalue().strip()
            self.assertEqual(len(pin), 64)
            cmd = ['compare', *args]
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(cmd), 2)
                cmd.extend(['--batch-id', pin])
                self.assertEqual(main(cmd), 0)
                result = json.loads(output.getvalue())
                self.assertEqual(result['evaluation_scope'], 'diagnostic_only_not_formal_admission')
                self.assertEqual(main(cmd+['--baseline', 'B']), 2)
                file.write_text(json.dumps(dict(sub, version='v2', task_id=stamp)), encoding='utf-8')
                self.assertEqual(main(cmd), 2)

    @unittest.skipUnless((ROOT / inventory(ROOT)['tables']['hf24']['path']).is_file() and
                         importlib.util.find_spec('docx'), 'needs the archived HighFold table and reader')
    def test_real_table_uses_the_same_comparator(self):
        out = highfold_replay(ROOT)
        self.assertEqual((out['evidence'], out['n_cases'], out['model_runs']), ('published', 63, 0))
        self.assertEqual(out['paired'][0]['n'], 63)
        self.assertAlmostEqual(out['paired'][0]['estimate'], 1.4780952380952381 - 1.7376190476190476)
        self.assertEqual(out['accounting']['HighFold']['cutoffs']['1.5A']['hits'], 37)
        self.assertIsNone(out['accounting']['HighFold']['elapsed_s'])
        self.assertNotIn('case001', json.dumps(out))

    @unittest.skipUnless((ROOT / inventory(ROOT)['tables']['hf25']['path']).is_file() and
                         importlib.util.find_spec('docx'), 'needs the archived HighFold3 table and reader')
    def test_three_method_replay_keeps_diagnostic_out(self):
        result = highfold_replay(ROOT, 'hf25.S5_S6')
        self.assertEqual(set(result['methods']), {'ESMFold', 'HelixFold', 'HighFold3'})
        self.assertEqual(result['accounting']['HighFold3']['cutoffs']['1.5A']['hits'], 44)
        self.assertEqual([p['n'] for p in result['paired']], [63, 63])
        self.assertEqual(result['protocol']['selection'], 'as-reported')
        self.assertNotIn('CABS', report_files(result)['report.md'].decode())
