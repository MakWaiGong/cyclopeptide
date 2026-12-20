import contextlib
from copy import deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cyclopeptide.evaluation.cli import main
from cyclopeptide.evaluation.ensemble_ledger import _summarize, audit_ensemble, ensemble_files


FIXTURES = ROOT / 'tests/fixtures/ensemble-ledger'


def load(name):
    return [json.loads(line) for line in (FIXTURES / (name + '.jsonl')).read_bytes().splitlines()]


class EnsembleLedgerTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads((FIXTURES / 'plan.json').read_bytes())
        self.refs, self.obs, self.mats, self.pairs = map(load, ('references', 'observations', 'matrices', 'pairs'))

    def audit(self):
        return audit_ensemble(self.plan, self.refs, self.obs, self.mats, self.pairs, manifest_id=None)

    def test_unequal_columns_and_distinct_denominators(self):
        report = self.audit()
        a, b = (report['cases'][0][m] for m in 'AB')
        self.assertEqual(a['metrics'], dict(cov_r=.5, mat_r=2, cov_p=1, mat_p=1))
        self.assertEqual(b['metrics'], dict(cov_r=1, mat_r=.75, cov_p=1, mat_p=.75))
        self.assertEqual([a['counts'][k] for k in ('slots', 'executions', 'retries', 'elapsed_ms_total')],
                         [2, 3, 1, 10])
        self.assertEqual([b['counts'][k] for k in ('outputs', 'reconstruction_failed', 'selected', 'pair_ok')],
                         [3, 1, 2, 4])
        stats = report['endpoints']['cov_r']
        self.assertEqual((stats['n_eligible'], stats['n_common']), (3, 1))
        self.assertEqual(stats['methods']['A']['observed']['n'], 2)
        self.assertEqual(stats['methods']['A']['common']['mean'], .5)
        self.assertEqual(stats['paired_vs_baseline']['B']['mean'], .5)
        pair = stats['paired_vs_baseline']['B']
        self.assertEqual((pair['planned'], pair['n'], pair['missing']), (3, 1, 2))
        self.assertEqual((pair['left_missing_only'], pair['right_missing_only'], pair['both_missing']), (1, 0, 1))
        self.assertEqual(pair['estimate'], .5)
        self.assertIsNone(pair['ci95'])
        self.assertEqual(report['inference']['unit'], 'independent_case_assumed')
        self.assertEqual(report['inference']['missing'], 'excluded_not_imputed')
        self.assertIsNone(report['accounting']['B']['counts']['elapsed_ms_total'])
        self.assertTrue(report['diagnostic_only'])
        self.assertEqual(report['model_runs'], 0)
        self.assertNotIn('"one"', json.dumps(report))
        self.assertEqual(len(ensemble_files(report)['cases.csv'].splitlines()), 7)

    def test_bootstrap_uses_complete_cases_and_discloses_missing_sides(self):
        example = self.audit()['cases'][0]
        cases = []
        # A is the baseline. Differences on the first two complete cases are
        # +.5 and -.25, with three distinct types of missingness afterward.
        for a, b in ((.2, .7), (.75, .5), (.1, None), (None, .4), (None, None)):
            case = deepcopy(example)
            for method, value in (('A', a), ('B', b)):
                case[method]['metrics'] = dict.fromkeys(('cov_r', 'mat_r', 'cov_p', 'mat_p'), value)
            cases.append(case)
        _, endpoints = _summarize(self.plan, ['A', 'B'], cases)
        pair = endpoints['cov_r']['paired_vs_baseline']['B']
        self.assertEqual((pair['n'], pair['planned'], pair['missing']), (2, 5, 3))
        self.assertEqual((pair['left_missing_only'], pair['right_missing_only'], pair['both_missing']), (1, 1, 1))
        self.assertAlmostEqual(pair['estimate'], .125)
        self.assertAlmostEqual(pair['ci95'][0], -.25)
        self.assertAlmostEqual(pair['ci95'][1], .5)
        self.assertEqual(pair['direction'], 'higher')
        self.assertEqual(endpoints['mat_r']['paired_vs_baseline']['B']['direction'], 'lower')
        self.assertEqual(_summarize(self.plan, ['A', 'B'], cases)[1], endpoints)
        empty = _summarize(self.plan, ['A', 'B'], cases[2:])[1]['cov_r']['paired_vs_baseline']['B']
        self.assertEqual(empty['n'], 0)
        self.assertIsNone(empty['estimate'])
        self.assertIsNone(empty['ci95'])

    def test_zero_eligible_is_not_missing_or_failed_measurement(self):
        _, two, three = self.audit()['cases']
        self.assertEqual(two['B']['flags'], ['zero_eligible', 'none_selected'])
        self.assertEqual(three['A']['flags'], ['unstarted_slots'])
        self.assertEqual(three['B']['flags'], ['measurement_failed'])
        for record in (two['B'], three['A'], three['B']):
            self.assertTrue(all(x is None for x in record['metrics'].values()))
        self.obs[3]['slots'][0][0]['outputs'][0].update(filter='passed', selection='excluded')
        self.assertEqual(self.audit()['cases'][1]['B']['flags'], ['none_selected'])

    def test_missing_and_empty_references(self):
        self.pairs.pop()
        for items, review, expected in ((None, 'pending', 'references_missing'),
                                        ([], 'accepted', 'references_empty')):
            self.refs[-1].update(items=items, review=review)
            for matrix in self.mats[-2:]:
                matrix.update(rows=items, distances=None)
            detail = self.audit()['cases'][2]['B']
            self.assertIn(expected, detail['flags'])
            self.assertEqual(detail['counts']['pairs_expected_unknown_cases'], int(items is None))
            self.assertIsNone(detail['metrics']['cov_r'])

    def test_late_failure_blocks_but_does_not_skip_pair_validation(self):
        self.obs[0]['slots'][1][0]['status'] = 'error'
        self.obs[0]['review'] = 'conflict'
        report = self.audit()
        self.assertEqual(report['cases'][0]['A']['flags'], ['review_conflict', 'failed_slots'])
        self.assertEqual(report['endpoints']['cov_p']['n_common'], 0)
        self.assertIsNone(report['endpoints']['mat_p']['paired_vs_baseline']['B']['mean'])
        self.pairs[1]['cells'][0][2] = 123
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            self.audit()

    def test_synchronized_permutation_and_detect_single_axis_swap(self):
        expected = self.audit()
        self.obs[1]['columns'].reverse()
        with self.assertRaisesRegex(ValueError, 'axes'):
            self.audit()
        self.mats[2]['columns'].reverse()
        for row in self.mats[2]['distances']:
            row.reverse()
        with self.assertRaisesRegex(ValueError, 'column or status'):
            self.audit()
        for row in self.pairs[3:5]:
            row['cells'].reverse()
        self.assertEqual(self.audit(), expected)
        self.mats[2]['rows'].reverse()
        with self.assertRaisesRegex(ValueError, 'axes'):
            self.audit()

    def test_partial_pairs_and_invalid_distances(self):
        for status in ('not_measured', 'unknown'):
            self.pairs[-1]['cells'][0][1] = status
            self.assertEqual(self.audit()['cases'][2]['B']['flags'], ['measurement_incomplete'])
        self.mats[-1]['distances'][0][0] = 0
        with self.assertRaisesRegex(ValueError, 'must be null'):
            self.audit()
        self.pairs[-1]['cells'][0][1] = 'ok'
        for value in (None, True, -1, float('inf'), float('nan')):
            self.mats[-1]['distances'][0][0] = self.pairs[-1]['cells'][0][2] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.audit()

    def test_invalid_stage_order_duplicate_occurrences_and_extra_records(self):
        for stream in (self.refs, self.obs, self.mats, self.pairs):
            stream.append(deepcopy(stream[-1]))
            with self.assertRaisesRegex(ValueError, 'extra'):
                self.audit()
            stream.pop()
        self.obs[0]['slots'][0].reverse()
        with self.assertRaisesRegex(ValueError, 'retry'):
            self.audit()
        self.obs[0]['slots'][0].reverse()
        rejected = self.obs[3]['slots'][0][0]['outputs'][0]
        rejected['selection'] = 'selected'
        with self.assertRaisesRegex(ValueError, 'selection'):
            self.audit()
        rejected['selection'] = 'not_run'
        self.obs[1]['slots'][0][0]['outputs'][1]['id'] = 'b1'
        with self.assertRaisesRegex(ValueError, 'repeated output'):
            self.audit()

    def test_no_silent_header_or_case_substitution(self):
        self.plan['budget_basis'] = 'uniform'
        with self.assertRaisesRegex(ValueError, 'uniform'):
            self.audit()
        self.plan['budget_basis'] = 'per_case'
        self.pairs[0]['measurement_sha256'] = 'f' * 64
        with self.assertRaisesRegex(ValueError, 'sources'):
            self.audit()
        self.pairs[0]['measurement_sha256'] = self.mats[0]['measurement_sha256']
        self.pairs[0]['unit'] = 'different'
        with self.assertRaisesRegex(ValueError, 'unit'):
            self.audit()
        self.pairs[0]['unit'] = self.plan['unit']
        self.obs[0], self.obs[1] = self.obs[1], self.obs[0]
        with self.assertRaisesRegex(ValueError, 'method'):
            self.audit()

    def invoke(self, *args):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()), \
                patch('cyclopeptide.evaluation.assets.urlopen', side_effect=AssertionError):
            status = main(list(map(str, args)))
        return status, stdout.getvalue().strip()

    def test_decimal_rounding_cannot_hide_a_different_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / 'plan.json'
            args = ['ensemble-manifest-id', '--plan', plan, '--references', FIXTURES/'references.jsonl',
                    '--observations', FIXTURES/'observations.jsonl']
            for number in ('-1e-500', '1.00000000000000001', 'Infinity', 'NaN'):
                plan.write_bytes(json.dumps(self.plan).replace('"threshold": 1,', '"threshold": ' + number + ',').encode())
                with self.subTest(number=number):
                    self.assertEqual(self.invoke(*args)[0], 2)

    def test_seal_and_replay_the_actual_input_streams(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan, mats, pairs, out = (root / s for s in ('plan.json', 'm.jsonl', 'p.jsonl', 'out'))
            plan.write_bytes(json.dumps(dict(self.plan, evidence='measured')).encode())
            inventory = ['--plan', plan, '--references', FIXTURES/'references.jsonl',
                         '--observations', FIXTURES/'observations.jsonl']
            code, mid = self.invoke('ensemble-manifest-id', *inventory)
            self.assertEqual(code, 0)
            for file, records in ((mats, self.mats), (pairs, self.pairs)):
                records[0]['manifest_id'] = mid
                file.write_bytes(b''.join(json.dumps(obj).encode() + b'\n' for obj in records))
            measured = ['--manifest-id', mid, '--matrices', mats, '--pairs', pairs]
            code, bid = self.invoke('ensemble-batch-id', *measured)
            self.assertEqual(code, 0)
            args = ['audit-ensemble', *inventory, *measured]
            self.assertEqual(self.invoke(*args, '--out', out)[0], 2)
            self.assertFalse(out.exists())
            args.extend(['--batch-id', bid])
            self.assertEqual(self.invoke(*args, '--out', out)[0], 0)
            pin = sha256((out / 'result.json').read_bytes()).hexdigest()
            replay = [*args, '--verify-out', out, '--sha256', pin]
            self.assertEqual(self.invoke(*replay)[0], 0)
            (out / 'cases.csv').write_bytes(b'changed')
            self.assertEqual(self.invoke(*replay)[0], 2)
            pairs.write_bytes(b' ' + pairs.read_bytes())
            self.assertEqual(self.invoke(*args, '--out', root/'other')[0], 2)
            self.assertFalse((root/'other').exists())
