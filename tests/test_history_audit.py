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
from cyclopeptide.evaluation.history_audit import audit_history, history_plan_id


FIXTURE = ROOT / 'tests/fixtures/history-audit.example.json'


class HistoryAuditTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(FIXTURE.read_bytes())
        self.plan = self.data['plan']
        self.rows = self.data['rows']

    def test_same_slot_joint_and_case_unit(self):
        result = audit_history(self.data)
        arm = result['accounting']['A']
        self.assertEqual([arm['gates'][k]['passed'] for k in 'xyz'], [1, 1, 2])
        self.assertEqual(arm['joint']['passed'], 0)
        self.assertEqual(arm['joint']['failed'], 2)
        self.assertEqual(arm['joint']['unknown_total'], 0)
        self.assertEqual(arm['joint']['decision_coverage'], 1)
        self.assertEqual(arm['joint']['success_rate_on_decided'], 0)
        self.assertEqual(arm['joint']['success_rate_bounds'], [0, 0])
        self.assertEqual([r['costs']['ticks']['total'] for r in arm['rounds']], [1, 2])
        self.assertEqual(arm['costs']['ticks']['status'], 'within')
        self.assertEqual(arm['costs']['ticks']['utilization'], 1)
        self.assertEqual(arm['costs']['ticks']['excess'], 0)
        self.assertEqual(arm['rounds'][0]['costs']['ticks']['record_coverage'], 1)
        self.assertFalse(arm['costs']['ticks']['actual_cost_verified'])
        self.assertFalse(result['actual_cost_verified'])
        self.assertEqual(result['paired_vs_baseline']['B']['estimate']['mean'], 1)
        four = result['paired_factorial']['estimate']
        self.assertEqual(four['paired'], 1)
        self.assertEqual(four['effects']['interaction'], -1)
        self.assertIsNone(four['interaction_se'])
        self.assertNotIn('anonymous-1', json.dumps(result))
        self.assertNotIn('block-1', json.dumps(result))
        self.assertFalse(result['project_model_evaluated'])
        self.rows.reverse()
        self.assertEqual(audit_history(self.data), result)

    def test_partial_failure_and_no_result_are_distinct(self):
        self.rows[0].update(status='partial', checks=dict(x=True, y=None, z=True))
        self.rows[1].update(status='timeout', checks=None)
        report = audit_history(self.data)
        arm = report['accounting']['A']
        self.assertEqual(arm['counts']['timeout'], 1)
        self.assertEqual(arm['costs']['ticks']['total'], 3)
        self.assertEqual(arm['gates']['y'], dict(passed=0, failed=0, unknown=1, unmeasured=1))
        self.assertEqual(arm['joint']['unknown'], 1)
        self.assertEqual(arm['joint']['unmeasured'], 1)
        self.assertIsNone(arm['joint']['rate_on_complete'])
        self.assertEqual(report['paired_factorial']['blocked_by'], ['no_complete_cases'])
        self.rows[0]['checks']['x'] = False
        joint = audit_history(self.data)['accounting']['A']['joint']
        self.assertEqual((joint['failed'], joint['unknown']), (1, 0))
        self.assertEqual((joint['passed'], joint['unknown_total'], joint['decided']), (0, 1, 1))
        self.assertEqual((joint['decision_coverage'], joint['success_rate_on_decided']), (0.5, 0))
        self.assertEqual(joint['success_rate_bounds'], [0, 0.5])

    def test_success_rates_use_distinct_denominators(self):
        self.rows[0].update(status='ok', checks=dict(x=True, y=True, z=True))
        self.rows[1].update(status='partial', checks=dict(x=False, y=None, z=True))
        joint = audit_history(self.data)['accounting']['A']['joint']
        self.assertEqual((joint['passed'], joint['failed'], joint['unknown_total']), (1, 1, 0))
        self.assertEqual(joint['confirmed_per_planned'], 0.5)
        self.assertEqual(joint['success_rate_on_decided'], 0.5)
        self.assertEqual(joint['rate_on_complete'], 1)
        self.assertEqual(joint['decision_coverage'], 1)
        self.rows[1].update(status='partial', checks=dict(x=True, y=None, z=True))
        joint = audit_history(self.data)['accounting']['A']['joint']
        self.assertEqual((joint['passed'], joint['failed'], joint['unknown_total']), (1, 0, 1))
        self.assertEqual(joint['confirmed_per_planned'], 0.5)
        self.assertEqual(joint['success_rate_on_decided'], 1)
        self.assertEqual(joint['decision_coverage'], 0.5)
        self.assertEqual(joint['success_rate_bounds'], [0.5, 1])

    def test_fully_unknown_outcomes_have_no_decided_rate(self):
        self.rows[0].update(status='partial', checks=dict(x=True, y=None, z=True))
        self.rows[1].update(status='timeout', checks=None)
        joint = audit_history(self.data)['accounting']['A']['joint']
        self.assertEqual((joint['unknown'], joint['unmeasured'], joint['unknown_total']), (1, 1, 2))
        self.assertEqual((joint['passed'], joint['failed'], joint['decided']), (0, 0, 0))
        self.assertIsNone(joint['success_rate_on_decided'])
        self.assertEqual(joint['decision_coverage'], 0)
        self.assertEqual(joint['success_rate_bounds'], [0, 1])

    def test_repeated_slots_are_not_independent_and_incomplete_cases_are_counted(self):
        self.plan['cases']['anonymous-2'] = ['other-1', 'other-2']
        self.plan['limits'] = dict(ticks=6, requests=2)
        extra = deepcopy(self.rows)
        for row in extra:
            row.update(case='anonymous-2', pair_id='other-' + str(row['round']))
        extra[-1].update(status='error', checks=None)
        self.rows.extend(extra)
        result = audit_history(self.data)
        self.assertEqual(result['paired_vs_baseline']['B']['estimate']['n'], 2)
        four = result['paired_factorial']
        self.assertEqual((four['planned_cases'], four['complete_cases']), (2, 1))
        self.assertEqual(four['estimate']['incomplete'], 1)
        self.assertIsNone(four['estimate']['interaction_se'])
        self.assertEqual(result['accounting']['D']['cases_with_hit'], 2)

    def test_equally_spent_total_cannot_hide_swapped_costs(self):
        self.rows[2]['cost'], self.rows[3]['cost'] = self.rows[3]['cost'], self.rows[2]['cost']
        result = audit_history(self.data)
        self.assertEqual(result['accounting']['A']['costs'], result['accounting']['B']['costs'])
        self.assertEqual(result['paired_factorial']['unequal_cost_slots'], 2)
        self.assertIsNone(result['paired_factorial']['estimate'])
        self.assertEqual(result['paired_vs_baseline']['B']['blocked_by'], ['unequal_slot_cost'])
        self.assertIsNotNone(result['paired_vs_baseline']['C']['estimate'])

    def test_unknown_and_exceeded_budget(self):
        self.rows[0]['cost']['ticks'] = None
        report = audit_history(self.data)
        cost = report['accounting']['A']['costs']['ticks']
        self.assertEqual((cost['known_subtotal'], cost['total'], cost['missing'], cost['limit'],
                          cost['status']), (2, None, 1, 3, 'unknown'))
        self.assertEqual((cost['recorded'], cost['record_coverage']), (1, 0.5))
        self.assertIsNone(cost['utilization'])
        self.assertAlmostEqual(cost['utilization_lower_bound'], 2/3)
        self.assertIsNone(cost['excess'])
        self.assertEqual(cost['excess_lower_bound'], 0)
        self.assertEqual(report['paired_factorial']['blocked_by'], ['unknown_cost'])
        self.plan['limits']['ticks'] = 1
        report = audit_history(self.data)
        self.assertEqual(report['accounting']['A']['costs']['ticks']['status'], 'exceeded')
        self.assertEqual(report['accounting']['A']['costs']['ticks']['excess_lower_bound'], 1)
        self.assertIsNone(report['accounting']['A']['costs']['ticks']['excess'])
        self.assertEqual(report['paired_factorial']['blocked_by'], ['limit_exceeded', 'unknown_cost'])
        self.assertIsNone(report['paired_factorial']['estimate'])
        self.rows[0]['cost']['ticks'] = 1
        cost = audit_history(self.data)['accounting']['A']['costs']['ticks']
        self.assertEqual((cost['total'], cost['utilization'], cost['excess']), (3, 3, 2))

    def test_measured_label_and_matching_plan_do_not_verify_cost(self):
        self.data['evidence'] = 'measured'
        result = audit_history(self.data, expected_plan_id=history_plan_id(self.plan))
        self.assertFalse(result['actual_cost_verified'])
        for arm in result['accounting'].values():
            for cost in arm['costs'].values():
                self.assertFalse(cost['actual_cost_verified'])

    def test_zero_budget_all_missing_and_complete_overage(self):
        self.plan['limits']['ticks'] = 0
        for row in self.rows[:2]:
            row['cost']['ticks'] = None
        cost = audit_history(self.data)['accounting']['A']['costs']['ticks']
        self.assertEqual((cost['recorded'], cost['missing'], cost['record_coverage']), (0, 2, 0))
        self.assertEqual((cost['status'], cost['total'], cost['excess']), ('unknown', None, None))
        self.assertIsNone(cost['utilization'])
        self.assertIsNone(cost['utilization_lower_bound'])
        self.rows[0]['cost']['ticks'] = 1
        cost = audit_history(self.data)['accounting']['A']['costs']['ticks']
        self.assertEqual((cost['status'], cost['excess_lower_bound']), ('exceeded', 1))
        self.rows[1]['cost']['ticks'] = 2
        cost = audit_history(self.data)['accounting']['A']['costs']['ticks']
        self.assertEqual((cost['total'], cost['excess'], cost['record_coverage']), (3, 3, 1))
        self.assertIsNone(cost['utilization'])
        self.rows[0]['cost']['ticks'] = self.rows[1]['cost']['ticks'] = 0
        cost = audit_history(self.data)['accounting']['A']['costs']['ticks']
        self.assertEqual((cost['status'], cost['excess']), ('within', 0))
        self.assertIsNone(cost['utilization'])

    def test_unused_slots_cost_zero_and_no_factorial_required(self):
        self.plan['cells'] = None
        for row in self.rows:
            row.update(status='not_attempted', checks=None, cost=dict(ticks=0, requests=0))
        result = audit_history(self.data)
        self.assertIsNone(result['paired_factorial'])
        self.assertEqual(result['accounting']['D']['counts']['not_attempted'], 2)
        self.assertIsNone(result['paired_vs_baseline']['D']['estimate'])
        self.rows[-1]['cost']['requests'] = 1
        with self.assertRaisesRegex(ValueError, 'unused slot'):
            audit_history(self.data)

    def test_reject_malformed_records_before_reporting(self):
        for changes in (dict(pair_id='block-2'), dict(arm='missing'), dict(round=True), dict(slot=0),
                        dict(status='error'), dict(status='partial'), dict(checks=dict(x=True, y=1, z=False)),
                        dict(cost={'ticks': 1}), dict(cost=dict(ticks=False, requests=0)),
                        dict(cost=dict(ticks=-1, requests=1)), dict(extra='unexpected')):
            obj = deepcopy(self.data)
            obj['rows'][0].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                audit_history(obj)
        for rows in (self.rows[:-1], self.rows[1:] + [self.rows[1]]):
            with self.assertRaises(ValueError):
                audit_history(dict(self.data, rows=rows))

    def test_frozen_layout_binds_slots_and_cell_assignment(self):
        pin = history_plan_id(self.plan)
        self.plan['cases']['anonymous-1'].reverse()
        self.assertNotEqual(history_plan_id(self.plan), pin)
        with self.assertRaisesRegex(ValueError, 'plan ID'):
            audit_history(self.data, expected_plan_id=pin)
        self.plan['cases']['anonymous-1'].reverse()
        self.plan['cells']['10'] = 'A'
        with self.assertRaises(ValueError):
            history_plan_id(self.plan)
        self.plan['cells'] = None
        self.plan['cases']['anonymous-2'] = ['block-1', 'other']
        with self.assertRaisesRegex(ValueError, 'pair ID'):
            history_plan_id(self.plan)

    def test_multiple_slots_per_round_and_two_arm_mode(self):
        self.plan.update(round_sizes=[2], arms=['A', 'B'], cells=None)
        del self.rows[4:]
        for row in self.rows:
            row.update(round=1, slot=row['round'])
        result = audit_history(self.data)
        self.assertEqual(len(result['accounting']['B']['rounds']), 1)
        self.assertEqual(result['accounting']['B']['rounds'][0]['joint']['passed'], 1)
        self.assertEqual(result['paired_vs_baseline']['B']['estimate']['n'], 1)

    def invoke(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()), \
                patch('cyclopeptide.evaluation.assets.urlopen', side_effect=AssertionError):
            status = main(list(map(str, args)))
        return status, out.getvalue().strip()

    def test_sealed_cli_and_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            plan, source, out = [Path(folder) / name for name in ('plan.json', 'input.json', 'out')]
            plan.write_bytes(json.dumps(self.plan).encode())
            status, pin = self.invoke('history-plan-id', '--plan', plan)
            self.assertEqual((status, pin), (0, history_plan_id(self.plan)))
            source.write_bytes(json.dumps(dict(self.data, evidence='measured')).encode())
            args = ['audit-history', '--input', source]
            self.assertEqual(self.invoke(*args, '--plan-id', pin)[0], 2)
            args += ['--input-sha256', sha256(source.read_bytes()).hexdigest()]
            self.assertEqual(self.invoke(*args)[0], 2)
            args += ['--plan-id', pin]
            self.assertEqual(self.invoke(*args, '--out', out)[0], 0)
            self.assertEqual(self.invoke(*args, '--out', out)[0], 2)
            raw = (out / 'result.json').read_bytes()
            self.assertIn('history_audit.py', json.loads(raw)['evaluator_sha256'])
            replay = [*args, '--verify-out', out, '--sha256', sha256(raw).hexdigest()]
            self.assertEqual(self.invoke(*replay)[0], 0)
            (out / 'metrics.csv').write_bytes(b'changed')
            self.assertEqual(self.invoke(*replay)[0], 2)
            source.write_bytes(source.read_bytes() + b' ')
            self.assertEqual(self.invoke(*args)[0], 2)
            source.write_bytes(FIXTURE.read_bytes().replace(b'"slot":1', b'"slot":2,"slot":1'))
            self.assertEqual(self.invoke('audit-history', '--input', source)[0], 2)
