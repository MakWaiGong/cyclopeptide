"""Synthetic three-gate contract checks, not CPSea structural scoring."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cyclopeptide.evaluation.comparison import compare, task_id


def make_task():
    return dict(schema='cycle-task/v2', benchmark='three_gate_demo', split='synthetic',
                cases=['x', 'y'], evidence='synthetic', kind='events',
                input_policy='blind', selection='fixed', metric_version='v1',
                reference_sha256='a' * 64, split_sha256='b' * 64,
                budget=dict(count=3, unit='samples', seconds_per_case=None),
                primary='joint_all', attempts=3, k=[1, 3], gates=['a', 'b', 'c'])


def make_submission(task, method, rows):
    return dict(schema='cycle-submission/v2', task_id=task_id(task), method=method,
                version='v1', rows=rows, exposure='unknown', run_sha256='c' * 64,
                weights_sha256=None, config_sha256='d' * 64)


def row(case, attempt, checks, status='ok'):
    return dict(case=case, attempt=attempt, status=status, elapsed_s=1, checks=checks)


def make_inputs():
    task = make_task()
    # x has three marginally positive checks, but no slot has all three.
    # y has one joint success and two recorded no-output slots.
    a = [row('x', 1, dict(a=True, b=True, c=False)),
         row('x', 2, dict(a=True, b=False, c=True)),
         row('x', 3, dict(a=False, b=True, c=True)),
         row('y', 1, dict(a=True, b=True, c=True)),
         row('y', 2, None, 'no_output'), row('y', 3, None, 'no_output')]
    b = [row(c, i, dict(a=False, b=False, c=False))
         for c in task['cases'] for i in range(1, 4)]
    return task, [make_submission(task, 'A', a), make_submission(task, 'B', b)]


class ThreeGateSyntheticTests(unittest.TestCase):
    def test_same_slot_and_failure_denominators(self):
        task, subs = make_inputs()
        result = compare(task, subs, 'B')
        stats = result['accounting']['A']
        # Independent hand count: x has 0/3 joint passes, y has 1/3;
        # each gate passes twice on x and once on y; two y slots fail.
        self.assertEqual(stats['gate_counts'], {'a': 3, 'b': 3, 'c': 3})
        self.assertEqual((stats['joint_count'], stats['planned'], stats['counts']['ok']), (1, 6, 4))
        self.assertEqual(stats['counts']['no_output'], 2)
        self.assertEqual(stats['joint_all'], 1 / 6)
        self.assertEqual(stats['joint_completed'], 1 / 4)
        # Each case has three planned slots: mean(0/3, 1/3) = 1/6.
        endpoint = result['endpoints']['joint_all']
        self.assertEqual(endpoint['denominator_semantics'], 'planned_cases_failures_zero')
        self.assertAlmostEqual(endpoint['methods']['A']['observed']['mean'], 1 / 6)
        self.assertEqual(result['measurement_coverage']['methods']['A'], 1)
        self.assertEqual(stats['first_k'], {'1': 1 / 2, '3': 1 / 2})
        self.assertEqual(stats['random_k']['1'], 1 / 6)
        only_x = dict(task, cases=['x'])
        isolated = [make_submission(only_x, sub['method'], sub['rows'][:3]) for sub in subs]
        x_stats = compare(only_x, isolated, 'B')['accounting']['A']
        self.assertEqual(x_stats['gate_counts'], {'a': 2, 'b': 2, 'c': 2})
        self.assertEqual(x_stats['joint_count'], 0)

    def test_attempt_order_not_record_order(self):
        task, subs = make_inputs()
        original = compare(task, subs, 'B')
        shuffled = copy.deepcopy(subs)
        shuffled[0]['rows'].reverse()
        self.assertEqual(compare(task, shuffled, 'B'), original)
        # Swap slot IDs, not merely array order: y's one success becomes third.
        moved = copy.deepcopy(subs)
        moved[0]['rows'][3]['attempt'] = 3
        moved[0]['rows'][5]['attempt'] = 1
        changed = compare(task, moved, 'B')
        self.assertEqual(changed['accounting']['A']['first_k'], {'1': 0, '3': 1 / 2})
        self.assertEqual(changed['accounting']['A']['joint_all'], 1 / 6)
        self.assertEqual(changed['accounting']['A']['random_k']['1'], 1 / 6)

    def test_malformed_checks_and_planned_slots_rejected(self):
        task, subs = make_inputs()
        for checks in (dict(a=True, b=True), dict(a=True, b=True, c=1),
                       dict(a=True, b=True, c=True, extra=True)):
            bad = copy.deepcopy(subs)
            bad[0]['rows'][0]['checks'] = checks
            with self.subTest(checks=checks), self.assertRaises(ValueError):
                compare(task, bad, 'B')
        for mutation in ('missing', 'duplicate', 'out_of_range', 'failed_payload'):
            bad = copy.deepcopy(subs)
            if mutation == 'missing':
                bad[0]['rows'].pop()
            elif mutation == 'duplicate':
                bad[0]['rows'][1]['attempt'] = 1
            elif mutation == 'out_of_range':
                bad[0]['rows'][0]['attempt'] = 4
            else:
                bad[0]['rows'][4]['checks'] = dict(a=True, b=True, c=True)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                compare(task, bad, 'B')
        with self.assertRaises(ValueError):
            task_id(dict(task, budget=dict(count=2, unit='samples', seconds_per_case=None)))
        reordered = dict(task, cases=list(reversed(task['cases'])))
        self.assertNotEqual(task_id(reordered), task_id(task))
        with self.assertRaises(ValueError):
            compare(reordered, subs, 'B')


if __name__ == '__main__':
    unittest.main()
