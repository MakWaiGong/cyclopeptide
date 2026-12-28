import unittest
import importlib

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))

import ringweave.evolution.budget as budget_module
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from ringweave.evolution.budget import GlobalBudget


class GlobalBudgetTests(unittest.TestCase):
    def test_cross_generation_shares_capacity_and_counts_failure(self):
        budget = GlobalBudget({'calls': 3, 'ms': 20})
        first = budget.reserve({'calls': 1, 'ms': 8})
        self.assertTrue(budget.start(first))
        budget.settle(first, {'calls': 1, 'ms': 6}, outcome='success')
        second = budget.reserve({'calls': 1, 'ms': 7})
        self.assertTrue(budget.start(second))
        budget.settle(second, {'calls': 1, 'ms': 5}, outcome='failure')
        self.assertIsNone(budget.reserve({'calls': 2, 'ms': 0}))
        third = budget.reserve({'calls': 1, 'ms': 9})
        self.assertIsNotNone(third)
        snap = budget.snapshot()
        self.assertEqual(dict(snap.spent), {'calls': 2, 'ms': 11})
        self.assertEqual(dict(snap.reserved), {'calls': 1, 'ms': 9})
        self.assertEqual((snap.successes, snap.failures, snap.open_reservations), (1, 1, 1))
        with self.assertRaises(TypeError):
            snap.spent['calls'] = 0

    def test_overage_is_not_clamped_even_on_failure(self):
        budget = GlobalBudget({'calls': 2, 'ms': 10})
        token = budget.reserve({'calls': 1, 'ms': 4})
        self.assertTrue(budget.start(token))
        budget.settle(token, {'calls': 3, 'ms': 14}, outcome='failure')
        self.assertEqual(dict(budget.snapshot().spent), {'calls': 3, 'ms': 14})
        self.assertIsNone(budget.reserve({'calls': 0, 'ms': 0}))

    def test_unknown_is_blocking_and_resolution_preserves_known(self):
        budget = GlobalBudget({'calls': 4, 'ms': 10, 'gpu': 10})
        token = budget.reserve({'calls': 1, 'ms': 3, 'gpu': 2})
        self.assertTrue(budget.start(token))
        budget.settle(token, {'calls': 1, 'ms': None, 'gpu': None}, outcome='failure')
        self.assertEqual(dict(budget.snapshot().spent), {'calls': 1, 'ms': 0, 'gpu': 0})
        self.assertEqual(budget.snapshot().unknown, 1)
        self.assertIsNone(budget.reserve({'calls': 0, 'ms': 0, 'gpu': 0}))
        budget.resolve(token, {'ms': 12})
        self.assertIsNone(budget.reserve({'calls': 0, 'ms': 0, 'gpu': 0}))
        with self.assertRaises(ValueError):
            budget.resolve(token, {'ms': 1})
        budget.resolve(token, {'gpu': 1})
        self.assertEqual(dict(budget.snapshot().spent), {'calls': 1, 'ms': 12, 'gpu': 1})
        self.assertEqual(budget.snapshot().unknown, 0)
        self.assertIsNone(budget.reserve({'calls': 0, 'ms': 0, 'gpu': 0}))
        with self.assertRaises(ValueError):
            budget.resolve(token, {'gpu': 1})

    def test_validation_never_mutates_or_releases_reservation(self):
        for invalid in ({}, {'x': -1}, {'x': True}, {'x': 1.0}, {' x': 1}, {'x': None}, []):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                GlobalBudget(invalid)
        budget = GlobalBudget({'x': 2})
        for estimate in ({}, {'x': True}, {'x': -1}, {'y': 1}, {'x': 1, 'y': 1}):
            with self.assertRaises(ValueError):
                budget.reserve(estimate)
        token = budget.reserve({'x': 1})
        for actual, outcome in (({'x': -1}, 'failure'), ({'x': 1}, 'bad'),
                                ({'y': 1}, 'success'), ({'x': True}, 'success')):
            with self.assertRaises(ValueError):
                budget.settle(token, actual, outcome=outcome)
        with self.assertRaises(ValueError):
            budget.settle([], {'x': 0}, outcome='failure')
        self.assertEqual(budget.snapshot().reserved['x'], 1)
        self.assertEqual(budget.snapshot().spent['x'], 0)
        self.assertTrue(budget.start(token))
        budget.settle(token, {'x': 1}, outcome='success')
        with self.assertRaises(ValueError):
            budget.settle(token, {'x': 1}, outcome='success')
        self.assertEqual(budget.snapshot().spent['x'], 1)

    def test_threaded_reservations_and_settlement_are_atomic(self):
        budget = GlobalBudget({'calls': 10, 'ms': 10})
        barrier = Barrier(40)
        def reserve(_):
            barrier.wait()
            return budget.reserve({'calls': 1, 'ms': 1})
        with ThreadPoolExecutor(max_workers=40) as pool:
            tokens = [t for t in pool.map(reserve, range(40)) if t is not None]
        self.assertEqual(len(tokens), 10)
        with ThreadPoolExecutor(max_workers=10) as pool:
            self.assertTrue(all(pool.map(budget.start, tokens)))
        with ThreadPoolExecutor(max_workers=10) as pool:
            list(pool.map(lambda t: budget.settle(t, {'calls': 1, 'ms': 2}, outcome='failure'), tokens))
        snap = budget.snapshot()
        self.assertEqual(dict(snap.spent), {'calls': 10, 'ms': 20})
        self.assertEqual(dict(snap.reserved), {'calls': 0, 'ms': 0})
        self.assertEqual((snap.open_reservations, snap.failures), (0, 10))

    def test_reservations_are_instance_scoped_and_snapshot_is_stable(self):
        a, b = GlobalBudget({'x': 2}), GlobalBudget({'x': 2})
        token = a.reserve({'x': 1})
        before = a.snapshot()
        with self.assertRaises(ValueError):
            b.settle(token, {'x': 1}, outcome='success')
        self.assertTrue(a.start(token))
        a.settle(token, {'x': 2}, outcome='success')
        self.assertEqual(before.reserved['x'], 1)
        self.assertEqual(before.spent['x'], 0)
        self.assertEqual(b.snapshot().spent['x'], 0)

    def test_pending_start_blocked_by_unknown_then_retry(self):
        budget = GlobalBudget({'x': 10})
        running = budget.reserve({'x': 3})
        pending = budget.reserve({'x': 4})
        self.assertTrue(budget.start(running))
        budget.settle(running, {'x': None}, outcome='failure')
        self.assertFalse(budget.start(pending))
        self.assertEqual(budget.snapshot().reserved['x'], 4)
        budget.resolve(running, {'x': 3})
        self.assertTrue(budget.start(pending))
        budget.settle(pending, {'x': 4}, outcome='success')
        self.assertEqual(budget.snapshot().spent['x'], 7)

    def test_pending_start_blocked_when_actual_plus_reserved_exceeds_limit(self):
        budget = GlobalBudget({'x': 10})
        running = budget.reserve({'x': 3})
        pending = budget.reserve({'x': 6})
        self.assertTrue(budget.start(running))
        budget.settle(running, {'x': 5}, outcome='success')
        self.assertFalse(budget.start(pending))
        budget.cancel(pending)
        self.assertEqual(budget.snapshot().spent['x'], 5)
        self.assertEqual(budget.snapshot().reserved['x'], 0)
        for action in (budget.start, budget.cancel):
            with self.assertRaises(ValueError):
                action(pending)

    def test_started_task_cannot_cancel_but_can_settle_after_unknown(self):
        budget = GlobalBudget({'x': 10})
        one, two = budget.reserve({'x': 3}), budget.reserve({'x': 3})
        self.assertTrue(budget.start(one))
        self.assertTrue(budget.start(two))
        with self.assertRaises(ValueError):
            budget.cancel(two)
        with self.assertRaises(ValueError):
            budget.start(two)
        budget.settle(one, {'x': None}, outcome='failure')
        budget.settle(two, {'x': 20}, outcome='failure')
        self.assertEqual(budget.snapshot().spent['x'], 20)
        budget.resolve(one, {'x': 8})
        self.assertEqual(budget.snapshot().spent['x'], 28)

    def test_token_type_state_and_foreign_token_validation(self):
        a, b = GlobalBudget({'x': 2}), GlobalBudget({'x': 2})
        token, other = a.reserve({'x': 1}), b.reserve({'x': 1})
        self.assertIs(type(token), object)
        class Evil:
            def __hash__(self):
                raise AssertionError('hash must not run')
            def __eq__(self, other):
                raise AssertionError('comparison must not run')
        for invalid in (True, False, 0, -1, 1.0, [], Evil(), other, object()):
            for operation in (a.start, a.cancel,
                              lambda t: a.settle(t, {'x': 0}, outcome='failure'),
                              lambda t: a.resolve(t, {'x': 0})):
                with self.subTest(invalid=invalid, operation=operation), self.assertRaises(ValueError):
                    operation(invalid)
        with self.assertRaises(ValueError):
            a.settle(token, {'x': 0}, outcome='failure')
        self.assertEqual(a.snapshot().reserved['x'], 1)
        a.cancel(token)
        self.assertEqual(a.snapshot().reserved['x'], 0)

    def test_start_cancel_race_has_one_winner(self):
        budget = GlobalBudget({'x': 1})
        token = budget.reserve({'x': 1})
        barrier = Barrier(2)
        def run(op):
            barrier.wait()
            try:
                op(token)
                return True
            except ValueError:
                return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            start = pool.submit(run, budget.start)
            cancel = pool.submit(run, budget.cancel)
            started, cancelled = start.result(), cancel.result()
        self.assertNotEqual(started, cancelled)
        if started:
            budget.settle(token, {'x': 1}, outcome='success')
        self.assertEqual(budget.snapshot().reserved['x'], 0)
        self.assertEqual(budget.snapshot().spent['x'], int(started))

    def test_reload_never_reuses_live_identity(self):
        old_budget = budget_module.GlobalBudget({'x': 1})
        old_token = old_budget.reserve({'x': 1})
        importlib.reload(budget_module)
        new_budget = budget_module.GlobalBudget({'x': 1})
        new_token = new_budget.reserve({'x': 1})
        self.assertIsNot(old_token, new_token)
        with self.assertRaises(ValueError):
            old_budget.start(new_token)
        with self.assertRaises(ValueError):
            new_budget.start(old_token)
        self.assertTrue(old_budget.start(old_token))
        self.assertTrue(new_budget.start(new_token))
        old_budget.settle(old_token, {'x': 1}, outcome='success')
        new_budget.settle(new_token, {'x': 1}, outcome='failure')

    def test_concurrent_duplicate_settlement_once(self):
        budget = GlobalBudget({'x': 5})
        token = budget.reserve({'x': 1})
        self.assertTrue(budget.start(token))
        barrier = Barrier(2)
        def settle():
            barrier.wait()
            try:
                budget.settle(token, {'x': 3}, outcome='failure')
                return True
            except ValueError:
                return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(settle) for _ in range(2)]
            outcomes = [f.result() for f in futures]
        self.assertEqual(sum(outcomes), 1)
        snap = budget.snapshot()
        self.assertEqual((snap.spent['x'], snap.reserved['x'], snap.failures), (3, 0, 1))

    def test_concurrent_duplicate_resolve_once(self):
        budget = GlobalBudget({'x': 5})
        token = budget.reserve({'x': 1})
        self.assertTrue(budget.start(token))
        budget.settle(token, {'x': None}, outcome='failure')
        barrier = Barrier(2)
        def resolve():
            barrier.wait()
            try:
                budget.resolve(token, {'x': 3})
                return True
            except ValueError:
                return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(resolve) for _ in range(2)]
            outcomes = [f.result() for f in futures]
        self.assertEqual(sum(outcomes), 1)
        snap = budget.snapshot()
        self.assertEqual((snap.spent['x'], snap.unknown, snap.failures), (3, 0, 1))


if __name__ == '__main__':
    unittest.main()
