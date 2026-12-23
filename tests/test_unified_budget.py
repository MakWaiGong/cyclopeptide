import copy
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from threading import Barrier
from unittest.mock import patch

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from cyclopeptide.evolution.unified_budget import UnifiedBudget, UnifiedError


class UnifiedBudgetTests(unittest.TestCase):
    def budget(self):
        return UnifiedBudget(4, {'calls': 10, 'ms': 20})

    def test_id_binding_serial_block_and_idempotence(self):
        b = self.budget()
        a = b.reserve('a', 'config', {'calls': 1, 'ms': 8})
        b.reserve('b', 'config', {'calls': 1, 'ms': 9})
        self.assertEqual(b.reserve('a', 'config', {'ms': 8, 'calls': 1}), a)
        for config, estimate in [('other', {'calls': 1, 'ms': 8}),
                                 ('config', {'calls': 1, 'ms': 7})]:
            with self.assertRaises(UnifiedError):
                b.reserve('a', config, estimate)
        self.assertEqual(b.start('a'), 'NEW')
        self.assertEqual(b.start('a'), 'ALREADY')
        self.assertTrue(b.snapshot().blocked)
        with self.assertRaises(UnifiedError): b.reserve('c', 'config', {'calls': 1, 'ms': 1})
        with self.assertRaises(UnifiedError): b.start('b')
        with self.assertRaises(UnifiedError): b.cancel('a')
        settled = b.settle('a', 'failure', {'calls': 1, 'ms': 7})
        self.assertEqual(b.settle('a', 'failure', {'calls': 1, 'ms': 7}), settled)
        with self.assertRaises(UnifiedError): b.settle('a', 'success', {'calls': 1, 'ms': 7})
        self.assertEqual(b.start('b'), 'NEW')
        snap = b.snapshot()
        self.assertEqual(snap.authorized_attempts, 2)
        self.assertEqual(dict(snap.spent), {'calls': 1, 'ms': 7})

    def test_unknown_dimensions_and_outcome_independently_block(self):
        b = self.budget()
        b.reserve('a', 'cfg', {'calls': 1, 'ms': 3})
        b.reserve('b', 'cfg', {'calls': 1, 'ms': 3})
        b.start('a')
        b.settle('a', 'unknown', {'calls': 1, 'ms': None})
        self.assertEqual(dict(b.snapshot().unknown_dimensions), {'calls': 0, 'ms': 1})
        b.resolve('a', {'ms': 5})
        self.assertTrue(b.snapshot().blocked)
        b.resolve('a', {}, outcome='failure')
        self.assertFalse(b.snapshot().blocked)
        record = b.resolve('a', {'ms': 5}, outcome='failure')
        self.assertEqual(record.actual, (('calls', 1), ('ms', 5)))
        with self.assertRaises(UnifiedError): b.resolve('a', {'ms': 6})
        with self.assertRaises(UnifiedError): b.resolve('a', {}, outcome='success')
        self.assertEqual(b.start('b'), 'NEW')
        self.assertEqual(dict(b.snapshot().spent), {'calls': 1, 'ms': 5})

    def test_overage_and_cancel_reserved(self):
        b = self.budget()
        b.reserve('a', 'cfg', {'calls': 1, 'ms': 3})
        b.reserve('b', 'cfg', {'calls': 1, 'ms': 15})
        b.start('a')
        b.settle('a', 'failure', {'calls': 2, 'ms': 8})
        self.assertEqual(dict(b.snapshot().spent), {'calls': 2, 'ms': 8})
        with self.assertRaises(UnifiedError): b.start('b')
        cancelled = b.cancel('b')
        self.assertEqual(b.cancel('b'), cancelled)
        self.assertEqual(b.reserve('b', 'cfg', {'calls': 1, 'ms': 15}), cancelled)
        with self.assertRaises(UnifiedError): b.start('b')
        self.assertEqual(b.snapshot().committed_attempts, 1)

    def test_input_validation_copy_and_immutability(self):
        class S(str): pass
        class Evil:
            def __hash__(self): raise AssertionError('user hash')
            def __eq__(self, other): raise AssertionError('user equality')
        for limit in (-1, True, 1.0):
            with self.assertRaises(UnifiedError): UnifiedBudget(limit, {'x': 1})
        for limits in ({}, {'x': True}, {' x': 1}, {'x': -1}, {'x': 1.0}, []):
            with self.assertRaises(UnifiedError): UnifiedBudget(1, limits)
        b = self.budget()
        for value in (None, '', ' x', S('x'), Evil()):
            with self.assertRaises(UnifiedError): b.reserve(value, 'c', {'calls': 1, 'ms': 1})
            with self.assertRaises(UnifiedError): b.reserve('a', value, {'calls': 1, 'ms': 1})
        for values in ({'calls': True, 'ms': 1}, {'calls': 1}, {'calls': 1, 'ms': None}, []):
            with self.assertRaises(UnifiedError): b.reserve('a', 'cfg', values)
        record = b.reserve('a', 'cfg', {'calls': 1, 'ms': 1})
        with self.assertRaises(FrozenInstanceError): record.state = 'settled'
        for copier in (copy.copy, copy.deepcopy):
            with self.assertRaises(TypeError): copier(b)
        self.assertEqual(b.snapshot().committed_attempts, 1)
        with self.assertRaises(UnifiedError): b.settle('a', 'success', {'calls': 1, 'ms': 1})
        b.start('a')
        for outcome, actual in [(True, {'calls': 1, 'ms': 1}),
                                ('success', {'calls': 1, 'ms': -1}),
                                ('success', {'calls': 1})]:
            with self.assertRaises(UnifiedError): b.settle('a', outcome, actual)
        self.assertEqual(b.lookup('a').state, 'authorized')

    def test_concurrent_same_id_single_new_and_distinct_blocked(self):
        b = self.budget()
        b.reserve('a', 'cfg', {'calls': 1, 'ms': 1})
        b.reserve('b', 'cfg', {'calls': 1, 'ms': 1})
        barrier = Barrier(24)
        def worker(_):
            barrier.wait()
            return b.start('a')
        with ThreadPoolExecutor(max_workers=24) as pool:
            results = list(pool.map(worker, range(24)))
        self.assertEqual(results.count('NEW'), 1)
        self.assertEqual(results.count('ALREADY'), 23)
        with self.assertRaises(UnifiedError): b.start('b')
        self.assertEqual(b.snapshot().authorized_attempts, 1)

    def test_concurrent_distinct_start_exactly_one(self):
        b = self.budget()
        for x in ('a', 'b'):
            b.reserve(x, 'cfg', {'calls': 1, 'ms': 1})
        barrier = Barrier(2)
        def worker(x):
            barrier.wait()
            try: return b.start(x)
            except UnifiedError: return 'blocked'
        with ThreadPoolExecutor(max_workers=2) as pool:
            result = list(pool.map(worker, ('a', 'b')))
        self.assertEqual(sorted(result), ['NEW', 'blocked'])
        self.assertEqual(b.snapshot().authorized_attempts, 1)

    def test_concurrent_same_settlement_and_resolution_idempotent(self):
        b = self.budget()
        b.reserve('a', 'cfg', {'calls': 1, 'ms': 1})
        b.start('a')
        barrier = Barrier(16)
        def settle(_):
            barrier.wait()
            return b.settle('a', 'failure', {'calls': 1, 'ms': None})
        with ThreadPoolExecutor(max_workers=16) as pool:
            records = list(pool.map(settle, range(16)))
        self.assertTrue(all(r == records[0] for r in records))
        barrier = Barrier(16)
        def resolve(_):
            barrier.wait()
            return b.resolve('a', {'ms': 7})
        with ThreadPoolExecutor(max_workers=16) as pool:
            records = list(pool.map(resolve, range(16)))
        self.assertTrue(all(r == records[0] for r in records))
        self.assertEqual(dict(b.snapshot().spent), {'calls': 1, 'ms': 7})
        self.assertFalse(b.snapshot().blocked)

    def test_publication_faults_each_transition(self):
        for operation in ('reserve', 'start', 'cancel', 'settle', 'resolve'):
            for timing in ('before', 'after'):
                with self.subTest(operation=operation, timing=timing):
                    b = self.budget()
                    if operation != 'reserve': b.reserve('a', 'cfg', {'calls': 1, 'ms': 1})
                    if operation in ('settle', 'resolve'): b.start('a')
                    if operation == 'resolve': b.settle('a', 'unknown', {'calls': 1, 'ms': None})
                    before = b.snapshot()
                    fn = {'reserve': lambda: b.reserve('a', 'cfg', {'calls': 1, 'ms': 1}),
                          'start': lambda: b.start('a'),
                          'cancel': lambda: b.cancel('a'),
                          'settle': lambda: b.settle('a', 'failure', {'calls': 1, 'ms': 2}),
                          'resolve': lambda: b.resolve('a', {'ms': 2}, outcome='failure')}[operation]
                    original = UnifiedBudget._publish
                    def failure(instance, root):
                        if timing == 'after': original(instance, root)
                        raise RuntimeError('injected')
                    with patch.object(UnifiedBudget, '_publish', failure):
                        with self.assertRaises(RuntimeError): fn()
                    after = b.snapshot()
                    if timing == 'before':
                        self.assertEqual(before, after)
                    else:
                        self.assertNotEqual(before, after)
                    if operation == 'start' and timing == 'after':
                        self.assertTrue(after.blocked)
                        with self.assertRaises(UnifiedError): b.reserve('b', 'cfg', {'calls': 1, 'ms': 1})
                        self.assertEqual(fn(), 'ALREADY')
                    else:
                        fn()
                    if operation in ('settle', 'resolve'):
                        self.assertEqual(dict(b.snapshot().spent), {'calls': 1, 'ms': 2})

    def test_capacity_cancel_while_authorized_and_exact_rechecks(self):
        b = UnifiedBudget(2, {'x': 10})
        b.reserve('a', 'cfg', {'x': 4})
        b.reserve('b', 'cfg', {'x': 6})
        with self.assertRaises(UnifiedError): b.reserve('c', 'cfg', {'x': 0})
        self.assertEqual(b.start('a'), 'NEW')
        self.assertEqual(b.cancel('b').state, 'cancelled')
        with self.assertRaises(UnifiedError): b.reserve('c', 'cfg', {'x': 0})
        b.settle('a', 'failure', {'x': 11})
        self.assertEqual(dict(b.snapshot().spent), {'x': 11})
        with self.assertRaises(UnifiedError): b.reserve('c', 'cfg', {'x': 0})
        self.assertEqual(b.snapshot().authorized_attempts, 1)

    def test_concurrent_conflicting_resolve_has_one_winner(self):
        b = UnifiedBudget(1, {'x': 5})
        b.reserve('a', 'cfg', {'x': 1})
        b.start('a')
        b.settle('a', 'unknown', {'x': None})
        barrier = Barrier(2)
        def worker(value):
            barrier.wait()
            try:
                b.resolve('a', {'x': value}, outcome='failure')
                return True
            except UnifiedError:
                return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            result = list(pool.map(worker, (2, 3)))
        self.assertEqual(sum(result), 1)
        snap = b.snapshot()
        self.assertIn(dict(snap.spent)['x'], (2, 3))
        self.assertFalse(snap.blocked)
        self.assertEqual(snap.authorized_attempts, 1)

    def test_conflicting_multi_dimension_resolution_is_atomic(self):
        b = self.budget()
        b.reserve('a', 'cfg', {'calls': 1, 'ms': 1})
        b.start('a')
        b.settle('a', 'unknown', {'calls': 1, 'ms': None})
        before = b.snapshot()
        with self.assertRaises(UnifiedError):
            b.resolve('a', {'calls': 2, 'ms': 8}, outcome='failure')
        self.assertEqual(b.snapshot(), before)
        b.resolve('a', {'ms': 8})
        self.assertTrue(b.snapshot().blocked)
        b.resolve('a', {}, outcome='failure')
        self.assertFalse(b.snapshot().blocked)

    def test_snapshot_blocked_is_not_capacity_or_execution_permit(self):
        b = UnifiedBudget(2, {'x': 10})
        b.reserve('a', 'cfg', {'x': 2})
        b.reserve('b', 'cfg', {'x': 8})
        b.start('a')
        running = b.snapshot()
        self.assertTrue(running.blocked)
        self.assertEqual(dict(running.unknown_dimensions), {'x': 0})
        b.settle('a', 'failure', {'x': 3})
        overage = b.snapshot()
        self.assertFalse(overage.blocked)
        self.assertEqual(dict(overage.spent)['x'] + dict(overage.reserved)['x'], 11)
        with self.assertRaises(UnifiedError): b.start('b')
        with self.assertRaises(UnifiedError): b.reserve('c', 'cfg', {'x': 0})
        b.cancel('b')
        b.reserve('c', 'cfg', {'x': 1})
        self.assertFalse(b.snapshot().blocked)
        with self.assertRaises(UnifiedError): b.reserve('d', 'cfg', {'x': 0})


if __name__ == '__main__':
    unittest.main()