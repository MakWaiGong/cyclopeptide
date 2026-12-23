import concurrent.futures
import copy
from dataclasses import FrozenInstanceError
from threading import Barrier, Event, current_thread
from unittest.mock import patch

import unittest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from cyclopeptide.evolution.attempt_ledger import (
    AttemptLedger, LedgerError, StartResult, State,
)



class TestAttemptLedger(unittest.TestCase):
    def test_copy_and_deepcopy_cannot_fork_attempt_capacity(self):
        ledger = AttemptLedger(1)
        for copier in (copy.copy, copy.deepcopy):
            with self.assertRaises(TypeError):
                copier(ledger)
        ledger.reserve("a", "cfg")
        self.assertIs(ledger.start("a"), StartResult.NEW)
        for copier in (copy.copy, copy.deepcopy):
            with self.assertRaises(TypeError):
                copier(ledger)
        self.assertEqual(ledger.counts().consumed, 1)
        with self.assertRaises(LedgerError):
            ledger.reserve("b", "cfg")

    def test_idempotence_capacity_and_nonrefundable_authorization(self):
        ledger = AttemptLedger(1)
        assert ledger.reserve("one", "config").state is State.RESERVED
        assert ledger.reserve("one", "config") == ledger.lookup("one")
        with self.assertRaises(LedgerError):
            ledger.reserve("one", "different")
        with self.assertRaises(LedgerError):
            ledger.reserve("two", "config")
        assert ledger.start("one") is StartResult.NEW
        assert ledger.start("one") is StartResult.ALREADY
        with self.assertRaises(LedgerError):
            ledger.cancel("one")
        assert ledger.finish("one", State.FAILURE).state is State.FAILURE
        assert ledger.finish("one", State.FAILURE).state is State.FAILURE
        with self.assertRaises(LedgerError):
            ledger.finish("one", State.SUCCESS)
        with self.assertRaises(LedgerError):
            ledger.reserve("two", "config")
        assert ledger.counts().consumed == ledger.counts().committed == 1
        assert ledger.start("one") is StartResult.ALREADY


    def test_cancel_does_not_reuse_identity(self):
        ledger = AttemptLedger(1)
        ledger.reserve("a", "cfg")
        assert ledger.cancel("a").state is State.CANCELLED
        assert ledger.cancel("a").state is State.CANCELLED
        assert ledger.reserve("a", "cfg").state is State.CANCELLED
        with self.assertRaises(LedgerError):
            ledger.start("a")
        ledger.reserve("b", "cfg")
        assert ledger.counts().committed == 1


    def test_unknown_blocks_only_new_reserve_and_authorization_until_reconciled(self):
        ledger = AttemptLedger(3)
        ledger.reserve("a", "cfg")
        ledger.reserve("b", "cfg")
        assert ledger.start("a") is StartResult.NEW
        ledger.finish("a", State.UNKNOWN)
        assert ledger.finish("a", State.UNKNOWN).state is State.UNKNOWN
        assert ledger.start("a") is StartResult.ALREADY
        assert ledger.reserve("a", "cfg").state is State.UNKNOWN
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "cfg")
        with self.assertRaises(LedgerError):
            ledger.start("b")
        with self.assertRaises(LedgerError):
            ledger.finish("a", State.SUCCESS)
        assert ledger.reconcile("a", State.SUCCESS).state is State.SUCCESS
        assert ledger.reconcile("a", State.SUCCESS).state is State.SUCCESS
        with self.assertRaises(LedgerError):
            ledger.reconcile("a", State.FAILURE)
        assert ledger.start("b") is StartResult.NEW
        assert ledger.counts().consumed == 2


    def test_id_validation_and_record_immutability(self):
        class StrSubclass(str):
            pass

        with self.assertRaises(LedgerError):
            AttemptLedger(True)
        ledger = AttemptLedger(1)
        for bad in ("", None, 1, StrSubclass("x")):
            with self.assertRaises(LedgerError):
                ledger.reserve(bad, "cfg")
            with self.assertRaises(LedgerError):
                ledger.reserve("x", bad)
        record = ledger.reserve("secret-id", "secret-config")
        assert "secret" not in repr(record)
        with self.assertRaises(FrozenInstanceError):
            record.state = State.SUCCESS
        with self.assertRaises(LedgerError):
            ledger.finish("secret-id", "success")
        with self.assertRaises(LedgerError):
            ledger.reconcile("secret-id", State.SUCCESS)
        assert ledger.lookup("missing") is None


    def test_concurrent_reserve_and_start_has_only_one_new(self):
        ledger = AttemptLedger(1)
        barrier = Barrier(32)

        def worker(_):
            barrier.wait()
            ledger.reserve("one", "cfg")
            return ledger.start("one")

        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
            results = list(pool.map(worker, range(32)))
        assert results.count(StartResult.NEW) == 1
        assert results.count(StartResult.ALREADY) == 31
        assert ledger.counts().consumed == 1
        assert ledger.counts().committed == 1


    def test_concurrent_distinct_reservations_never_exceed_limit(self):
        ledger = AttemptLedger(5)
        barrier = Barrier(30)

        def worker(n):
            barrier.wait()
            try:
                ledger.reserve(str(n), "cfg")
                return True
            except LedgerError:
                return False

        with concurrent.futures.ThreadPoolExecutor(max_workers=30) as pool:
            results = list(pool.map(worker, range(30)))
        assert sum(results) == 5
        assert ledger.counts().reserved == 5
        assert ledger.counts().committed == 5


    def test_fault_before_and_after_publication_recover_by_id(self):
        ledger = AttemptLedger(1)
        real_publish = AttemptLedger._publish

        def before(self, root):
            raise RuntimeError("before publication")

        with patch.object(AttemptLedger, "_publish", before):
            with self.assertRaises(RuntimeError):
                ledger.reserve("a", "cfg")
        assert ledger.lookup("a") is None
        assert ledger.counts().committed == 0

        def after(self, root):
            real_publish(self, root)
            raise RuntimeError("lost receipt")

        with patch.object(AttemptLedger, "_publish", after):
            with self.assertRaises(RuntimeError):
                ledger.reserve("a", "cfg")
        assert ledger.reserve("a", "cfg").state is State.RESERVED
        with patch.object(AttemptLedger, "_publish", after):
            with self.assertRaises(RuntimeError):
                ledger.start("a")
        assert ledger.lookup("a").state is State.AUTHORIZED
        assert ledger.start("a") is StartResult.ALREADY
        assert ledger.counts().consumed == 1
        # A lost authorization receipt does not show whether external work ran.
        ledger.finish("a", State.UNKNOWN)
        assert ledger.counts().unknown == 1
        ledger.reconcile("a", State.FAILURE)
        assert ledger.counts().consumed == 1


    def test_finish_and_reconcile_receipt_loss_and_conflict(self):
        ledger = AttemptLedger(1)
        ledger.reserve("x", "cfg")
        ledger.start("x")
        real_publish = AttemptLedger._publish

        def after(self, root):
            real_publish(self, root)
            raise RuntimeError("lost receipt")

        with patch.object(AttemptLedger, "_publish", after):
            with self.assertRaises(RuntimeError):
                ledger.finish("x", State.UNKNOWN)
        assert ledger.finish("x", State.UNKNOWN).state is State.UNKNOWN
        with patch.object(AttemptLedger, "_publish", after):
            with self.assertRaises(RuntimeError):
                ledger.reconcile("x", State.SUCCESS)
        assert ledger.reconcile("x", State.SUCCESS).state is State.SUCCESS
        with self.assertRaises(LedgerError):
            ledger.reconcile("x", State.FAILURE)
        assert ledger.counts().consumed == 1


    def test_lost_receipt_window_requires_caller_coordination(self):
        ledger = AttemptLedger(3)
        ledger.reserve("a", "cfg")
        lost = Event()
        other_started = Event()
        original = AttemptLedger._publish

        def fault_after_authorizing_a(instance, root):
            original(instance, root)
            if (current_thread().name.startswith("loss-owner") and
                    any(r.request_id == "a" and r.state is State.AUTHORIZED for r in root)):
                raise RuntimeError("lost authorization receipt")

        def owner():
            with patch.object(AttemptLedger, "_publish", fault_after_authorizing_a):
                with self.assertRaises(RuntimeError):
                    ledger.start("a")
                lost.set()
                self.assertTrue(other_started.wait(5))
            # There was no automatic UNKNOWN while the caller was delayed.
            self.assertEqual(ledger.lookup("a").state, State.AUTHORIZED)
            ledger.finish("a", State.UNKNOWN)

        def concurrent_caller():
            self.assertTrue(lost.wait(5))
            ledger.reserve("b", "cfg")
            result = ledger.start("b")
            other_started.set()
            return result

        # Different executors give the faulting thread a distinct name; the
        # second thread demonstrates the real interval before UNKNOWN is saved.
        with concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="loss-owner") as first:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="other") as second:
                a = first.submit(owner)
                b = second.submit(concurrent_caller)
                self.assertIs(b.result(timeout=10), StartResult.NEW)
                a.result(timeout=10)
        with self.assertRaises(LedgerError):
            ledger.reserve("c", "cfg")
        self.assertEqual(ledger.counts().consumed, 2)
