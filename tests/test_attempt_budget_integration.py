"""CPU-only integration tests for cooperative score authorizations."""
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cyclopeptide.evolution.attempt_ledger import AttemptLedger, LedgerError, State
from cyclopeptide.evolution.generation import (CandidateFailure, Individual, Proposal,
    ScoreAuthorizations, run_generation)
from cyclopeptide.evolution.search import GenerationPlan, run_search
from cyclopeptide.evolution.selection import Candidate


def config(ledger, *ids):
    return ScoreAuthorizations(ledger, "public-config", tuple(ids))


def generation(authorization, score, propose=None, attempts=1):
    return run_generation([], [], (), population_target=0, parent_target=0,
        max_attempts=attempts, max_completed_scores=attempts,
        propose=propose or (lambda parents, n: Proposal(str(n), "pose", b"x")),
        score=score, score_authorizations=authorization)


def search(authorization, score, propose=None, generations=2, attempts=1):
    return run_search([], generations=generations, population_target=0, parent_target=0,
        max_attempts=attempts, max_completed_scores=attempts,
        plan=lambda g, p: GenerationPlan((), ()),
        propose=propose or (lambda g, p, n: Proposal("same", "pose", b"x")),
        score=score, score_authorizations=authorization)


class AuthorizationIntegration(unittest.TestCase):
    def test_search_cache_hits_and_distinct_generations(self):
        ledger = AttemptLedger(2)
        calls = []
        r = search(config(ledger, "g0", "g1"), lambda p: calls.append(p.key) or (.2, .3))
        self.assertEqual((len(calls), r.score_calls, r.score_cache_hits), (1, 1, 1))
        self.assertIs(ledger.lookup("g0").state, State.SUCCESS)
        self.assertIsNone(ledger.lookup("g1"))
        ledger = AttemptLedger(2)
        search(config(ledger, "g0", "g1"), lambda p: (.2, .3),
               propose=lambda g, p, n: Proposal(str(g), "pose", b"x"))
        self.assertEqual(ledger.counts().success, 2)

    def test_failed_cache_and_duplicate_do_not_get_extra_authorizations(self):
        ledger = AttemptLedger(1)
        def bad(p):
            raise CandidateFailure("expected")
        r = search(config(ledger, "a", "b"), bad)
        self.assertEqual([x.attempts[0].status for x in r.generations],
                         ["score_failed", "cached_failure"])
        self.assertIs(ledger.lookup("a").state, State.FAILURE)
        self.assertIsNone(ledger.lookup("b"))
        ledger = AttemptLedger(2)
        generation(config(ledger, "a", "b"), lambda p: (.2, .2),
                   propose=lambda p, n: Proposal("same", "pose", b"x"), attempts=2)
        self.assertIsNone(ledger.lookup("b"))

    def test_validation_precedes_callbacks(self):
        calls = []
        for ids in [("a", "a"), ("a",), ("a", "")]:
            with self.assertRaises(ValueError):
                search(config(AttemptLedger(2), *ids), lambda p: calls.append(1))
        self.assertEqual(calls, [])

    def test_reuse_and_capacity_never_dispatch(self):
        ledger = AttemptLedger(1)
        calls = []
        generation(config(ledger, "a"), lambda p: calls.append(1) or (.2, .2))
        for name in ("a", "b"):
            with self.assertRaises(LedgerError):
                generation(config(ledger, name), lambda p: calls.append(2))
        self.assertEqual(calls, [1])

    def test_proposal_failure_skips_preallocated_slot(self):
        ledger = AttemptLedger(1)
        def propose(p, n):
            if n == 1:
                raise CandidateFailure("no proposal")
            return Proposal("good", "pose", b"x")
        generation(config(ledger, "unused", "used"), lambda p: (.2, .2), propose, 2)
        self.assertIsNone(ledger.lookup("unused"))
        self.assertIs(ledger.lookup("used").state, State.SUCCESS)

    def test_bad_return_is_successful_callback_not_successful_validation(self):
        ledger = AttemptLedger(1)
        with self.assertRaises(ValueError):
            search(config(ledger, "id"), lambda p: (2, 0), generations=1)
        self.assertIs(ledger.lookup("id").state, State.SUCCESS)

    def test_unexpected_error_unknown_blocks_until_reconciled(self):
        ledger = AttemptLedger(2)
        original = RuntimeError("scorer error")
        def bad(p):
            raise original
        with self.assertRaises(RuntimeError) as caught:
            generation(config(ledger, "a"), bad)
        self.assertIs(caught.exception, original)
        self.assertIs(ledger.lookup("a").state, State.UNKNOWN)
        with self.assertRaises(LedgerError):
            generation(config(ledger, "b"), lambda p: (.1, .1))
        ledger.reconcile("a", State.FAILURE)
        generation(config(ledger, "b"), lambda p: (.1, .1))

    def test_publication_before_and_after_each_transition(self):
        class Inject(AttemptLedger):
            def __init__(self, transition, after):
                super().__init__(1)
                self.transition, self.after, self.fired = transition, after, False
            def _publish(self, records):
                state = records[0].state
                if state is self.transition and not self.fired:
                    self.fired = True
                    if self.after:
                        super()._publish(records)
                    raise RuntimeError("publication lost")
                super()._publish(records)
        for transition in (State.RESERVED, State.AUTHORIZED, State.SUCCESS):
            for after in (False, True):
                with self.subTest(transition=transition, after=after):
                    ledger, calls = Inject(transition, after), []
                    with self.assertRaisesRegex(RuntimeError, "publication lost"):
                        generation(config(ledger, "held"), lambda p: calls.append(1) or (.1, .1))
                    record = ledger.lookup("held")
                    expected = ({State.RESERVED: (None, State.RESERVED),
                                 State.AUTHORIZED: (State.RESERVED, State.AUTHORIZED),
                                 State.SUCCESS: (State.AUTHORIZED, State.SUCCESS)}[transition][after])
                    self.assertEqual(None if record is None else record.state, expected)
                    self.assertEqual(len(calls), int(transition is State.SUCCESS))
                    if record and record.state is State.RESERVED:
                        ledger.cancel("held")
                        self.assertIs(ledger.lookup("held").state, State.CANCELLED)
                    if record and record.state in (State.AUTHORIZED, State.SUCCESS):
                        with self.assertRaises(LedgerError):
                            generation(config(ledger, "held"), lambda p: calls.append(2))
                        self.assertNotIn(2, calls)

    def test_cleanup_error_does_not_hide_callback_error(self):
        class BadFinish(AttemptLedger):
            def finish(self, request_id, outcome):
                raise RuntimeError("cleanup error")
        for error in (RuntimeError("original"), CandidateFailure("original")):
            for use_search in (False, True):
                ledger = BadFinish(1)
                def bad(p):
                    raise error
                with self.assertRaises(type(error)) as caught:
                    if use_search:
                        search(config(ledger, "held"), bad, generations=1)
                    else:
                        generation(config(ledger, "held"), bad)
                self.assertIs(caught.exception, error)
                self.assertIs(ledger.lookup("held").state, State.AUTHORIZED)

    def test_outcome_publication_failure_preserves_original(self):
        class Inject(AttemptLedger):
            def __init__(self, after):
                super().__init__(1)
                self.after = after
            def _publish(self, records):
                if records[0].state in (State.UNKNOWN, State.FAILURE):
                    if self.after:
                        super()._publish(records)
                    raise RuntimeError("cleanup publication failed")
                super()._publish(records)
        for exception in (RuntimeError("original"), CandidateFailure("original")):
            for after in (False, True):
                ledger = Inject(after)
                def bad(p):
                    raise exception
                with self.assertRaises(type(exception)) as caught:
                    search(config(ledger, "held"), bad, generations=1)
                self.assertIs(caught.exception, exception)
                expected = (State.FAILURE if isinstance(exception, CandidateFailure)
                            else State.UNKNOWN) if after else State.AUTHORIZED
                self.assertIs(ledger.lookup("held").state, expected)

    def test_infrastructure_candidate_failure_is_not_cached(self):
        class Broken(AttemptLedger):
            def reserve(self, request_id, configuration):
                raise CandidateFailure("infrastructure")
        original_calls = []
        with self.assertRaisesRegex(CandidateFailure, "infrastructure"):
            search(config(Broken(2), "a", "b"),
                   lambda p: original_calls.append(1) or (.1, .1))
        self.assertEqual(original_calls, [])

    def test_known_candidate_failure_cleanup_failure_does_not_continue(self):
        class Broken(AttemptLedger):
            def finish(self, request_id, outcome):
                raise RuntimeError("unavailable")
        calls = []
        def fail(p):
            calls.append(p.key)
            raise CandidateFailure("original")
        with self.assertRaisesRegex(CandidateFailure, "original"):
            generation(config(Broken(2), "a", "b"), fail, attempts=2)
        self.assertEqual(len(calls), 1)

    def test_cleanup_failure_retains_exception_chain_and_diagnostics(self):
        class BadFinish(AttemptLedger):
            def __init__(self):
                super().__init__(2)
                self.cleanup = RuntimeError("finish failed")
            def finish(self, request_id, outcome):
                raise self.cleanup
        for kind in (CandidateFailure, RuntimeError):
            for use_search in (False, True):
                for suppress in (False, True):
                    with self.subTest(kind=kind, search=use_search, suppress=suppress):
                        ledger = BadFinish()
                        observed = []
                        authorization = ScoreAuthorizations(ledger, "public-config", ("held",),
                            lambda request_id, error: observed.append((request_id, error)))
                        original = kind("original")
                        cause = ValueError("explicit cause")
                        context = LookupError("original context")
                        def bad(p):
                            try:
                                raise context
                            except LookupError:
                                original.__cause__ = cause
                                original.__suppress_context__ = suppress
                                raise original
                        try:
                            raise OSError("caller is handling an exception")
                        except OSError:
                            with self.assertRaises(kind) as caught:
                                if use_search:
                                    search(authorization, bad, generations=1)
                                else:
                                    generation(authorization, bad)
                        self.assertIs(caught.exception, original)
                        self.assertIs(original.__cause__, cause)
                        self.assertIs(original.__context__, context)
                        self.assertIs(original.__suppress_context__, suppress)
                        self.assertEqual(observed, [("held", ledger.cleanup)])
                        self.assertIs(ledger.lookup("held").state, State.AUTHORIZED)
                        # AUTHORIZED alone does not block another ID: caller coordination is required.
                        ledger.reserve("other", "public-config")
                        ledger.start("other")
                        self.assertIs(ledger.lookup("other").state, State.AUTHORIZED)

    def test_cleanup_observer_failure_does_not_replace_original(self):
        class BadFinish(AttemptLedger):
            def finish(self, request_id, outcome):
                raise RuntimeError("finish failure")
        def observer(request_id, error):
            raise RuntimeError("observer failure")
        for use_search in (False, True):
            ledger = BadFinish(1)
            authorization = ScoreAuthorizations(ledger, "public-config", ("held",), observer)
            original = CandidateFailure("original")
            def score(p):
                raise original
            with self.assertRaises(CandidateFailure) as caught:
                if use_search:
                    search(authorization, score, generations=1)
                else:
                    generation(authorization, score)
            self.assertIs(caught.exception, original)
            self.assertIs(ledger.lookup("held").state, State.AUTHORIZED)

    def test_hostile_exception_attribute_hooks_and_traceback(self):
        class BadFinish(AttemptLedger):
            def finish(self, request_id, outcome):
                raise RuntimeError("cleanup")
        class StrictFailure(CandidateFailure):
            def __setattr__(self, name, value):
                raise AssertionError("attribute write rejected")
        for use_search in (False, True):
            original = StrictFailure("original")
            cause = ValueError("cause")
            def scorer_with_explicit_cause(p):
                raise original from cause
            try:
                if use_search:
                    search(config(BadFinish(1), "held"), scorer_with_explicit_cause,
                           generations=1)
                else:
                    generation(config(BadFinish(1), "held"), scorer_with_explicit_cause)
            except StrictFailure as caught:
                self.assertIs(caught, original)
                self.assertIs(caught.__cause__, cause)
                frames = []
                traceback = caught.__traceback__
                while traceback is not None:
                    frames.append(traceback.tb_frame.f_code.co_name)
                    traceback = traceback.tb_next
                self.assertIn("scorer_with_explicit_cause", frames)
            else:
                self.fail("original exception did not propagate")

    def test_exception_descriptors_cannot_mask_original_or_chain(self):
        class BadFinish(AttemptLedger):
            def __init__(self, after):
                super().__init__(1)
                self.after = after
                self.error = RuntimeError("cleanup failed")
            def finish(self, request_id, outcome):
                if self.after:
                    super().finish(request_id, outcome)
                raise self.error

        def forbidden_get(self):
            raise RuntimeError("subclass descriptor get")
        def forbidden_set(self, value):
            raise RuntimeError("subclass descriptor set")
        descriptor = property(forbidden_get, forbidden_set)
        class HostileFailure(CandidateFailure):
            __cause__ = descriptor
            __context__ = descriptor
            __suppress_context__ = descriptor
            __traceback__ = descriptor

        slots = BaseException.__dict__
        for use_search in (False, True):
            for after in (False, True):
                for suppress in (False, True):
                    with self.subTest(search=use_search, after=after, suppress=suppress):
                        ledger = BadFinish(after)
                        observed = []
                        auth = ScoreAuthorizations(ledger, "public-config", ("held",),
                            lambda request_id, error: observed.append((request_id, error)))
                        original = HostileFailure("original")
                        cause = ValueError("explicit cause")
                        context = LookupError("original context")
                        def scorer(p):
                            try:
                                raise context
                            except LookupError:
                                slots["__cause__"].__set__(original, cause)
                                slots["__suppress_context__"].__set__(original, suppress)
                                raise original
                        try:
                            raise OSError("outer context")
                        except OSError:
                            try:
                                if use_search:
                                    search(auth, scorer, generations=1)
                                else:
                                    generation(auth, scorer)
                            except HostileFailure as caught:
                                self.assertIs(caught, original)
                                self.assertIs(slots["__cause__"].__get__(caught), cause)
                                self.assertIs(slots["__context__"].__get__(caught), context)
                                self.assertIs(slots["__suppress_context__"].__get__(caught), suppress)
                                tb = slots["__traceback__"].__get__(caught)
                                frames = []
                                while tb:
                                    frames.append(tb.tb_frame.f_code.co_name)
                                    tb = tb.tb_next
                                self.assertIn("scorer", frames)
                            else:
                                self.fail("original exception did not propagate")
                        self.assertEqual(observed, [("held", ledger.error)])
                        self.assertIs(ledger.lookup("held").state,
                                      State.FAILURE if after else State.AUTHORIZED)

    def test_lazy_result_failure_is_after_callback_return(self):
        for use_search in (False, True):
            ledger = AttemptLedger(1)
            events = []
            def score(p):
                events.append("returned")
                def values():
                    events.append("iterated")
                    raise RuntimeError("lazy failure")
                    yield 0
                return values()
            with self.assertRaisesRegex(RuntimeError, "lazy failure"):
                if use_search:
                    search(config(ledger, "held"), score, generations=1)
                else:
                    generation(config(ledger, "held"), score)
            self.assertEqual(events, ["returned", "iterated"])
            self.assertIs(ledger.lookup("held").state, State.SUCCESS)

    def test_same_id_concurrent_only_one_dispatch(self):
        ledger = AttemptLedger(1)
        entered, release = threading.Event(), threading.Event()
        calls, errors = [], []
        def score(p):
            calls.append(1)
            entered.set()
            self.assertTrue(release.wait(5))
            return (.1, .1)
        def run():
            try:
                generation(config(ledger, "same"), score)
            except BaseException as exc:
                errors.append(exc)
        a = threading.Thread(target=run)
        a.start()
        self.assertTrue(entered.wait(5))
        try:
            run()
        finally:
            release.set()
            a.join(5)
        self.assertFalse(a.is_alive())
        self.assertEqual(calls, [1])
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], LedgerError)

if __name__ == "__main__":
    unittest.main()
