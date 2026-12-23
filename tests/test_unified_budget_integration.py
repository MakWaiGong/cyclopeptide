"""Synthetic, CPU-only integration tests; no external scoring or resources."""
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from cyclopeptide.evolution.attempt_ledger import AttemptLedger
from cyclopeptide.evolution.generation import (CachedScore, CandidateFailure, Proposal,
    ScoreAuthorizations, UnifiedScoreAuthorizations, UnknownScoreCosts, run_generation)
from cyclopeptide.evolution.search import GenerationPlan, run_search
from cyclopeptide.evolution.unified_budget import UnifiedBudget, UnifiedError


def setup(ledger=None, count=2, measure=lambda _: {'cpu': 2, 'ms': 3}):
    ledger = ledger or UnifiedBudget(8, {'cpu': 20, 'ms': 20})
    return UnifiedScoreAuthorizations(ledger, 'cfg', tuple('id%d' % i for i in range(count)),
        tuple({'cpu': 3, 'ms': 4} for _ in range(count)), measure, {}, {}, {})


def gen(cfg, score, *, attempts=1, propose=None, **kw):
    return run_generation([], [], (), population_target=0, parent_target=0,
        max_attempts=attempts, max_completed_scores=attempts,
        propose=propose or (lambda p, n: Proposal(str(n), 'pose', b'x')),
        score=score, unified_score_authorizations=cfg, **kw)


def search(cfg, score, *, generations=2, attempts=1, propose=None, **kw):
    return run_search([], generations=generations, population_target=0, parent_target=0,
        max_attempts=attempts, max_completed_scores=attempts,
        plan=lambda g, p: GenerationPlan((), ()),
        propose=propose or (lambda g, p, n: Proposal('same', 'pose', b'x')),
        score=score, unified_score_authorizations=cfg, **kw)


class UnifiedIntegration(unittest.TestCase):
    def test_cache_reuse_and_distinct_ids_across_generations(self):
        cfg=setup()
        calls=[]
        result=search(cfg, lambda p: calls.append(p.key) or (.2,.3))
        self.assertEqual((len(calls),result.score_calls,result.score_cache_hits),(1,1,1))
        self.assertEqual(cfg.ledger.lookup('id0').state,'settled')
        self.assertIsNone(cfg.ledger.lookup('id1'))
        cfg=setup()
        search(cfg, lambda p: (.2,.3), propose=lambda g,p,n: Proposal(str(g),'pose',b'x'))
        self.assertEqual(cfg.ledger.snapshot().authorized_attempts,2)

    def test_internal_cache_is_authorized(self):
        cfg=setup(count=1)
        gen(cfg, lambda p: CachedScore((.2,.3)))
        self.assertEqual(cfg.ledger.snapshot().authorized_attempts,1)
        self.assertEqual(dict(cfg.ledger.snapshot().spent),{'cpu':2,'ms':3})

    def test_mutual_exclusion_and_prevalidation_before_callbacks(self):
        old=ScoreAuthorizations(AttemptLedger(1),'c',('x',))
        calls=[]
        cfg=setup(count=1)
        with self.assertRaises(ValueError):
            gen(cfg,lambda p:calls.append('score'),score_authorizations=old)
        with self.assertRaises(ValueError):
            search(cfg,lambda p:calls.append('score'),generations=1,score_authorizations=old)
        cfg=UnifiedScoreAuthorizations(cfg.ledger,'cfg',('a','a'),({'cpu':1,'ms':1},)*2,
                                       None,{},{},{})
        with self.assertRaises(ValueError):
            gen(cfg,lambda p:calls.append('score'),attempts=2,
                propose=lambda p,n:calls.append('proposal'))
        cfg=UnifiedScoreAuthorizations(cfg.ledger,'cfg',('a','b'),
                                       ({'cpu':1,'ms':1},{'cpu':True,'ms':1}),None,{},{},{})
        with self.assertRaises(ValueError):
            search(cfg,lambda p:calls.append('score'),
                   propose=lambda g,p,n:calls.append('proposal'))
        self.assertFalse(calls)

    def test_estimates_are_snapshotted_before_callbacks(self):
        cfg=setup(count=2)
        def proposal(p,n):
            cfg.estimates[1]['cpu']=999
            return Proposal(str(n),'pose',b'x')
        gen(cfg,lambda p:(.2,.3),attempts=2,propose=proposal)
        self.assertEqual(dict(cfg.ledger.lookup('id1').estimate),{'cpu':3,'ms':4})

    def test_missing_invalid_and_exception_measurements_stop(self):
        def raise_measure(_): raise RuntimeError('meter failed')
        for measure in (None, lambda _: {'cpu': 1}, lambda _: {'cpu': True,'ms': 1},
                        raise_measure, lambda _: {'cpu': 1,'ms': None}):
            for use_search in (False,True):
                cfg=setup(count=2,measure=measure)
                calls=[]
                with self.assertRaises(UnknownScoreCosts):
                    if use_search:
                        search(cfg,lambda p: calls.append('score') or (.2,.3),
                               propose=lambda g,p,n: calls.append('proposal') or Proposal(str(g),'p',b'x'))
                    else:
                        gen(cfg,lambda p: calls.append('score') or (.2,.3),attempts=2,
                            propose=lambda p,n: calls.append('proposal') or Proposal(str(n),'p',b'x'))
                self.assertEqual(calls,['proposal','score'])
                self.assertTrue(cfg.ledger.snapshot().blocked)
                self.assertIsNone(cfg.ledger.lookup('id1'))
                if measure is not None and measure.__name__ == '<lambda>' and measure('x').get('ms') is None and len(measure('x')) == 2:
                    self.assertEqual(dict(cfg.ledger.lookup('id0').actual), {'cpu':1,'ms':None})
                else:
                    self.assertEqual(dict(cfg.ledger.lookup('id0').actual), {'cpu':None,'ms':None})
                    self.assertIn('id0',cfg.observation_errors)

    def test_candidate_failure_known_can_continue_unknown_must_propagate(self):
        for use_search in (False,True):
            cfg=setup(measure=lambda _: {'cpu':None,'ms':3})
            error=CandidateFailure('original')
            cause=ValueError('cause')
            def score(p): raise error from cause
            calls=[]
            try:
                if use_search:
                    search(cfg,score,propose=lambda g,p,n:calls.append(g) or Proposal(str(g),'p',b'x'))
                else:
                    gen(cfg,score,attempts=2,propose=lambda p,n:calls.append(n) or Proposal(str(n),'p',b'x'))
            except CandidateFailure as actual:
                self.assertIs(actual,error)
                self.assertIs(actual.__cause__,cause)
                self.assertIn('score', [x.name for x in __import__('traceback').extract_tb(actual.__traceback__)])
            else: self.fail('candidate error swallowed')
            self.assertEqual(len(calls),1)
            self.assertEqual(cfg.ledger.lookup('id0').outcome,'failure')
            self.assertTrue(cfg.ledger.snapshot().blocked)
        cfg=setup()
        calls=[]
        def fail(p):
            calls.append(1)
            raise CandidateFailure('normal')
        gen(cfg,fail,attempts=2)
        self.assertEqual(len(calls),2)
        self.assertEqual(cfg.ledger.snapshot().authorized_attempts,2)

    def test_observer_and_settlement_failure_preserve_original(self):
        class Broken(UnifiedBudget):
            def settle(self,*args): raise RuntimeError('settle failed')
        def measure(_): raise RuntimeError('measure failed')
        for use_search in (False,True):
            cfg=setup(Broken(2,{'cpu':20,'ms':20}),measure=measure)
            original=CandidateFailure('original')
            cause=ValueError('cause')
            def score(p): raise original from cause
            with self.assertRaises(CandidateFailure) as caught:
                if use_search: search(cfg,score,generations=1)
                else: gen(cfg,score)
            self.assertIs(caught.exception,original)
            self.assertIs(original.__cause__,cause)
            self.assertEqual(str(cfg.observation_errors['id0']),'measure failed')
            self.assertEqual(str(cfg.settlement_errors['id0']),'settle failed')
            self.assertEqual(cfg.ledger.lookup('id0').state,'authorized')
            self.assertTrue(cfg.ledger.snapshot().blocked)

    def test_settle_before_after_publication_no_score_replay(self):
        class Fault(UnifiedBudget):
            def __init__(self,after):
                super().__init__(2,{'cpu':20,'ms':20});self.after=after
            def settle(self,*args):
                if self.after: super().settle(*args)
                raise RuntimeError('settle lost')
        for after in (False,True):
            ledger=Fault(after);cfg=setup(ledger,count=1); calls=[]
            with self.assertRaisesRegex(RuntimeError,'settle lost'):
                gen(cfg,lambda p:calls.append(1) or (.2,.3))
            self.assertEqual(calls,[1])
            rec=ledger.lookup('id0')
            self.assertEqual(rec.state,'settled' if after else 'authorized')
            outcome,actual=cfg.intents['id0']
            UnifiedBudget.settle(ledger,'id0',outcome,dict(actual))
            with self.assertRaises((ValueError,UnifiedError)):
                gen(cfg,lambda p:calls.append(2))
            self.assertEqual(calls,[1])

    def test_start_lost_receipt_blocks_other_id(self):
        class Fault(UnifiedBudget):
            def start(self,request_id):
                super().start(request_id)
                raise RuntimeError('lost NEW')
        ledger=Fault(2,{'cpu':20,'ms':20});cfg=setup(ledger,count=1); calls=[]
        with self.assertRaisesRegex(RuntimeError,'lost NEW'):
            gen(cfg,lambda p:calls.append(1))
        self.assertFalse(calls)
        self.assertEqual(ledger.lookup('id0').state,'authorized')
        with self.assertRaises(UnifiedError): ledger.reserve('other','cfg',{'cpu':1,'ms':1})

    def test_same_id_concurrency_only_one_callback(self):
        import threading
        ledger=UnifiedBudget(2,{'cpu':20,'ms':20})
        entered=threading.Event(); release=threading.Event()
        calls=[]; errors=[]
        def score(p):
            calls.append(1); entered.set()
            self.assertTrue(release.wait(5))
            return (.2,.3)
        # Each caller has separate receipt stores but the same ID and ledger.
        first=setup(ledger,count=1)
        second=setup(ledger,count=1)
        def run(cfg):
            try: gen(cfg,score)
            except BaseException as error: errors.append(error)
        t=threading.Thread(target=run,args=(first,));t.start()
        self.assertTrue(entered.wait(5))
        try: run(second)
        finally:
            release.set();t.join(5)
        self.assertFalse(t.is_alive())
        self.assertEqual(calls,[1])
        self.assertEqual(len(errors),1)
        self.assertIsInstance(errors[0],UnifiedError)

    def test_measure_runs_outside_ledger_lock(self):
        import threading
        cfg=setup(count=1)
        results=[]
        def measure(_):
            t=threading.Thread(target=lambda: results.append(cfg.ledger.snapshot().blocked))
            t.start();t.join(2)
            if t.is_alive(): raise RuntimeError('lock held during observer')
            return {'cpu':1,'ms':1}
        cfg=UnifiedScoreAuthorizations(cfg.ledger,cfg.configuration,cfg.request_ids,
             cfg.estimates,measure,cfg.intents,cfg.observation_errors,cfg.settlement_errors)
        gen(cfg,lambda p:(.2,.3))
        self.assertEqual(results,[True])

    def test_start_authorized_blocks_other_requests_during_callback(self):
        cfg=setup(count=1)
        def score(p):
            with self.assertRaises(UnifiedError):
                cfg.ledger.reserve('other','cfg',{'cpu':1,'ms':1})
            return (.2,.3)
        gen(cfg,score)
        cfg.ledger.reserve('other','cfg',{'cpu':1,'ms':1})

    def test_scorer_exception_chain_survives_hostile_measure_and_settlement(self):
        class Broken(UnifiedBudget):
            def settle(self,*args): raise ValueError('settle')
        def observer(_): raise RuntimeError('observation')
        def denied_get(self): raise RuntimeError('descriptor read')
        def denied_set(self,value): raise RuntimeError('descriptor write')
        denied=property(denied_get,denied_set)
        class Hostile(CandidateFailure):
            __cause__=denied
            __context__=denied
            __suppress_context__=denied
            __traceback__=denied
        slots=BaseException.__dict__
        for use_search in (False, True):
            for suppress in (False, True):
                cfg=setup(Broken(2,{'cpu':20,'ms':20}),count=1,measure=observer)
                original=Hostile('original');cause=ValueError('cause');context=LookupError('context')
                def score(p):
                    try: raise context
                    except LookupError:
                        slots['__cause__'].__set__(original,cause)
                        slots['__suppress_context__'].__set__(original,suppress)
                        raise original
                try:
                    raise OSError('outer')
                except OSError:
                    try:
                        if use_search: search(cfg,score,generations=1)
                        else: gen(cfg,score)
                    except Hostile as exc:
                        self.assertIs(exc,original)
                        self.assertIs(slots['__cause__'].__get__(exc),cause)
                        self.assertIs(slots['__context__'].__get__(exc),context)
                        self.assertIs(slots['__suppress_context__'].__get__(exc),suppress)
                        tb=slots['__traceback__'].__get__(exc);names=[]
                        while tb:
                            names.append(tb.tb_frame.f_code.co_name);tb=tb.tb_next
                        self.assertIn('score',names)
                    else: self.fail('exception swallowed')
                self.assertEqual(str(cfg.observation_errors['id0']),'observation')
                self.assertEqual(str(cfg.settlement_errors['id0']),'settle')
                self.assertTrue(cfg.ledger.snapshot().blocked)

    def test_unexpected_scorer_error_keeps_unknown_outcome(self):
        cfg=setup(count=1)
        original=RuntimeError('score')
        def score(p): raise original
        with self.assertRaises(RuntimeError) as caught: gen(cfg,score)
        self.assertIs(caught.exception,original)
        rec=cfg.ledger.lookup('id0')
        self.assertEqual(rec.outcome,'unknown')
        self.assertEqual(dict(rec.actual),{'cpu':2,'ms':3})
        self.assertTrue(cfg.ledger.snapshot().blocked)

    def test_success_receipt_lost_does_not_cache_or_return_score(self):
        class Fault(UnifiedBudget):
            def settle(self,*args):
                super().settle(*args)
                raise RuntimeError('lost settlement receipt')
        ledger=Fault(3,{'cpu':20,'ms':20}); cfg=setup(ledger)
        calls=[]
        with self.assertRaisesRegex(RuntimeError,'lost settlement receipt'):
            search(cfg,lambda p:calls.append(p.key) or (.2,.3))
        self.assertEqual(len(calls),1)
        self.assertEqual(ledger.lookup('id0').state,'settled')
        self.assertFalse(ledger.snapshot().blocked)
        self.assertIsNone(ledger.lookup('id1'))

    def test_lazy_score_is_not_part_of_measurement_boundary(self):
        for use_search in (False,True):
            events=[]
            def measure(_):
                events.append('measure')
                return {'cpu':1,'ms':1}
            def score(p):
                events.append('score-return')
                def lazy():
                    events.append('iterate')
                    raise RuntimeError('later failure')
                    yield 0
                return lazy()
            cfg=setup(count=1,measure=measure)
            with self.assertRaisesRegex(RuntimeError,'later failure'):
                if use_search: search(cfg,score,generations=1)
                else: gen(cfg,score)
            self.assertEqual(events,['score-return','measure','iterate'])
            self.assertEqual(cfg.ledger.lookup('id0').outcome,'success')

    def test_candidate_failure_from_ledger_never_becomes_cache_failure(self):
        class Broken(UnifiedBudget):
            def settle(self,*args): raise CandidateFailure('ledger error')
        for use_search in (False,True):
            cfg=setup(Broken(2,{'cpu':20,'ms':20}),count=1)
            calls=[]
            with self.assertRaisesRegex(CandidateFailure,'ledger error'):
                if use_search:
                    search(cfg,lambda p:calls.append(1) or (.2,.3),generations=1)
                else: gen(cfg,lambda p:calls.append(1) or (.2,.3))
            self.assertEqual(calls,[1])
            self.assertEqual(cfg.ledger.lookup('id0').state,'authorized')

    def test_known_cost_candidate_failure_cached_in_search(self):
        cfg=setup()
        calls=[]
        def score(p):
            calls.append(p.key)
            raise CandidateFailure('failed')
        result=search(cfg,score)
        self.assertEqual(len(calls),1)
        self.assertEqual([g.attempts[0].status for g in result.generations],
                         ['score_failed','cached_failure'])
        self.assertIsNone(cfg.ledger.lookup('id1'))

    def test_concurrent_mutation_after_snapshot_cannot_change_reserved_or_actual(self):
        import threading
        from unittest.mock import patch
        import cyclopeptide.evolution.generation as module
        original_validator=module._validate_amount_snapshot
        for use_search in (False,True):
            for kind in ('estimate','observation'):
                with self.subTest(search=use_search,kind=kind):
                    captured=threading.Event(); changed=threading.Event()
                    observed={'cpu':None if kind == 'observation' else 2,'ms':3}
                    cfg=setup(count=1,measure=lambda _:observed)
                    source=cfg.estimates[0] if kind == 'estimate' else observed
                    def validator(items,dimensions,*,unknown):
                        if unknown == (kind == 'observation'):
                            captured.set()
                            if not changed.wait(5): raise AssertionError('mutation timed out')
                        return original_validator(items,dimensions,unknown=unknown)
                    def mutate():
                        if captured.wait(5):
                            source['cpu']=-1 if kind == 'estimate' else 0
                            changed.set()
                    t=threading.Thread(target=mutate);t.start()
                    try:
                        with patch.object(module,'_validate_amount_snapshot',side_effect=validator):
                            if kind == 'observation':
                                with self.assertRaises(UnknownScoreCosts):
                                    if use_search: search(cfg,lambda p:(.2,.3),generations=1)
                                    else: gen(cfg,lambda p:(.2,.3))
                            elif use_search: search(cfg,lambda p:(.2,.3),generations=1)
                            else: gen(cfg,lambda p:(.2,.3))
                    finally:
                        t.join(5)
                    self.assertFalse(t.is_alive())
                    rec=cfg.ledger.lookup('id0')
                    if kind == 'estimate':
                        self.assertEqual(dict(rec.estimate),{'cpu':3,'ms':4})
                    else:
                        self.assertEqual(dict(rec.actual),{'cpu':None,'ms':3})
                        self.assertTrue(cfg.ledger.snapshot().blocked)

    def test_hostile_keys_fail_before_hash_equality_or_callbacks(self):
        class Evil:
            armed=False
            def __hash__(self):
                if self.armed: raise AssertionError('hash called')
                return hash('cpu')
            def __eq__(self,other):
                if self.armed: raise AssertionError('equality called')
                return False
        for use_search in (False,True):
            evil=Evil(); estimate={evil:1,'cpu':3,'ms':4};evil.armed=True
            cfg=setup(count=1)
            cfg=UnifiedScoreAuthorizations(cfg.ledger,'cfg',('id0',),(estimate,),
                cfg.measure,{},{},{})
            calls=[]
            with self.assertRaises(ValueError):
                if use_search:
                    search(cfg,lambda p:calls.append('score'),generations=1,
                           propose=lambda g,p,n:calls.append('propose'))
                else: gen(cfg,lambda p:calls.append('score'),
                          propose=lambda p,n:calls.append('propose'))
            self.assertFalse(calls)
            evil=Evil(); actual={evil:1,'cpu':1,'ms':1};evil.armed=True
            cfg=setup(count=1,measure=lambda _:actual)
            with self.assertRaises(UnknownScoreCosts):
                if use_search: search(cfg,lambda p:(.2,.3),generations=1)
                else: gen(cfg,lambda p:(.2,.3))
            self.assertEqual(dict(cfg.ledger.lookup('id0').actual),{'cpu':None,'ms':None})
            self.assertTrue(cfg.ledger.snapshot().blocked)

    def test_estimate_snapshot_failure_precedes_all_callbacks(self):
        from unittest.mock import patch
        import cyclopeptide.evolution.generation as module
        for use_search in (False,True):
            cfg=setup(count=1);calls=[]
            def fail(*args,**kwargs):
                raise RuntimeError('dictionary changed size during iteration')
            with patch.object(module,'_snapshot_amounts',side_effect=fail):
                with self.assertRaisesRegex(RuntimeError,'dictionary changed'):
                    if use_search:
                        run_search([],generations=1,population_target=0,parent_target=0,
                            max_attempts=1,max_completed_scores=1,
                            plan=lambda *args:calls.append('plan'),
                            propose=lambda *args:calls.append('propose'),
                            score=lambda *args:calls.append('score'),unified_score_authorizations=cfg)
                    else: gen(cfg,lambda p:calls.append('score'),
                              propose=lambda *args:calls.append('propose'))
            self.assertEqual(calls,[])
            self.assertIsNone(cfg.ledger.lookup('id0'))

    def test_search_scorer_internal_cache_returns_normal_scores(self):
        cfg=setup(count=1); calls=[]
        caller_cache={('same','pose'):(.2,.3)}
        def score(proposal):
            calls.append(proposal.key)
            return caller_cache[proposal.key]
        result=search(cfg,score,generations=1)
        self.assertEqual(calls,[('same','pose')])
        self.assertEqual(result.score_calls,1)
        self.assertEqual(cfg.ledger.snapshot().authorized_attempts,1)

    def test_snapshot_iteration_exception_fails_closed(self):
        from unittest.mock import patch
        import cyclopeptide.evolution.generation as module
        original=module._snapshot_amounts
        def snapshot(value,dimensions,*,unknown):
            if unknown: raise RuntimeError('dictionary changed size during iteration')
            return original(value,dimensions,unknown=unknown)
        for use_search in (False,True):
            cfg=setup(count=1)
            with patch.object(module,'_snapshot_amounts',side_effect=snapshot):
                with self.assertRaises(UnknownScoreCosts):
                    if use_search: search(cfg,lambda p:(.2,.3),generations=1)
                    else: gen(cfg,lambda p:(.2,.3))
            self.assertIsInstance(cfg.observation_errors['id0'],RuntimeError)
            self.assertEqual(dict(cfg.ledger.lookup('id0').actual),{'cpu':None,'ms':None})
            self.assertTrue(cfg.ledger.snapshot().blocked)

    def test_cleanup_rethrows_same_exception_preserves_chain_and_scorer_traceback(self):
        from cyclopeptide.evolution.attempt_ledger import AttemptLedger
        slots=BaseException.__dict__
        def denied_get(self): raise RuntimeError('descriptor get')
        def denied_set(self,value): raise RuntimeError('descriptor set')
        forbidden=property(denied_get,denied_set)
        class Hostile(CandidateFailure):
            __cause__=forbidden
            __context__=forbidden
            __suppress_context__=forbidden
            __traceback__=forbidden
        for mode in ('legacy-finish','legacy-observer','unified-measure','unified-settle'):
            for use_search in (False,True):
                with self.subTest(mode=mode,search=use_search):
                    original=Hostile('original'); cause=ValueError('cause'); context=LookupError('context')
                    def score(p):
                        try: raise context
                        except LookupError:
                            slots['__cause__'].__set__(original,cause)
                            slots['__suppress_context__'].__set__(original,False)
                            raise original
                    def rethrow():
                        raise BaseException.with_traceback(original,None)
                    if mode.startswith('legacy'):
                        class Ledger(AttemptLedger):
                            def finish(self,*args):
                                if mode == 'legacy-finish': rethrow()
                                raise RuntimeError('finish failed')
                        def observer(*args): rethrow()
                        kwargs={'score_authorizations':ScoreAuthorizations(Ledger(1),'c',('id0',),observer)}
                        cfg=None
                    else:
                        class Ledger(UnifiedBudget):
                            def settle(self,*args):
                                if mode == 'unified-settle': rethrow()
                                return super().settle(*args)
                        def measure(_):
                            if mode == 'unified-measure': rethrow()
                            return {'cpu':2,'ms':3}
                        cfg=setup(Ledger(1,{'cpu':20,'ms':20}),count=1,measure=measure)
                        kwargs={}
                    try:
                        raise OSError('outer')
                    except OSError:
                        try:
                            if use_search: search(cfg,score,generations=1,**kwargs)
                            else: gen(cfg,score,**kwargs)
                        except Hostile as exc:
                            self.assertIs(exc,original)
                            self.assertIs(slots['__cause__'].__get__(exc),cause)
                            self.assertIs(slots['__context__'].__get__(exc),context)
                            self.assertIs(slots['__suppress_context__'].__get__(exc),False)
                            tb=slots['__traceback__'].__get__(exc);names=[]
                            while tb:
                                names.append(tb.tb_frame.f_code.co_name);tb=tb.tb_next
                            self.assertIn('score',names)
                        else: self.fail('original exception swallowed')

    def test_success_settlement_failure_recorded_without_masking(self):
        from unittest.mock import patch
        import cyclopeptide.evolution.generation as module
        slots=BaseException.__dict__
        for use_search in (False,True):
            for after in (False,True):
                for error_type in (RuntimeError,CandidateFailure):
                    for record_fails in (False,True):
                        with self.subTest(search=use_search,after=after,kind=error_type,record_fails=record_fails):
                            original=error_type('settlement');cause=ValueError('cause');context=LookupError('context')
                            class Fault(UnifiedBudget):
                                def settle(self,*args):
                                    if after: super().settle(*args)
                                    try: raise context
                                    except LookupError: raise original from cause
                            cfg=setup(Fault(2,{'cpu':20,'ms':20}),count=1)
                            calls=[]
                            def recorder(*args):
                                if record_fails: raise BaseException.with_traceback(original,None)
                                cfg.settlement_errors[args[1]]=args[2]
                            with patch.object(module,'_record_settlement_error',side_effect=recorder):
                                try:
                                    if use_search: search(cfg,lambda p:calls.append(1) or (.2,.3),generations=1)
                                    else: gen(cfg,lambda p:calls.append(1) or (.2,.3))
                                except error_type as exc:
                                    self.assertIs(exc,original)
                                    self.assertIs(slots['__cause__'].__get__(exc),cause)
                                    self.assertIs(slots['__context__'].__get__(exc),context)
                                    self.assertTrue(slots['__suppress_context__'].__get__(exc))
                                    tb=slots['__traceback__'].__get__(exc);names=[]
                                    while tb:
                                        names.append(tb.tb_frame.f_code.co_name);tb=tb.tb_next
                                    self.assertIn('settle',names)
                                else: self.fail('settlement error swallowed')
                            self.assertEqual(calls,[1])
                            self.assertEqual(cfg.ledger.lookup('id0').state,'settled' if after else 'authorized')
                            self.assertEqual(cfg.intents['id0'],('success',(('cpu',2),('ms',3))))
                            if record_fails: self.assertNotIn('id0',cfg.settlement_errors)
                            else: self.assertIs(cfg.settlement_errors['id0'],original)

    def test_unknown_actual_cannot_be_hidden_by_estimate(self):
        cfg=setup(count=1,measure=lambda _: {'cpu':None,'ms':7})
        with self.assertRaises(UnknownScoreCosts): gen(cfg,lambda p:(.2,.3))
        rec=cfg.ledger.lookup('id0')
        self.assertEqual(dict(rec.actual),{'cpu':None,'ms':7})
        self.assertEqual(cfg.intents['id0'],('success',(('cpu',None),('ms',7))))
        self.assertTrue(cfg.ledger.snapshot().blocked)
        cfg.ledger.resolve('id0',{'cpu':2})
        self.assertFalse(cfg.ledger.snapshot().blocked)

if __name__ == '__main__': unittest.main()
