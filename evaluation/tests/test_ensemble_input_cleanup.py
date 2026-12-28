"""Synthetic ensemble input cleanup exception preservation checks."""
import io
import contextlib
from types import SimpleNamespace
import traceback
import unittest
from unittest.mock import patch

import test_ensemble_snapshot as fixtures
from evaluation.src.cli import _ensemble_command


class InputCleanupTests(unittest.TestCase):
    def case(self):
        item = fixtures.EnsembleSnapshotTests(methodName='test_invalid_inventory_and_bad_pin_do_not_open_measurement')
        item.setUp()
        self.addCleanup(item.doCleanups)
        return item

    def test_inventory_read_and_close_keep_primary_in_both_backends(self):
        for backend in ('temporary', 'memory'):
            for name in ('references', 'observations'):
                with self.subTest(backend=backend, name=name):
                    item = self.case()
                    args = item.command_args()
                    if backend == 'memory':
                        args.inventory_memory_max_bytes = 100000
                    primary, cause = ValueError('synthetic read'), LookupError('synthetic cause')
                    events, made = [], []
                    original_open = fixtures.Path.open
                    class BrokenSource:
                        def __init__(self, stream): self.stream = stream
                        def __enter__(self): return self
                        def read(self, size):
                            raise primary from cause
                        def __exit__(self, *exc):
                            self.stream.close()
                            events.append('source-close')
                            raise OSError('synthetic source close')
                    def opened(path, *a, **kw):
                        stream = original_open(path, *a, **kw)
                        if path == item.paths[name] and a and a[0] == 'rb':
                            return BrokenSource(stream)
                        if path in (item.paths['matrices'], item.paths['pairs']):
                            events.append('measurement-open')
                        return stream
                    class Snapshot(io.BytesIO):
                        def close(self):
                            events.append('snapshot-close')
                            super().close()
                    def factory(*a, **kw):
                        result = Snapshot()
                        made.append(result)
                        return result
                    patch_target = 'io.BytesIO' if backend == 'memory' else 'tempfile.TemporaryFile'
                    with patch.object(fixtures.Path, 'open', opened), patch(patch_target, side_effect=factory), \
                         patch('logging.getLogger', side_effect=KeyboardInterrupt('logging failure')):
                        try:
                            _ensemble_command(args)
                        except BaseException as caught:
                            self.assertIs(caught, primary)
                            self.assertIs(caught.__cause__, cause)
                            self.assertIn('read', [f.name for f in traceback.extract_tb(caught.__traceback__)])
                        else:
                            self.fail('primary exception disappeared')
                    self.assertIn('source-close', events)
                    self.assertNotIn('measurement-open', events)
                    self.assertEqual(events.count('snapshot-close'), len(made))
                    self.assertTrue(all(s.closed for s in made))
                    self.assertFalse(args.out.exists())

    def test_measurement_and_snapshot_close_failures_keep_primary(self):
        for backend in ('temporary', 'memory'):
            with self.subTest(backend=backend):
                item = self.case()
                args = item.command_args()
                if backend == 'memory': args.inventory_memory_max_bytes = 100000
                primary, cause = ValueError('synthetic audit'), LookupError('synthetic cause')
                events, made = [], []
                original_open = fixtures.Path.open
                class BrokenSource:
                    def __init__(self, stream, name): self.stream, self.name = stream, name
                    def __enter__(self): return self
                    def __iter__(self): return iter(self.stream)
                    def __exit__(self, *exc):
                        self.stream.close()
                        events.append(self.name)
                        raise OSError(self.name + ' close')
                def opened(path, *a, **kw):
                    stream = original_open(path, *a, **kw)
                    for name in ('matrices', 'pairs'):
                        if path == item.paths[name] and a and a[0] == 'rb':
                            return BrokenSource(stream, name)
                    return stream
                class BrokenSnapshot(io.BytesIO):
                    def close(self):
                        super().close()
                        events.append('snapshot')
                        raise OSError('snapshot close')
                def factory(*a, **kw):
                    result = BrokenSnapshot()
                    made.append(result)
                    return result
                def fail_audit(*a, **kw): raise primary from cause
                patch_target = 'io.BytesIO' if backend == 'memory' else 'tempfile.TemporaryFile'
                with patch.object(fixtures.Path, 'open', opened), patch(patch_target, side_effect=factory), \
                     patch('evaluation.src.aggregation.ensemble_ledger.audit_ensemble', fail_audit), \
                     patch('logging.getLogger', side_effect=KeyboardInterrupt('logging failure')):
                    try:
                        _ensemble_command(args)
                    except BaseException as caught:
                        self.assertIs(caught, primary)
                        self.assertIs(caught.__cause__, cause)
                        self.assertIn('fail_audit', [f.name for f in traceback.extract_tb(caught.__traceback__)])
                    else:
                        self.fail('primary exception disappeared')
                self.assertEqual(events, ['pairs', 'matrices', 'snapshot', 'snapshot'])
                self.assertTrue(all(s.closed for s in made))
                self.assertFalse(args.out.exists())

    def test_partial_callback_registration_attempts_close_once(self):
        for partial in (False, True):
            with self.subTest(partial=partial):
                item = self.case()
                primary = OSError('registration failure')
                made, events = [], []
                original_push = contextlib.ExitStack.push
                class Snapshot(io.BytesIO):
                    def close(self):
                        events.append('close')
                        super().close()
                        raise OSError('close failure')
                def factory(*args, **kwargs):
                    made.append(Snapshot())
                    return made[-1]
                def fail_push(stack, callback):
                    if partial: original_push(stack, callback)
                    raise primary
                with patch('tempfile.TemporaryFile', side_effect=factory), \
                     patch.object(contextlib.ExitStack, 'push', fail_push), \
                     patch('logging.getLogger', side_effect=RuntimeError('logging failure')):
                    try:
                        _ensemble_command(item.command_args())
                    except BaseException as caught:
                        self.assertIs(caught, primary)
                    else:
                        self.fail('registration error disappeared')
                self.assertEqual(events, ['close'])
                self.assertTrue(made[0].closed)
                self.assertFalse((item.root / 'out').exists())

    def test_enter_failure_and_close_failure_preserve_enter_error(self):
        item = self.case()
        primary = ValueError('synthetic enter')
        events = []
        original_open = fixtures.Path.open
        class FailedEnter:
            def __init__(self, stream): self.stream = stream
            def __enter__(self): raise primary
            def __exit__(self, *exc): self.fail('unexpected exit')
            def close(self):
                self.stream.close()
                events.append('close')
                raise OSError('synthetic close')
        def opened(path, *args, **kwargs):
            stream = original_open(path, *args, **kwargs)
            if path == item.paths['references'] and args and args[0] == 'rb':
                return FailedEnter(stream)
            return stream
        with patch.object(fixtures.Path, 'open', opened), \
             patch('logging.getLogger', side_effect=RuntimeError('logging failure')):
            try:
                _ensemble_command(item.command_args())
            except ValueError as caught:
                self.assertIs(caught, primary)
            else:
                self.fail('missing enter error')
        self.assertEqual(events, ['close'])
        self.assertFalse((item.root / 'out').exists())

    def test_batch_id_read_error_survives_close_failure(self):
        item = self.case()
        primary, cause = ValueError('batch read'), LookupError('cause')
        events = []
        original_open = fixtures.Path.open
        class Broken:
            def __init__(self, stream): self.stream = stream
            def __enter__(self): return self
            def read(self, size): raise primary from cause
            def __exit__(self, *exc):
                self.stream.close()
                events.append('close')
                raise OSError('batch close')
        def opened(path, *args, **kwargs):
            stream = original_open(path, *args, **kwargs)
            if path == item.paths['matrices'] and args and args[0] == 'rb': return Broken(stream)
            return stream
        args = SimpleNamespace(command='ensemble-batch-id', manifest_id=item.mid,
                               matrices=item.paths['matrices'], pairs=item.paths['pairs'])
        with patch.object(fixtures.Path, 'open', opened), patch('logging.getLogger'):
            try:
                _ensemble_command(args)
            except BaseException as caught:
                self.assertIs(caught, primary)
                self.assertIs(caught.__cause__, cause)
                self.assertIn('read', [f.name for f in traceback.extract_tb(caught.__traceback__)])
            else:
                self.fail('missing batch read error')
        self.assertEqual(events, ['close'])

    def test_successful_body_closing_multiple_measurements_fails_without_publication(self):
        item = self.case()
        args = item.command_args()
        args.inventory_memory_max_bytes = 100000
        errors = {'matrices': OSError('matrices close'), 'pairs': OSError('pairs close')}
        events = []
        original_open = fixtures.Path.open
        class BrokenSource:
            def __init__(self, stream, name): self.stream, self.name = stream, name
            def __enter__(self): return self
            def __iter__(self): return iter(self.stream)
            def __exit__(self, *exc):
                self.stream.close()
                events.append(self.name)
                raise errors[self.name]
        def opened(path, *a, **kw):
            stream = original_open(path, *a, **kw)
            for name in errors:
                if path == item.paths[name] and a and a[0] == 'rb': return BrokenSource(stream, name)
            return stream
        with patch.object(fixtures.Path, 'open', opened), patch('logging.getLogger') as logger:
            try:
                _ensemble_command(args)
            except OSError as caught:
                self.assertIs(caught, errors['pairs'])
            else:
                self.fail('missing close failure')
            self.assertEqual(logger.return_value.error.call_count, 1)
        self.assertEqual(events, ['pairs', 'matrices'])
        self.assertFalse(args.out.exists())


if __name__ == '__main__': unittest.main()
