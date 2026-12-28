import contextlib
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
import traceback
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.src.cli import main, _ensemble_command
from evaluation.src.aggregation.ensemble_ledger import ensemble_batch_id, ensemble_manifest_id

FIXTURES = Path(__file__).resolve().parent / 'fixtures' / 'ensemble-ledger'


class EnsembleSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.paths = {name: self.root / (name + '.jsonl') for name in
                      ('references', 'observations', 'matrices', 'pairs')}
        self.plan_path = self.root / 'plan.json'
        self.plan = json.loads((FIXTURES / 'plan.json').read_bytes())
        self.plan['evidence'] = 'measured'
        # Preserve noncanonical lexical forms and CRLF in the inventory hashes.
        for name in ('references', 'observations'):
            original = (FIXTURES / (name + '.jsonl')).read_bytes()
            data = b'\r\n'.join(b'  ' + line for line in original.splitlines())
            self.paths[name].write_bytes(data)  # No final newline.
        self.plan_path.write_text(json.dumps(self.plan).replace('"threshold": 1,', '"threshold": 1.00,'))
        self.plan = json.loads(self.plan_path.read_bytes())
        self.mid = ensemble_manifest_id(self.plan, self.hash('references'), self.hash('observations'))
        for name in ('matrices', 'pairs'):
            rows = [json.loads(line) for line in (FIXTURES / (name + '.jsonl')).read_bytes().splitlines()]
            rows[0]['manifest_id'] = self.mid
            self.paths[name].write_bytes(b''.join(json.dumps(row).encode() + b'\n' for row in rows))
        self.bid = ensemble_batch_id(self.mid, self.hash('matrices'), self.hash('pairs'))

    def hash(self, name):
        return sha256(self.paths[name].read_bytes()).hexdigest()

    def args(self, *, mid=True, bid=True):
        args = ['audit-ensemble', '--plan', self.plan_path]
        for name in ('references', 'observations', 'matrices', 'pairs'):
            args += ['--' + name, self.paths[name]]
        if mid:
            args += ['--manifest-id', self.mid]
        if bid:
            args += ['--batch-id', self.bid]
        args += ['--out', self.root / 'out']
        return list(map(str, args))

    def run_audit(self, args, *, replace_on_matrix=False, tempfile_factory=None):
        opened = []
        real_open = Path.open
        def monitored(path, *a, **kw):
            if path in self.paths.values():
                opened.append(path)
            if replace_on_matrix and path == self.paths['matrices']:
                # The in-flight audit must use previously validated snapshots.
                for name in ('references', 'observations'):
                    with open(self.paths[name], 'wb') as stream:
                        stream.write(b'corrupted after validation\n')
            return real_open(path, *a, **kw)
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(Path, 'open', monitored))
            stack.enter_context(contextlib.redirect_stdout(stdout))
            stack.enter_context(contextlib.redirect_stderr(stderr))
            if tempfile_factory is not None:
                stack.enter_context(patch('tempfile.TemporaryFile', tempfile_factory))
            status = main(args)
        return status, opened, stderr.getvalue()

    def assert_no_measurement(self, args, **kwargs):
        status, opened, _ = self.run_audit(args, **kwargs)
        self.assertNotEqual(status, 0)
        self.assertNotIn(self.paths['matrices'], opened)
        self.assertNotIn(self.paths['pairs'], opened)
        self.assertFalse((self.root / 'out').exists())

    def test_invalid_inventory_and_bad_pin_do_not_open_measurement(self):
        args = self.args()
        for name in ('references', 'observations'):
            original = self.paths[name].read_bytes()
            self.paths[name].write_bytes(original + b'\n{}\n')
            self.assert_no_measurement(args)
            self.paths[name].write_bytes(original)
        self.assert_no_measurement(self.args(mid=False))
        args[args.index('--manifest-id') + 1] = 'f' * 64
        self.assert_no_measurement(args)
        self.plan['threshold'] = -1
        self.plan_path.write_text(json.dumps(self.plan))
        self.assert_no_measurement(self.args())

    def test_snapshot_write_or_seek_failure_does_not_open_measurement(self):
        class Broken(io.BytesIO):
            def __init__(self, where):
                super().__init__()
                self.where = where
            def write(self, data):
                if self.where == 'write':
                    raise OSError('snapshot write failed')
                if self.where == 'short':
                    return max(0, len(data) - 1)
                if self.where == 'zero':
                    return 0
                if self.where == 'corrupt':
                    return super().write(b'\t' + data[1:])
                return super().write(data)
            def flush(self):
                if self.where == 'flush':
                    raise OSError('snapshot flush failed')
                return super().flush()
            def seek(self, *args):
                if self.where == 'seek':
                    raise OSError('snapshot seek failed')
                return super().seek(*args)
        for where in ('write', 'short', 'zero', 'corrupt', 'flush', 'seek'):
            made = []
            def factory(**kwargs):
                f = Broken(where)
                made.append(f)
                return f
            with self.subTest(where=where):
                self.assert_no_measurement(self.args(), tempfile_factory=factory)
                self.assertTrue(all(f.closed for f in made))

    def command_args(self):
        return SimpleNamespace(command='audit-ensemble', plan=self.plan_path,
                               references=self.paths['references'], observations=self.paths['observations'],
                               matrices=self.paths['matrices'], pairs=self.paths['pairs'],
                               manifest_id=self.mid, batch_id=self.bid,
                               out=self.root / 'out', verify_out=None, sha256=None)

    def test_both_closes_preserve_original_identity_traceback_and_cause(self):
        cause = LookupError('upstream cause')
        for kind in (ValueError, KeyboardInterrupt, SystemExit):
            primary = kind('original failure')
            failures = [OSError('refs close'), KeyboardInterrupt('obs close')]
            made = []
            class BrokenClose(io.BytesIO):
                def __init__(self, failure):
                    super().__init__()
                    self.failure = failure
                def close(self):
                    super().close()
                    raise self.failure
            def factory(**kwargs):
                item = BrokenClose(failures[len(made)])
                made.append(item)
                return item
            def fail_audit(*args, **kwargs):
                raise primary from cause
            with self.subTest(kind=kind):
                with patch('tempfile.TemporaryFile', factory), \
                     patch('evaluation.src.aggregation.ensemble_ledger.audit_ensemble', fail_audit), \
                     patch('logging.getLogger') as logger:
                    with self.assertRaises(kind) as raised:
                        _ensemble_command(self.command_args())
                    self.assertIs(raised.exception, primary)
                    self.assertIs(primary.__cause__, cause)
                    self.assertEqual(logger.return_value.error.call_count, 2)
                    names = [call.args[1] for call in logger.return_value.error.call_args_list]
                    self.assertEqual(names, ['observations', 'references'])
                self.assertEqual(len(made), 2)
                self.assertTrue(all(item.closed for item in made))
                # unittest.assertRaises clears __traceback__; inspect primary at propagation below.
                self.assertFalse((self.root / 'out').exists())

    def test_cli_reports_both_cleanup_failures_and_original_error(self):
        class BrokenClose(io.BytesIO):
            def close(self):
                super().close()
                raise OSError('injected close failure')
        def fail_audit(*args, **kwargs):
            raise ValueError('original validation error')
        with patch('tempfile.TemporaryFile', lambda **kw: BrokenClose()), \
             patch('evaluation.src.aggregation.ensemble_ledger.audit_ensemble', fail_audit), \
             self.assertLogs('evaluation.src.cli', level='ERROR') as captured:
            status, _, stderr = self.run_audit(self.args())
        self.assertNotEqual(status, 0)
        self.assertIn('original validation error', stderr)
        self.assertEqual(len(captured.records), 2)
        self.assertTrue(all(r.exc_info and isinstance(r.exc_info[1], OSError)
                            for r in captured.records))
        self.assertFalse((self.root / 'out').exists())

    def test_observation_failure_does_not_replace_primary_or_traceback(self):
        primary = KeyboardInterrupt('original failure')
        cause = ValueError('cause')
        class BrokenClose(io.BytesIO):
            def close(self):
                super().close()
                raise SystemExit('cleanup failure')
        def fail_audit(*args, **kwargs):
            raise primary from cause
        with patch('tempfile.TemporaryFile', lambda **kw: BrokenClose()), \
             patch('evaluation.src.aggregation.ensemble_ledger.audit_ensemble', fail_audit), \
             patch('logging.getLogger', side_effect=KeyboardInterrupt('logging failure')):
            try:
                _ensemble_command(self.command_args())
            except BaseException as caught:
                self.assertIs(caught, primary)
                self.assertIs(caught.__cause__, cause)
                self.assertIn('fail_audit', [f.name for f in traceback.extract_tb(caught.__traceback__)])
            else:
                self.fail('missing primary exception')
        self.assertFalse((self.root / 'out').exists())

    def test_successful_audit_close_failure_is_reported_and_never_published(self):
        made = []
        failures = [OSError('refs close'), OSError('obs close')]
        class BrokenClose(io.BytesIO):
            def __init__(self, failure):
                super().__init__()
                self.failure = failure
            def close(self):
                super().close()
                raise self.failure
        def factory(**kwargs):
            item = BrokenClose(failures[len(made)])
            made.append(item)
            return item
        with patch('tempfile.TemporaryFile', factory), patch('logging.getLogger') as logger:
            try:
                _ensemble_command(self.command_args())
            except OSError as caught:
                self.assertIs(caught, failures[1])
                self.assertIn('close', [f.name for f in traceback.extract_tb(caught.__traceback__)])
            else:
                self.fail('missing close error')
            self.assertEqual(logger.return_value.error.call_count, 1)
        self.assertEqual(len(made), 2)
        self.assertTrue(all(item.closed for item in made))
        self.assertFalse((self.root / 'out').exists())

    def test_single_read_snapshot_survives_replacement_and_preserves_hashes(self):
        ref_hash, obs_hash = self.hash('references'), self.hash('observations')
        status, opened, err = self.run_audit(self.args(), replace_on_matrix=True)
        self.assertEqual(status, 0, err)
        self.assertEqual(opened.count(self.paths['references']), 1)
        self.assertEqual(opened.count(self.paths['observations']), 1)
        self.assertLess(opened.index(self.paths['observations']), opened.index(self.paths['matrices']))
        result = json.loads((self.root / 'out' / 'result.json').read_bytes())
        self.assertEqual(result['computed_manifest_id'], self.mid)
        self.assertEqual(result['inputs']['references'], ref_hash)
        self.assertEqual(result['inputs']['observations'], obs_hash)
        self.assertEqual(result['manifest_id'], self.mid)
        self.assertEqual(result['batch_id'], self.bid)

    def test_bad_measurement_and_batch_do_not_publish(self):
        args = self.args()
        args[args.index('--batch-id') + 1] = 'f' * 64
        status, opened, _ = self.run_audit(args)
        self.assertNotEqual(status, 0)
        self.assertIn(self.paths['matrices'], opened)
        self.assertFalse((self.root / 'out').exists())
        self.paths['pairs'].write_bytes(self.paths['pairs'].read_bytes() + b'{}\n')
        status, _, _ = self.run_audit(self.args())
        self.assertNotEqual(status, 0)
        self.assertFalse((self.root / 'out').exists())

    def test_synthetic_with_pins_retains_manifest(self):
        self.plan['evidence'] = 'synthetic'
        self.plan_path.write_text(json.dumps(self.plan))
        self.mid = ensemble_manifest_id(self.plan, self.hash('references'), self.hash('observations'))
        for name in ('matrices', 'pairs'):
            rows = [json.loads(line) for line in self.paths[name].read_bytes().splitlines()]
            rows[0]['manifest_id'] = self.mid
            self.paths[name].write_bytes(b''.join(json.dumps(row).encode() + b'\n' for row in rows))
        self.bid = ensemble_batch_id(self.mid, self.hash('matrices'), self.hash('pairs'))
        status, _, err = self.run_audit(self.args())
        self.assertEqual(status, 0, err)
        result = json.loads((self.root / 'out' / 'result.json').read_bytes())
        self.assertEqual(result['manifest_id'], self.mid)
        self.assertEqual(result['batch_id'], self.bid)

    def test_synthetic_without_pin_retains_null_manifest(self):
        self.plan['evidence'] = 'synthetic'
        self.plan_path.write_text(json.dumps(self.plan))
        for name in ('matrices', 'pairs'):
            rows = [json.loads(line) for line in self.paths[name].read_bytes().splitlines()]
            rows[0]['manifest_id'] = None
            self.paths[name].write_bytes(b''.join(json.dumps(row).encode() + b'\n' for row in rows))
        status, _, err = self.run_audit(self.args(mid=False, bid=False))
        self.assertEqual(status, 0, err)
        result = json.loads((self.root / 'out' / 'result.json').read_bytes())
        self.assertIsNone(result['manifest_id'])
        self.assertEqual(result['model_runs'], 0)


if __name__ == '__main__':
    unittest.main()
