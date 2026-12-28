"""Synthetic tests for explicit bounded ensemble inventory snapshots."""
import io
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import test_ensemble_snapshot as fixtures
from evaluation.src.cli import _ensemble_command


class MemoryInventoryTests(unittest.TestCase):
    def case(self):
        item = fixtures.EnsembleSnapshotTests(methodName='test_invalid_inventory_and_bad_pin_do_not_open_measurement')
        item.setUp()
        self.addCleanup(item.doCleanups)
        return item

    def test_total_exact_boundary_matches_temporary_backend(self):
        file_case, memory_case = self.case(), self.case()
        total = sum(memory_case.paths[name].stat().st_size for name in ('references', 'observations'))
        status, _, err = file_case.run_audit(file_case.args())
        self.assertEqual(status, 0, err)
        with patch('tempfile.TemporaryFile', side_effect=AssertionError('unexpected disk snapshot')):
            status, opened, err = memory_case.run_audit(memory_case.args() +
                ['--inventory-memory-max-bytes', str(total)])
        self.assertEqual(status, 0, err)
        self.assertEqual(opened.count(memory_case.paths['references']), 1)
        self.assertEqual(opened.count(memory_case.paths['observations']), 1)
        disk_result = json.loads((file_case.root / 'out/result.json').read_bytes())
        memory_result = json.loads((memory_case.root / 'out/result.json').read_bytes())
        self.assertEqual(disk_result, memory_result)

    def test_limit_exceeded_before_measurement_and_output(self):
        for excess in ('first', 'second', 'one-byte'):
            with self.subTest(excess=excess):
                item = self.case()
                r = item.paths['references'].stat().st_size
                o = item.paths['observations'].stat().st_size
                cap = {'first': r - 1, 'second': r, 'one-byte': r + o - 1}[excess]
                with patch('tempfile.TemporaryFile', side_effect=AssertionError('unexpected disk snapshot')):
                    status, opened, err = item.run_audit(item.args() +
                        ['--inventory-memory-max-bytes', str(cap)])
                self.assertEqual(status, 2, err)
                self.assertIn('exceed combined memory byte limit', err)
                self.assertNotIn(item.paths['matrices'], opened)
                self.assertNotIn(item.paths['pairs'], opened)
                self.assertFalse((item.root / 'out').exists())

    def test_remaining_budget_limits_next_read(self):
        item = self.case()
        cap = item.paths['references'].stat().st_size
        requests = {name: [] for name in ('references', 'observations')}
        original_open = fixtures.Path.open
        class SourceProxy:
            def __init__(self, stream, name):
                self.stream, self.name = stream, name
            def __enter__(self):
                self.stream.__enter__()
                return self
            def __exit__(self, *args):
                return self.stream.__exit__(*args)
            def read(self, size):
                requests[self.name].append(size)
                data = self.stream.read(size)
                self_size = size
                if len(data) > self_size:
                    raise AssertionError('read returned more than requested')
                return data
        def monitored(path, *args, **kwargs):
            stream = original_open(path, *args, **kwargs)
            for name in requests:
                if path == item.paths[name] and args and args[0] == 'rb':
                    return SourceProxy(stream, name)
            return stream
        with patch.object(fixtures.Path, 'open', monitored):
            status, opened, err = item.run_audit(item.args() +
                ['--inventory-memory-max-bytes', str(cap)])
        self.assertEqual(status, 2, err)
        self.assertEqual(requests['references'], [cap + 1, 1])
        self.assertEqual(requests['observations'], [1])
        self.assertNotIn(item.paths['matrices'], opened)
        self.assertFalse((item.root / 'out').exists())

    def test_multiblock_read_is_limited_and_rejects_before_measurement(self):
        item = self.case()
        path = item.paths['references']
        original = path.read_bytes()
        path.write_bytes(b' ' * (1024 * 1024 + 3) + original)
        cap = 1024 * 1024 + 2
        requests = []
        original_open = fixtures.Path.open
        class SourceProxy:
            def __init__(self, stream):
                self.stream = stream
            def __enter__(self):
                self.stream.__enter__()
                return self
            def __exit__(self, *args):
                return self.stream.__exit__(*args)
            def read(self, size):
                requests.append(size)
                return self.stream.read(size)
        def monitored(current, *args, **kwargs):
            stream = original_open(current, *args, **kwargs)
            if current == path and args and args[0] == 'rb':
                return SourceProxy(stream)
            return stream
        with patch.object(fixtures.Path, 'open', monitored):
            status, opened, err = item.run_audit(item.args() +
                ['--inventory-memory-max-bytes', str(cap)])
        self.assertEqual(status, 2, err)
        self.assertEqual(requests, [1024 * 1024, 3])
        self.assertNotIn(item.paths['matrices'], opened)
        self.assertNotIn(item.paths['pairs'], opened)
        self.assertFalse((item.root / 'out').exists())

    def test_invalid_limits_before_inventory_io(self):
        for cap in ('0', '-1', str(sys.maxsize)):
            with self.subTest(cap=cap):
                item = self.case()
                status, opened, err = item.run_audit(item.args() + ['--inventory-memory-max-bytes', cap])
                self.assertEqual(status, 2, err)
                self.assertIn('positive platform-sized integer', err)
                self.assertEqual(opened, [])
                self.assertFalse((item.root / 'out').exists())

    def test_memory_snapshot_survives_original_path_replacement(self):
        item = self.case()
        expected = {name: item.hash(name) for name in ('references', 'observations')}
        total = sum(item.paths[name].stat().st_size for name in expected)
        with patch('tempfile.TemporaryFile', side_effect=AssertionError('unexpected disk snapshot')):
            status, opened, err = item.run_audit(item.args() +
                ['--inventory-memory-max-bytes', str(total)], replace_on_matrix=True)
        self.assertEqual(status, 0, err)
        result = json.loads((item.root / 'out/result.json').read_bytes())
        self.assertEqual({name: result['inputs'][name] for name in expected}, expected)
        self.assertLess(opened.index(item.paths['observations']), opened.index(item.paths['matrices']))

    def test_snapshot_failure_closes_created_streams_without_measurements(self):
        for where in ('write', 'short', 'flush', 'seek', 'second-create'):
            with self.subTest(where=where):
                item = self.case()
                total = sum(item.paths[name].stat().st_size for name in ('references', 'observations'))
                made = []
                class Broken(io.BytesIO):
                    def write(self, data):
                        if where == 'write':
                            raise OSError('synthetic snapshot write')
                        if where == 'short':
                            return len(data) - 1
                        return super().write(data)
                    def flush(self):
                        if where == 'flush':
                            raise OSError('synthetic snapshot flush')
                        return super().flush()
                    def seek(self, *args):
                        if where == 'seek':
                            raise OSError('synthetic snapshot seek')
                        return super().seek(*args)
                def factory():
                    if where == 'second-create' and made:
                        raise OSError('synthetic allocation failure')
                    made.append(Broken())
                    return made[-1]
                with patch('io.BytesIO', side_effect=factory), \
                     patch('tempfile.TemporaryFile', side_effect=AssertionError('unexpected disk snapshot')):
                    status, opened, err = item.run_audit(item.args() +
                        ['--inventory-memory-max-bytes', str(total)])
                self.assertEqual(status, 2, err)
                self.assertNotIn(item.paths['matrices'], opened)
                self.assertNotIn(item.paths['pairs'], opened)
                self.assertTrue(made)
                self.assertTrue(all(f.closed for f in made))
                self.assertFalse((item.root / 'out').exists())

    def test_limit_error_preserves_first_failure_during_close(self):
        item = self.case()
        args = item.command_args()
        args.inventory_memory_max_bytes = item.paths['references'].stat().st_size
        made = []
        class BrokenClose(io.BytesIO):
            def close(self):
                super().close()
                raise OSError('synthetic close failure')
        with patch('io.BytesIO', side_effect=lambda: made.append(BrokenClose()) or made[-1]), \
             patch('logging.getLogger') as logger:
            with self.assertRaisesRegex(ValueError, 'exceed combined memory byte limit'):
                _ensemble_command(args)
        self.assertEqual(len(made), 2)
        self.assertTrue(all(f.closed for f in made))
        self.assertEqual(logger.return_value.error.call_count, 2)
        self.assertFalse((item.root / 'out').exists())


if __name__ == '__main__':
    unittest.main()
