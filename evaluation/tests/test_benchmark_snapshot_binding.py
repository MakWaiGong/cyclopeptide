import contextlib
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.src.validators import assets
from evaluation.src.reporting import benchmark
from evaluation.src import cli
from evaluation.src.reporting import diagnostic_published
from evaluation.src.reporting import published as legacy
from evaluation.src.reporting import reported


def digest(data):
    return sha256(data).hexdigest()


class SnapshotBinding(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.out = self.root / 'output'
        self.contents = {k: ('trusted-' + k).encode() for k in ('tao', 'cabs', 'hf24', 'hf25')}
        self.specs = {}
        for k, data in self.contents.items():
            rel = 'data/raw/published_evaluation/' + k
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            self.specs[k] = dict(path=rel, bytes=len(data), sha256=digest(data),
                                 source='https://ndownloader.figshare.com/test',
                                 paper='trusted-paper-' + k, license='trusted-license')
        doc = dict(schema='offline-assets/v1', tables=self.specs,
                   references={k: {} for k in ('ringer_license', 'ringer_metric',
                                               'cp_composer_license', 'cp_composer_metric')})
        self.manifest = json.dumps(doc).encode()
        swapped = json.loads(self.manifest)
        for key, item in swapped['tables'].items():
            fake = ('malicious-' + key).encode()
            fake_path = 'data/raw/published_evaluation/swapped-' + key
            (self.root / fake_path).write_bytes(fake)
            item.update(paper='swapped-paper', path=fake_path,
                        bytes=len(fake), sha256=digest(fake))
        self.swapped = json.dumps(swapped).encode()
        self.summary = json.dumps({'scope': 'trusted', 'Study': dict(source='trusted', locator='p1',
                                                                      value='trusted-value')}).encode()
        self.summary_swap = json.dumps({'scope': 'swapped', 'Study': dict(source='swapped', locator='p2',
                                                                           value='swapped-value')}).encode()
        for rel, raw in [(assets.LOCK, self.manifest), (benchmark.REPORTED, self.summary)]:
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        self.pins = {assets.LOCK: digest(self.manifest), benchmark.REPORTED: digest(self.summary)}
        self.seen = []

    @contextlib.contextmanager
    def readers(self):
        def document(stream):
            data = stream.read()
            self.seen.append(data)
            return data
        class Book:
            def close(self):
                pass
        def workbook(stream, **kwargs):
            self.seen.append(stream.read())
            return Book()
        def cabs(doc, series, notes):
            notes['cabs'] = {'S12_APPTEST_training_flags': 0}
            return set(), {}
        def highfold(d1, d2, series, notes, ids, mapped):
            notes['highfold'] = {'same_ids_2024_2025': 0}
        with patch.object(diagnostic_published, '_readers', return_value=(document, workbook)), \
             patch.object(diagnostic_published, '_cabs', side_effect=cabs), \
             patch.object(diagnostic_published, '_highfold', side_effect=highfold), \
             patch.object(diagnostic_published, '_tao'), \
             patch.object(reported, 'check_tables', side_effect=lambda data: {'value': data['Study']['value']}):
            yield

    @contextlib.contextmanager
    def changing_manifests(self):
        original_open = Path.open
        calls = {assets.LOCK: 0, benchmark.REPORTED: 0}
        def open_spy(path, mode='r', *args, **kwargs):
            for key, good, bad in ((assets.LOCK, self.manifest, self.swapped),
                                   (benchmark.REPORTED, self.summary, self.summary_swap)):
                if path == self.root / key and mode in ('r', 'rb'):
                    index = calls[key]
                    calls[key] += 1
                    raw = [good, bad, bad, good][min(index, 3)]
                    return io.BytesIO(raw) if mode == 'rb' else io.StringIO(raw.decode())
            return original_open(path, mode, *args, **kwargs)
        with patch.object(Path, 'open', open_spy):
            yield calls

    def test_archive_uses_pinned_snapshots_for_all_outputs_and_parser(self):
        original_local_bytes = benchmark.local_bytes
        def replace_after_read(root, group, spec):
            raw = original_local_bytes(root, group, spec)
            (root / spec['path']).write_bytes(b'replaced after verification')
            return raw
        with patch.dict(benchmark.PINS, self.pins, clear=True), self.readers(), \
             self.changing_manifests() as calls, \
             patch.object(benchmark, 'local_bytes', side_effect=replace_after_read), \
             contextlib.redirect_stdout(io.StringIO()):
            status = benchmark.audit(self.root, self.out, 'off')
        self.assertEqual(calls, {assets.LOCK: 1, benchmark.REPORTED: 1})
        self.assertEqual(status['state'], 'completed')
        self.assertEqual(status['studies']['Study']['source'], 'trusted')
        self.assertTrue(all(v['paper'].startswith('trusted-paper-') for v in status['tables'].values()))
        self.assertCountEqual(self.seen, self.contents.values())
        self.assertEqual((self.out / 'reported-input.json').read_bytes(), self.summary)
        summary = json.loads((self.out / 'reported/result.json').read_bytes())
        self.assertEqual(summary['checks']['value'], 'trusted-value')
        self.assertEqual(summary['inputs']['reported'], digest(self.summary))
        archive = json.loads((self.out / 'published/result.json').read_bytes())
        self.assertEqual(archive['inputs']['manifest'], digest(self.manifest))
        self.assertEqual({k: archive['inputs'][k] for k in self.contents},
                         {k: digest(v) for k, v in self.contents.items()})
        self.assertNotIn('swapped-paper', (self.out / 'report.md').read_text())

    def test_swapped_initial_manifest_is_rejected(self):
        (self.root / assets.LOCK).write_bytes(self.swapped)
        with patch.dict(benchmark.PINS, self.pins, clear=True):
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                benchmark.audit(self.root, self.out, 'off')
        self.assertEqual(json.loads((self.out / 'status.json').read_bytes())['state'], 'failed')
        self.assertFalse((self.out / 'published').exists())

    def test_swapped_initial_reported_is_rejected(self):
        (self.root / benchmark.REPORTED).write_bytes(self.summary_swap)
        with patch.dict(benchmark.PINS, self.pins, clear=True):
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                benchmark.audit(self.root, self.out, 'off')
        self.assertEqual(json.loads((self.out / 'status.json').read_bytes())['state'], 'failed')
        self.assertFalse((self.out / 'reported').exists())

    def test_bad_manifest_schema_is_rejected_after_authentication(self):
        bad = json.loads(self.manifest)
        bad['schema'] = 'unknown'
        raw = json.dumps(bad).encode()
        (self.root / assets.LOCK).write_bytes(raw)
        pins = dict(self.pins, **{})
        pins[assets.LOCK] = digest(raw)
        with patch.dict(benchmark.PINS, pins, clear=True):
            with self.assertRaisesRegex(ValueError, 'unknown asset schema'):
                benchmark.audit(self.root, self.out, 'off')
        self.assertEqual(json.loads((self.out / 'status.json').read_bytes())['state'], 'failed')

    def test_parser_failure_does_not_report_completion(self):
        with patch.dict(benchmark.PINS, self.pins, clear=True), self.readers(), \
             patch.object(diagnostic_published, '_cabs', side_effect=ValueError('bad synthetic table')), \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, 'bad synthetic table'):
                benchmark.audit(self.root, self.out, 'off')
        self.assertEqual(json.loads((self.out / 'status.json').read_bytes())['state'], 'failed')
        self.assertFalse((self.out / 'published').exists())
        self.assertFalse((self.out / 'series.csv').exists())

    def test_missing_and_corrupt_tables_are_incomplete(self):
        (self.root / self.specs['tao']['path']).unlink()
        (self.root / self.specs['hf24']['path']).write_bytes(b'bad')
        with patch.dict(benchmark.PINS, self.pins, clear=True), self.readers(), \
             contextlib.redirect_stdout(io.StringIO()):
            result = benchmark.audit(self.root, self.out, 'off')
        self.assertEqual(result['state'], 'incomplete')
        self.assertEqual(result['tables']['tao']['status'], 'missing')
        self.assertEqual(result['tables']['hf24']['status'], 'invalid')
        self.assertEqual(self.seen, [])
        self.assertFalse((self.out / 'published').exists())
        self.assertFalse((self.out / 'series.csv').exists())

    def test_standalone_reports_consumed_manifest_not_later_content(self):
        # This unpinned alternate manifest is valid for the standalone API.
        (self.root / assets.LOCK).write_bytes(self.swapped)
        with self.readers():
            result = diagnostic_published.published(self.root)
        self.assertEqual(result['inputs']['manifest'], digest(self.swapped))
        self.assertCountEqual(self.seen, [('malicious-' + k).encode() for k in self.contents])

    def test_public_compatibility_and_archive_cli(self):
        self.assertIs(benchmark.published, diagnostic_published.published)
        self.assertIs(benchmark.reported, reported.reported)
        with patch.dict(benchmark.PINS, self.pins, clear=True), self.readers(), \
             self.changing_manifests() as calls, contextlib.redirect_stdout(io.StringIO()):
            result = benchmark.main(['--root', str(self.root), '--out', str(self.out), '--progress', 'off'])
        self.assertEqual(result, 0)
        self.assertEqual(calls, {assets.LOCK: 1, benchmark.REPORTED: 1})
        self.assertEqual(json.loads((self.out / 'status.json').read_bytes())['state'], 'completed')

    def test_reported_standalone_retains_unpinned_semantics(self):
        (self.root / benchmark.REPORTED).write_bytes(self.summary_swap)
        with self.readers():
            result = reported.reported(self.root)
        self.assertEqual(result['checks']['value'], 'swapped-value')
        self.assertEqual(result['inputs']['reported'], digest(self.summary_swap))

    @contextlib.contextmanager
    def legacy_readers(self):
        from types import SimpleNamespace
        def document(stream):
            raw = stream.read()
            self.seen.append(raw)
            return raw
        class Book:
            def close(self):
                pass
        def workbook(stream, **kwargs):
            self.seen.append(stream.read())
            return Book()
        docx = SimpleNamespace(Document=document)
        excel = SimpleNamespace(load_workbook=workbook)
        with patch.dict(sys.modules, {'docx': docx, 'openpyxl': excel}), \
             patch.object(legacy, '_cabs', return_value=(set(), {})), \
             patch.object(legacy, '_highfold'), patch.object(legacy, '_tao'):
            yield

    def test_legacy_direct_reads_one_manifest_and_original_table_bytes(self):
        original = legacy.local_bytes
        def replace_after_read(root, group, spec):
            raw = original(root, group, spec)
            (root / spec['path']).write_bytes(b'replaced after verification')
            return raw
        with self.legacy_readers(), self.changing_manifests() as calls, \
             patch.object(legacy, 'local_bytes', side_effect=replace_after_read):
            result = legacy.published(self.root)
        self.assertEqual(calls[assets.LOCK], 1)
        self.assertEqual(result['inputs']['manifest'], digest(self.manifest))
        self.assertEqual({k: result['inputs'][k] for k in self.contents},
                         {k: digest(v) for k, v in self.contents.items()})
        self.assertCountEqual(self.seen, self.contents.values())

    def test_legacy_cli_binds_manifest_to_parsed_tables(self):
        output = io.StringIO()
        with self.legacy_readers(), self.changing_manifests() as calls, \
             contextlib.redirect_stdout(output):
            rc = cli.main(['published', '--root', str(self.root)])
        result = json.loads(output.getvalue())
        self.assertEqual(rc, 0)
        self.assertEqual(calls[assets.LOCK], 1)
        self.assertEqual(result['inputs']['manifest'], digest(self.manifest))
        self.assertCountEqual(self.seen, self.contents.values())

    def test_legacy_standalone_remains_unpinned(self):
        (self.root / assets.LOCK).write_bytes(self.swapped)
        with self.legacy_readers():
            result = legacy.published(self.root)
        self.assertEqual(result['inputs']['manifest'], digest(self.swapped))
        self.assertCountEqual(self.seen, [('malicious-' + k).encode() for k in self.contents])

    def test_legacy_rejects_bom_and_checks_schema(self):
        with self.legacy_readers():
            (self.root / assets.LOCK).write_bytes(bytes([0xef, 0xbb, 0xbf]) + self.manifest)
            with self.assertRaises(ValueError):
                legacy.published(self.root)
            bad = json.loads(self.manifest)
            bad['schema'] = 'unknown'
            (self.root / assets.LOCK).write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, 'unknown asset schema'):
                legacy.published(self.root)

    def test_legacy_dependency_error_precedes_input_reads(self):
        (self.root / assets.LOCK).unlink()
        with patch.dict(sys.modules, {'docx': None}):
            with self.assertRaisesRegex(ValueError, 'requires python-docx and openpyxl'):
                legacy.published(self.root)

    def test_standalone_manifest_is_read_once(self):
        with self.readers(), self.changing_manifests() as calls:
            result = diagnostic_published.published(self.root)
        self.assertEqual(calls[assets.LOCK], 1)
        self.assertEqual(result['inputs']['manifest'], digest(self.manifest))
        self.assertCountEqual(self.seen, self.contents.values())


if __name__ == '__main__':
    unittest.main()
