import csv
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('public_tables', ROOT / 'analysis/tables/archive_benchmark_tables.py')
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)


class ArchiveTests(unittest.TestCase):
    def test_input_drift(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'input').write_bytes(b'edited')
            with self.assertRaisesRegex(ValueError, 'Source changed'):
                archive.checked(root, 'input', archive.sha(b'original'))

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'report'
            out.mkdir()
            with self.assertRaises(FileExistsError):
                archive.publish(out, {'A/report.md': b'new'})
            self.assertEqual(list(out.iterdir()), [])
            (Path(folder) / 'second.zip').write_bytes(b'existing')
            with self.assertRaises(FileExistsError):
                archive.publish(Path(folder) / 'second', {'README.md': b'new'})
            self.assertFalse((Path(folder) / 'second').exists())
            self.assertEqual((Path(folder) / 'second.zip').read_bytes(), b'existing')

    @unittest.skipUnless((ROOT / archive.CSV).is_file(), 'Reviewed local snapshot is not distributed')
    def test_snapshot(self):
        files = archive.tables(ROOT)
        manifest = json.loads(files['manifest.json'])
        self.assertFalse(manifest['project_model_evaluated'])
        self.assertEqual(manifest['model_runs'], 0)
        status = list(csv.reader(io.StringIO(files['status.csv'].decode('utf-8-sig'))))[1:]
        self.assertEqual([r[0] for r in status], list('ABCDEFGH'))
        self.assertTrue(all(r[3:6] == ['未启动', '0', ''] and r[-1] in files for r in status))
        rows = []
        for key in 'ABCDEFGH':
            report = files[key + '/report.md'].decode()
            self.assertIn('自研实测：未启动', report)
            self.assertIn('来源：', report)
            group = list(csv.reader(io.StringIO(files[key + '/public.csv'].decode('utf-8-sig'))))[1:]
            self.assertTrue(group)
            self.assertTrue(all(len(r) == 8 and r[0].startswith(key) for r in group))
            self.assertTrue(all(r[6] in report for r in group))
            rows.extend(group)
        with (ROOT / archive.CSV).open(encoding='utf-8-sig', newline='') as f:
            self.assertEqual(rows, [r[:8] for r in list(csv.reader(f))[1:]])
        self.assertEqual(sum(bool(r[5]) for r in rows), 167)
        self.assertEqual(sum(not r[5] for r in rows), 8)
        self.assertEqual(len({(r[0], r[2]) for r in rows}), 37)
        self.assertEqual(tuple(dict.fromkeys(r[0] for r in rows)), archive.PROTOCOLS)
        excluded = json.loads(files['audit/excluded.json'])
        self.assertEqual({k for k, v in excluded.items() if not v['matches']}, {'cpu-pause', 'cpu-resume'})
        with tempfile.TemporaryDirectory() as folder:
            package = archive.publish(Path(folder) / 'review', files)
            with ZipFile(package) as z:
                self.assertEqual(set(z.namelist()), set(manifest['outputs']) | {'manifest.json'})
                for name, digest in manifest['outputs'].items():
                    self.assertEqual(archive.sha(z.read(name)), digest)
