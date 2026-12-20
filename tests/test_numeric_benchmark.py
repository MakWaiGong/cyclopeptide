import contextlib
import csv
from hashlib import sha256
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cyclopeptide.evaluation.assets import LOCK, inventory
from cyclopeptide.evaluation.benchmark import PINS, REPORTED, audit, main


class NumericAuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / 'audit'
        for key in PINS:
            (self.root / key).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / key, self.root / key)

    def test_no_network_no_silent_drop_missing_or_corrupt_tables(self):
        path = self.root / inventory(self.root)['tables']['hf24']['path']
        path.parent.mkdir(parents=True)
        path.write_bytes(b'damaged')
        with patch('cyclopeptide.evaluation.assets.urlopen', side_effect=AssertionError), \
             contextlib.redirect_stdout(io.StringIO()):
            rc = main(['--root', str(self.root), '--out', str(self.out), '--progress', 'off'])
        self.assertEqual(rc, 2)
        status = json.loads((self.out / 'status.json').read_bytes())
        self.assertTrue({'benchmark.py', '../monitoring.py', 'diagnostic_published.py',
                         'diagnostic_metrics.py', '../../../scripts/evaluate.py'} <= status['evaluator_sha256'].keys())
        self.assertEqual(status['state'], 'incomplete')
        self.assertEqual(status['aggregate_studies'], 5)
        self.assertEqual(status['numeric_series'], 0)
        self.assertEqual(status['tables']['hf24']['status'], 'invalid')
        self.assertEqual(status['tables']['tao']['status'], 'missing')
        self.assertNotIn('series.csv', status['outputs'])
        self.assertFalse((self.out / 'published').exists())
        self.assertEqual(path.read_bytes(), b'damaged')
        with self.assertRaises(FileExistsError):
            audit(self.root, self.out)

    def test_independent_manifest_pins(self):
        for i, key in enumerate((LOCK, REPORTED)):
            original = (self.root / key).read_bytes()
            (self.root / key).write_bytes(original + b' ')
            out = self.root / str(i)
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                audit(self.root, out, 'off')
            self.assertEqual(json.loads((out / 'status.json').read_bytes())['state'], 'failed')
            self.assertFalse((out / 'reported').exists())
            (self.root / key).write_bytes(original)

    def test_do_not_write_in_inputs(self):
        with self.assertRaisesRegex(ValueError, 'data/'):
            audit(self.root, self.root / 'data' / 'raw' / 'results')
        self.assertFalse((self.root / 'data' / 'raw').exists())

    @unittest.skipUnless(all((ROOT / x['path']).is_file() for x in inventory(ROOT)['tables'].values())
                         and all(importlib.util.find_spec(x) for x in ('docx', 'openpyxl')),
                         'requires locked supplements and document readers')
    def test_numeric_report_is_traceable_without_model_runs(self):
        status = audit(ROOT, self.out, 'off')
        self.assertEqual(status['state'], 'completed')
        self.assertEqual(status['model_runs'], 0)
        self.assertFalse(status['project_model_evaluated'])
        self.assertEqual(status['numeric_series'], 13)
        self.assertEqual(len(status['tables']), 4)
        self.assertEqual({r['status'] for r in status['tables'].values()}, {'verified'})
        for name, digest in status['outputs'].items():
            self.assertEqual(sha256((self.out / name).read_bytes()).hexdigest(), digest)
        with (self.out / 'series.csv').open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len({r['series'] for r in rows}), 13)
        first = next(r for r in rows if r['series'] == 'hf24.rank1' and r['column'] == 'HighFold')
        self.assertEqual(first['common'], '63')
        self.assertAlmostEqual(float(first['common_mean']), 1.4781, places=4)
        diagnostic = [r for r in rows if r['series'] == 'hf25.S4_diagnostic']
        self.assertEqual({r['selection'] for r in diagnostic}, {'audit_only'})
        self.assertEqual((self.out / 'reported-input.json').read_bytes(), (ROOT / REPORTED).read_bytes())
