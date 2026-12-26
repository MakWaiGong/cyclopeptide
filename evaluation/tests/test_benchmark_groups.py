"""Offline-only contract checks: public records are not project submissions."""
import contextlib
import csv
from hashlib import sha256
from importlib.util import find_spec
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.src.reporting import benchmark_groups as groups
from evaluation.src.reporting import evidence_audit as audit
from evaluation.src.validators.assets import LOCK, inventory
from evaluation.src.cli import main

TABLES = inventory(ROOT)['tables']
HAVE_SUPPLEMENTS = (all((ROOT / spec['path']).is_file() for spec in TABLES.values())
                    and all(find_spec(lib) for lib in ('docx', 'openpyxl')))


class BenchmarkGroupsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / 'new'
        offline = patch('evaluation.src.validators.assets.urlopen', side_effect=AssertionError('network'))
        offline.start()
        self.addCleanup(offline.stop)

    def copy(self, *paths):
        for key in paths:
            target = self.root / key
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / key, target)

    def invoke(self, *args, rc=0, root=None):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            actual = main(['benchmark', *map(str, args), '--root', str(root or self.root)])
        self.assertEqual(actual, rc, err.getvalue() or out.getvalue()[:200])
        return out.getvalue()

    def test_list_needs_no_files_and_is_not_coverage(self):
        catalog = json.loads(self.invoke('list'))
        self.assertEqual(list(catalog), list('ABCDEFGH'))
        self.assertEqual(catalog['B']['protocols'], ['B1', 'B2'])
        self.assertEqual(catalog['F']['supplements'], ['hf24', 'hf25'])
        self.assertEqual(catalog['E']['scope'], 'summary_only')
        self.assertFalse(list(self.root.iterdir()))

    def test_invalid_selection_fails_before_io(self):
        with patch.object(groups, '_scorecard', side_effect=AssertionError('read before validation')):
            for selection in [('A', 'a'), ('all', 'F'), ('list', 'B'), ('F1',), ('AB',), ('?',)]:
                with self.subTest(selection=selection):
                    self.invoke(*selection, '--out', self.out, rc=2)
            self.invoke('list', '--out', self.out, rc=2)
            self.invoke('A', '--verify-out', self.root, rc=2)
            self.invoke('A', '--sha256', '0'*64, rc=2)
        self.assertFalse(self.out.exists())

    def test_no_unselected_table_access_and_no_implicit_reordering_of_methods(self):
        self.copy(groups.SCORECARD, audit.TARGETS)
        with patch.object(audit, '_table', wraps=audit._table) as read_table, \
             patch.object(audit, '_checked', side_effect=AssertionError('unrelated manifest')):
            result = json.loads(self.invoke('e', 'D'))
        self.assertEqual([c.args[1] for c in read_table.call_args_list], ['D', 'E'])
        self.assertEqual(result['selected'], ['D', 'E'])
        self.assertEqual(result['table_status'], {})
        self.assertEqual(result['counts']['aggregate'], 40)
        self.assertEqual(result['groups']['D']['scores'][0]['method'], 'RDKit')
        self.assertEqual(set(result['outputs']), {'D.csv', 'E.csv', 'coverage.csv', 'metrics.csv', 'report.md'})

    def test_missing_reported_cells_are_distinct_from_real_zero(self):
        self.copy(groups.SCORECARD, audit.TARGETS, audit.REPORTED)
        result = json.loads(self.invoke('B', 'a', 'C'))
        self.assertEqual(result['state'], 'completed')
        self.assertEqual(result['counts'], dict(aggregate=85, rechecked=0, not_reported=8, unavailable=0))
        scores = result['groups']['A']['scores']
        self.assertEqual(sum(r['snapshot'] is None for r in scores), 8)
        self.assertTrue(any(r['snapshot'] == 0 and r['evidence'] == 'aggregate' for r in scores))
        self.assertTrue(all(r['recomputed'] is None for r in scores))
        self.assertEqual(result['groups']['B']['protocols'], ['B1', 'B2'])
        self.assertNotIn(LOCK.as_posix(), result['inputs'])

    def test_missing_or_corrupt_supplements_do_not_become_fresh_results(self):
        self.copy(groups.SCORECARD, LOCK)
        path = self.root / TABLES['hf25']['path']
        path.parent.mkdir(parents=True)
        path.write_bytes(b'damaged')
        result = json.loads(self.invoke('H', 'F', rc=2))
        self.assertEqual(result['table_status'], {'hf24': 'missing', 'hf25': 'invalid', 'tao': 'missing'})
        self.assertEqual(result['state'], 'incomplete')
        self.assertEqual(result['counts'], dict(aggregate=9, rechecked=0, not_reported=0, unavailable=18))
        self.assertIsNone(result['groups']['F']['detail'])
        self.assertTrue(all(r['recomputed'] is None for r in result['groups']['H']['scores']))
        self.assertEqual(path.read_bytes(), b'damaged')
        self.invoke('G', '--out', self.out, rc=2)
        self.assertIn('待复核', (self.out / 'report.md').read_text(encoding='utf-8'))
        self.assertNotIn('1.973', (self.out / 'report.md').read_text(encoding='utf-8'))

    def test_tampered_scorecard_rejected_before_output(self):
        self.copy(groups.SCORECARD, audit.TARGETS)
        path = self.root / groups.SCORECARD
        path.write_bytes(path.read_bytes() + b' ')
        self.invoke('D', '--out', self.out, rc=2)
        self.assertFalse(self.out.exists())

    def test_verify_rejects_wrong_selection_extra_file_and_modified_output(self):
        self.copy(groups.SCORECARD, audit.TARGETS)
        self.invoke('D', '--out', self.out)
        digest = sha256((self.out / 'result.json').read_bytes()).hexdigest()
        verify = ('--verify-out', self.out, '--sha256', digest)
        self.invoke('D', *verify)
        self.invoke('D', '--out', self.out, rc=2)
        self.invoke('E', *verify, rc=2)
        self.invoke('D', '--verify-out', self.out, '--sha256', '0'*64, rc=2)
        (self.out / 'D.csv').write_bytes(b'changed')
        self.invoke('D', *verify, rc=2)
        self.assertEqual((self.out / 'D.csv').read_bytes(), b'changed')
        self.assertEqual(sha256((self.out / 'result.json').read_bytes()).hexdigest(), digest)
        other = self.root / 'extra'
        self.invoke('D', '--out', other)
        (other / 'E.csv').write_bytes(b'unexpected')
        self.invoke('D', '--verify-out', other, '--sha256', digest, rc=2)

    def test_no_write_to_data_directly(self):
        self.copy(groups.SCORECARD, audit.TARGETS)
        data = self.root / 'data'
        data.mkdir()
        self.invoke('D', '--out', data / 'new', rc=2)
        self.assertEqual(list(data.iterdir()), [])

    def test_no_write_to_data_even_through_alias(self):
        self.copy(groups.SCORECARD, audit.TARGETS)
        data = self.root / 'data'
        data.mkdir()
        alias = self.root / 'link'
        try:
            alias.symlink_to(data, target_is_directory=True)
        except OSError as exc:
            if getattr(exc, 'winerror', None) != 1314:
                raise
            self.skipTest('Windows did not grant symlink creation privilege')
        self.invoke('D', '--out', alias / 'new', rc=2)
        self.assertEqual(list(data.iterdir()), [])

    @unittest.skipUnless(HAVE_SUPPLEMENTS, 'requires public supplements and table readers')
    def test_one_real_group_does_not_access_other_supplements(self):
        self.copy(groups.SCORECARD, LOCK, TABLES['tao']['path'])
        result = json.loads(self.invoke('H'))
        self.assertEqual(result['table_status'], {'tao': 'verified'})
        self.assertEqual(result['groups']['H']['detail']['S3']['top100'], 157)
        self.assertEqual(result['counts']['rechecked'], 3)
        self.assertEqual(result['counts']['aggregate'], 9)
        with patch.object(groups, '_recomputed', return_value={('H', 'Best-of-10 · Cα RMSD / Å', 'MODPEP2.0'): 0}):
            with self.assertRaisesRegex(ValueError, 'public score replay mismatch'):
                groups.benchmark(self.root, ['H'])

    @unittest.skipUnless(HAVE_SUPPLEMENTS, 'requires public supplements and table readers')
    def test_all_ten_protocols_and_cell_level_reconciliation(self):
        self.invoke('all', '--out', self.out, root=ROOT)
        r = json.loads((self.out / 'result.json').read_bytes())
        self.assertEqual(r['counts'], dict(aggregate=134, rechecked=33, not_reported=8, unavailable=0))
        self.assertEqual(r['evaluation_scope'], 'public_evidence_only')
        self.assertEqual(r['selected'], list('ABCDEFGH'))
        self.assertFalse(r['formal_evaluation'])
        self.assertFalse(r['project_model_evaluated'])
        self.assertIsNone(r['project_score'])
        self.assertEqual(r['model_runs'], 0)
        self.assertTrue({'benchmark_groups.py', 'observation_math.py', 'diagnostic_published.py',
                         'evidence_audit.py', 'legacy_attribution.py'} <= r['evaluator_sha256'].keys())
        self.assertEqual(len(r['outputs']), 11)
        for name, checksum in r['outputs'].items():
            self.assertEqual(sha256((self.out / name).read_bytes()).hexdigest(), checksum)
        rows = []
        for key in r['selected']:
            with (self.out / f'{key}.csv').open(encoding='utf-8-sig', newline='') as f:
                rows.extend(csv.DictReader(f))
        self.assertEqual(len(rows), 175)
        self.assertTrue(all(row['project_score'] == row['project_delta'] == '' for row in rows))
        self.assertEqual(len({r['protocol'] for r in rows}), 10)
        self.assertEqual(len({(r['protocol'], r['metric']) for r in rows}), 37)
        self.assertEqual(sum(bool(r['recomputed']) for r in rows), 33)
        self.assertEqual(sum(not r['snapshot'] for r in rows), 8)
        self.assertEqual(r['groups']['F']['detail']['shared_ids'], 63)
        diag = r['groups']['F']['detail']['rank1_binary']
        self.assertEqual((diag['only_a'], diag['only_b'], diag['neither']), (4, 3, 23))
        self.assertEqual(r['groups']['G']['detail']['tables']['S12_unflagged']['n'], 10)
        self.assertTrue(all(row['method'] == 'MODPEP2.0' for row in rows
                            if row['protocol'] == 'H' and row['recomputed']))
