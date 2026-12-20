import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cyclopeptide.evaluation.cli import main


class SplitCliTests(unittest.TestCase):
    def run_audit(self, payload, *extra):
        output, errors = io.StringIO(), io.StringIO()
        with patch.object(Path, 'read_bytes', return_value=json.dumps(payload).encode()), \
             contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = main(['audit-splits', '--input', 'unused.json', *extra])
        return code, output.getvalue(), errors.getvalue()

    def test_disjoint_and_leaking(self):
        for test, expected, code in [(['c'], 'verified_disjoint', 0),
                                     (['a'], 'leakage_detected', 2),
                                     ([None], 'unverifiable', 2)]:
            with self.subTest(test=test):
                status, output, _ = self.run_audit({'train': ['a'], 'validation': ['b'], 'test': test})
                self.assertEqual(status, code)
                result = json.loads(output)
                self.assertEqual(result['status'], expected)
                self.assertEqual(result['schema'], 'split-audit-result/v1')
                self.assertIn('input_sha256', result)

    def test_wrong_input_digest_fails(self):
        code, output, errors = self.run_audit({'train': ['a'], 'validation': ['b'], 'test': ['c']},
                                               '--input-sha256', '0' * 64)
        self.assertEqual(code, 2)
        self.assertEqual(output, '')
        self.assertIn('incorrect trusted input digest', errors)

    def test_output_and_replay_with_trusted_result_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'splits.json'
            source.write_text(json.dumps({'train': ['a'], 'validation': ['b'], 'test': ['c']}),
                              encoding='utf-8')
            out = root / 'report'
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main(['audit-splits', '--input', str(source), '--out', str(out)]), 0)
            stamp = output.getvalue().split('result_sha256=')[1].strip()
            self.assertTrue((out / 'metrics.csv').exists())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(['audit-splits', '--input', str(source),
                                       '--verify-out', str(out), '--sha256', stamp]), 0)


if __name__ == '__main__':
    unittest.main()
