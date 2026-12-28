"""Exercise the checkout evaluation entry without changing installed packages."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / 'evaluation/scripts/evaluate.py'


class SourceEntryTests(unittest.TestCase):
    def test_checkout_source_precedes_conflicting_pythonpath(self):
        with tempfile.TemporaryDirectory(prefix='cyclopeptide-entry-') as tmp:
            directory = Path(tmp)
            package = directory / 'evaluation'
            package.mkdir()
            (package / '__init__.py').write_text("raise RuntimeError('unexpected decoy import')\n", encoding='utf-8')
            env = os.environ.copy()
            env.update(PYTHONPATH=str(directory), PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
                       CUDA_VISIBLE_DEVICES='')
            program = "\n".join([
                "import runpy,sys",
                "sys.argv=[sys.argv[1],'--help']",
                "try:",
                "    runpy.run_path(sys.argv[0],run_name='__main__')",
                "except SystemExit as error:",
                "    assert error.code == 0",
                "import evaluation.src.cli as cli",
                "print('MODULE=',cli.__file__)",
            ])
            control = subprocess.run([sys.executable, '-B', '-c', 'import evaluation'], cwd=directory,
                                     env=env, text=True, encoding='utf-8', errors='replace',
                                     capture_output=True, timeout=30, check=False)
            self.assertNotEqual(control.returncode, 0)
            self.assertIn('unexpected decoy import', control.stderr)
            for cwd in (ROOT, directory):
                with self.subTest(cwd=cwd):
                    direct = subprocess.run([sys.executable, '-B', str(ENTRY), '--help'], cwd=cwd,
                                            env=env, text=True, encoding='utf-8', errors='replace',
                                            capture_output=True, timeout=30, check=False)
                    self.assertEqual(direct.returncode, 0, direct.stderr)
                    self.assertIn('audit-ensemble', direct.stdout)
                    self.assertIn('diagnostic-ledger', direct.stdout)
                    result = subprocess.run([sys.executable, '-B', '-c', program, str(ENTRY)], cwd=cwd,
                                            env=env, text=True, encoding='utf-8', errors='replace',
                                            capture_output=True, timeout=30, check=False)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn('audit-ensemble', result.stdout)
                    self.assertIn('diagnostic-ledger', result.stdout)
                    self.assertIn('MODULE= ' + str(ROOT / 'evaluation/src/cli.py'), result.stdout)
                    self.assertNotIn('unexpected decoy import', result.stderr)


if __name__ == '__main__':
    unittest.main()
