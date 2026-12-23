import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


PATH = Path(__file__).resolve().parents[1] / 'scripts/inspect_chiral_data.py'
SPEC = importlib.util.spec_from_file_location('inspect_chiral_entry', PATH)
ENTRY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ENTRY)


class InspectionEntryTests(unittest.TestCase):
    def test_explicit_policy_defaults_off(self):
        args = ENTRY.parser().parse_args(['--dataset', 'pepbench'])
        self.assertFalse(args.accept_polymer_backbone)
        self.assertFalse(args.allow_terminal_oxt_absence)
        self.assertFalse(args.allow_asp_lys_lactam)

    def test_sample_budget(self):
        for count in ('0', '-1', '17'):
            with self.subTest(count=count):
                args = ENTRY.parser().parse_args(['--dataset', 'pepbench', '--max-samples', count])
                with self.assertRaises(ValueError):
                    ENTRY.validate_options(args)

    def test_noise_seed_and_atom_limits(self):
        for option, value in (('--noise-scale', 'nan'), ('--noise-scale', '0'),
                              ('--seed', '-1'), ('--max-target-atoms', '0'),
                              ('--max-ligand-atoms', '0'), ('--hidden', '0')):
            with self.subTest(option=option, value=value):
                args = ENTRY.parser().parse_args(['--dataset', 'cpcore', option, value])
                with self.assertRaises(ValueError):
                    ENTRY.validate_options(args)

    def test_existing_report_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'existing.json'
            path.write_text('keep', encoding='utf8')
            args = ENTRY.parser().parse_args(['--dataset', 'pepbench', '--output', str(path)])
            with self.assertRaises(FileExistsError):
                ENTRY.validate_options(args)
            self.assertEqual(path.read_text(encoding='utf8'), 'keep')

    def test_failure_is_structured(self):
        output = io.StringIO()
        with patch.object(ENTRY, 'main', side_effect=ValueError('bad chemistry')):
            with contextlib.redirect_stderr(output):
                self.assertEqual(ENTRY.entrypoint([]), 2)
        error = json.loads(output.getvalue())
        self.assertEqual(error['status'], 'failed')
        self.assertFalse(error['training_started'])
        self.assertEqual(error['error'], 'bad chemistry')

    def test_incomplete_cpsea_has_no_implicit_layout(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            ENTRY.parser().parse_args(['--dataset', 'cpsea'])


if __name__ == '__main__':
    unittest.main()
