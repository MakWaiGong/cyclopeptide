"""Focused CLI reporting checks; core/real archive coverage is tested separately."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch

_PATH = Path(__file__).resolve().parents[1] / 'scripts/inspect_real_data.py'
_SPEC = importlib.util.spec_from_file_location('inspect_real_data_entry', _PATH)
_ENTRY = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_ENTRY)


class FakeDataset:
    def __len__(self):
        return 2

    def set_epoch(self, epoch):
        self.epoch = epoch


def batch():
    def role():
        return {
            'coordinates': torch.tensor([[[1., 2., 3.], [0., 0., 0.]],
                                         [[4., 5., 6.], [7., 8., 9.]]]),
            'atom_mask': torch.tensor([[True, False], [True, True]]),
            'residue_indices': torch.tensor([[0, -1], [0, 1]], dtype=torch.long),
        }
    return {'sample_ids': ('first', 'second'), 'sources': ('pepbench', 'pepbench'),
            'splits': ('train', 'train'), 'samples': (object(), object()),
            'receptor': role(), 'peptide': role()}


class InspectRealDataEntryTests(unittest.TestCase):
    def run_entry(self, batches, *extra):
        module = types.ModuleType('cyclopeptide.data')
        module.build_dataset = lambda *args, **kwargs: FakeDataset()
        module.make_dataloader = lambda *args, **kwargs: batches
        stream = io.StringIO()
        with patch.dict(sys.modules, {'cyclopeptide.data': module}), contextlib.redirect_stdout(stream):
            code = _ENTRY.main(['--dataset', 'pepbench', '--batches', '2', *extra])
        return code, json.loads(stream.getvalue())

    def test_reports_real_tensor_shapes_and_scope(self):
        code, report = self.run_entry([batch()])
        self.assertEqual(code, 0)
        self.assertEqual(report['loaded_samples'], 2)
        self.assertEqual(report['loaded_batches'], 1)
        self.assertEqual(report['batches'][0]['receptor']['atom_counts'], [1, 2])
        self.assertEqual(report['batches'][0]['peptide']['coordinates_shape'], [2, 2, 3])
        self.assertIs(report['training_started'], False)

    def test_rejects_identity_length_mismatch(self):
        value = batch()
        value['sources'] = ('only-one',)
        with self.assertRaisesRegex(ValueError, 'identity metadata'):
            self.run_entry([value])

    def test_rejects_tensor_batch_length_mismatch(self):
        value = batch()
        value['peptide']['coordinates'] = value['peptide']['coordinates'][:1]
        value['peptide']['atom_mask'] = value['peptide']['atom_mask'][:1]
        with self.assertRaisesRegex(ValueError, 'coordinate/mask shape'):
            self.run_entry([value])

    def test_rejects_index_dtype(self):
        value = batch()
        value['peptide']['residue_indices'] = value['peptide']['residue_indices'].float()
        with self.assertRaisesRegex(ValueError, 'index shape/dtype'):
            self.run_entry([value])

    def test_rejects_nonfinite_coordinates_and_bad_padding(self):
        value = batch()
        value['peptide']['coordinates'][0, 0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            self.run_entry([value])
        value = batch()
        value['peptide']['residue_indices'][0, 1] = 0
        with self.assertRaisesRegex(ValueError, 'padding indices'):
            self.run_entry([value])

    def test_rejects_duplicates_and_empty_load(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.run_entry([batch(), batch()])
        with self.assertRaisesRegex(ValueError, 'no batches'):
            self.run_entry([])

    def test_exclusive_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'report.json'
            self.run_entry([batch()], '--output', str(path))
            original = path.read_bytes()
            with self.assertRaises(FileExistsError):
                self.run_entry([batch()], '--output', str(path))
            self.assertEqual(path.read_bytes(), original)

    def test_rejects_invalid_budget(self):
        with self.assertRaisesRegex(ValueError, 'positive'):
            self.run_entry([batch()], '--batch-size', '0')


if __name__ == '__main__':
    unittest.main()
