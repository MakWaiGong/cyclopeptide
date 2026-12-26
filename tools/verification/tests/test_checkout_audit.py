import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location('checkout_audit', ROOT / 'tools/verification/verify_baseline_sources.py')
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class CheckoutAuditTests(unittest.TestCase):
    def setUp(self):
        self.repo = json.loads((ROOT / 'manifests/baselines.json').read_bytes())['repositories'][0]

    def test_committed_and_indexed_pins(self):
        for repo in json.loads((ROOT / 'manifests/baselines.json').read_bytes())['repositories']:
            with self.subTest(repo=repo['repo_id']):
                self.assertEqual(audit.verify(repo, True), 'PIN_ONLY')

    def test_uninitialized_is_not_a_verified_checkout(self):
        with patch.object(Path, 'is_file', return_value=False):
            with self.assertRaisesRegex(ValueError, 'not initialized'):
                audit.verify(self.repo)

    def test_matching_files_missing_extra_and_same_size_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            row = {'path': 'file', 'size': 2, 'sha': hashlib.sha1(b'blob 2\0ok').hexdigest()}
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                audit.check_files(root, [row])
            (root / 'file').write_bytes(b'no')
            with self.assertRaisesRegex(ValueError, 'blob mismatch'):
                audit.check_files(root, [row])
            (root / 'file').write_bytes(b'ok')
            audit.check_files(root, [row])
            (root / 'extra').write_bytes(b'')
            with self.assertRaisesRegex(ValueError, 'non-inventory'):
                audit.check_files(root, [row])
