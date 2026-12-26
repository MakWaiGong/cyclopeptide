import importlib.util
import unittest
import tempfile
from unittest import mock
import urllib.error
from pathlib import Path

PATH = Path(__file__).resolve().parents[3] / 'tools/maintenance/fetch_baseline_sources.py'
SPEC = importlib.util.spec_from_file_location('source_fetch_policy', PATH)
POLICY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(POLICY)


class SourceFetchPolicyTests(unittest.TestCase):
    def check(self, path, expected, size=100, mode='100644', kind='blob'):
        item = {'path': path, 'type': kind, 'mode': mode, 'size': size}
        self.assertEqual(POLICY.source_decision(item)[0], expected, path)

    def test_code_and_metadata(self):
        for path in ('model.py', 'data/loader.py', 'scripts/run.sh', 'configs/model.yaml',
                     'configs/task.json', 'README.md', 'LICENSE', '.gitignore',
                     'requirements.txt', 'env/requirements-dev.txt', 'CITATION.cff',
                     'af/examples/af_cyc_design.ipynb', 'src/kernel.cu'):
            with self.subTest(path=path):
                self.check(path, True)

    def test_embedded_assets_are_not_sources(self):
        for path in ('checkpoints/dcflow.pt', 'checkpoints/model.ckpt',
                     'colabdesign/mpnn/weights/v_48_020.pkl', 'params/AF.npy',
                     'datasets/train.csv', 'data/test.json', 'assets/results.json',
                     'test/input.pdb', 'figures/overview.png', 'README.pdf',
                     'examples/sample.sdf', 'raw/coordinates.npz', 'vocabulary.bin'):
            with self.subTest(path=path):
                self.check(path, False)

    def test_unsafe_and_large_entries(self):
        self.check('../secret.py', False)
        self.check('/absolute.py', False)
        self.check('bad\nfile.py', False)
        self.check('large.ipynb', False, size=POLICY.MAX_FILE_BYTES + 1)
        self.check('linked.py', False, mode='120000')
        self.check('external', False, mode='160000', kind='commit')

    def test_rate_limit_fallback_keeps_source_policy(self):
        sample = [{'path': 'model.py', 'size': 50, 'type': 'blob', 'mode': '100644'}]
        url = 'https://github.com/example/source'
        error = urllib.error.HTTPError(url, 403, 'rate limited', {}, None)
        with mock.patch.object(POLICY.os, 'environ', {}), \
             mock.patch.object(POLICY.urllib.request, 'urlopen', side_effect=error), \
             mock.patch.object(POLICY, 'git_tree_inventory', return_value=sample) as fallback:
            self.assertEqual(POLICY.github_tree(url, 'a' * 40), sample)
            fallback.assert_called_once_with(url, 'a' * 40)

    def test_other_http_errors_do_not_silently_fallback(self):
        url = 'https://github.com/example/source'
        error = urllib.error.HTTPError(url, 404, 'not found', {}, None)
        with mock.patch.object(POLICY.os, 'environ', {}), \
             mock.patch.object(POLICY.urllib.request, 'urlopen', side_effect=error), \
             mock.patch.object(POLICY, 'git_tree_inventory') as fallback:
            with self.assertRaises(urllib.error.HTTPError):
                POLICY.github_tree(url, 'a' * 40)
            fallback.assert_not_called()

    def test_reviewed_aggregate_is_a_bound_not_a_fake_actual_size(self):
        item = {'path': 'model.py', 'mode': '100644', 'type': 'blob',
                'size': None, 'reviewed_size_upper_bound': 1000}
        self.assertTrue(POLICY.source_decision(item)[0])
        self.assertIsNone(item['size'])
        self.assertFalse(POLICY.source_decision(dict(item, path='weights.pt'))[0])
        self.assertFalse(POLICY.source_decision(dict(item, reviewed_size_upper_bound=POLICY.MAX_FILE_BYTES+1))[0])

    def test_restore_accepts_empty_submodule_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / 'baseline'
            destination.mkdir()
            with mock.patch.object(POLICY, 'command') as command:
                POLICY.initialize_checkout(destination, 'https://github.com/example/source')
                self.assertEqual(command.call_count, 2)
                self.assertEqual(command.call_args_list[0].args[0][:2], ['git', 'init'])

    def test_restore_refuses_unregistered_nonempty_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / 'baseline'
            destination.mkdir()
            (destination / 'user-file.txt').write_text('keep')
            with mock.patch.object(POLICY, 'command') as command:
                with self.assertRaises(RuntimeError):
                    POLICY.initialize_checkout(destination, 'https://github.com/example/source')
                command.assert_not_called()

    def test_sparse_patterns_are_literal(self):
        self.assertEqual(POLICY.escaped_pattern('src/[old]*.py'), '/src/\\[old\\]\\*.py')


if __name__ == '__main__':
    unittest.main()
