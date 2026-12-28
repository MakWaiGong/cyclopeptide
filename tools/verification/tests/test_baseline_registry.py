import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


class BaselineRegistryTests(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads((ROOT / 'manifests/baselines.json').read_text())

    def test_selected_repositories_are_pinned_and_licensed(self):
        repositories = self.manifest['repositories']
        ids = [item['repo_id'] for item in repositories]
        self.assertEqual(len(ids), len(set(ids)))
        for item in repositories:
            with self.subTest(repo_id=item['repo_id']):
                self.assertRegex(item['commit'], r'^[0-9a-f]{40}$')
                self.assertTrue(item['url'].startswith('https://github.com/'))
                self.assertTrue(item['source_license'])

    def test_selection_maps_to_evidence_and_source(self):
        repositories = {item['repo_id']: item for item in self.manifest['repositories']}
        entries = self.manifest['entries']
        self.assertEqual(len(entries), 9)
        self.assertEqual(len({entry['method_id'] for entry in entries}), len(entries))
        for entry in entries:
            with self.subTest(method_id=entry['method_id']):
                self.assertTrue((ROOT / entry['evidence_report']).is_file())
                self.assertTrue((ROOT / entry['structured_evidence']).is_file())
                self.assertNotEqual(entry['execution_status'], 'passed')
                if entry['selected_for_source']:
                    repo = repositories[entry['repo_id']]
                    self.assertEqual(entry['reviewed_commit'], repo['commit'])
                    method = json.loads((ROOT / 'methods/registry.yaml').read_bytes())['methods'][entry['method_id']]
                    self.assertEqual(method['repo_id'], entry['repo_id'])
                    self.assertTrue((ROOT / 'methods' / method['directory'] / 'README.md').is_file())
                else:
                    self.assertIsNone(entry['repo_id'])
                    self.assertEqual(entry['decision_role'], 'deferred')

    def test_known_execution_and_task_blockers_are_routed(self):
        entries = {item['method_id']: item for item in self.manifest['entries']}
        pepflow = entries['pepflow-multimodal']
        self.assertEqual(pepflow['execution_status'], 'blocked_not_run')
        self.assertEqual(pepflow['decision_role'], 'auxiliary_execution_blocked')
        self.assertTrue(any('duplicate' in item for item in pepflow['execution_blockers']))
        self.assertTrue(any('clustering' in item for item in pepflow['execution_blockers']))
        for method in ('cpsde', 'cycledesigner', 'hfguideddesign'):
            self.assertFalse(entries[method]['selected_for_source'])
        self.assertEqual(sum(item['decision_role'] == 'main_common_task'
                             for item in entries.values()), 3)


if __name__ == '__main__':
    unittest.main()
