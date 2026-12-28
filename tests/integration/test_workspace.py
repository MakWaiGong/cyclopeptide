"""Workspace contracts using a temporary root, never the research asset store."""
import ast
import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cyclopeptide import lab

ROOT = Path(__file__).resolve().parents[2]


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.scratch = Path(temp.name).resolve()
        for folder in ('methods', 'benchmarks'):
            (self.scratch / folder).mkdir()
            (self.scratch / folder / 'registry.yaml').write_bytes((ROOT / folder / 'registry.yaml').read_bytes())
        (self.scratch / 'runs').mkdir()
        env = patch.dict(os.environ, CYCLOPEPTIDE_ROOT=str(self.scratch))
        env.start()
        self.addCleanup(env.stop)

    def test_source_root_and_registry(self):
        del os.environ['CYCLOPEPTIDE_ROOT']
        self.assertEqual(lab.paths.root(), ROOT)
        self.assertIn('reported-v1.json', lab.data.list())
        methods = lab.methods.list()
        self.assertEqual(len({m['directory'] for m in methods.values()}), len(methods))
        sources = json.loads((ROOT / 'manifests/baselines.json').read_bytes())
        expected = {e['method_id']: e['repo_id'] for e in sources['entries'] if e['selected_for_source']}
        self.assertEqual({k: v['repo_id'] for k, v in methods.items() if v['origin'] == 'external'}, expected)
        for key, row in methods.items():
            self.assertTrue((lab.methods.directory(key) / 'README.md').is_file())
            self.assertTrue((ROOT / 'weights' / row['directory']).is_dir())
        with self.assertRaises(KeyError):
            lab.methods.directory('../data')

    def test_task_and_experiment_links(self):
        entry = lab.tasks.list()['demo-events']
        spec = json.loads(lab.paths.inside(ROOT, entry['definition']).read_bytes())
        self.assertEqual((spec['benchmark'], spec['evidence']), ('demo-events', 'synthetic'))
        with (ROOT / 'experiments/registry.csv').open(encoding='utf-8', newline='') as fp:
            for row in csv.DictReader(fp):
                self.assertTrue((ROOT / 'experiments' / row['experiment']).is_dir())
                if row['protocol']:
                    self.assertTrue((ROOT / 'experiments' / row['protocol']).is_file())

    def test_unique_run_and_no_legacy_rewrite(self):
        hist = self.scratch / 'runs/legacy'
        hist.mkdir()
        (hist / 'manifest.json').write_text('{"legacy":true}')
        params = dict(stage='audit', experiment='review', method='ringweave')
        self.assertEqual(lab.runs.create('r_first', **params), self.scratch / 'runs/r_first')
        self.assertEqual(set(lab.runs.list()), {'r_first'})
        self.assertEqual(lab.runs.list(experiment='review')['r_first']['status'], 'planned')
        self.assertEqual(lab.runs.list(experiment='other'), {})
        for key in ('r_first', 'legacy'):
            with self.assertRaises(FileExistsError):
                lab.runs.create(key, **params)
        self.assertEqual((hist / 'manifest.json').read_text(), '{"legacy":true}')

    def test_bad_paths_and_identifiers(self):
        for key in ('', '..', 'a/b', '../other', 'a\\b'):
            with self.assertRaises(ValueError):
                lab.runs.create(key, stage='audit', experiment='review')
        self.assertFalse(any((self.scratch / 'runs').iterdir()))
        with self.assertRaises(ValueError):
            lab.paths.inside(self.scratch, '../file')
        os.environ['CYCLOPEPTIDE_ROOT'] = '.'
        with self.assertRaises(ValueError):
            lab.paths.root()

    def test_weight_declaration_is_not_a_checkpoint(self):
        version = self.scratch / 'weights/cp_composer/v1'
        version.mkdir(parents=True)
        self.assertEqual(lab.weights.list(method='cp-composer'), {})
        manifest = version / 'manifest.json'
        manifest.write_text('{"method_id":"cp-composer","version":"v1"}')
        self.assertEqual(set(lab.weights.list(method='cp-composer')), {'v1'})
        manifest.write_text('{"method_id":"wrong","version":"v1"}')
        with self.assertRaises(ValueError):
            lab.weights.list(method='cp-composer')

    def test_no_competing_imports(self):
        for folder in ('evaluation', 'data_pipeline', 'methods/ringweave'):
            forbidden = {'cyclopeptide', 'methods', 'third_party', 'baselines'}
            forbidden |= {'evaluation', 'data_pipeline'} if folder.startswith('methods/') else {'ringweave'}
            if folder == 'data_pipeline':
                forbidden.add('evaluation')
            for sub in ('src', 'scripts'):
                for path in (ROOT / folder / sub).rglob('*.py'):
                    for node in ast.walk(ast.parse(path.read_bytes())):
                        if isinstance(node, ast.Import):
                            names = [n.name for n in node.names]
                        elif isinstance(node, ast.ImportFrom) and not node.level:
                            names = [node.module]
                        else:
                            continue
                        for name in names:
                            self.assertNotIn(name.split('.')[0], forbidden, (path, node.lineno))
