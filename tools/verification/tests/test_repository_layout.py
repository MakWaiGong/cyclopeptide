"""Check the shared workspace, not a particular user's checkout or installed packages."""
import ast
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
METHOD = ROOT / 'methods/ringweave'


class RepositoryLayoutTests(unittest.TestCase):
    def test_required_boundaries_exist(self):
        for folder in ('api', 'methods', 'benchmarks/tasks', 'benchmarks/schemas', 'tests/integration',
                       'third_party', 'data_pipeline/src', 'evaluation/src',
                       'evaluation/protocols', 'experiments', 'analysis', 'data/raw',
                       'data/processed', 'data/targets', 'data/manifests', 'data/splits',
                       'weights', 'data/references', 'data/processed/methods', 'runs', 'tools', 'docs'):
            with self.subTest(folder=folder):
                self.assertTrue((ROOT / folder).is_dir())
        for folder in ('chemistry', 'proposal', 'flow', 'models', 'data', 'training',
                       'inference', 'evolution', 'scoring', 'utils'):
            with self.subTest(folder=folder):
                self.assertTrue((METHOD / 'src/ringweave' / folder).is_dir())
        self.assertTrue((METHOD / 'tests').is_dir())
        self.assertFalse((ROOT / 'baselines').exists())
        for name in ('src', 'scripts', 'configs'):
            self.assertFalse((ROOT / name).exists(), name)
            self.assertTrue((METHOD / name).is_dir(), name)
        for name in ('docs', 'README.md', 'environment.yml', 'pyproject.toml'):
            self.assertTrue((METHOD / name).exists(), name)

    def test_tracking_boundaries(self):
        tracked = ('README.md', 'methods/ringweave/pyproject.toml', 'methods/ringweave/docs/algorithm.md',
                   'methods/ringweave/src/ringweave/flow/core.py', 'evaluation/tests/fixtures/tiny.sdf',
                   'methods/example/environment.yml', 'experiments/example/configs/task.yaml',
                   'manifests/weights.yaml', 'data/manifests/source.json', 'data/splits/v1/train.json',
                   'data/README.md', 'data/raw/.gitkeep', 'data/processed/.gitkeep', 'data/targets/.gitkeep',
                   'weights/README.md', 'weights/dcflow/.gitkeep', 'weights/ringweave/.gitkeep',
                   'runs/README.md', 'runs/.gitkeep', '.gitmodules', '.env.example',
                   'data/references/.gitkeep', 'data/raw/ccd/.gitkeep', 'data/processed/common/.gitkeep',
                   'methods/registry.yaml', 'benchmarks/registry.yaml', 'data/processed/methods/ringweave/.gitkeep')
        ignored = ('data/raw/source/structure.cif', 'data/processed/v1/features.pt',
                   'data/targets/task/protein.pdb', 'data/unregistered.bin', 'checkpoints/pretrained/model.pt',
                   'checkpoints/trained/run/last.ckpt', 'runs/run/log.txt', 'outputs/generated.sdf',
                   'cache/features.pkl', '.cache/publish/repo.bundle', '.venv/bin/python',
                   'methods/ringweave/src/ringweave/__pycache__/x.cpython-310.pyc', '.env', '.env.local',
                   '.dsh-remote-meta.json', '.remote-ssh.json', 'run/old.log', '.test-tmp/log.txt',
                   'runs/evaluation/report.json', 'runs/audits/example/source.zip', 'data/raw/ccd/v1/x.cif',
                   'checkpoints/trained/ringweave/example/best.pt', 'checkpoints/pretrained/dc-flow/m.ckpt',
                   'weights/dcflow/v1/model.pt', 'weights/ringweave/v1/manifest.json', 'runs/r_demo/manifest.json',
                   'data/references/snapshot.bin', 'data/manifests/acquired-20261223/record.json')
        # A mirror may not contain .git. Test the actual rules in an isolated Git worktree.
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            shutil.copyfile(ROOT / '.gitignore', root / '.gitignore')
            subprocess.run(['git', 'init', '-q'], cwd=root, check=True)
            paths = tracked + ignored
            check = subprocess.run(['git', '-c', 'core.excludesFile=', 'check-ignore', '--no-index', '-z', '--stdin'],
                                   input=('\0'.join(paths) + '\0').encode(), cwd=root, capture_output=True)
            self.assertEqual(check.returncode, 0, check.stderr)
            self.assertEqual(set(check.stdout.decode().rstrip('\0').split('\0')), set(ignored))

    def test_baseline_manifest_is_source_only(self):
        registry = json.loads((ROOT / 'manifests/baselines.json').read_text(encoding='utf-8'))
        self.assertEqual(registry['schema_version'], 1)
        self.assertEqual(registry['scope'], 'source_only_no_install_no_weights_no_data_no_model_runs')
        self.assertIsInstance(registry['entries'], list)
        methods = json.loads((ROOT / 'methods/registry.yaml').read_bytes())['methods']
        for row in registry['entries']:
            if row['selected_for_source']:
                folder = ROOT / 'methods' / methods[row['method_id']]['directory']
                for part in ('src', 'scripts', 'configs', 'patches', 'tests'):
                    self.assertTrue((folder / part).is_dir(), (row['method_id'], part))

    def test_no_cross_imports(self):
        for project in (METHOD, ROOT / 'evaluation', ROOT / 'data_pipeline'):
            forbidden = {'methods', 'cyclopeptide', 'baselines', 'third_party'}
            forbidden |= {'evaluation', 'data_pipeline'} if project == METHOD else {'ringweave'}
            if project.name == 'data_pipeline':
                forbidden.add('evaluation')
            for tree in ('src', 'scripts'):
                for path in (project / tree).rglob('*.py'):
                    for node in ast.walk(ast.parse(path.read_bytes())):
                        if isinstance(node, ast.Import):
                            names = [alias.name for alias in node.names]
                        elif isinstance(node, ast.ImportFrom) and not node.level:
                            names = [node.module]
                        else:
                            continue
                        for name in names:
                            self.assertNotIn(name.split('.')[0], forbidden, (path, node.lineno, name))
