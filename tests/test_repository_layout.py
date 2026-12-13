import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class RepositoryLayoutTests(unittest.TestCase):
    def test_required_boundaries_exist(self):
        for path in ("src/cyclopeptide/chemistry", "src/cyclopeptide/proposal",
                     "src/cyclopeptide/flow", "src/cyclopeptide/evolution",
                     "src/cyclopeptide/scoring", "src/cyclopeptide/evaluation",
                     "baselines", "third_party", "configs", "data/raw",
                     "data/processed", "data/targets", "data/manifests",
                     "data/splits", "checkpoints/pretrained",
                     "checkpoints/trained", "runs", "scripts", "docs"):
            with self.subTest(path=path):
                self.assertTrue((ROOT / path).is_dir())

    def test_tracking_boundaries(self):
        tracked = ("README.md", "pyproject.toml", "docs/algorithm.md",
                   "src/cyclopeptide/flow/model.py", "tests/fixtures/tiny.sdf",
                   "baselines/example/environment.yml", "configs/targets/task.yaml",
                   "manifests/weights.yaml", "data/manifests/source.json",
                   "data/splits/v1/train.json", "data/README.md",
                   "data/raw/.gitkeep", "data/processed/.gitkeep",
                   "data/targets/.gitkeep", "checkpoints/README.md",
                   "checkpoints/pretrained/.gitkeep",
                   "checkpoints/trained/.gitkeep", "runs/README.md",
                   "runs/.gitkeep", ".gitmodules", ".env.example")
        ignored = ("data/raw/source/structure.cif", "data/processed/v1/features.pt",
                   "data/targets/task/protein.pdb", "data/unregistered.bin",
                   "checkpoints/pretrained/model.pt",
                   "checkpoints/trained/run/last.ckpt", "runs/run/log.txt",
                   "outputs/generated.sdf", "cache/features.pkl",
                   ".cache/publish/repo.bundle", ".venv/bin/python",
                   "src/cyclopeptide/__pycache__/x.cpython-310.pyc",
                   ".env", ".env.local", ".dsh-remote-meta.json",
                   ".remote-ssh.json")
        for expected, paths in ((False, tracked), (True, ignored)):
            for path in paths:
                with self.subTest(path=path):
                    result = subprocess.run(
                        ["git", "check-ignore", "--no-index", "-q", "--", path],
                        cwd=ROOT, capture_output=True, text=True)
                    self.assertIn(result.returncode, (0, 1), result.stderr)
                    self.assertEqual(result.returncode == 0, expected)

    def test_baseline_manifest_is_source_only(self):
        manifest = json.loads((ROOT / "manifests/baselines.json").read_text())
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["scope"],
                         "source_only_no_install_no_weights_no_data_no_model_runs")
        self.assertIsInstance(manifest["entries"], list)


if __name__ == "__main__":
    unittest.main()
