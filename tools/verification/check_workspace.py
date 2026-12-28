"""Discover the active project tests, never third-party or historical worktrees."""
import argparse
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
METHOD = ROOT / 'methods/ringweave'
GROUPS = (METHOD / 'tests/unit', METHOD / 'tests/integration', ROOT / 'data_pipeline/tests',
          ROOT / 'evaluation/tests', ROOT / 'tools/verification/tests', ROOT / 'tests/integration')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layout', action='store_true', help='only check layout, registries and workspace API')
    parser.add_argument('-v', '--verbose', action='store_true')
    args = parser.parse_args()
    sys.path[:0] = [str(path) for path in (ROOT, METHOD / 'src', METHOD / 'tests', *GROUPS)]
    suite = unittest.TestSuite()
    seen = set()
    for directory in GROUPS:
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for path in sorted(directory.glob('test_*.py')):
            if args.layout and directory != ROOT / 'tools/verification/tests' and path.name != 'test_workspace.py':
                continue
            if path.stem in seen:
                raise ValueError(f'Duplicate test module: {path.name}')
            seen.add(path.stem)
            suite.addTests(unittest.TestLoader().discover(str(directory), pattern=path.name))
    if not suite.countTestCases():
        raise RuntimeError('No tests found')
    return int(not unittest.TextTestRunner(verbosity=2 if args.verbose else 1).run(suite).wasSuccessful())


if __name__ == '__main__':
    raise SystemExit(main())
