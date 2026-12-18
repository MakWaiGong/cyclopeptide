"""Read-only audit. A gitlink, an empty checkout and verified files are different states."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def git(folder, *args):
    env = dict(os.environ, GIT_NO_LAZY_FETCH='1', GIT_OPTIONAL_LOCKS='0',
               GIT_TERMINAL_PROMPT='0', GIT_ALLOW_PROTOCOL='')
    return subprocess.check_output(['git', '-c', 'core.quotepath=false', *args], cwd=folder,
                                   env=env, encoding='utf-8', timeout=30).strip()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_files(folder, files):
    expected = {row['path']: row for row in files}
    require(len(expected) == len(files) > 0, 'empty or duplicate inventory')
    present = set()
    for entry in folder.rglob('*'):
        name = entry.relative_to(folder).as_posix()
        require(not entry.is_symlink() and entry.resolve().is_relative_to(folder), 'unsafe link')
        if name == '.git':
            continue
        if entry.is_dir():
            continue
        require(entry.is_file() and name in expected, 'non-inventory file in checkout')
        row = expected[name]
        require(entry.stat().st_size == row['size'], 'file size mismatch: ' + name)
        data = entry.read_bytes()
        oid = hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()
        require(oid == row['sha'], 'blob mismatch: ' + name)
        present.add(name)
    require(present == set(expected), f'incomplete view: {len(present)}/{len(expected)}')


def verify(repo, pins_only=False):
    name, oid = repo['repo_id'], repo['commit']
    require(re.fullmatch('[a-z0-9_-]+', name) and re.fullmatch('[0-9a-f]{40}', oid), 'invalid pin')
    path = 'third_party/' + name
    a = repo['acquisition']
    require(a['audit'] == f'manifests/source_checkouts/{name}.json' and a['path'] == path,
            'unexpected inventory or checkout path')
    inv = json.loads((ROOT / a['audit']).read_bytes())
    require(inv['repo_id'] == name and inv['commit'] == oid == a['commit'] and inv['url'] == repo['url'],
            'inventory identity mismatch')
    for key, value in [('url', repo['url']), ('path', path), ('update', 'none')]:
        require(git(ROOT, 'config', '-f', '.gitmodules', '--get', f'submodule.{name}.{key}') == value,
                'submodule metadata mismatch: ' + key)
    require(git(ROOT, 'ls-tree', 'HEAD', '--', path) == f'160000 commit {oid}\t{path}', 'wrong HEAD pin')
    require(git(ROOT, 'ls-files', '--stage', '--', path) == f'160000 {oid} 0\t{path}', 'wrong index pin')
    files = inv['source_files']
    included = {r['path'] for r in files}
    omitted = {r['path'] for r in inv['excluded_files']}
    require(len(included) == len(files) == a['source_file_count'] and included.isdisjoint(omitted)
            and len(omitted) == a['excluded_file_count'] and len(files) > 0, 'inventory count mismatch')
    require(sum(r['size'] for r in files) == inv['source_bytes'] == a['source_bytes'], 'size total mismatch')
    if pins_only:
        return 'PIN_ONLY'
    folder = ROOT / path
    require(folder.resolve() == folder and (folder / '.git').is_file(), 'not initialized as a submodule')
    require(Path(git(folder, 'rev-parse', '--show-toplevel')).resolve() == folder, 'wrong worktree')
    require(git(folder, 'rev-parse', 'HEAD') == oid, 'checkout HEAD mismatch')
    check_files(folder, files)
    return 'VERIFIED'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pins-only', action='store_true', help='only check parent pins and inventories')
    args = parser.parse_args()
    repos = json.loads((ROOT / 'manifests/baselines.json').read_bytes())['repositories']
    require(len({r['repo_id'] for r in repos}) == len(repos) > 0, 'empty or duplicate repository list')
    failed = 0
    for repo in repos:
        try:
            status = verify(repo, args.pins_only)
            print(repo['repo_id'], status, repo['commit'][:12], 'listed:', repo['acquisition']['source_file_count'])
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            failed += 1
            print(repo['repo_id'], 'NOT_VERIFIED', exc)
    return int(bool(failed))


if __name__ == '__main__':
    raise SystemExit(main())
