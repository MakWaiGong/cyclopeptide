"""Acquire pinned source-only views of public GitHub baseline repositories."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
CODE_SUFFIXES = {'.py', '.pyi', '.sh', '.bash', '.c', '.cc', '.cpp', '.h', '.hpp',
                 '.cu', '.cuh', '.f', '.f90', '.cmake', '.r', '.jl', '.bat', '.ps1'}
CONFIG_SUFFIXES = {'.json', '.yaml', '.yml', '.toml', '.cfg', '.ini'}
DOC_SUFFIXES = {'.md', '.rst', '.cff'}
ASSET_DIRS = {'data', 'dataset', 'datasets', 'weights', 'weights_soluble',
              'checkpoints', 'checkpoint', 'assets', 'outputs', 'results',
              'logs', 'images', 'figures', 'input_pdbs', 'pdbs'}
ASSET_SUFFIXES = {'.pt', '.pth', '.ckpt', '.safetensors', '.bin', '.pkl', '.pickle',
                  '.npy', '.npz', '.h5', '.hdf5', '.pdb', '.cif', '.mmcif', '.sdf',
                  '.mol', '.mol2', '.csv', '.tsv', '.parquet', '.arrow', '.zip',
                  '.tar', '.gz', '.bz2', '.xz', '.png', '.jpg', '.jpeg', '.gif',
                  '.pdf', '.mp4', '.so', '.dll', '.exe', '.whl'}
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_TOTAL_BYTES = 50 * 1024 * 1024


def source_decision(item):
    path = PurePosixPath(item['path'])
    if path.is_absolute() or '..' in path.parts or any(c in item['path'] for c in ('\n', '\r', '\0')):
        return False, 'unsafe_path'
    if item.get('type') != 'blob' or item.get('mode') not in ('100644', '100755'):
        return False, 'not_regular_source_file'
    bounded_size = item.get('size')
    if bounded_size is None:
        bounded_size = item.get('reviewed_size_upper_bound')
    if not isinstance(bounded_size, int) or bounded_size > MAX_FILE_BYTES:
        return False, 'size_limit_or_unknown'
    suffix = path.suffix.lower()
    name = path.name.lower()
    if suffix in ASSET_SUFFIXES:
        return False, 'asset_extension'
    if suffix in CODE_SUFFIXES:
        return True, 'code'
    if name in ('.gitignore', '.gitattributes', '.gitmodules', 'makefile', 'dockerfile'):
        return True, 'repository_metadata'
    if name.startswith(('license', 'copying', 'notice', 'citation')):
        return True, 'license_or_citation'
    if suffix in DOC_SUFFIXES or name.startswith('readme'):
        return True, 'documentation'
    asset_path = any(part.lower() in ASSET_DIRS for part in path.parts[:-1])
    if asset_path:
        return False, 'asset_directory_metadata'
    if suffix in CONFIG_SUFFIXES:
        return True, 'configuration'
    if suffix == '.txt' and (name.startswith('requirements') or name == 'cmakelists.txt'):
        return True, 'dependency_definition'
    if suffix == '.ipynb':
        return True, 'notebook_source'
    return False, 'unclassified'


def escaped_pattern(path):
    for token in ('\\', '*', '?', '[', ']'):
        path = path.replace(token, '\\' + token)
    return '/' + path


def command(args, cwd=ROOT, check=True):
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0', GIT_LFS_SKIP_SMUDGE='1')
    if args[0] == 'git':
        args = ['git', '-c', 'http.version=HTTP/1.1', *args[1:]]
    result = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True, timeout=180)
    if check and result.returncode:
        raise RuntimeError('Command failed: ' + ' '.join(args[:5]) + '\n' + result.stderr[-3000:])
    return result


def has_local_commit(directory, commit):
    objects = command(['git', 'cat-file', '--batch-all-objects', '--batch-check=%(objectname) %(objecttype)'], cwd=directory).stdout.splitlines()
    return commit + ' commit' in objects


def git_tree_inventory(url, commit, reviewed=None):
    match = re.fullmatch(r'https://github[.]com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:[.]git)?/?', url)
    if not match or not re.fullmatch(r'[0-9a-f]{40}', commit):
        raise ValueError('Expected a public GitHub URL and full pinned commit')
    owner, name = match.groups()
    metadata = ROOT / '.cache/source_metadata' / (owner + '__' + name + '.git')
    cached_commit = metadata.exists() and has_local_commit(metadata, commit)
    if not cached_commit:
        packet_env = dict(os.environ, GIT_TRACE_PACKET='1', GIT_TERMINAL_PROMPT='0')
        probe = subprocess.run(['git', '-c', 'protocol.version=2', 'ls-remote', url, 'HEAD'],
                               env=packet_env, capture_output=True, text=True, timeout=45)
        if probe.returncode or not re.search(r'fetch=.*\bfilter\b', probe.stderr):
            raise RuntimeError('Filtering capability not verified before metadata fetch')
    if not metadata.exists():
        metadata.parent.mkdir(parents=True, exist_ok=True)
        command(['git', 'init', '--bare', str(metadata)])
        command(['git', 'remote', 'add', 'origin', url], cwd=metadata)
    for key, value in (('remote.origin.promisor', 'true'),
                       ('remote.origin.partialclonefilter', 'blob:none')):
        command(['git', 'config', '--local', key, value], cwd=metadata)
    if not cached_commit:
        command(['git', 'fetch', '--depth=1', '--no-tags', '--filter=blob:none', 'origin', commit], cwd=metadata)
    local = command(['git', 'cat-file', '--batch-all-objects',
                     '--batch-check=%(objecttype)'], cwd=metadata).stdout.splitlines()
    if 'blob' in local:
        raise RuntimeError('Metadata fetch unexpectedly included blob payloads')
    inventory = []
    listing = command(['git', 'ls-tree', '-rz', commit], cwd=metadata).stdout
    for record in listing.split('\0'):
        if not record:
            continue
        fields, path = record.split('\t', 1)
        mode, kind, sha = fields.split()
        inventory.append({'path': path, 'mode': mode, 'type': kind, 'sha': sha,
                          'size': None, 'metadata_source': 'git_tree_plus_http_head'})
    if reviewed is not None:
        paths = reviewed['paths']
        total = reviewed['source_bytes']
        if reviewed['commit'] != commit or len(paths) != len(set(paths)):
            raise RuntimeError('Reviewed source identity mismatch')
        if not isinstance(total, int) or not 0 < total <= MAX_FILE_BYTES:
            raise RuntimeError('Reviewed aggregate cannot bound every source file')
        by_path = {item['path']: item for item in inventory}
        for path in paths:
            if path not in by_path or not source_decision(dict(by_path[path], size=0))[0]:
                raise RuntimeError('Reviewed path does not match pinned source tree: ' + path)
            by_path[path]['reviewed_size_upper_bound'] = total
            by_path[path]['metadata_source'] = 'git_tree_plus_reviewed_aggregate'
        return inventory
    candidates = [item for item in inventory if source_decision(dict(item, size=0))[0]]
    cache_path = metadata.parent / (metadata.name + '_' + commit + '_sizes.json')
    cached = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    def measure(item):
        cache_key = item['sha']
        if cache_key in cached:
            item['size'] = cached[cache_key]
            return
        quoted = urllib.parse.quote(item['path'], safe='/')
        request = urllib.request.Request(
            f'https://raw.githubusercontent.com/{owner}/{name}/{commit}/{quoted}',
            method='HEAD', headers={'User-Agent': 'cyclopeptide-source-audit', 'Accept-Encoding': 'identity'})
        last_error = None
        for attempt in range(2):
            try:
                with urllib.request.urlopen(request, timeout=25) as response:
                    length = response.headers.get('Content-Length')
                if length is None or not length.isdecimal():
                    raise RuntimeError('Missing Content-Length')
                item['size'] = int(length)
                return
            except (OSError, urllib.error.URLError, RuntimeError) as error:
                last_error = error
        raise RuntimeError('Source size unavailable after 2 attempts: ' + item['path']) from last_error
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(measure, candidates))
    finally:
        for item in candidates:
            if isinstance(item.get('size'), int):
                cached[item['sha']] = item['size']
        cache_path.write_text(json.dumps(cached, sort_keys=True) + '\n', encoding='utf-8')
    return inventory

def github_tree(url, commit, reviewed=None):
    if reviewed is not None:
        return git_tree_inventory(url, commit, reviewed)
    if os.environ.get('CYCLOPEPTIDE_SOURCE_METADATA') == 'git':
        return git_tree_inventory(url, commit)
    match = re.fullmatch(r'https://github[.]com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:[.]git)?/?', url)
    if not match or not re.fullmatch(r'[0-9a-f]{40}', commit):
        raise ValueError('Expected a public GitHub URL and full pinned commit')
    owner, repo = match.groups()
    request = urllib.request.Request(
        f'https://api.github.com/repos/{owner}/{repo}/git/trees/{commit}?recursive=1',
        headers={'Accept': 'application/vnd.github+json', 'User-Agent': 'cyclopeptide-source-audit'})
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            tree = json.load(response)
    except urllib.error.HTTPError as error:
        if error.code != 403:
            raise
        return git_tree_inventory(url, commit)
    if tree.get('truncated') or tree.get('sha') is None:
        raise RuntimeError('Incomplete GitHub tree; refusing partial inventory')
    return tree['tree']


def initialize_checkout(destination, url):
    if (destination / '.git').exists():
        return
    if destination.exists() and any(destination.iterdir()):
        raise RuntimeError('Refusing to initialize a nonempty unregistered directory')
    command(['git', 'init', str(destination)])
    command(['git', 'remote', 'add', 'origin', url], cwd=destination)

def acquire(repo):
    repo_id, url, commit = repo['repo_id'], repo['url'], repo['commit']
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]*', repo_id):
        raise ValueError('Unsafe repository identifier')
    relative = 'third_party/' + repo_id
    destination = ROOT / relative
    reviewed = repo.get('reviewed_source_inventory')
    tree = github_tree(url, commit, reviewed)
    selected, excluded = [], []
    for item in tree:
        if item.get('type') == 'tree':
            continue
        accepted, reason = source_decision(item)
        record = {'path': item['path'], 'sha': item.get('sha'), 'size': item.get('size'), 'reason': reason}
        (selected if accepted else excluded).append(record)
    estimated_total = reviewed['source_bytes'] if reviewed else sum(item['size'] for item in selected)
    if reviewed and {item['path'] for item in selected} != set(reviewed['paths']):
        raise RuntimeError('Selected set differs from reviewed source inventory')
    if not selected or estimated_total > MAX_TOTAL_BYTES:
        raise RuntimeError('Empty source set or total source size exceeds 50 MiB')
    initialize_checkout(destination, url)
    cached_commit = has_local_commit(destination, commit)
    if not cached_commit:
        packet_env = dict(os.environ, GIT_TRACE_PACKET='1', GIT_TERMINAL_PROMPT='0')
        packet = subprocess.run(['git', '-c', 'protocol.version=2', 'ls-remote', url, 'HEAD'],
                                env=packet_env, capture_output=True, text=True, timeout=45)
        if packet.returncode or not re.search(r'fetch=.*\bfilter\b', packet.stderr):
            raise RuntimeError('Server filtering capability not verified; refusing unfiltered clone')
    existing_url = command(['git', 'remote', 'get-url', 'origin'], cwd=destination).stdout.strip()
    if existing_url.rstrip('/').removesuffix('.git') != url.rstrip('/').removesuffix('.git'):
        raise RuntimeError('Existing checkout has a different origin')
    for key, value in (('remote.origin.promisor', 'true'),
                       ('remote.origin.partialclonefilter', 'blob:none'),
                       ('core.sparseCheckout', 'true'), ('core.sparseCheckoutCone', 'false'),
                       ('core.autocrlf', 'false'), ('filter.lfs.process', ''),
                       ('filter.lfs.smudge', ''), ('filter.lfs.required', 'false')):
        command(['git', 'config', '--local', key, value], cwd=destination)
    if not cached_commit:
        command(['git', 'fetch', '--depth=1', '--no-tags', '--filter=blob:none', 'origin', commit], cwd=destination)
    git_dir = Path(command(['git', 'rev-parse', '--absolute-git-dir'], cwd=destination).stdout.strip())
    (git_dir / 'info').mkdir(exist_ok=True)
    (git_dir / 'info/sparse-checkout').write_text(
        '\n'.join(escaped_pattern(item['path']) for item in selected) + '\n', encoding='utf-8')
    command(['git', '-c', 'core.hooksPath=/dev/null', 'checkout', '--detach', '--no-progress', commit], cwd=destination)
    actual = command(['git', 'rev-parse', 'HEAD'], cwd=destination).stdout.strip()
    if actual != commit:
        raise RuntimeError('Checkout commit mismatch')
    selected_paths = {item['path'] for item in selected}
    present = set()
    for parent, dirs, names in os.walk(destination):
        dirs[:] = [name for name in dirs if name != '.git']
        for name in names:
            path = Path(parent) / name
            relative_file = path.relative_to(destination).as_posix()
            if relative_file == '.git':
                continue
            if path.is_symlink() or relative_file not in selected_paths:
                raise RuntimeError('Unexpected materialized file: ' + relative_file)
            present.add(relative_file)
    if present != selected_paths:
        raise RuntimeError('Missing selected source files')
    for item in selected:
        contents = (destination / item['path']).read_bytes()
        digest = hashlib.sha1(b'blob ' + str(len(contents)).encode() + b'\0' + contents).hexdigest()
        if len(contents) > MAX_FILE_BYTES or digest != item['sha']:
            raise RuntimeError('Source blob mismatch or size excess: ' + item['path'])
        if item['size'] is not None and len(contents) != item['size']:
            raise RuntimeError('Source size mismatch: ' + item['path'])
        item['size'] = len(contents)
    if reviewed and sum(item['size'] for item in selected) != reviewed['source_bytes']:
        raise RuntimeError('Materialized source aggregate differs from reviewed total')
    local_objects = command(['git', 'cat-file', '--batch-all-objects',
                             '--batch-check=%(objectname) %(objecttype)'], cwd=destination).stdout.splitlines()
    allowed_blobs = {item['sha'] for item in selected}
    unexpected = [line.split()[0] for line in local_objects
                  if line.endswith(' blob') and line.split()[0] not in allowed_blobs]
    if unexpected:
        raise RuntimeError('Unselected blob objects fetched: ' + str(len(unexpected)))
    check = command(['git', 'config', '-f', '.gitmodules', '--get', 'submodule.' + repo_id + '.path'], check=False)
    if check.returncode:
        command(['git', 'submodule', 'add', '--force', '--name', repo_id, url, relative])
    elif check.stdout.strip() != relative:
        raise RuntimeError('Conflicting submodule path')
    command(['git', 'submodule', 'absorbgitdirs', '--', relative])
    command(['git', 'config', '-f', '.gitmodules', 'submodule.' + repo_id + '.update', 'none'])
    command(['git', 'config', '-f', '.gitmodules', 'submodule.' + repo_id + '.shallow', 'true'])
    command(['git', 'add', '--', '.gitmodules', relative])
    audit = {'schema_version': 1, 'repo_id': repo_id, 'url': url, 'commit': commit,
             'mode': 'blobless_sparse_source_only', 'lfs_smudge': False,
             'upstream_submodules_initialized': False, 'source_files': selected,
             'excluded_files': excluded, 'source_bytes': sum(x['size'] for x in selected),
             'local_blob_audit': 'selected_source_blobs_only',
             'metadata_source': tree[0].get('metadata_source', 'github_tree_api') if tree else 'unknown',
             'model_environment_installed': False, 'models_run': False}
    audit_path = ROOT / 'manifests/source_checkouts' / (repo_id + '.json')
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return {'status': 'source_acquired_not_run', 'path': relative, 'commit': commit,
            'source_file_count': len(selected), 'excluded_file_count': len(excluded),
            'source_bytes': audit['source_bytes'],
            'audit': audit_path.relative_to(ROOT).as_posix()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo_ids', nargs='+')
    args = parser.parse_args()
    manifest_path = ROOT / 'manifests/baselines.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    repositories = {repo['repo_id']: repo for repo in manifest.get('repositories', [])}
    for repo_id in args.repo_ids:
        if repo_id not in repositories:
            raise SystemExit('Unknown selected repository: ' + repo_id)
        result = acquire(repositories[repo_id])
        repositories[repo_id]['acquisition'] = result
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps({'repo_id': repo_id, **result}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
