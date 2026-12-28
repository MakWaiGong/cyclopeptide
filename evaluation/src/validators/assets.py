"""Content-pinned numerical supplements and third-party metric references only."""
import json
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen

from evaluation.src.metrics.metrics import check

LOCK = Path('data/manifests/offline-v1.json')
ROOTS = {'tables': 'data/raw/published_evaluation', 'references': '.cache/evaluation-sources'}
HOSTS = {'tables': {'pmc-oa-opendata.s3.amazonaws.com', 'ndownloader.figshare.com'},
         'references': {'raw.githubusercontent.com'}}


def inventory_snapshot(raw):
    """Validate and decode the exact manifest bytes supplied by the caller."""
    data = json.loads(raw)
    check(data['schema'] == 'offline-assets/v1', 'unknown asset schema')
    check(set(data['tables']) == {'tao', 'cabs', 'hf24', 'hf25'}, 'unexpected tables')
    check(set(data['references']) == {'ringer_license', 'ringer_metric', 'cp_composer_license',
                                      'cp_composer_metric'}, 'unexpected references')
    return data


def inventory(root):
    return inventory_snapshot((root / LOCK).read_text(encoding='utf-8'))


def path_for(root, group, spec):
    base = root.resolve() / ROOTS[group]
    path = (root / spec['path']).resolve()
    check(path.is_relative_to(base) and path != base, 'asset path outside approved directory')
    check(urlparse(spec['source']).scheme == 'https' and urlparse(spec['source']).netloc in HOSTS[group],
          'unrecognized asset origin')
    check(type(spec['bytes']) is int and 0 < spec['bytes'] <= 2_000_000, 'invalid asset size')
    if group == 'references':
        check('/' + spec['commit'] + '/' in spec['source'], 'source is not pinned')
    return path


def verify_bytes(raw, spec):
    check(len(raw) == spec['bytes'] and sha256(raw).hexdigest() == spec['sha256'],
          'asset integrity mismatch: ' + spec['path'])
    return raw


def local_bytes(root, group, spec):
    path = path_for(root, group, spec)
    with path.open('rb') as f:
        return verify_bytes(f.read(spec['bytes'] + 1), spec)


def sync(root, group, *, download=False):
    """Network access is opt-in. Refuse overwrite, including on digest mismatch."""
    result = {}
    for key, spec in inventory(root)[group].items():
        path = path_for(root, group, spec)
        fetched = False
        if not path.exists() and download:
            with urlopen(spec['source'], timeout=40) as response:
                check(urlparse(response.geturl()).scheme == 'https', 'insecure redirect')
                payload = verify_bytes(response.read(spec['bytes'] + 1), spec)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as out:
                out.write(payload)
            fetched = True
        local_bytes(root, group, spec)
        result[key] = {'sha256': spec['sha256'], 'bytes': spec['bytes'], 'downloaded': fetched}
    return result
