"""List local version records without opening or deserializing weight files."""
from . import methods, paths


def list(method: str) -> dict:
    name = methods.list()[method]['directory']
    folder = paths.inside(paths.inside(paths.root(), 'weights'), name)
    records = {}
    for version, record in paths.manifests(folder):
        if record.get('method_id') != method or record.get('version') != version:
            raise ValueError(f'Weight manifest does not match {method}/{version}')
        records[version] = record
    return records
