"""Catalog explicitly identified runs, leaving unversioned historical trees alone."""
import json
import re
from pathlib import Path

from . import methods, paths

SCHEMA = 'cyclopeptide-run/v1'
STAGES = ('data_processing', 'training', 'generation', 'evaluation', 'analysis', 'audit')


def list(*, experiment: str | None = None) -> dict:
    records = {}
    for run_id, record in paths.manifests(paths.inside(paths.root(), 'runs')):
        if record.get('schema') != SCHEMA:
            continue  # A historical manifest is not necessarily a run manifest.
        if record.get('run_id') != run_id:
            raise ValueError(f'Run manifest does not match {run_id}')
        if experiment is None or record.get('experiment_id') == experiment:
            records[run_id] = record
    return records


def create(run_id: str, *, experiment: str, stage: str, method: str | None = None,
           parents: tuple[str, ...] = ()) -> Path:
    """Reserve one new directory. This records a plan, not an approved execution."""
    for name in (run_id, experiment, *parents):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,127}', name):
            raise ValueError(f'Invalid identifier: {name!r}')
    if (stage not in STAGES or run_id in parents or isinstance(parents, str)
            or (method is not None and method not in methods.list())):
        raise ValueError('Invalid stage, method or parent')
    record = dict(schema=SCHEMA, run_id=run_id, experiment_id=experiment, stage=stage,
                  method_id=method, parent_run_ids=parents, status='planned')
    directory = paths.inside(paths.root(), 'runs') / run_id
    directory.mkdir(exist_ok=False)
    with (directory / 'manifest.json').open('x', encoding='utf-8') as stream:
        json.dump(record, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    return directory
