"""Resolve one checkout, never a mixture of assets from different roots."""
import json
import os
from pathlib import Path


def root() -> Path:
    configured = os.environ.get('CYCLOPEPTIDE_ROOT')
    base = Path(configured).expanduser() if configured is not None else Path(__file__).resolve().parents[1]
    if not base.is_absolute():
        raise ValueError('CYCLOPEPTIDE_ROOT must be an absolute path')
    base = base.resolve(strict=True)
    if not all((base / name / 'registry.yaml').is_file() for name in ('methods', 'benchmarks')):
        raise FileNotFoundError('Set CYCLOPEPTIDE_ROOT to a Cyclopeptide project with both registries')
    return base


def inside(base: Path, relative: str) -> Path:
    """Reject traversal and links outside the chosen directory."""
    path = Path(relative)
    if path.anchor or '..' in path.parts:
        raise ValueError(f'Expected a project-relative path: {relative}')
    resolved = (base / path).resolve()
    if not resolved.is_relative_to(base):
        raise ValueError(f'Path outside {base.name}: {relative}')
    return resolved


def registry(name: str, key: str) -> dict:
    # Registries use the JSON subset of YAML; no framework or YAML runtime needed.
    record = json.loads(inside(root(), f'{name}/registry.yaml').read_bytes())
    if record.get('schema_version') != 1 or not isinstance(record.get(key), dict):
        raise ValueError(f'Invalid {name} registry')
    return record[key]


def manifests(folder: Path):
    """Only inspect direct children. Never recurse into archived experiments."""
    for child in sorted(folder.iterdir()):
        manifest = child / 'manifest.json'
        if child.is_symlink() or not child.is_dir() or manifest.is_symlink() or not manifest.is_file():
            continue
        record = json.loads(inside(folder, f'{child.name}/manifest.json').read_bytes())
        if isinstance(record, dict):
            yield child.name, record
