"""Enumerate top-level public manifest names, not raw files or test labels."""
from . import paths


def list() -> tuple[str, ...]:
    folder = paths.inside(paths.root(), 'data/manifests')
    return tuple(sorted(p.name for p in folder.iterdir()
                        if p.suffix in ('.json', '.tsv') and p.is_file() and not p.is_symlink()))
