"""Method IDs remain stable even if the containing directory changes."""
from . import paths


def list() -> dict:
    return paths.registry('methods', 'methods')


def directory(method: str):
    entry = list()[method]
    return paths.inside(paths.inside(paths.root(), 'methods'), entry['directory'])
