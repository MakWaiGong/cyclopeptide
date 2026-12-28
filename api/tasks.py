"""Task metadata is not a grant to read the data behind a task."""
from . import paths


def list() -> dict:
    return paths.registry('benchmarks', 'tasks')
