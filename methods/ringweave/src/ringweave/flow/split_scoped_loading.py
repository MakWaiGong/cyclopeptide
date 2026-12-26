"""Explicit metadata-first selection before invoking a trusted fetch callback.

The caller supplies a frozen manifest as a tuple of ManifestEntry values and
explicitly authorizes train, val, or both. The complete manifest is validated
before any fetch: source IDs are unique, each parent belongs to one declared
split, and all split labels are train, val, or test. Only authorized train/val
source IDs are passed to the callback; test entries are metadata only. Results
follow manifest order, and an empty manifest or selection yields an empty tuple.

The manifest is a caller declaration, not authentication of provenance, split
assignment, grouping, or data semantics. The fetcher is trusted: this module
cannot prevent it from independently accessing arbitrary content, nor certify
absence of leakage. Fetch results are opaque, may be mutable, and are neither
inspected nor copied. A fetch exception propagates; earlier callback effects
cannot be rolled back. This interface performs no file or network access itself,
does not construct training records, and is not connected to the trainer.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ManifestEntry:
    """Caller-declared source and parent identities and their split label."""

    source_id: str
    parent_id: str
    split: str


@dataclass(frozen=True)
class ScopedFetchResult:
    """Declared metadata and the corresponding opaque, potentially mutable value."""

    metadata: ManifestEntry
    value: object


def fetch_authorized(manifest, *, authorized_splits, fetcher):
    """Validate a frozen manifest, then fetch only explicitly authorized sources.

    ``manifest`` must be a tuple of ManifestEntry objects with nonblank string
    IDs and one of the exact labels ``train``, ``val``, or ``test``. The
    nonempty ``authorized_splits`` collection must contain only ``train`` and/or
    ``val``; strings themselves are not collections for this purpose. The
    callable ``fetcher`` receives a source ID and may return any object. Only
    manifest fields are read; no attributes of returned objects are accessed.
    """
    if type(manifest) is not tuple:
        raise ValueError("manifest must be a tuple of ManifestEntry values")
    if isinstance(authorized_splits, (str, bytes)):
        raise ValueError("authorized_splits must be a nonempty collection of train and/or val")
    try:
        authorized_values = tuple(authorized_splits)
    except TypeError:
        raise ValueError("authorized_splits must be a nonempty collection of train and/or val") from None
    if (not authorized_values or
            any(type(value) is not str or value not in ("train", "val")
                for value in authorized_values)):
        raise ValueError("authorized_splits must be a nonempty collection of train and/or val")
    authorized = frozenset(authorized_values)
    if not callable(fetcher):
        raise ValueError("fetcher must be callable")

    sources, parents, validated = set(), {}, []
    for entry in manifest:
        if type(entry) is not ManifestEntry:
            raise ValueError("manifest entries must be ManifestEntry values")
        source, parent, split = entry.source_id, entry.parent_id, entry.split
        if any(type(value) is not str or not value.strip() for value in (source, parent)):
            raise ValueError("source_id and parent_id must be nonempty strings")
        if type(split) is not str or split not in ("train", "val", "test"):
            raise ValueError("split must be train, val, or test")
        if source in sources:
            raise ValueError("source IDs must be unique")
        if parent in parents and parents[parent] != split:
            raise ValueError("parent identity overlaps splits")
        sources.add(source)
        parents[parent] = split
        validated.append(ManifestEntry(source, parent, split))

    return tuple(ScopedFetchResult(entry, fetcher(entry.source_id))
                 for entry in validated if entry.split in authorized)
