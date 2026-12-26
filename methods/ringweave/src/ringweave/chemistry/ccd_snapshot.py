"""Read caller-selected CCD snapshot bytes and check a declared digest.

Digest agreement verifies only the bytes read against the caller's declaration;
it does not authenticate their source, establish a version, or interpret CIF.
The source record's references are never used as local paths.
"""

from dataclasses import dataclass, field
import hashlib
import os

from .ccd_inventory import CCDSourceRecord


@dataclass(frozen=True)
class CCDSnapshot:
    """Immutable result of a successful load, retaining the explicit path.

    Constructing this record directly does not perform verification. The
    loader retains the bytes in memory; the path may be relative and may later
    refer to a different file. No source or version claim is verified.
    """

    source: CCDSourceRecord
    read_path: str
    byte_length: int
    raw_bytes: bytes = field(repr=False)


def load_ccd_snapshot(source: CCDSourceRecord, *, path) -> CCDSnapshot:
    """Read *path* verbatim and require agreement with ``source.raw_sha256``.

    The required path is a caller-supplied string or string-valued PathLike,
    independent of ``source.raw_snapshot_ref``. File errors propagate as
    OSError; a digest mismatch raises ValueError. No decoding, decompression,
    CIF parsing or scientific inference is performed. Reading consumes the
    supplied stream until EOF with no size limit; the caller must ensure it is
    a bounded ordinary file. Reads can update filesystem access metadata, and
    failures do not return the captured bytes.
    """

    if not isinstance(source, CCDSourceRecord):
        raise ValueError("source must be a CCDSourceRecord")
    read_path = os.fspath(path)
    if not isinstance(read_path, str) or not read_path:
        raise ValueError("path must be a nonempty string or string-valued PathLike")

    with open(read_path, "rb") as snapshot_file:
        raw_bytes = snapshot_file.read()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    if digest != source.raw_sha256:
        raise ValueError(
            f"snapshot SHA-256 mismatch: expected {source.raw_sha256}, got {digest}"
        )
    return CCDSnapshot(
        source=source,
        read_path=read_path,
        byte_length=len(raw_bytes),
        raw_bytes=raw_bytes,
    )
