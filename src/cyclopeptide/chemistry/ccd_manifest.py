"""Read caller-selected CCD acquisition TSV declarations, not CCD files.

These records are not source inventory entries, candidates, or admissions. A
successful acquisition declaration does not establish that a response is a
valid CIF, nor does this module check the declared size, digest, or origin.
"""

import csv
from dataclasses import dataclass
from datetime import datetime
import os
import re
from typing import Optional, Tuple


_COLUMNS = ("code", "url", "utc_time", "http_status", "bytes", "sha256", "failure_reason")
_UTC_TIME = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})T"
    r"([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.[0-9]+)?Z"
)
_DIGEST = re.compile(r"[0-9a-fA-F]{64}")
_UNSIGNED = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CCDManifestRecord:
    """One immutable row; direct construction does not validate a manifest.

    ``utc_time`` is the original UTC text, including all fractional digits.
    ``bytes`` and ``sha256`` are unverified declarations, not observed content.
    Empty optional cells are represented by None; a supplied digest and failure
    reason retain their original text. ``raw_fields`` contains decoded TSV cell
    values in the documented column order, including empty cells; it is not the
    raw file bytes or a way to reconstruct quoting or line endings. Neither
    HTTP status nor a failure reason is converted to an overall outcome.
    """

    code: str
    url: str
    utc_time: str
    http_status: Optional[int]
    bytes: Optional[int]
    sha256: Optional[str]
    failure_reason: Optional[str]
    raw_fields: Tuple[str, ...]


def _parse_row(row, line):
    def error(message):
        raise ValueError(f"manifest line {line}: {message}")

    code = row["code"]
    url = row["url"]
    for name, value in (("code", code), ("url", url)):
        if not value.strip():
            error(f"{name} must be nonempty")
        if value != value.strip() or any(ord(char) < 32 or ord(char) == 127 for char in value):
            error(f"{name} must not have surrounding whitespace or control characters")

    utc_time = row["utc_time"]
    match = _UTC_TIME.fullmatch(utc_time)
    if match is None:
        error("utc_time must be an ISO UTC timestamp ending in Z")
    try:
        # Validate the calendar and clock without parsing away fractional digits.
        datetime(*(int(part) for part in match.groups()))
    except ValueError as exc:
        raise ValueError(f"manifest line {line}: invalid utc_time") from exc

    status_text = row["http_status"]
    if status_text:
        if _UNSIGNED.fullmatch(status_text) is None:
            error("http_status must be an HTTP status number or empty")
        http_status = int(status_text)
        if not 100 <= http_status <= 599:
            error("http_status must be in 100..599")
    else:
        http_status = None

    size_text = row["bytes"]
    if size_text:
        if _UNSIGNED.fullmatch(size_text) is None:
            error("bytes must be a nonnegative integer or empty")
        byte_count = int(size_text)
    else:
        byte_count = None

    digest = row["sha256"] or None
    if digest is not None and _DIGEST.fullmatch(digest) is None:
        error("sha256 must be 64 hexadecimal characters or empty")

    reason = row["failure_reason"] or None
    if reason is not None and not reason.strip():
        error("failure_reason must be nonblank or empty")
    return CCDManifestRecord(
        code=code,
        url=url,
        utc_time=utc_time,
        http_status=http_status,
        bytes=byte_count,
        sha256=digest,
        failure_reason=reason,
        raw_fields=tuple(row[column] for column in _COLUMNS),
    )


def load_ccd_manifest(*, path) -> Tuple[CCDManifestRecord, ...]:
    """Read an explicitly selected UTF-8 TSV into an immutable tuple.

    Headers must contain exactly the seven named fields, in any order. Missing
    or duplicate columns, malformed rows, repeated codes, and an empty file or
    manifest are errors. File errors propagate as OSError; invalid TSV or values
    raise ValueError. Blank HTTP status, size, digest, and failure reason are
    retained as unknown rather than used to infer an overall outcome; apparent
    conflicts are preserved. No raw file, network resource, URI
    mapping, source version, or chemical information is accessed or inferred.
    """

    read_path = os.fspath(path)
    if not isinstance(read_path, str) or not read_path.strip():
        raise ValueError("path must be a nonempty string or string-valued PathLike")

    records = []
    seen = set()
    try:
        with open(read_path, "r", encoding="utf-8", newline="") as manifest_file:
            reader = csv.reader(manifest_file, delimiter="\t", strict=True)
            header = next(reader, None)
            if header is None:
                raise ValueError("manifest is empty")
            if len(header) != len(set(header)):
                raise ValueError("manifest has duplicate column names")
            if len(header) != len(_COLUMNS) or set(header) != set(_COLUMNS):
                raise ValueError("manifest must contain exactly the required columns")
            for fields in reader:
                if len(fields) != len(header):
                    raise ValueError(f"manifest line {reader.line_num}: incorrect column count")
                record = _parse_row(dict(zip(header, fields)), reader.line_num)
                if record.code in seen:
                    raise ValueError(f"manifest line {reader.line_num}: duplicate code {record.code!r}")
                seen.add(record.code)
                records.append(record)
    except (csv.Error, UnicodeError) as exc:
        raise ValueError(f"invalid manifest TSV: {exc}") from exc

    if not records:
        raise ValueError("manifest has no records")
    return tuple(records)
