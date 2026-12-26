"""Compose explicit local CCD snapshot loading with syntax-level CIF parsing.

This module does not fetch from a URI, infer a path from a source declaration,
cache files, authenticate provenance, validate chemistry, or create templates.
"""

from dataclasses import dataclass
import hashlib

from .ccd_cif import CCDParsedCIF, parse_ccd_cif
from .ccd_inventory import CCDSourceRecord
from .ccd_snapshot import CCDSnapshot, load_ccd_snapshot


@dataclass(frozen=True)
class CCDLoadedCIF:
    """The source declaration, captured snapshot, and parsed representation.

    Direct construction does not validate or verify any field. Only the
    ``load_ccd_cif`` function performs the checks described in its docstring.
    """

    record: CCDSourceRecord
    snapshot: CCDSnapshot
    parsed: CCDParsedCIF


def load_ccd_cif(source: CCDSourceRecord, *, path) -> CCDLoadedCIF:
    """Load *path* and parse the exact captured bytes for ``source.ccd_id``.

    The caller must supply both the source declaration and a local path; its
    URI and snapshot reference are never followed. The loader verifies the
    caller-declared SHA-256, and this function independently checks the
    returned snapshot's source, byte length and digest before parsing. It then
    checks the parsed identifier, block name, bytes and digest against that
    same snapshot and declaration. Loader and parser exceptions propagate.

    Digest agreement is not source authentication or scientific validation.
    Gemmi is an optional parser dependency and is neither installed nor
    substituted by this function. No chemical state is inferred or admitted.
    """

    snapshot = load_ccd_snapshot(source, path=path)
    if not isinstance(snapshot, CCDSnapshot) or snapshot.source is not source:
        raise ValueError("snapshot does not bind the supplied source")
    raw_bytes = snapshot.raw_bytes
    if type(raw_bytes) is not bytes or snapshot.byte_length != len(raw_bytes):
        raise ValueError("snapshot byte length or bytes are inconsistent")
    if hashlib.sha256(raw_bytes).hexdigest() != source.raw_sha256:
        raise ValueError("snapshot bytes do not match the declared SHA-256")

    parsed = parse_ccd_cif(raw_bytes, ccd_id=source.ccd_id)
    if (not isinstance(parsed, CCDParsedCIF)
            or parsed.ccd_id != source.ccd_id
            or parsed.block_name != source.ccd_id):
        raise ValueError("parsed CIF identity does not match the source")
    if parsed.raw_bytes != raw_bytes or parsed.raw_sha256 != source.raw_sha256:
        raise ValueError("parsed CIF bytes or SHA-256 do not match the snapshot")
    # Check the component token as well as the parser's top-level identifier:
    # CCDParsedCIF itself can be constructed without running the parser.
    from gemmi import cif

    component_id = parsed.component.get("_chem_comp.id")
    if (component_id is None or component_id in ("?", ".")
            or cif.as_string(component_id) != source.ccd_id):
        raise ValueError("parsed component id does not match the source")

    return CCDLoadedCIF(record=source, snapshot=snapshot, parsed=parsed)
