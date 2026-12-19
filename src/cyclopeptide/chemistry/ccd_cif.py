"""Syntax-level, non-admitting CCD CIF reader for caller-supplied bytes.

This module does not fetch data, authenticate its origin, validate chemistry or
stereochemistry, create ChemicalRecord instances, or admit generation templates.
Gemmi's CIF DOM retains raw values including quotes (see
https://gemmi.readthedocs.io/en/latest/cif.html). All fields in each selected
category are preserved as raw tokens; other categories remain in ``raw_bytes``.
"""

from dataclasses import dataclass, field
import hashlib
from typing import Optional, Tuple


@dataclass(frozen=True)
class CIFRow:
    """A row's tag/token pairs, in input order, with original tag spelling.

    ``get`` returns None for an absent tag, not for either CIF null token.
    The tokens ``?`` and ``.`` are distinct from quoted strings such as
    ``'?'`` and ``'.'``. Tag matching is case-insensitive, as in CIF.
    """

    fields: Tuple[Tuple[str, str], ...]

    def get(self, tag: str) -> Optional[str]:
        found = None
        matched = False
        for name, token in self.fields:
            if name.lower() == tag.lower():
                if matched:
                    raise ValueError(f"duplicate CIF tag: {tag!r}")
                found = token
                matched = True
        return found


@dataclass(frozen=True)
class CCDParsedCIF:
    """Uninterpreted CCD categories bound to caller input and its SHA-256.

    ``atoms`` or ``bonds`` is None when that category is absent, not a claim
    that the component has no atoms or bonds. Each row preserves every input field in
    that category, including optional charge, aromaticity and stereo tokens.
    These labels are annotations, not validated chemical or stereo properties.
    The digest binds bytes only; it does not authenticate a CCD source.
    """

    ccd_id: str
    raw_sha256: str
    raw_bytes: bytes = field(repr=False)
    block_name: str
    component: CIFRow
    atoms: Optional[Tuple[CIFRow, ...]]
    bonds: Optional[Tuple[CIFRow, ...]]


def _category(block, prefix):
    """Read one category as either one loop or a collection of pairs.

    Reject split loops and mixtures rather than guessing how rows align. Gemmi
    documents ``Item.pair``, ``Item.loop``, ``Loop.tags`` and ``Loop.values``;
    its values are row-major. No CIF text is split on whitespace here.
    """
    pairs = []
    loops = []
    for item in block:
        if item.frame is not None:
            raise ValueError("save frames are not supported in a CCD data block")
        if item.pair is not None:
            tag, value = item.pair
            if tag.lower().startswith(prefix):
                pairs.append((tag, value))
        elif item.loop is not None:
            loop = item.loop
            tags = tuple(loop.tags)
            selected = [tag.lower().startswith(prefix) for tag in tags]
            if any(selected):
                if not all(selected):
                    raise ValueError(f"{prefix} loop contains other categories")
                loops.append((tags, tuple(loop.values)))
    if len(loops) > 1 or (pairs and loops):
        raise ValueError(f"{prefix} must be a single loop or a set of pairs")
    if pairs:
        names = [tag.lower() for tag, _ in pairs]
        if len(names) != len(set(names)):
            raise ValueError(f"{prefix} contains duplicate tags")
        return (CIFRow(tuple(pairs)),)
    if not loops:
        return None
    tags, values = loops[0]
    if len(tags) != len({tag.lower() for tag in tags}):
        raise ValueError(f"{prefix} contains duplicate tags")
    if not tags or not values or len(values) % len(tags):
        raise ValueError(f"{prefix} loop has no complete rows")
    width = len(tags)
    return tuple(
        CIFRow(tuple(zip(tags, values[start:start + width])))
        for start in range(0, len(values), width)
    )


def _known_identity(cif, row, tag):
    """Decode a nonempty identity without treating a CIF null as a name."""
    token = row.get(tag)
    if token is None or token in ("?", "."):
        return None
    return cif.as_string(token) or None


def parse_ccd_cif(raw_bytes: bytes, *, ccd_id: str) -> CCDParsedCIF:
    """Parse one explicit CCD component, preserving its original CIF tokens.

    ``raw_bytes`` must be the uncompressed CIF bytes and ``ccd_id`` the exact
    decoded component identifier and block name; no normalization is performed.
    Exactly one component row with a matching known _chem_comp.id is required.
    Atom and bond identities and other fields may be absent or unknown; no
    value is filled in. An absent atom or bond category remains None. Absent
    fields can be distinguished using ``row.get(full_tag)``. Empty decoded
    identities are retained as raw tokens but cannot identify a row or endpoint.
    Raises ImportError if the optional Gemmi dependency is unavailable;
    malformed CIF errors from Gemmi propagate. Structural conflicts raise
    ValueError. Presence of element and bond-order tags does not establish that
    their values are known or chemically valid; this is not full dictionary
    validation. Nothing is read from disk or requested from a network.
    """
    if type(raw_bytes) is not bytes:
        raise TypeError("raw_bytes must be bytes")
    if type(ccd_id) is not str or not ccd_id or ccd_id != ccd_id.strip():
        raise ValueError("ccd_id must be a nonempty, unpadded string")
    try:
        from gemmi import cif
    except ImportError as exc:
        raise ImportError("Gemmi is required to parse CCD CIF bytes") from exc

    doc = cif.read_string(raw_bytes)
    if len(doc) != 1:
        raise ValueError("CCD CIF must contain exactly one data block")
    block = doc[0]
    if not block.name or not block.name.strip():
        raise ValueError("CCD CIF must have a named data block")
    if block.name != ccd_id:
        raise ValueError("CIF data block name does not match the requested CCD id")
    components = _category(block, "_chem_comp.")
    if components is None or len(components) != 1:
        raise ValueError("CCD CIF must contain exactly one _chem_comp row")
    component = components[0]
    component_id = _known_identity(cif, component, "_chem_comp.id")
    if component_id is None or component_id != ccd_id:
        raise ValueError("_chem_comp.id does not match the requested CCD id")

    atoms = _category(block, "_chem_comp_atom.")
    atom_ids = set()
    if atoms is not None:
        for row in atoms:
            comp = _known_identity(cif, row, "_chem_comp_atom.comp_id")
            if comp is not None and comp != ccd_id:
                raise ValueError("atom comp_id does not match the requested CCD id")
            atom_id = _known_identity(cif, row, "_chem_comp_atom.atom_id")
            if atom_id is not None:
                if atom_id in atom_ids:
                    raise ValueError(f"duplicate atom_id: {atom_id!r}")
                atom_ids.add(atom_id)

    bonds = _category(block, "_chem_comp_bond.")
    seen_bonds = set()
    if bonds is not None:
        for row in bonds:
            comp = _known_identity(cif, row, "_chem_comp_bond.comp_id")
            if comp is not None and comp != ccd_id:
                raise ValueError("bond comp_id does not match the requested CCD id")
            first = _known_identity(cif, row, "_chem_comp_bond.atom_id_1")
            second = _known_identity(cif, row, "_chem_comp_bond.atom_id_2")
            if first is None or second is None:
                continue
            if first == second:
                raise ValueError("bond endpoints must differ")
            endpoints = frozenset((first, second))
            if endpoints in seen_bonds:
                raise ValueError("duplicate bond endpoints")
            seen_bonds.add(endpoints)

    return CCDParsedCIF(
        ccd_id=ccd_id,
        raw_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        raw_bytes=raw_bytes,
        block_name=block.name,
        component=component,
        atoms=atoms,
        bonds=bonds,
    )
