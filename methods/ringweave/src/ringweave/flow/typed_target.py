"""Explicit, immutable target-atom input records, independent of flow models.

Every field is supplied by the caller; None means unknown, not false, zero, or
an empty bond set. Atom-order-aligned fields refer to the supplied coordinate
rows, without sorting. No structure reading, chemistry inference, model wiring,
or ligand/contact data are part of this schema. Only declared structural fields
are accepted; there is no free-form label or additional payload field.

The interface source is a caller declaration, not verification of its origin.
The caller must ensure every field is available at inference time and that it
contains no information derived from a true ligand or its contacts. These
records cannot authenticate provenance, detect encoded leakage, or validate
chemical, structural, coordinate-frame, or interface semantics.
"""

from collections.abc import Mapping, Set
from dataclasses import dataclass

from .core import _coordinates, _number


def _ordered(value, name):
    if isinstance(value, (str, bytes, Mapping, Set)):
        raise ValueError(f"{name} must be an ordered iterable")
    try:
        return tuple(value)
    except TypeError:
        raise ValueError(f"{name} must be an ordered iterable") from None


def _text(value, name):
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")
    return value


def _aligned(value, size, name, check, *, nullable_items=False):
    values = _ordered(value, name)
    if len(values) != size:
        raise ValueError(f"{name} must have one entry per atom")
    for item in values:
        if item is None and nullable_items:
            continue
        check(item, name)
    return values


def _boolean(value, name):
    if type(value) is not bool:
        raise ValueError(f"{name} must contain explicit bool values")


def _integer(value, name):
    if type(value) is not int:
        raise ValueError(f"{name} must contain integers or unknown values")


@dataclass(frozen=True, slots=True)
class TargetBond:
    """Caller-declared bond by zero-based atom rows; order may be unknown.

    A non-None order is a finite real number supplied by the caller. This
    representation does not interpret the value or establish chemical validity.
    """

    first: int
    second: int
    order: object

    def __post_init__(self):
        if (type(self.first) is not int or type(self.second) is not int or
                self.first < 0 or self.second < 0 or self.first == self.second):
            raise ValueError("bond endpoints must be distinct nonnegative atom row indices")
        if self.order is not None:
            object.__setattr__(self, "order", _number(self.order, "bond order"))


@dataclass(frozen=True, slots=True)
class TypedTarget:
    """Caller-declared fixed target atoms in their original row order.

    ``coordinate_unit`` and ``coordinate_frame`` are explicit opaque nonblank
    strings; no default or conversion is supplied. ``elements`` and
    ``residue_types`` are nonblank opaque strings for every atom; no fixed
    biochemical vocabulary is assumed. ``interface_mask`` consists exclusively
    of bools and must select at least one atom. ``interface_source`` must be
    exactly ``'user-declared'``: this is a declaration, not evidence of origin.

    Optional fields are still required arguments and may be None. Atom IDs,
    when supplied, must be unique; residue IDs can repeat and are caller-defined
    identity strings. Both must cover every row. Other optional per-atom fields
    may be None as a whole or contain None for individual unknown atoms.
    ``main_side_chain`` entries are opaque caller-supplied strings;
    ``formal_charges`` entries are integers; aromatic and donor/acceptor entries
    are bools. Explicit False and 0 are preserved, distinct from None.

    ``bonds`` is None for unknown connectivity, or an ordered iterable of
    TargetBond records declaring the complete bond set; an empty iterable is an
    explicit declaration of no bonds. Endpoint indices use this target's atom
    order, and duplicate unordered pairs are rejected. Neither completeness of
    that declaration nor the truth of any supplied field can be verified here.
    """

    coordinates: object
    coordinate_unit: str
    coordinate_frame: str
    elements: object
    residue_types: object
    interface_mask: object
    interface_source: str
    atom_ids: object
    residue_ids: object
    main_side_chain: object
    bonds: object
    formal_charges: object
    aromatic: object
    hydrogen_bond_donor: object
    hydrogen_bond_acceptor: object

    def __post_init__(self):
        rows = _ordered(self.coordinates, "coordinates")
        rows = tuple(_ordered(row, "coordinate row") for row in rows)
        rows = _coordinates(rows, "coordinates")
        object.__setattr__(self, "coordinates", rows)
        size = len(rows)
        _text(self.coordinate_unit, "coordinate_unit")
        _text(self.coordinate_frame, "coordinate_frame")
        if self.interface_source != "user-declared" or type(self.interface_source) is not str:
            raise ValueError("interface_source must be 'user-declared'")

        for name in ("elements", "residue_types"):
            object.__setattr__(self, name, _aligned(getattr(self, name), size, name, _text))
        mask = _aligned(self.interface_mask, size, "interface_mask", _boolean)
        if not any(mask):
            raise ValueError("interface_mask must select at least one atom")
        object.__setattr__(self, "interface_mask", mask)

        for name in ("atom_ids", "residue_ids"):
            value = getattr(self, name)
            if value is not None:
                value = _aligned(value, size, name, _text)
                if name == "atom_ids" and len(set(value)) != size:
                    raise ValueError("atom_ids must be unique")
                object.__setattr__(self, name, value)

        for name, check in (("main_side_chain", _text), ("formal_charges", _integer),
                            ("aromatic", _boolean), ("hydrogen_bond_donor", _boolean),
                            ("hydrogen_bond_acceptor", _boolean)):
            value = getattr(self, name)
            if value is not None:
                value = _aligned(value, size, name, check, nullable_items=True)
                object.__setattr__(self, name, value)

        if self.bonds is not None:
            bonds = _ordered(self.bonds, "bonds")
            pairs = set()
            for bond in bonds:
                if type(bond) is not TargetBond:
                    raise ValueError("bonds must contain only TargetBond records")
                if bond.first >= size or bond.second >= size:
                    raise ValueError("bond endpoint is outside the target atom rows")
                pair = (min(bond.first, bond.second), max(bond.first, bond.second))
                if pair in pairs:
                    raise ValueError("bonds must not contain duplicate atom pairs")
                pairs.add(pair)
            object.__setattr__(self, "bonds", bonds)
