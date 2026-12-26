"""Caller-declared atom/bond records, independent of generation templates.

Explicit hydrogens are atoms with element ``H`` and explicitly recorded bonds;
implicit hydrogen counts are separate per-atom declarations. No values or
connections are inferred, including from an atom's name or element. This is not
a chemical-validity, stereochemical-verification or template-admission check.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Tuple, Union


class Unspecified(Enum):
    """Distinct declarations: the value is unknown, or is not applicable."""

    UNKNOWN = "unknown"
    NOT_APPLICABLE = "not_applicable"


class ReviewStatus(Enum):
    """This standalone record makes no confirmed review declaration."""

    UNCONFIRMED = "unconfirmed"


IntegerDeclaration = Union[int, Unspecified]
TextDeclaration = Union[str, Unspecified]
BooleanDeclaration = Union[bool, Unspecified]


def _text(value, name):
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _text_declaration(value, name):
    if isinstance(value, Unspecified):
        return
    _text(value, name)
    if value.strip().casefold() in {"?", ".", "unknown", "not applicable", "not_applicable", "n/a", "unspecified"}:
        raise ValueError(f"{name} must use an Unspecified member for missing values")


def _integer_declaration(value, name, *, nonnegative=False):
    if isinstance(value, Unspecified):
        return
    if type(value) is not int or (nonnegative and value < 0):
        requirement = "a nonnegative integer" if nonnegative else "an integer"
        raise ValueError(f"{name} must be {requirement} or an Unspecified value")


def _boolean_declaration(value, name):
    if type(value) is not bool and not isinstance(value, Unspecified):
        raise ValueError(f"{name} must be a bool or an Unspecified value")


@dataclass(frozen=True)
class ChemicalAtom:
    """Atom data exactly as declared, without chemical interpretation.

    ``formal_charge`` is an integer or an explicit unspecified state;
    ``implicit_hydrogens`` is a nonnegative integer or such a state. Neither
    defaults to zero. Protonation and stereochemistry are caller-declared
    labels or unspecified states, not labels inferred or verified here.
    """

    name: str
    element: str
    formal_charge: IntegerDeclaration
    implicit_hydrogens: IntegerDeclaration
    protonation: TextDeclaration
    stereochemistry: TextDeclaration
    aromatic: BooleanDeclaration

    def __post_init__(self):
        _text(self.name, "atom name")
        _text(self.element, "element")
        _integer_declaration(self.formal_charge, "formal charge")
        _integer_declaration(self.implicit_hydrogens, "implicit hydrogens", nonnegative=True)
        _text_declaration(self.protonation, "protonation")
        _text_declaration(self.stereochemistry, "atom stereochemistry")
        _boolean_declaration(self.aromatic, "atom aromatic state")


@dataclass(frozen=True)
class ChemicalBond:
    """Caller-declared bond; ``order`` has no default or inferred meaning.

    Text values are literal caller labels, not interpreted chemical values.
    Use an ``Unspecified`` member rather than a string for unknown or not
    applicable. Bond stereochemistry and aromaticity are independent fields.
    """

    first: str
    second: str
    order: TextDeclaration
    stereochemistry: TextDeclaration
    aromatic: BooleanDeclaration

    def __post_init__(self):
        _text(self.first, "first atom name")
        _text(self.second, "second atom name")
        if self.first == self.second:
            raise ValueError("a bond cannot connect an atom to itself")
        _text_declaration(self.order, "bond order")
        _text_declaration(self.stereochemistry, "bond stereochemistry")
        _boolean_declaration(self.aromatic, "bond aromatic state")


@dataclass(frozen=True)
class ChemicalRecord:
    """One structurally checked, caller-declared atom and bond graph.

    Source and version are declarations, not authenticated provenance. An
    unknown or inapplicable version is represented by ``Unspecified``. Atom
    names and undirected bond endpoint pairs must be unique, and every bond
    must refer to listed atoms. These checks do not establish chemical validity,
    completeness, hydrogen count, protonation or absolute stereochemistry.
    Review status is unconfirmed; no review or admission is performed here.
    """

    source_ref: str
    source_version: TextDeclaration
    atoms: Tuple[ChemicalAtom, ...]
    bonds: Tuple[ChemicalBond, ...]
    review_status: ReviewStatus = ReviewStatus.UNCONFIRMED

    def __post_init__(self):
        _text(self.source_ref, "source reference")
        _text_declaration(self.source_version, "source version")
        if type(self.atoms) is not tuple or not self.atoms or any(
                type(atom) is not ChemicalAtom for atom in self.atoms):
            raise ValueError("atoms must be a nonempty tuple of ChemicalAtom")
        if type(self.bonds) is not tuple or any(type(bond) is not ChemicalBond for bond in self.bonds):
            raise ValueError("bonds must be a tuple of ChemicalBond")
        names = {atom.name for atom in self.atoms}
        if len(names) != len(self.atoms):
            raise ValueError("atom names must be unique")
        seen = set()
        for bond in self.bonds:
            endpoints = frozenset((bond.first, bond.second))
            if not endpoints <= names:
                raise ValueError("bond references an unknown atom")
            if endpoints in seen:
                raise ValueError("duplicate bond")
            seen.add(endpoints)
        if self.review_status is not ReviewStatus.UNCONFIRMED:
            raise ValueError("review status must be unconfirmed")
