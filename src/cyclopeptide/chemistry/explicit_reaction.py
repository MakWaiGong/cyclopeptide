"""Atomic, caller-declared edits to one standalone chemical record.

This module contains no reaction rules. Edits preserve untouched declarations;
all other atom and bond fields are supplied in full by the caller. In
particular no hydrogen, charge, protonation, aromaticity or stereochemistry is
inferred or chemically verified. The result is not a template-admission decision.

An atom name is its identity within this operation: replacements cannot rename
it, and new names cannot match *any* input name, including deleted names. A
different name added after a deletion is a new identity in this operation; this
API does not assert a rename or a chemical atom correspondence between them.
Similarly, a bond replacement must keep its undirected endpoint pair. These
restrictions make each mapping unambiguous, not chemically meaningful.
Name reuse is checked only against the immediate input, not earlier operations.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

from .chemical_record import ChemicalAtom, ChemicalBond, ChemicalRecord, TextDeclaration


@dataclass(frozen=True)
class AtomReplacement:
    """Replace one named atom with a complete, explicitly declared atom."""

    before: ChemicalAtom
    after: ChemicalAtom

    def __post_init__(self):
        if type(self.before) is not ChemicalAtom or type(self.after) is not ChemicalAtom:
            raise ValueError("atom replacement requires two ChemicalAtom values")
        if self.before.name != self.after.name:
            raise ValueError("atom replacement cannot change identity (name)")
        if self.before.element != self.after.element:
            raise ValueError("atom replacement cannot change the element of a retained atom")
        if self.before == self.after:
            raise ValueError("atom replacement must change the declaration")


def _bond_key(bond):
    return frozenset((bond.first, bond.second))


@dataclass(frozen=True)
class BondReplacement:
    """Replace a bond's complete declaration without changing its endpoints."""

    before: ChemicalBond
    after: ChemicalBond

    def __post_init__(self):
        if type(self.before) is not ChemicalBond or type(self.after) is not ChemicalBond:
            raise ValueError("bond replacement requires two ChemicalBond values")
        if _bond_key(self.before) != _bond_key(self.after):
            raise ValueError("bond replacement cannot change its endpoint pair")
        if self.before == self.after:
            raise ValueError("bond replacement must change the declaration")


def _tuple_of(value, item_type, label):
    if type(value) is not tuple or any(type(item) is not item_type for item in value):
        raise ValueError(f"{label} must be a tuple of {item_type.__name__}")


@dataclass(frozen=True)
class ExplicitEdits:
    """One simultaneous edit batch; all six tuples must be supplied explicitly.

    Deletions and replacements contain complete expected old declarations,
    not just names. They must exactly match the original record, including bond
    endpoint order and every field. Additions are complete new declarations.
    No operation in the batch may refer to an intermediate state.
    """

    delete_atoms: Tuple[ChemicalAtom, ...]
    replace_atoms: Tuple[AtomReplacement, ...]
    add_atoms: Tuple[ChemicalAtom, ...]
    delete_bonds: Tuple[ChemicalBond, ...]
    replace_bonds: Tuple[BondReplacement, ...]
    add_bonds: Tuple[ChemicalBond, ...]

    def __post_init__(self):
        for name, item_type in (
            ("delete_atoms", ChemicalAtom), ("replace_atoms", AtomReplacement),
            ("add_atoms", ChemicalAtom), ("delete_bonds", ChemicalBond),
            ("replace_bonds", BondReplacement), ("add_bonds", ChemicalBond),
        ):
            _tuple_of(getattr(self, name), item_type, name)


@dataclass(frozen=True)
class AtomMapping:
    """Exact before/after declarations; None marks deletion or addition."""

    before: Optional[ChemicalAtom]
    after: Optional[ChemicalAtom]


@dataclass(frozen=True)
class BondMapping:
    """Exact before/after declarations, including order and endpoint ordering."""

    before: Optional[ChemicalBond]
    after: Optional[ChemicalBond]


@dataclass(frozen=True)
class ExplicitReactionResult:
    """Input, edits and graph plus complete declaration-level mappings.

    ``reaction_basis`` and the graph's source fields are caller declarations,
    not evidence authenticated, looked up, or verified by this module. Retaining
    the whole input prevents replacement from erasing its prior source or values.
    Directly constructing this container does not prove that edits were applied.
    """

    original: ChemicalRecord
    edits: ExplicitEdits
    reaction_basis: str
    graph: ChemicalRecord
    atom_mapping: Tuple[AtomMapping, ...]
    bond_mapping: Tuple[BondMapping, ...]


def _unique(items, key, label):
    result = {}
    for item in items:
        identity = key(item)
        if identity in result:
            raise ValueError(f"duplicate {label}")
        result[identity] = item
    return result


def apply_explicit_edits(
    record: ChemicalRecord,
    edits: ExplicitEdits,
    *,
    source_ref: str,
    source_version: TextDeclaration,
    reaction_basis: str,
) -> ExplicitReactionResult:
    """Apply a fully specified batch or raise without returning a partial result.

    References and expected old values are resolved against ``record``. New
    bonds reference the final atom names. Existing atoms/bonds keep their input
    order and replacements occupy their old positions; additions follow in
    caller-supplied order. Input and returned records and edit descriptions are
    immutable. The source fields name the caller-declared *result* source;
    neither those fields nor ``reaction_basis`` establish actual provenance.

    The operation checks structural consistency only. In particular it does not
    validate valence, CIP, graph completeness, or reaction plausibility, and it
    does not consume CCD records or authorize any use as a template.
    Connectivity changes never automatically revise retained atom or bond fields;
    the caller must explicitly replace any declarations that should change.
    """
    if type(record) is not ChemicalRecord or type(edits) is not ExplicitEdits:
        raise ValueError("record and edits must be ChemicalRecord and ExplicitEdits")
    if type(reaction_basis) is not str or not reaction_basis.strip():
        raise ValueError("reaction basis must be a nonempty caller declaration")
    if not any((edits.delete_atoms, edits.replace_atoms, edits.add_atoms,
                edits.delete_bonds, edits.replace_bonds, edits.add_bonds)):
        raise ValueError("edit batch must not be empty")

    atoms = {atom.name: atom for atom in record.atoms}
    bonds = {_bond_key(bond): bond for bond in record.bonds}
    delete_atoms = _unique(edits.delete_atoms, lambda atom: atom.name, "atom deletion")
    replace_atoms = _unique(edits.replace_atoms, lambda edit: edit.before.name, "atom replacement")
    add_atoms = _unique(edits.add_atoms, lambda atom: atom.name, "atom addition")
    delete_bonds = _unique(edits.delete_bonds, _bond_key, "bond deletion")
    replace_bonds = _unique(edits.replace_bonds, lambda edit: _bond_key(edit.before), "bond replacement")
    add_bonds = _unique(edits.add_bonds, _bond_key, "bond addition")

    if delete_atoms.keys() & replace_atoms.keys():
        raise ValueError("an atom cannot be both deleted and replaced")
    if add_atoms.keys() & atoms.keys():
        raise ValueError("new atom names must not occur in the original record")
    if delete_bonds.keys() & replace_bonds.keys():
        raise ValueError("a bond cannot be both deleted and replaced")
    if add_bonds.keys() & bonds.keys():
        raise ValueError("an original bond cannot be deleted and re-added; replace it")

    for name, expected in delete_atoms.items():
        if atoms.get(name) != expected:
            raise ValueError(f"unknown or mismatched atom deletion: {name!r}")
    for name, edit in replace_atoms.items():
        if atoms.get(name) != edit.before:
            raise ValueError(f"unknown or mismatched atom replacement: {name!r}")
    for key, expected in delete_bonds.items():
        if bonds.get(key) != expected:
            raise ValueError("unknown or mismatched bond deletion")
    for key, edit in replace_bonds.items():
        if bonds.get(key) != edit.before:
            raise ValueError("unknown or mismatched bond replacement")

    deleted_names = set(delete_atoms)
    for key in bonds:
        if key & deleted_names and key not in delete_bonds:
            raise ValueError("every bond incident to a deleted atom must be explicitly deleted")
    final_names = (set(atoms) - deleted_names) | set(add_atoms)
    if not final_names:
        raise ValueError("result must contain at least one atom")
    for key in add_bonds:
        if not key <= final_names:
            raise ValueError("new bond references an unknown or deleted atom")

    atom_mapping = tuple(
        AtomMapping(atom, None if atom.name in delete_atoms else
                    replace_atoms[atom.name].after if atom.name in replace_atoms else atom)
        for atom in record.atoms
    ) + tuple(AtomMapping(None, atom) for atom in edits.add_atoms)
    bond_mapping = tuple(
        BondMapping(bond, None if _bond_key(bond) in delete_bonds else
                    replace_bonds[_bond_key(bond)].after if _bond_key(bond) in replace_bonds else bond)
        for bond in record.bonds
    ) + tuple(BondMapping(None, bond) for bond in edits.add_bonds)

    graph = ChemicalRecord(
        source_ref=source_ref, source_version=source_version,
        atoms=tuple(mapping.after for mapping in atom_mapping if mapping.after is not None),
        bonds=tuple(mapping.after for mapping in bond_mapping if mapping.after is not None),
        review_status=record.review_status,
    )
    return ExplicitReactionResult(record, edits, reaction_basis, graph, atom_mapping, bond_mapping)
