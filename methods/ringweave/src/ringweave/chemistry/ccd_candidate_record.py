"""Non-admitting CCD candidate records from an explicitly selected snapshot.

Only ``load_ccd_candidate_record`` connects loading and mapping in one call.
Direct construction of any dataclass here or in the loading stack does not
establish that its contents were parsed, correspond to a source, or are authentic.
The verified digest binds bytes to a caller declaration, not to an authority.

This is a syntax-level representation, not a chemical validation or admission
decision. It does not make a ChemicalRecord, a template, or a success flag for
generation, training, or scoring. Those uses require separate, appropriate
validation and admission; incomplete critical information cannot establish it.
The upstream parser imposes structural and identity requirements even though
optional information may be incomplete; its errors propagate unchanged.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

from .ccd_cif import CIFRow
from .ccd_fields import CIFFieldState, read_cif_field
from .ccd_inventory import CCDSourceRecord
from .ccd_loading import CCDLoadedCIF, load_ccd_cif


class CandidateFieldState(Enum):
    """Distinguish absent fields, bare CIF nulls, and ordinary tokens."""

    MISSING = "missing"
    UNKNOWN = "unknown"
    NOT_APPLICABLE = "not_applicable"
    VALUE = "value"


class AtomTableState(Enum):
    """Category presence, not a conclusion about molecular composition."""

    ATOM_TABLE_MISSING = "atom_table_missing"
    ATOM_TABLE_PRESENT = "atom_table_present"


class BondTableState(Enum):
    """Category presence, not a conclusion about molecular connectivity."""

    BOND_TABLE_MISSING = "bond_table_missing"
    BOND_TABLE_PRESENT = "bond_table_present"


class ComponentAssociationState(Enum):
    """Whether a row explicitly identifies the requested component."""

    ASSOCIATED = "associated"
    UNASSOCIATED = "unassociated"


class AtomReferenceState(Enum):
    """Whether one endpoint references a uniquely identified associated row."""

    RESOLVED = "resolved"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class CandidateField:
    """One declaration with its raw token and, for VALUE, decoded text.

    ``tag`` is the requested CCD tag, ``source_tag`` its spelling in the row.
    Both are None for an unmapped concept, such as implicit hydrogen count.
    Only bare ``?`` and ``.`` are nulls; quoted forms are VALUE. No value is
    chemically interpreted, normalized, corrected, or inferred.
    """

    state: CandidateFieldState
    tag: Optional[str]
    source_tag: Optional[str]
    token: Optional[str]
    text: Optional[str]


@dataclass(frozen=True)
class CandidateAtom:
    """Mapped atom fields and the complete original parsed row."""

    component_id: CandidateField
    component_association: ComponentAssociationState
    atom_id: CandidateField
    element: CandidateField
    formal_charge: CandidateField
    aromatic: CandidateField
    stereochemistry: CandidateField
    implicit_hydrogens: CandidateField
    protonation: CandidateField
    n_methyl: CandidateField
    raw_row: CIFRow


@dataclass(frozen=True)
class CandidateBond:
    """A raw bond row, not a validated graph edge.

    Indices, if present, are zero-based positions in the candidate atom tuple.
    Resolution means only an explicit, unique identity match to an associated
    atom row; it does not establish a chemical bond or graph completeness.
    """

    component_id: CandidateField
    component_association: ComponentAssociationState
    atom_id_1: CandidateField
    atom_id_2: CandidateField
    atom_id_1_reference_state: AtomReferenceState
    atom_id_1_index: Optional[int]
    atom_id_2_reference_state: AtomReferenceState
    atom_id_2_index: Optional[int]
    order: CandidateField
    aromatic: CandidateField
    stereochemistry: CandidateField
    raw_row: CIFRow


@dataclass(frozen=True)
class CCDCandidateRecord:
    """Snapshot and parsed candidate rows, without chemical or use approval.

    ``loaded`` retains the caller's source declaration, the explicit read path,
    the original bytes, and parsed component and category rows. Missing atom
    and bond categories use their respective MISSING states and None, never an
    empty table. Presence alone does not prove chemical completeness.
    All dataclasses are data containers; constructing one directly is not proof
    of identity, origin, parsing, validation, or admission.
    """

    loaded: CCDLoadedCIF
    atom_table_state: AtomTableState
    atoms: Optional[Tuple[CandidateAtom, ...]]
    bond_table_state: BondTableState
    bonds: Optional[Tuple[CandidateBond, ...]]


_FIELD_STATES = {
    CIFFieldState.ABSENT: CandidateFieldState.MISSING,
    CIFFieldState.QUESTION_MARK: CandidateFieldState.UNKNOWN,
    CIFFieldState.PERIOD: CandidateFieldState.NOT_APPLICABLE,
    CIFFieldState.VALUE: CandidateFieldState.VALUE,
}


def _field(row: CIFRow, tag: str) -> CandidateField:
    source_field = read_cif_field(row, tag)
    return CandidateField(
        state=_FIELD_STATES[source_field.state],
        tag=tag,
        source_tag=source_field.source_tag,
        token=source_field.token,
        text=source_field.text,
    )


def _unmapped() -> CandidateField:
    # No tag has been mapped for these concepts. In particular explicit H
    # atoms and the molecular graph do not imply an implicit count or label.
    return CandidateField(CandidateFieldState.MISSING, None, None, None, None)


def _association(field: CandidateField, ccd_id: str) -> ComponentAssociationState:
    if field.state is CandidateFieldState.VALUE and field.text == ccd_id:
        return ComponentAssociationState.ASSOCIATED
    return ComponentAssociationState.UNASSOCIATED


def _atom(row: CIFRow, ccd_id: str) -> CandidateAtom:
    component_id = _field(row, "_chem_comp_atom.comp_id")
    return CandidateAtom(
        component_id=component_id,
        component_association=_association(component_id, ccd_id),
        atom_id=_field(row, "_chem_comp_atom.atom_id"),
        element=_field(row, "_chem_comp_atom.type_symbol"),
        formal_charge=_field(row, "_chem_comp_atom.charge"),
        aromatic=_field(row, "_chem_comp_atom.pdbx_aromatic_flag"),
        stereochemistry=_field(row, "_chem_comp_atom.pdbx_stereo_config"),
        implicit_hydrogens=_unmapped(),
        protonation=_unmapped(),
        n_methyl=_unmapped(),
        raw_row=row,
    )


def _reference(field, association, atom_indices):
    if (association is ComponentAssociationState.ASSOCIATED
            and field.state is CandidateFieldState.VALUE and field.text):
        index = atom_indices.get(field.text)
        if index is not None:
            return AtomReferenceState.RESOLVED, index
    return AtomReferenceState.UNRESOLVED, None


def _bond(row: CIFRow, ccd_id: str, atom_indices) -> CandidateBond:
    component_id = _field(row, "_chem_comp_bond.comp_id")
    association = _association(component_id, ccd_id)
    first = _field(row, "_chem_comp_bond.atom_id_1")
    second = _field(row, "_chem_comp_bond.atom_id_2")
    first_state, first_index = _reference(first, association, atom_indices)
    second_state, second_index = _reference(second, association, atom_indices)
    return CandidateBond(
        component_id=component_id,
        component_association=association,
        atom_id_1=first,
        atom_id_2=second,
        atom_id_1_reference_state=first_state,
        atom_id_1_index=first_index,
        atom_id_2_reference_state=second_state,
        atom_id_2_index=second_index,
        order=_field(row, "_chem_comp_bond.value_order"),
        aromatic=_field(row, "_chem_comp_bond.pdbx_aromatic_flag"),
        stereochemistry=_field(row, "_chem_comp_bond.pdbx_stereo_config"),
        raw_row=row,
    )


def load_ccd_candidate_record(source: CCDSourceRecord, *, path) -> CCDCandidateRecord:
    """Load and map the same parsed rows from caller-supplied source and path.

    This delegates all snapshot and parser checks to ``load_ccd_cif`` and maps
    only its returned rows within this call. Required columns, identity checks,
    parser dependency and other structural constraints remain those of that
    loader; no exception is swallowed. No URI or snapshot reference is followed.
    Missing optional tags and bare nulls remain distinct; no reaction, leaving
    atom, bond order, protonation, implicit H or N-methyl state is inferred.
    """

    loaded = load_ccd_cif(source, path=path)
    parsed_atoms = loaded.parsed.atoms
    if parsed_atoms is None:
        atom_state = AtomTableState.ATOM_TABLE_MISSING
        atoms = None
        atom_indices = {}
    else:
        atom_state = AtomTableState.ATOM_TABLE_PRESENT
        atoms = tuple(_atom(row, loaded.parsed.ccd_id) for row in parsed_atoms)
        # The parser rejects duplicate known IDs across all atom rows.
        atom_indices = {
            atom.atom_id.text: index
            for index, atom in enumerate(atoms)
            if atom.component_association is ComponentAssociationState.ASSOCIATED
            and atom.atom_id.state is CandidateFieldState.VALUE and atom.atom_id.text
        }
    parsed_bonds = loaded.parsed.bonds
    if parsed_bonds is None:
        state = BondTableState.BOND_TABLE_MISSING
        bonds = None
    else:
        state = BondTableState.BOND_TABLE_PRESENT
        bonds = tuple(_bond(row, loaded.parsed.ccd_id, atom_indices) for row in parsed_bonds)
    return CCDCandidateRecord(
        loaded=loaded, atom_table_state=atom_state, atoms=atoms,
        bond_table_state=state, bonds=bonds,
    )
