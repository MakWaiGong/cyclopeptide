"""Bounded, non-admitting diagnostics for a caller-selected CCD snapshot.

The only entry point that establishes the described read-and-diagnose sequence is
``diagnose_ccd_candidate``. Directly constructed results or candidate rows are
untrusted containers. A SHA-256 match binds the bytes to the caller's declaration,
not to an authenticated source. The source path may later change. The loader
reads the entire file without a size limit; the caller must supply a bounded local
file. No network request, correction, inference, or cross-candidate cache is used.

The caller supplies the diagnostic field scope and acceptable syntactic states,
not a scientifically reviewed completeness policy. Even no reported issues is
not proof of a complete graph, chemistry, reactions, stereochemistry, or fitness
for any use. No formal generation, training, or scoring is admitted here; an
independent use-specific review and admission process is required. No reviewed
policy or template is supplied by this module.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

from .ccd_candidate_record import (
    AtomReferenceState,
    AtomTableState,
    BondTableState,
    CandidateFieldState,
    ComponentAssociationState,
    load_ccd_candidate_record,
)
from .ccd_fields import CIFFieldState, read_cif_field
from .ccd_inventory import CCDSourceRecord


class DiagnosticIssueKind(Enum):
    ATOM_TABLE_MISSING = "atom_table_missing"
    BOND_TABLE_MISSING = "bond_table_missing"
    UNASSOCIATED_ROW = "unassociated_row"
    UNIDENTIFIABLE_ATOM = "unidentifiable_atom"
    UNRESOLVED_ENDPOINT = "unresolved_endpoint"
    EMPTY_VALUE = "empty_value"
    FIELD_STATE_NOT_SELECTED = "field_state_not_selected"


class FormalUseStatus(Enum):
    """This module has no mechanism to grant formal use."""

    NOT_ADMITTED = "not_admitted"


@dataclass(frozen=True)
class DiagnosticIssue:
    """One observation, using a zero-based category row index when available.

    ``field`` is a mapped CandidateAtom/CandidateBond attribute name where
    applicable; ``tag`` and ``source_tag`` retain requested and original CIF tag
    spelling. For an unmapped field both tags can be None. For an empty raw CIF
    field, ``field`` is None and ``tag`` identifies the actual source column.
    Category-level issues have no row or field. Tokens and states are not
    interpreted as chemical facts.
    """

    kind: DiagnosticIssueKind
    category: str
    row_index: Optional[int]
    field: Optional[str]
    tag: Optional[str]
    source_tag: Optional[str]
    token: Optional[str]
    state: Optional[CandidateFieldState]
    detail: str


# Specifications are tuples of (exact attribute name, tuple of accepted states).
# The list is deliberately limited to mapped CandidateField attributes, not
# arbitrary attributes, and is not a suggested scientific requirement list.
_ATOM_FIELDS = frozenset((
    "component_id", "atom_id", "element", "formal_charge", "aromatic",
    "stereochemistry", "implicit_hydrogens", "protonation", "n_methyl",
))
_BOND_FIELDS = frozenset((
    "component_id", "atom_id_1", "atom_id_2", "order", "aromatic",
    "stereochemistry",
))


@dataclass(frozen=True)
class CCDCandidateDiagnostics:
    """Observations and their explicitly selected scope, never an admission.

    A caller may directly construct this container: only a fresh return from
    ``diagnose_ccd_candidate`` records the described loading and checks. Even
    that return cannot be used as an authorization, including when issues is
    empty; unchecked fields and chemical validity are not established.
    """

    source: CCDSourceRecord
    read_path: str
    raw_sha256: str
    atom_fields: Tuple[Tuple[str, Tuple[CandidateFieldState, ...]], ...]
    bond_fields: Tuple[Tuple[str, Tuple[CandidateFieldState, ...]], ...]
    issues: Tuple[DiagnosticIssue, ...]

    @property
    def formal_use_status(self) -> FormalUseStatus:
        """Always NOT_ADMITTED, independent of observations or scope."""
        return FormalUseStatus.NOT_ADMITTED


def _validate_scope(scope, names, category):
    if type(scope) is not tuple:
        raise TypeError(f"{category} field scope must be a tuple")
    if not scope:
        raise ValueError(f"{category} field scope must not be empty")
    seen = set()
    for item in scope:
        if type(item) is not tuple or len(item) != 2:
            raise TypeError(f"{category} field specification must be a pair tuple")
        name, states = item
        if type(name) is not str:
            raise TypeError(f"{category} field name must be a string")
        if name not in names:
            raise ValueError(f"unknown {category} field: {name!r}")
        if name in seen:
            raise ValueError(f"duplicate {category} field: {name!r}")
        seen.add(name)
        if type(states) is not tuple:
            raise TypeError(f"{category}.{name} accepted states must be a tuple")
        if not states:
            raise ValueError(f"{category}.{name} accepted states must not be empty")
        selected = set()
        for state in states:
            if type(state) is not CandidateFieldState:
                raise TypeError(f"{category}.{name} state must be CandidateFieldState")
            if state not in (CandidateFieldState.VALUE, CandidateFieldState.NOT_APPLICABLE):
                raise ValueError(f"{category}.{name} cannot accept missing or unknown")
            if state in selected:
                raise ValueError(f"duplicate state for {category}.{name}")
            selected.add(state)


def _mapped_issue(kind, category, index, name, value, detail):
    return DiagnosticIssue(kind, category, index, name, value.tag,
                           value.source_tag, value.token, value.state, detail)


def _empty_values(issues, category, index, row):
    # Include every present column, not only mapped or caller-selected fields.
    for tag, _ in row.fields:
        field = read_cif_field(row, tag)
        if field.state is CIFFieldState.VALUE and field.text == "":
            issues.append(DiagnosticIssue(
                DiagnosticIssueKind.EMPTY_VALUE, category, index, None,
                field.tag, field.source_tag, field.token, CandidateFieldState.VALUE,
                "Decoded CIF VALUE is empty; no value is inferred.",
            ))


def _check_rows(issues, category, rows, scope):
    for index, row in enumerate(rows):
        _empty_values(issues, category, index, row.raw_row)
        if row.component_association is ComponentAssociationState.UNASSOCIATED:
            issues.append(_mapped_issue(
                DiagnosticIssueKind.UNASSOCIATED_ROW, category, index,
                "component_id", row.component_id,
                "Row does not explicitly identify the requested component.",
            ))
        if category == "atom" and (
            row.atom_id.state is not CandidateFieldState.VALUE or not row.atom_id.text
        ):
            issues.append(_mapped_issue(
                DiagnosticIssueKind.UNIDENTIFIABLE_ATOM, category, index,
                "atom_id", row.atom_id,
                "Atom row does not declare a nonempty identity.",
            ))
        for name, accepted in scope:
            value = getattr(row, name)
            if value.state not in accepted:
                issues.append(_mapped_issue(
                    DiagnosticIssueKind.FIELD_STATE_NOT_SELECTED, category, index,
                    name, value, "Field state is outside the caller-selected scope.",
                ))
        if category == "bond":
            for name, reference in (
                ("atom_id_1", row.atom_id_1_reference_state),
                ("atom_id_2", row.atom_id_2_reference_state),
            ):
                if reference is AtomReferenceState.UNRESOLVED:
                    issues.append(_mapped_issue(
                        DiagnosticIssueKind.UNRESOLVED_ENDPOINT, category, index,
                        name, getattr(row, name),
                        "Endpoint does not resolve to a unique associated atom row.",
                    ))


def diagnose_ccd_candidate(source: CCDSourceRecord, *, path, atom_fields, bond_fields):
    """Reread and diagnose a source and explicit path in this same call.

    ``atom_fields`` and ``bond_fields`` must each be nonempty exact tuples of
    pairs: (exact mapped attribute name, nonempty tuple of accepted
    ``CandidateFieldState`` members). Names and states may not repeat. Only
    VALUE and explicitly selected NOT_APPLICABLE are permitted; MISSING and
    UNKNOWN can never be accepted. Empty decoded VALUEs are issues regardless
    of selected states. NOT_APPLICABLE is not presumed appropriate for any field.

    Mandatory diagnostics cover missing atom/bond categories, unassociated
    rows, unidentifiable atoms, each unresolved bond endpoint, and empty decoded values across every
    present component, atom, and bond column. Additional checks cover only the
    caller-selected mapped fields. Issue row indices are zero-based within the
    category. The list is not a prediction of which fields a downstream use
    needs and does not characterize unchecked fields or chemical conflicts.
    Loader, parser, and decoding exceptions propagate unchanged; the loader may
    reject structural conflicts before a diagnostic report can be returned.
    """
    _validate_scope(atom_fields, _ATOM_FIELDS, "atom")
    _validate_scope(bond_fields, _BOND_FIELDS, "bond")
    candidate = load_ccd_candidate_record(source, path=path)
    issues = []
    _empty_values(issues, "component", 0, candidate.loaded.parsed.component)
    if candidate.atom_table_state is AtomTableState.ATOM_TABLE_MISSING:
        issues.append(DiagnosticIssue(
            DiagnosticIssueKind.ATOM_TABLE_MISSING, "atom", None, None,
            None, None, None, None, "Atom category is absent.",
        ))
    else:
        _check_rows(issues, "atom", candidate.atoms, atom_fields)
    if candidate.bond_table_state is BondTableState.BOND_TABLE_MISSING:
        issues.append(DiagnosticIssue(
            DiagnosticIssueKind.BOND_TABLE_MISSING, "bond", None, None,
            None, None, None, None, "Bond category is absent.",
        ))
    else:
        _check_rows(issues, "bond", candidate.bonds, bond_fields)
    return CCDCandidateDiagnostics(
        source=source,
        read_path=candidate.loaded.snapshot.read_path,
        raw_sha256=candidate.loaded.parsed.raw_sha256,
        atom_fields=atom_fields,
        bond_fields=bond_fields,
        issues=tuple(issues),
    )
