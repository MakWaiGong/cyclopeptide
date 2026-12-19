"""Optional, bounded RDKit validation of an expanded atom graph.

This checks basic RDKit valence and aromaticity, not peptide-level cyclization,
absolute stereochemistry, conformation, template leaving groups or experimental
binding affinity. AtomGraph does not specify hydrogen counts or forbid implicit
hydrogens: RDKit's default implicit-hydrogen rules are therefore used. Stereo
labels are not translated into RDKit chiral tags or validated.
"""
from dataclasses import dataclass
from importlib import import_module
from numbers import Real
from typing import Any, Optional, Tuple

from .expansion import Atom, AtomGraph, Bond


@dataclass(frozen=True)
class ValidationIssue:
    """A stable category and human-readable diagnostic, optionally indexed."""
    code: str
    message: str
    index: Optional[int] = None


@dataclass(frozen=True)
class RDKitValidationResult:
    """The sanitized molecule is present only on successful validation."""
    errors: Tuple[ValidationIssue, ...]
    warnings: Tuple[ValidationIssue, ...]
    molecule: Any = None

    @property
    def valid(self):
        return not self.errors and self.molecule is not None


def validate_atom_graph(graph: AtomGraph) -> RDKitValidationResult:
    """Validate and convert a graph, preserving atom and input bond indices.

    Invalid data and unavailable RDKit are reported in ``errors`` rather than
    accepted. Sanitization may normalize bond representation (e.g. aromaticity).
    """
    warnings = [ValidationIssue(
        'implicit_hydrogens',
        'RDKit default implicit hydrogens are assumed; explicit hydrogen counts and no-implicit flags are unavailable.'
    )]
    errors = []
    if not isinstance(graph, AtomGraph):
        return RDKitValidationResult((ValidationIssue('graph_type', 'Expected an AtomGraph.'),), tuple(warnings))
    if not isinstance(graph.atoms, tuple) or not isinstance(graph.bonds, tuple):
        return RDKitValidationResult((ValidationIssue('graph_type', 'Atoms and bonds must be tuples.'),), tuple(warnings))
    if not graph.atoms:
        errors.append(ValidationIssue('empty_graph', 'The atom graph is empty.'))
    for position, atom in enumerate(graph.atoms):
        if not isinstance(atom, Atom):
            errors.append(ValidationIssue('atom_type', 'Expected an Atom.', position))
            continue
        if isinstance(atom.index, bool) or not isinstance(atom.index, int) or atom.index != position:
            errors.append(ValidationIssue('atom_index', 'Atom indices must equal their zero-based positions.', position))
        if isinstance(atom.formal_charge, bool) or not isinstance(atom.formal_charge, int):
            errors.append(ValidationIssue('formal_charge', 'Formal charge must be an integer.', position))
        elif not -128 <= atom.formal_charge <= 127:
            errors.append(ValidationIssue('formal_charge', 'Formal charge exceeds RDKit signed-byte range.', position))
        if not isinstance(atom.element, str) or not atom.element:
            errors.append(ValidationIssue('element', 'Element must be a valid element symbol.', position))
        if not isinstance(atom.stereochemistry, str) or not isinstance(atom.unit_stereochemistry, str):
            errors.append(ValidationIssue('stereochemistry', 'Stereochemistry labels must be strings.', position))
        elif atom.stereochemistry or atom.unit_stereochemistry:
            warnings.append(ValidationIssue('unverified_stereochemistry', 'Stereo labels were not translated or validated.', position))
    seen = set()
    for position, bond in enumerate(graph.bonds):
        if not isinstance(bond, Bond):
            errors.append(ValidationIssue('bond_type', 'Expected a Bond.', position))
            continue
        endpoints = (bond.first, bond.second)
        if any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(graph.atoms) for i in endpoints):
            errors.append(ValidationIssue('bond_index', 'Bond endpoints must be valid atom indices.', position))
        elif bond.first == bond.second:
            errors.append(ValidationIssue('bond_index', 'A bond cannot join an atom to itself.', position))
        else:
            edge = frozenset(endpoints)
            if edge in seen:
                errors.append(ValidationIssue('duplicate_bond', 'Bond duplicates an existing edge.', position))
            seen.add(edge)
        if isinstance(bond.order, bool) or not isinstance(bond.order, Real) or bond.order not in (1, 1.5, 2, 3):
            errors.append(ValidationIssue('bond_order', 'Supported bond orders are 1, 1.5, 2 and 3.', position))
    if errors:
        return RDKitValidationResult(tuple(errors), tuple(warnings))

    try:
        chem = import_module('rdkit.Chem')
    except ImportError as exc:
        return RDKitValidationResult((ValidationIssue('rdkit_unavailable', f'RDKit is unavailable: {exc}'),), tuple(warnings))

    table = chem.GetPeriodicTable()
    symbols = {table.GetElementSymbol(i) for i in range(1, 119)}
    for position, atom in enumerate(graph.atoms):
        if atom.element not in symbols:
            errors.append(ValidationIssue('element', f'Invalid element symbol: {atom.element!r}.', position))
    if errors:
        return RDKitValidationResult(tuple(errors), tuple(warnings))

    try:
        editable = chem.RWMol()
        for atom in graph.atoms:
            rd_atom = chem.Atom(atom.element)
            rd_atom.SetFormalCharge(atom.formal_charge)
            if rd_atom.GetFormalCharge() != atom.formal_charge:
                raise ValueError('RDKit did not preserve the formal charge')
            editable.AddAtom(rd_atom)
        orders = {1: chem.BondType.SINGLE, 1.5: chem.BondType.AROMATIC,
                  2: chem.BondType.DOUBLE, 3: chem.BondType.TRIPLE}
        for bond in graph.bonds:
            editable.AddBond(bond.first, bond.second, orders[bond.order])
            if bond.order == 1.5:
                editable.GetAtomWithIdx(bond.first).SetIsAromatic(True)
                editable.GetAtomWithIdx(bond.second).SetIsAromatic(True)
                editable.GetBondBetweenAtoms(bond.first, bond.second).SetIsAromatic(True)
        molecule = editable.GetMol()
        chem.SanitizeMol(molecule)
    except (ValueError, RuntimeError, OverflowError) as exc:
        return RDKitValidationResult((ValidationIssue('sanitize', f'RDKit construction/sanitization failed: {exc}'),), tuple(warnings))
    return RDKitValidationResult((), tuple(warnings), molecule)
