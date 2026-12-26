"""Lossless observed structural records; no inferred chemistry or training labels."""
from __future__ import annotations
from dataclasses import dataclass

RESIDUE_NAMES = ('UNK', 'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY',
                 'HIS', 'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL')
RESIDUE_TOKENS = {name: i for i, name in enumerate(RESIDUE_NAMES)}
ELEMENT_NAMES = ('UNK', 'H', 'C', 'N', 'O', 'S', 'P', 'F', 'CL', 'BR', 'I', 'SE',
                 'B', 'SI', 'NA', 'MG', 'K', 'CA', 'MN', 'FE', 'CO', 'NI', 'CU', 'ZN')
ELEMENT_TOKENS = {name: i for i, name in enumerate(ELEMENT_NAMES)}

class DataValidationError(ValueError):
    """Invalid, ambiguous, unsafe, or unverified input; never silently skipped."""

@dataclass(frozen=True)
class IndexEntry:
    sample_id: str
    receptor_chain: str
    peptide_chain: str
    nonstandard: bool | None = None

@dataclass(frozen=True)
class ResidueIdentity:
    chain: str
    number: int
    insertion_code: str
    name: str
    record_type: str

@dataclass(frozen=True)
class AtomRecord:
    serial: int
    name: str
    element: str
    element_inferred: bool
    residue: ResidueIdentity
    coordinates: tuple[float, float, float]
    altloc: str
    occupancy: float | None

@dataclass(frozen=True)
class CovalentConnection:
    """Explicit connectivity; order is known only from repeated CONECT targets."""
    first_serial: int
    second_serial: int
    source: str
    order: int | None = None

@dataclass(frozen=True)
class ParsedChain:
    chain_id: str
    atoms: tuple[AtomRecord, ...]
    residues: tuple[ResidueIdentity, ...]
    atom_residue_indices: tuple[int, ...]
    break_after: tuple[ResidueIdentity, ...] = ()

@dataclass(frozen=True)
class ParsedComplex:
    sample_id: str
    source: str
    split: str
    archive_member: str
    receptor: ParsedChain
    peptide: ParsedChain
    nonstandard: bool | None
    model: int
    source_md5: str
    pdb_sha256: str
    # Absence means unknown, NOT a claim that the structure has no bonds/stereochemistry.
    chemistry_binding: None = None
    connections: tuple[CovalentConnection, ...] = ()
