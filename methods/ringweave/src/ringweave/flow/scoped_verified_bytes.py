"""Two-phase scoped in-memory byte verification and trusted parsing.

The manifest and digest declarations are independently trusted inputs, not
proof of origin, permission, chemistry, split correctness, or no leakage.
Callbacks must be trusted and all inputs must remain unchanged throughout the
call. This is not an access-control sandbox: callbacks may access other data or
have irreversible effects. Limits bound returned bytes and saved byte totals,
not callback allocations, blocking, or parser memory and CPU. Parser
correctness is an explicit trust requirement; a raw-byte hash does not by
itself authenticate the parser's object or semantics, source identity, or test
content. Frozen records and the private _structure attribute prevent accidental
mutation through ordinary APIs only; object.__setattr__ or __dict__ access can
bypass them. This module does not sandbox an untrusted parser or arbitrary values
returned by it. No files, network, training, or test bodies are accessed here.
"""
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
import re

from ..chemistry.expansion import Atom, AtomGraph, Bond
from .split_scoped_loading import fetch_authorized
from .training_data import LabeledStructure, _snapshot


@dataclass(frozen=True)
class ByteDeclaration:
    """Independently supplied expected raw-byte identity for one source."""
    source_id: str
    byte_length: int
    sha256: str


@dataclass(frozen=True)
class VerifiedStructure:
    """Isolated snapshot; frozen is not a defense against object.__setattr__."""
    metadata: object
    sha256: str
    byte_length: int
    _structure: LabeledStructure = field(repr=False)

    @property
    def structure(self):
        """Return a fresh independent copy of the validated snapshot."""
        return deepcopy(self._structure)


def load_verified_bytes(manifest, declarations, *, authorized_splits,
                        max_sources, max_one, max_total, fetch_bytes, parse_bytes):
    """Verify all selected bytes before parsing any; return records in manifest order.

    Both arguments are exact tuples. Every manifest entry, including test, needs
    exactly one ByteDeclaration. The authorization is an exact tuple, list, or
    frozenset containing one or two exact strings from train and val; generators
    and other containers are rejected without iteration. ``max_sources`` limits
    all manifest entries;
    ``max_one`` and ``max_total`` limit selected declared and actual byte sizes.
    Empty bytes are allowed; limits themselves must be positive exact integers.
    ``fetch_bytes(source_id)`` is called once per selected entry, while
    ``parse_bytes(raw_bytes)`` receives that identical saved bytes object.
    The parser returns an exact LabeledStructure. Bond orders must be exact int
    or float (not bool or subclasses), then are checked and saved as exact float.
    It is validated and copied before the next parser call. No partial result is returned on failure;
    earlier callback side effects cannot be rolled back. Empty manifests are
    accepted; the downstream scoped-pairs API separately requires train and val.
    """
    for value, name in ((max_sources, 'max_sources'), (max_one, 'max_one'),
                        (max_total, 'max_total')):
        if type(value) is not int or value <= 0:
            raise ValueError(f'{name} must be a positive exact integer')
    if not callable(fetch_bytes) or not callable(parse_bytes):
        raise ValueError('fetch_bytes and parse_bytes must be callable')
    if (type(authorized_splits) not in (tuple, list, frozenset)
            or not 1 <= len(authorized_splits) <= 2
            or any(type(value) is not str or value not in ('train', 'val')
                   for value in authorized_splits)):
        raise ValueError('authorized_splits must be a bounded train/val collection')
    if type(manifest) is not tuple:
        raise ValueError('manifest must be an exact tuple')
    if len(manifest) > max_sources:
        raise ValueError('manifest exceeds max_sources')
    # This shared metadata preflight runs no externally supplied callback.
    selected = fetch_authorized(manifest, authorized_splits=authorized_splits,
                                fetcher=lambda source_id: None)
    if type(declarations) is not tuple:
        raise ValueError('declarations must be an exact tuple')
    if len(declarations) != len(manifest):
        raise ValueError('declaration count must match the manifest')
    declared = {}
    for item in declarations:
        if (type(item) is not ByteDeclaration or type(item.source_id) is not str
                or not item.source_id.strip() or type(item.byte_length) is not int
                or item.byte_length < 0 or type(item.sha256) is not str
                or re.fullmatch(r'[0-9a-f]{64}', item.sha256) is None):
            raise ValueError('invalid byte declaration')
        if item.source_id in declared:
            raise ValueError('duplicate byte declaration')
        declared[item.source_id] = item
    if set(declared) != {entry.source_id for entry in manifest}:
        raise ValueError('declarations must cover the complete manifest exactly')
    entries = tuple(item.metadata for item in selected)
    if any(declared[entry.source_id].byte_length > max_one for entry in entries):
        raise ValueError('selected declaration exceeds max_one')
    if sum(declared[entry.source_id].byte_length for entry in entries) > max_total:
        raise ValueError('selected declarations exceed max_total')

    captured = []
    for entry in entries:
        expected = declared[entry.source_id]
        raw = fetch_bytes(entry.source_id)
        if type(raw) is not bytes:
            raise ValueError('fetch_bytes must return exact immutable bytes')
        if len(raw) != expected.byte_length or len(raw) > max_one:
            raise ValueError('fetched byte length mismatch or exceeds max_one')
        if sha256(raw).hexdigest() != expected.sha256:
            raise ValueError('fetched byte digest mismatch')
        captured.append((entry, expected, raw))

    result = []
    for entry, expected, raw in captured:
        structure = parse_bytes(raw)
        if (type(structure) is not LabeledStructure
                or type(structure.source_id) is not str
                or type(structure.parent_id) is not str
                or structure.source_id != entry.source_id
                or structure.parent_id != entry.parent_id):
            raise ValueError('parsed structure identity does not match manifest')
        # Reject order subclasses before _snapshot can invoke __float__ or
        # __deepcopy__; neither is a safe basis for retaining a mutable number.
        graph = structure.graph
        if (type(graph) is not AtomGraph or type(graph.atoms) is not tuple
                or type(graph.bonds) is not tuple
                or any(type(bond) is not Bond or type(bond.order) not in (int, float)
                       for bond in graph.bonds)):
            raise ValueError('bond orders must be exact int or float')
        source, parent, graph, target, interface, endpoint, retained = _snapshot(structure)
        # Reconstruct every graph record: _snapshot deepcopies the original,
        # which alone does not guarantee isolation against custom deepcopy.
        if (type(graph) is not AtomGraph or not isinstance(graph.atoms, tuple)
                or not isinstance(graph.bonds, tuple)):
            raise ValueError('invalid copied graph')
        atoms = []
        for i, atom in enumerate(graph.atoms):
            if (type(atom) is not Atom or type(atom.index) is not int or atom.index != i
                    or type(atom.formal_charge) is not int
                    or any(type(v) is not str for v in
                           (atom.unit, atom.name, atom.element, atom.stereochemistry,
                            atom.unit_stereochemistry, atom.unit_template))):
                raise ValueError('invalid copied atom')
            atoms.append(Atom(atom.index, atom.unit, atom.name, atom.element,
                              atom.formal_charge, atom.stereochemistry,
                              atom.unit_stereochemistry, atom.unit_template))
        bonds = []
        for bond in graph.bonds:
            if (type(bond) is not Bond or type(bond.first) is not int
                    or type(bond.second) is not int or type(bond.source) is not str
                    or type(bond.origin_kind) is not str):
                raise ValueError('invalid copied bond')
            order = bond.order
            if type(order) not in (int, float):
                raise ValueError('bond orders must be exact int or float')
            order = float(order)
            if order not in (1.0, 1.5, 2.0, 3.0):
                raise ValueError('invalid copied bond order')
            bonds.append(Bond(bond.first, bond.second, order, bond.source, bond.origin_kind))
        graph = AtomGraph(tuple(atoms), tuple(bonds))
        # _indices accepts int subclasses. Do not retain caller-owned subclasses.
        if any(type(index) is not int for index in interface + retained):
            raise ValueError('indices must be exact integers')
        # Recheck the reconstructed graph's topology and normalized fields.
        snapshot = LabeledStructure(*_snapshot(LabeledStructure(
            source, parent, graph, target, interface, endpoint, retained)))
        result.append(VerifiedStructure(entry, expected.sha256,
                                        expected.byte_length, snapshot))
    return tuple(result)
