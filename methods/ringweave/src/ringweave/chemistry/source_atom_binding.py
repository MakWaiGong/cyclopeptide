"""Bind explicitly selected source atom identities to graph rows in memory.

This is not a structure parser, source authenticator, or chemistry validator.
It does not infer mappings, assembly selection, alternate locations, units,
coordinate frames, stereochemistry, or provenance. The caller must supply a
single already-selected set from one declared structure snapshot and a correct,
explicit one-to-one mapping. No claim is made about atoms outside that set or
an unexpanded assembly. All labels are exact and are never normalized. None means a field is known absent,
not unknown; unknown or ambiguous identities must be resolved outside this API.
Input containers and records must not be mutated concurrently during snapshot.
A bounded graph snapshot is checked by the private training_data._graph helper;
its graph-structure constraints are not chemical validation. The resulting
frozen records protect normal API use, not malicious __dict__ mutation or
object.__setattr__ bypasses.
"""
from dataclasses import dataclass
from math import isfinite

from .coordinates import AtomCoordinate, bind_atom_coordinates
from .expansion import Atom, AtomGraph, Bond

MAX_ATOMS = 10000
MAX_BONDS = 100000
MAX_LABEL_LENGTH = 256


def _label(value, name, *, absent=False):
    if absent and value is None:
        return None
    if (type(value) is not str or not value.strip() or
            len(value) > MAX_LABEL_LENGTH):
        raise ValueError(f"{name} must be a nonblank bounded string" +
                         (" or None for known absent" if absent else ""))
    return value


def _sequence(value, name, maximum, *, nonempty=True):
    if type(value) not in (list, tuple):
        raise ValueError(f"{name} must be a list or tuple")
    if (nonempty and not value) or len(value) > maximum:
        raise ValueError(f"{name} has invalid size")
    return tuple(value)


def _point(value):
    values = _sequence(value, "coordinate", 3)
    if len(values) != 3 or any(type(x) not in (int, float) for x in values):
        raise ValueError("coordinate must contain exactly three finite real numbers")
    try:
        point = tuple(float(x) for x in values)
    except (ValueError, OverflowError):
        raise ValueError("coordinate must contain exactly three finite real numbers") from None
    if not all(isfinite(x) for x in point):
        raise ValueError("coordinate must contain exactly three finite real numbers")
    return point


@dataclass(frozen=True, slots=True)
class SourceAtomKey:
    """Exact source identity; all eight fields must be explicitly supplied.

    None denotes *known absence* in model, assembly_instance, chain, residue,
    insertion, or altloc. component and atom require names. Unknown fields must
    not be encoded as None. Names are opaque bounded strings and are not parsed.
    """
    model: str | None
    assembly_instance: str | None
    chain: str | None
    residue: str | None
    insertion: str | None
    component: str
    atom: str
    altloc: str | None

    def __post_init__(self):
        for name in ("model", "assembly_instance", "chain", "residue", "insertion", "altloc"):
            _label(getattr(self, name), name, absent=True)
        _label(self.component, "component")
        _label(self.atom, "atom")


@dataclass(frozen=True, slots=True)
class SourceAtom:
    """A source declaration with coordinates normalized on construction.

    Each coordinate component is converted to a Python float, which may round
    or lose integer precision. The stored tuple is not a lossless snapshot of
    the original numeric values; later binding uses these converted values.
    """
    key: SourceAtomKey
    element: str
    coordinate: object

    def __post_init__(self):
        if type(self.key) is not SourceAtomKey:
            raise ValueError("key must be a SourceAtomKey")
        _label(self.element, "element")
        object.__setattr__(self, "coordinate", _point(self.coordinate))


@dataclass(frozen=True, slots=True)
class GraphRowSource:
    row: int
    key: SourceAtomKey

    def __post_init__(self):
        if type(self.row) is not int or self.row < 0:
            raise ValueError("row must be a nonnegative integer")
        if type(self.key) is not SourceAtomKey:
            raise ValueError("key must be a SourceAtomKey")


@dataclass(frozen=True, slots=True)
class SourceAtomBinding:
    """Bound coordinates and the source key for each graph row."""
    bound: object
    row_keys: tuple[SourceAtomKey, ...]


def _snapshot_graph(graph):
    if type(graph) is not AtomGraph:
        raise ValueError("graph must be an exact AtomGraph")
    atoms = _sequence(graph.atoms, "graph atoms", MAX_ATOMS)
    bonds = _sequence(graph.bonds, "graph bonds", MAX_BONDS, nonempty=False)
    copied_atoms = []
    for i, atom in enumerate(atoms):
        if type(atom) is not Atom or type(atom.index) is not int or atom.index != i:
            raise ValueError("graph atoms must have consecutive integer indices")
        for name in ("unit", "name", "element", "stereochemistry", "unit_stereochemistry", "unit_template"):
            value = getattr(atom, name)
            if type(value) is not str or len(value) > MAX_LABEL_LENGTH:
                raise ValueError("graph atom fields must be bounded strings")
        _label(atom.element, "graph element")
        if type(atom.formal_charge) is not int:
            raise ValueError("graph atom formal charge must be an integer")
        copied_atoms.append(Atom(atom.index, atom.unit, atom.name, atom.element,
                                 atom.formal_charge, atom.stereochemistry,
                                 atom.unit_stereochemistry, atom.unit_template))
    copied_bonds = []
    for bond in bonds:
        if (type(bond) is not Bond or type(bond.first) is not int or
                type(bond.second) is not int or type(bond.order) not in (int, float) or
                type(bond.source) is not str or type(bond.origin_kind) is not str or
                len(bond.source) > MAX_LABEL_LENGTH or len(bond.origin_kind) > MAX_LABEL_LENGTH):
            raise ValueError("graph bond fields must be bounded structural values")
        # Keep the original exact built-in numeric value; validation must not
        # operate on an already rounded replacement of the input.
        copied_bonds.append(Bond(bond.first, bond.second, bond.order,
                                 bond.source, bond.origin_kind))
    snapshot = AtomGraph(tuple(copied_atoms), tuple(copied_bonds))
    # Reuse the current training structural contract on this isolated snapshot,
    # and use its returned copy for every subsequent match and binding.
    from ..flow.training_data import _graph
    return _graph(snapshot, len(snapshot.atoms))


def bind_source_atoms(graph, source_atoms, row_mapping):
    """Return a graph-order binding from an explicit complete bijection.

    Inputs are bounded list/tuple containers. Snapshot before matching; the
    result owns a graph snapshot and immutable coordinates and source-key order.
    All supplied source atoms must be selected exactly once and every graph row
    mapped exactly once. Graph and source element strings must match exactly.
    No mapping is inferred, even when names happen to agree. This verifies only
    consistency of declarations, not their source or scientific correctness.
    """
    graph = _snapshot_graph(graph)
    source_atoms = _sequence(source_atoms, "source atoms", MAX_ATOMS)
    row_mapping = _sequence(row_mapping, "row mapping", MAX_ATOMS)
    # Reconstruct records to capture mutable coordinate storage before comparing.
    sources = []
    for item in source_atoms:
        if type(item) is not SourceAtom:
            raise ValueError("source atoms must contain SourceAtom records")
        sources.append(SourceAtom(item.key, item.element, item.coordinate))
    mapping = []
    for item in row_mapping:
        if type(item) is not GraphRowSource:
            raise ValueError("row mapping must contain GraphRowSource records")
        mapping.append(GraphRowSource(item.row, item.key))
    by_key = {}
    for item in sources:
        if item.key in by_key:
            raise ValueError("duplicate source atom key")
        by_key[item.key] = item
    ordered = [None] * len(graph.atoms)
    used = set()
    for item in mapping:
        if item.row >= len(ordered) or ordered[item.row] is not None:
            raise ValueError("duplicate or unknown graph row")
        if item.key in used:
            raise ValueError("source atom key mapped more than once")
        if item.key not in by_key:
            raise ValueError("mapping references unknown source atom key")
        if graph.atoms[item.row].element != by_key[item.key].element:
            raise ValueError("source and graph elements differ")
        ordered[item.row] = item.key
        used.add(item.key)
    if any(key is None for key in ordered) or used != set(by_key):
        raise ValueError("mapping must cover all graph rows and selected source atoms")
    records = tuple(AtomCoordinate(atom, by_key[key].coordinate)
                    for atom, key in zip(graph.atoms, ordered))
    return SourceAtomBinding(bind_atom_coordinates(graph, records), tuple(ordered))
