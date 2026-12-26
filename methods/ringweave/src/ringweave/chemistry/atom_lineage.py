"""Resolve retained-base atom indices after explicit unit-graph crossover.

Only identical retained units can be mapped. This does not establish chemical
validity, graph isomorphism, or equivalence of atom names across templates.
Donor atoms deliberately remain unmapped: the repair flow must supply their own
initial positions and noise. Unit identifiers are local to each graph.
"""
from dataclasses import dataclass

from .expansion import AtomGraph, expand_units
from .subgraph import Lineage, inherit_subgraph


def _index(graph, label):
    if not isinstance(graph, AtomGraph):
        raise ValueError(f'{label} must be an AtomGraph')
    by_unit = {}
    for expected_index, atom in enumerate(graph.atoms):
        if type(atom.index) is not int or atom.index != expected_index:
            raise ValueError(f'{label} atom indices must equal tuple positions')
        unit = by_unit.setdefault(atom.unit, {})
        if atom.name in unit:
            raise ValueError(f'{label} contains duplicate atom names within a unit')
        unit[atom.name] = atom
    return by_unit


def _bonds(graph, indices, remap):
    """Describe bonds induced by indices in a shared index space."""
    result = set()
    seen = set()
    for bond in graph.bonds:
        if (type(bond.first) is not int or type(bond.second) is not int or
                not 0 <= bond.first < len(graph.atoms) or
                not 0 <= bond.second < len(graph.atoms) or bond.first == bond.second):
            raise ValueError('invalid atom bond indices')
        pair = tuple(sorted((bond.first, bond.second)))
        if pair in seen:
            raise ValueError('duplicate atom bond')
        seen.add(pair)
        if bond.first in indices and bond.second in indices:
            mapped = tuple(sorted((remap[bond.first], remap[bond.second])))
            result.add((mapped, bond.order, bond.origin_kind, bond.source))
    return result


def inherited_base_atom_indices(parent: AtomGraph, child: AtomGraph, lineage: Lineage):
    """Return child-index -> parent-index for retained-base atoms.

    The supplied lineage must originate from the same crossover and expansion.
    All atoms of every retained base unit must be present with the same names,
    element, charge, atom stereochemistry and unit stereochemistry. A mismatch
    fails closed; no atom pairing or stereochemical inference is attempted.
    This mapping is initial-coordinate inheritance, not a freezing constraint.
    """
    if not isinstance(lineage, Lineage):
        raise ValueError('lineage must be a crossover Lineage')
    parent_by_unit = _index(parent, 'parent')
    child_by_unit = _index(child, 'child')
    origins = {}
    parent_units = set()
    for origin in lineage.units:
        if origin.parent_role not in ('base', 'donor'):
            raise ValueError('unsupported unit origin role')
        if origin.child in origins:
            raise ValueError('duplicate child unit origin')
        origins[origin.child] = origin
        if origin.parent_role == 'base':
            if origin.parent_unit in parent_units:
                raise ValueError('base unit origin reused')
            parent_units.add(origin.parent_unit)
    if set(origins) != set(child_by_unit):
        raise ValueError('child atom units do not match lineage')
    result = {}
    for unit_id, origin in origins.items():
        if origin.parent_role != 'base':
            continue
        source = parent_by_unit.get(origin.parent_unit)
        dest = child_by_unit[unit_id]
        if source is None or set(source) != set(dest):
            raise ValueError('retained unit atoms differ or are missing')
        for name, dst in dest.items():
            src = source[name]
            src_identity = (src.unit_template, src.element, src.formal_charge, src.stereochemistry,
                            src.unit_stereochemistry)
            dst_identity = (dst.unit_template, dst.element, dst.formal_charge, dst.stereochemistry,
                            dst.unit_stereochemistry)
            if src_identity != dst_identity:
                raise ValueError('retained atom identity differs')
            result[dst.index] = src.index
    if len(set(result.values())) != len(result):
        raise ValueError('parent atom reused')
    parent_ids = set(result.values())
    if _bonds(parent, parent_ids, {i: i for i in parent_ids}) != _bonds(child, set(result), result):
        raise ValueError('retained atom bonds differ')
    return result


@dataclass(frozen=True)
class MappedCrossover:
    """Graphs and mapping produced by a single, internally linked operation."""
    unit_graph: object
    parent_atoms: AtomGraph
    child_atoms: AtomGraph
    lineage: Lineage
    # Tuple form makes the returned mapping immutable.
    inherited_pairs: tuple[tuple[int, int], ...]


def crossover_with_atom_mapping(base, donor, remove, take, seams, templates,
                                connection_orders, *, compatibility, validate_graph):
    """Construct and expand one crossover before resolving its own lineage.

    The low-level mapping function accepts externally supplied lineage and cannot
    detect another structurally identical operation; prefer this single-call
    interface when creating a child. Validators must explicitly accept the child.
    This binds an operation's in-memory artifacts, not the identity or provenance
    of externally supplied structures, templates, labels, or coordinates.
    """
    if not callable(compatibility) or not callable(validate_graph):
        raise ValueError('edge and whole-graph validators must be callable')
    result = inherit_subgraph(base, donor, remove, take, seams, compatibility)
    if validate_graph(result.graph) is not True:
        raise ValueError('child rejected by whole-graph validator')
    parent_atoms = expand_units(base, templates, connection_orders)
    child_atoms = expand_units(result.graph, templates, connection_orders)
    mapping = inherited_base_atom_indices(parent_atoms, child_atoms, result.lineage)
    return MappedCrossover(result.graph, parent_atoms, child_atoms, result.lineage,
                           tuple(sorted(mapping.items())))
