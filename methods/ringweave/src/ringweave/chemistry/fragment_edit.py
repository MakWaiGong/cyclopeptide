"""Explicit, transactional single-parent unit-graph fragment editing.

This is structural bookkeeping, not a chemistry engine or an atom mapping.
The caller supplies the entire fragment and every new edge rule, and must
validate both edge compatibility and the complete child graph. Graph
connectivity of each selected unit set is checked, but graph connectivity is
not proof of a continuous chemical backbone: UnitGraph has no backbone labels.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

from .mutation import GraphValidator
from .subgraph import CompatibilityValidator, Edge, Endpoint, Unit, UnitGraph


@dataclass(frozen=True)
class FragmentSeam:
    """Join a freed parent endpoint to a free endpoint in the supplied fragment.

    Both endpoints use input graph IDs, not generated child IDs.
    """
    parent: Endpoint
    fragment: Endpoint
    rule: str

    def __post_init__(self):
        if not isinstance(self.parent, Endpoint) or not isinstance(self.fragment, Endpoint):
            raise ValueError("seam requires two endpoints")
        if not isinstance(self.rule, str) or not self.rule:
            raise ValueError("seam requires a nonempty connection rule")


@dataclass(frozen=True)
class FragmentUnitOrigin:
    child: str
    source: str  # parent or fragment
    source_unit: str


@dataclass(frozen=True)
class FragmentEdgeOrigin:
    child: Edge
    source: str  # parent, fragment, seam, or direct
    source_edge: Optional[Edge] = None
    # One entry for a seam, two for a direct edge, in child endpoint order.
    parent_cuts: Tuple[Edge, ...] = ()


@dataclass(frozen=True)
class FragmentEditLineage:
    parent_graph: UnitGraph
    fragment_graph: UnitGraph
    units: Tuple[FragmentUnitOrigin, ...]
    edges: Tuple[FragmentEdgeOrigin, ...]
    removed_edges: Tuple[Edge, ...]
    removed_units: Tuple[Unit, ...]


@dataclass(frozen=True)
class FragmentEditResult:
    graph: UnitGraph
    lineage: FragmentEditLineage


def _connected(graph, ids):
    if not ids:
        return True
    seen = {next(iter(ids))}
    todo = list(seen)
    adjacency = {unit: set() for unit in ids}
    for edge in graph.edges:
        a, b = edge.first.unit, edge.second.unit
        if a in ids and b in ids:
            adjacency[a].add(b)
            adjacency[b].add(a)
    while todo:
        for unit in adjacency[todo.pop()] - seen:
            seen.add(unit)
            todo.append(unit)
    return seen == ids


def _same_edge(a, b):
    return a.rule == b.rule and ((a.first == b.first and a.second == b.second)
                                 or (a.first == b.second and a.second == b.first))


def edit_fragment(parent: UnitGraph, fragment: UnitGraph, remove: frozenset, *,
                  seams: Tuple[FragmentSeam, ...],
                  direct_edges: Tuple[Edge, ...] = (),
                  cut_edges: Tuple[Edge, ...] = (),
                  compatibility: CompatibilityValidator,
                  validate_graph: GraphValidator) -> FragmentEditResult:
    """Replace connected ``remove`` by a caller-supplied connected fragment.

    Every parent edge touching a removed unit is removed. To insert between
    retained units, explicitly list their existing edges in ``cut_edges``;
    these must have two retained ends. Every retained endpoint of every removed
    or explicitly cut edge must occur exactly once, either as a seam's parent
    endpoint or in an explicitly ruled ``direct_edges`` connection. Fragment
    seam endpoints must exist and be unoccupied in the fragment; not all free
    fragment ports need be used. Direct edges connect two freed parent endpoints.
    Self-unit edges (including inherited ones), endpoint reuse, missing cuts and
    ambiguous pairings are rejected. Input ordering is preserved; fragment IDs are deterministically
    renamed to avoid all parent IDs and lineage records the correspondence.

    Connectedness is only a necessary graph-level proxy for a continuous
    fragment; backbone selection, admissible free ports, rings, connectivity of
    the final molecule, valence, stereochemistry, and chemical validity are the
    caller's responsibility. Every child edge and then the entire child are
    presented to required callbacks, which must return the literal ``True``.
    Exceptions propagate; neither input is mutated, including on rejection.
    """
    if not isinstance(parent, UnitGraph) or not isinstance(fragment, UnitGraph):
        raise ValueError("parent and fragment must be UnitGraph instances")
    if not callable(compatibility) or not callable(validate_graph):
        raise ValueError("edge and whole-graph validators are required")
    if not isinstance(remove, frozenset):
        raise ValueError("remove must be a frozenset")
    if not isinstance(seams, tuple) or any(not isinstance(s, FragmentSeam) for s in seams):
        raise ValueError("seams must be a tuple of FragmentSeam")
    if not isinstance(direct_edges, tuple) or any(not isinstance(e, Edge) for e in direct_edges):
        raise ValueError("direct_edges must be a tuple of Edge")
    if not isinstance(cut_edges, tuple) or any(not isinstance(e, Edge) for e in cut_edges):
        raise ValueError("cut_edges must be a tuple of Edge")
    parent_ids = {u.id for u in parent.units}
    fragment_ids = {u.id for u in fragment.units}
    if not remove <= parent_ids:
        raise ValueError("remove references unknown parent units")
    if not remove and not fragment.units:
        raise ValueError("empty fragment edit is not a mutation")
    if not _connected(parent, set(remove)) or not _connected(fragment, fragment_ids):
        raise ValueError("removed units and fragment must each be connected")

    cut_indices = set()
    for requested in cut_edges:
        matches = [i for i, e in enumerate(parent.edges) if _same_edge(e, requested)]
        if len(matches) != 1 or matches[0] in cut_indices:
            raise ValueError("explicit cut must uniquely identify a parent edge")
        index = matches[0]
        e = parent.edges[index]
        if e.first.unit in remove or e.second.unit in remove:
            raise ValueError("explicit cuts must join retained parent units")
        cut_indices.add(index)

    removed_edges = []
    retained_edges = []
    boundaries = {}
    for i, edge in enumerate(parent.edges):
        removed = i in cut_indices or edge.first.unit in remove or edge.second.unit in remove
        if removed:
            removed_edges.append(edge)
            for endpoint in (edge.first, edge.second):
                if endpoint.unit not in remove:
                    boundaries[endpoint] = edge
        else:
            retained_edges.append(edge)

    used_parent = [s.parent for s in seams]
    for edge in direct_edges:
        if edge.first.unit == edge.second.unit:
            raise ValueError("new self-unit edge is illegal")
        used_parent.extend((edge.first, edge.second))
    if len(set(used_parent)) != len(used_parent) or set(used_parent) != set(boundaries):
        raise ValueError("every retained cut endpoint must be paired exactly once")
    used_fragment = [s.fragment for s in seams]
    if len(set(used_fragment)) != len(used_fragment):
        raise ValueError("fragment endpoint reused")
    frag_lookup = {u.id: u for u in fragment.units}
    occupied = {p for edge in fragment.edges for p in (edge.first, edge.second)}
    for endpoint in used_fragment:
        if endpoint.unit not in frag_lookup or endpoint.port not in frag_lookup[endpoint.unit].ports:
            raise ValueError("unknown fragment endpoint")
        if endpoint in occupied:
            raise ValueError("fragment endpoint already occupied")

    # Never reuse any parent ID, even one belonging to a removed unit.
    reserved = set(parent_ids)
    mapping = {}
    next_id = 0
    for unit in fragment.units:
        while f"fragment:{next_id}" in reserved:
            next_id += 1
        mapping[unit.id] = f"fragment:{next_id}"
        reserved.add(mapping[unit.id])
        next_id += 1
    retained_units = tuple(u for u in parent.units if u.id not in remove)
    child_fragment = tuple(Unit(mapping[u.id], u.template, u.stereochemistry, u.ports,
                                u.is_residue) for u in fragment.units)
    unit_origins = tuple(FragmentUnitOrigin(u.id, "parent", u.id) for u in retained_units)
    unit_origins += tuple(FragmentUnitOrigin(mapping[u.id], "fragment", u.id)
                          for u in fragment.units)

    def map_fragment(endpoint):
        return Endpoint(mapping[endpoint.unit], endpoint.port)

    edge_origins = [FragmentEdgeOrigin(e, "parent", source_edge=e) for e in retained_edges]
    for edge in fragment.edges:
        child_edge = Edge(map_fragment(edge.first), map_fragment(edge.second), edge.rule)
        edge_origins.append(FragmentEdgeOrigin(child_edge, "fragment", source_edge=edge))
    for seam in seams:
        child_edge = Edge(seam.parent, map_fragment(seam.fragment), seam.rule)
        edge_origins.append(FragmentEdgeOrigin(child_edge, "seam", parent_cuts=(boundaries[seam.parent],)))
    for edge in direct_edges:
        edge_origins.append(FragmentEdgeOrigin(edge, "direct", parent_cuts=(boundaries[edge.first],
                                                                             boundaries[edge.second])))
    child = UnitGraph(retained_units + child_fragment, tuple(o.child for o in edge_origins))
    lookup = {unit.id: unit for unit in child.units}
    for edge in child.edges:
        if edge.first.unit == edge.second.unit:
            raise ValueError("self-unit edge is illegal")
        if compatibility(lookup[edge.first.unit], edge.first.port,
                         lookup[edge.second.unit], edge.second.port, edge.rule) is not True:
            raise ValueError("edge rejected by compatibility validator")
    if validate_graph(child) is not True:
        raise ValueError("child rejected by whole-graph validator")
    lineage = FragmentEditLineage(parent, fragment, unit_origins, tuple(edge_origins),
                                  tuple(removed_edges),
                                  tuple(u for u in parent.units if u.id in remove))
    return FragmentEditResult(child, lineage)
