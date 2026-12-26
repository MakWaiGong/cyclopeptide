"""Transactional single-unit and explicitly designated edge mutations.

This module checks the structural constraints of :class:`UnitGraph` and delegates
all connection chemistry and whole-graph validity to required caller callbacks.
It does not expand atoms or independently establish connectivity, valence, ring
formation, stereochemistry, or molecular validity. "Bridge" means an edge the
caller designates; no rule name or topology is inferred to identify one.
"""

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

from .subgraph import CompatibilityValidator, Edge, Unit, UnitGraph


GraphValidator = Callable[[UnitGraph], bool]


@dataclass(frozen=True)
class UnitMutationOrigin:
    """Corresponding parent and child units; replacement is not atom identity."""

    parent: Unit
    child: Unit
    replaced: bool


@dataclass(frozen=True)
class EdgeMutationOrigin:
    """Parent edge for a retained/reconnected edge, or None for an added edge."""

    child: Edge
    parent: Optional[Edge]
    kind: str  # 'retained', 'added', or 'reconnected'


@dataclass(frozen=True)
class MutationLineage:
    # Parent is immutable and retained exactly, including edge ordering, so a
    # caller can recover it even after an edge deletion or reconnection.
    parent_graph: UnitGraph
    units: Tuple[UnitMutationOrigin, ...]
    edges: Tuple[EdgeMutationOrigin, ...]
    removed_edges: Tuple[Edge, ...]


@dataclass(frozen=True)
class MutationResult:
    graph: UnitGraph
    lineage: MutationLineage


def _callbacks(compatibility, validate_graph):
    if not callable(compatibility):
        raise ValueError("compatibility validator must be callable")
    if not callable(validate_graph):
        raise ValueError("whole-graph validator must be callable")


def _parent(graph):
    if not isinstance(graph, UnitGraph):
        raise ValueError("graph must be a UnitGraph")


def _same_edge(a, b):
    # An undirected edge cannot become a chemical mutation merely by reversing
    # its endpoint order. Rule identity remains part of the edge identity.
    return a.rule == b.rule and (
        (a.first == b.first and a.second == b.second)
        or (a.first == b.second and a.second == b.first)
    )


def _edge_index(graph, edge):
    if not isinstance(edge, Edge):
        raise ValueError("edge must be an Edge")
    for index, existing in enumerate(graph.edges):
        if _same_edge(existing, edge):
            return index
    raise ValueError("edge is not present in parent graph")


def _finish(parent, units, edges, edge_origins, removed_edges,
            compatibility, validate_graph):
    # Constructor validates endpoint existence and exclusive port occupancy.
    child = UnitGraph(tuple(units), tuple(edges))
    lookup = {unit.id: unit for unit in child.units}
    for edge in child.edges:
        accepted = compatibility(lookup[edge.first.unit], edge.first.port,
                                 lookup[edge.second.unit], edge.second.port,
                                 edge.rule)
        if accepted is not True:
            raise ValueError("edge rejected by compatibility validator")
    if validate_graph(child) is not True:
        raise ValueError("child rejected by whole-graph validator")
    old_units = {unit.id: unit for unit in parent.units}
    origins = tuple(UnitMutationOrigin(old_units[unit.id], unit,
                                       old_units[unit.id] != unit)
                    for unit in child.units)
    return MutationResult(child, MutationLineage(parent, origins, tuple(edge_origins),
                                                tuple(removed_edges)))


def replace_unit(graph: UnitGraph, replacement: Unit, *,
                 compatibility: CompatibilityValidator,
                 validate_graph: GraphValidator) -> MutationResult:
    """Replace one explicitly supplied whole unit with the same local ID.

    Existing edges stay attached to their named ports; missing ports, occupied
    ports, or changed incompatibilities cause rejection. The provided template,
    stereochemistry, ports and residue flag are used as-is: there is no template
    library, atom mapping or implicit reconnection. Equal replacements are no-ops
    and are rejected rather than reported as chemical mutations.
    """
    _parent(graph)
    _callbacks(compatibility, validate_graph)
    if not isinstance(replacement, Unit):
        raise ValueError("replacement must be a Unit")
    old = next((unit for unit in graph.units if unit.id == replacement.id), None)
    if old is None:
        raise ValueError("replacement references an unknown unit")
    if old == replacement:
        raise ValueError("replacement is unchanged")
    units = tuple(replacement if unit.id == replacement.id else unit
                  for unit in graph.units)
    origins = tuple(EdgeMutationOrigin(edge, edge, 'retained') for edge in graph.edges)
    return _finish(graph, units, graph.edges, origins, (), compatibility, validate_graph)


def add_bridge(graph: UnitGraph, edge: Edge, *,
               compatibility: CompatibilityValidator,
               validate_graph: GraphValidator) -> MutationResult:
    """Add the explicitly specified edge between two currently unused ports."""
    _parent(graph)
    _callbacks(compatibility, validate_graph)
    if not isinstance(edge, Edge):
        raise ValueError("edge must be an Edge")
    origins = tuple(EdgeMutationOrigin(e, e, 'retained') for e in graph.edges)
    origins += (EdgeMutationOrigin(edge, None, 'added'),)
    return _finish(graph, graph.units, graph.edges + (edge,), origins, (),
                   compatibility, validate_graph)


def remove_bridge(graph: UnitGraph, edge: Edge, *,
                  compatibility: CompatibilityValidator,
                  validate_graph: GraphValidator) -> MutationResult:
    """Remove one caller-designated parent edge; whole-graph checks may reject."""
    _parent(graph)
    _callbacks(compatibility, validate_graph)
    index = _edge_index(graph, edge)
    removed = graph.edges[index]
    edges = graph.edges[:index] + graph.edges[index + 1:]
    origins = tuple(EdgeMutationOrigin(e, e, 'retained') for e in edges)
    return _finish(graph, graph.units, edges, origins, (removed,),
                   compatibility, validate_graph)


def reconnect_bridge(graph: UnitGraph, old_edge: Edge, new_edge: Edge, *,
                     compatibility: CompatibilityValidator,
                     validate_graph: GraphValidator) -> MutationResult:
    """Atomically replace a designated edge, including a possible rule change.

    Either freed endpoint may be reused; all other ports must be unoccupied. An
    identical edge, including one with reversed endpoint order, is rejected.
    """
    _parent(graph)
    _callbacks(compatibility, validate_graph)
    index = _edge_index(graph, old_edge)
    if not isinstance(new_edge, Edge):
        raise ValueError("new_edge must be an Edge")
    removed = graph.edges[index]
    if _same_edge(removed, new_edge):
        raise ValueError("reconnection is unchanged")
    edges = graph.edges[:index] + (new_edge,) + graph.edges[index + 1:]
    origins = tuple(EdgeMutationOrigin(e, removed if i == index else e,
                                       'reconnected' if i == index else 'retained')
                    for i, e in enumerate(edges))
    return _finish(graph, graph.units, edges, origins, (removed,),
                   compatibility, validate_graph)
