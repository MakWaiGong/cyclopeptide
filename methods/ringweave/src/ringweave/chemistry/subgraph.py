"""Immutable unit-graph crossover; structural validation is not chemistry.

No atom expansion, geometry, connectivity, valence or stereochemical rules are
inferred here. Supply an edge compatibility validator to enforce known template
and connection rules. Cut ports on *both* parents must be explicitly paired;
there is no implicit bridge repair or automatic selection of seam chemistry.
"""

from dataclasses import dataclass
from typing import Callable, FrozenSet, Optional, Tuple


def _name(value: str, label: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a nonempty string")


@dataclass(frozen=True)
class Unit:
    id: str
    template: str
    stereochemistry: str
    ports: Tuple[str, ...]
    is_residue: bool = True

    def __post_init__(self):
        _name(self.id, "unit id")
        _name(self.template, "template")
        if not isinstance(self.stereochemistry, str):
            raise ValueError("stereochemistry must be a string")
        if not isinstance(self.ports, tuple):
            raise ValueError("ports must be a tuple")
        for port in self.ports:
            _name(port, "port name")
        if len(set(self.ports)) != len(self.ports):
            raise ValueError("duplicate port name")
        if not isinstance(self.is_residue, bool):
            raise ValueError("is_residue must be bool")


@dataclass(frozen=True, order=True)
class Endpoint:
    unit: str
    port: str

    def __post_init__(self):
        _name(self.unit, "endpoint unit")
        _name(self.port, "endpoint port")


@dataclass(frozen=True)
class Edge:
    first: Endpoint
    second: Endpoint
    rule: str

    def __post_init__(self):
        if not isinstance(self.first, Endpoint) or not isinstance(self.second, Endpoint):
            raise ValueError("edge requires two complete endpoints")
        if self.first == self.second:
            raise ValueError("edge cannot reuse the same endpoint")
        _name(self.rule, "connection rule")


@dataclass(frozen=True)
class UnitGraph:
    units: Tuple[Unit, ...]
    edges: Tuple[Edge, ...]

    def __post_init__(self):
        if not isinstance(self.units, tuple) or not isinstance(self.edges, tuple):
            raise ValueError("units and edges must be tuples")
        if any(not isinstance(u, Unit) for u in self.units):
            raise ValueError("invalid unit")
        lookup = {u.id: u for u in self.units}
        if len(lookup) != len(self.units):
            raise ValueError("duplicate unit id")
        used = set()
        for edge in self.edges:
            if not isinstance(edge, Edge):
                raise ValueError("invalid edge")
            for endpoint in (edge.first, edge.second):
                if endpoint.unit not in lookup or endpoint.port not in lookup[endpoint.unit].ports:
                    raise ValueError("edge references an unknown unit or port")
                if endpoint in used:
                    raise ValueError("port is used by multiple edge endpoints")
                used.add(endpoint)

    @property
    def residue_count(self) -> int:
        return sum(unit.is_residue for unit in self.units)


@dataclass(frozen=True)
class Seam:
    """Pair a retained base cut endpoint with a selected donor cut endpoint.

    Endpoints use their respective parent IDs, not child IDs. The caller must
    explicitly choose the new connection rule; neither cut edge supplies it.
    """
    base: Endpoint
    donor: Endpoint
    rule: str

    def __post_init__(self):
        if not isinstance(self.base, Endpoint) or not isinstance(self.donor, Endpoint):
            raise ValueError("seam requires two complete endpoints")
        _name(self.rule, "seam rule")


@dataclass(frozen=True)
class UnitOrigin:
    child: str
    parent_role: str  # 'base' or 'donor', local to this operation
    parent_unit: str


@dataclass(frozen=True)
class EdgeOrigin:
    child: Edge
    parent_role: str  # 'base', 'donor', or 'seam'
    parent_edge: Optional[Edge] = None
    base_cut: Optional[Edge] = None
    donor_cut: Optional[Edge] = None


@dataclass(frozen=True)
class Lineage:
    units: Tuple[UnitOrigin, ...]
    edges: Tuple[EdgeOrigin, ...]


@dataclass(frozen=True)
class InheritanceResult:
    graph: UnitGraph
    lineage: Lineage


# Receives units, their port names and the chosen connection rule, in edge order.
CompatibilityValidator = Callable[[Unit, str, Unit, str, str], bool]


def _partition(graph: UnitGraph, selected: FrozenSet[str]):
    """Return inside edges and boundary map keyed by their inside endpoint."""
    inside, boundary = [], {}
    for edge in graph.edges:
        a = edge.first.unit in selected
        b = edge.second.unit in selected
        if a and b:
            inside.append(edge)
        elif a != b:
            boundary[edge.first if a else edge.second] = edge
    return inside, boundary


def inherit_subgraph(
    base: UnitGraph,
    donor: UnitGraph,
    remove: FrozenSet[str],
    take: FrozenSet[str],
    seams: Tuple[Seam, ...],
    compatibility: Optional[CompatibilityValidator] = None,
) -> InheritanceResult:
    """Replace base ``remove`` with donor ``take`` using complete cut pairing.

    A cut is every edge with exactly one endpoint in the retained base or in
    the selected donor subgraph. Every such endpoint must appear exactly once
    in ``seams``. Components need not be connected. Empty selections are valid
    when they leave no unpaired cuts. Child IDs are local, deterministic IDs;
    lineage is stored separately and does not affect graph equality.

    Without ``compatibility`` only graph/port structure is checked: successful
    assembly is NOT a claim of chemical validity. If supplied, the validator
    must return True for every retained, donor and newly joined edge.
    """
    if not isinstance(base, UnitGraph) or not isinstance(donor, UnitGraph):
        raise ValueError("base and donor must be UnitGraph instances")
    if not isinstance(remove, frozenset) or not isinstance(take, frozenset):
        raise ValueError("remove and take must be frozensets")
    if not isinstance(seams, tuple) or any(not isinstance(s, Seam) for s in seams):
        raise ValueError("seams must be a tuple of Seam instances")
    base_ids = {u.id for u in base.units}
    donor_ids = {u.id for u in donor.units}
    if not remove <= base_ids or not take <= donor_ids:
        raise ValueError("selection references unknown units")
    retained = frozenset(base_ids - remove)
    base_edges, base_cuts = _partition(base, retained)
    donor_edges, donor_cuts = _partition(donor, take)
    seam_base = [s.base for s in seams]
    seam_donor = [s.donor for s in seams]
    if len(set(seam_base)) != len(seam_base) or len(set(seam_donor)) != len(seam_donor):
        raise ValueError("seam endpoint reused")
    if set(seam_base) != set(base_cuts) or set(seam_donor) != set(donor_cuts):
        raise ValueError("seams must pair every base and donor cut endpoint exactly once")

    ordered = [("base", u) for u in sorted(base.units, key=lambda u: u.id) if u.id in retained]
    ordered += [("donor", u) for u in sorted(donor.units, key=lambda u: u.id) if u.id in take]
    ids = {(role, unit.id): f"u{i}" for i, (role, unit) in enumerate(ordered)}
    units = tuple(Unit(ids[(role, unit.id)], unit.template, unit.stereochemistry,
                       unit.ports, unit.is_residue) for role, unit in ordered)
    origins = tuple(UnitOrigin(ids[(role, unit.id)], role, unit.id) for role, unit in ordered)

    def mapped(role, endpoint):
        return Endpoint(ids[(role, endpoint.unit)], endpoint.port)

    edge_origins = []
    for role, edges in (("base", base_edges), ("donor", donor_edges)):
        for edge in edges:
            child = Edge(mapped(role, edge.first), mapped(role, edge.second), edge.rule)
            edge_origins.append(EdgeOrigin(child, role, parent_edge=edge))
    for seam in seams:
        child = Edge(mapped("base", seam.base), mapped("donor", seam.donor), seam.rule)
        edge_origins.append(EdgeOrigin(child, "seam", base_cut=base_cuts[seam.base],
                                       donor_cut=donor_cuts[seam.donor]))
    graph = UnitGraph(units, tuple(o.child for o in edge_origins))
    if compatibility is not None:
        if not callable(compatibility):
            raise ValueError("compatibility must be callable")
        lookup = {u.id: u for u in graph.units}
        for edge in graph.edges:
            accepted = compatibility(lookup[edge.first.unit], edge.first.port,
                                     lookup[edge.second.unit], edge.second.port, edge.rule)
            if accepted is not True:
                raise ValueError("edge rejected by compatibility validator")
    return InheritanceResult(graph, Lineage(origins, tuple(edge_origins)))
