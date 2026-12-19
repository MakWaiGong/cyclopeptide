"""Explicit immutable V1 backbone-assembly transitions, not chemistry.

The N-to-C order and edge roles are caller declarations. Neither a port name,
edge endpoint order, rule, unit ID nor template is interpreted as a chemical
identity or direction. No residue/ring-length limit is imposed here. A caller
may apply explicit limits separately, without treating them as defaults.

A state is a connected linear prefix, optionally with exactly one closure.
The complete-graph chemistry policy is deliberately not run on prefixes. A
terminal decision is conditional on three external, pure semantic callbacks;
they are not authenticated and their effects cannot be rolled back. This module
provides no sampling, scorer, trained model, or identity canonicalization.
"""

from dataclasses import dataclass
from typing import Tuple, Union

from cyclopeptide.chemistry.backbone_policy import (
    BackboneDirectionValidator,
    BackbonePolicyResult,
    evaluate_backbone_policy,
)
from cyclopeptide.chemistry.single_macrocycle import (
    EdgeRole,
    EdgeSemanticValidator,
    GraphSemanticValidator,
)
from cyclopeptide.chemistry.subgraph import Edge, Endpoint, Unit, UnitGraph


class AssemblyStateError(ValueError):
    """A supplied assembly state does not satisfy the structural contract."""


class AssemblyActionError(ValueError):
    """An action is malformed or structurally illegal for a valid state."""


@dataclass(frozen=True)
class AssemblyState:
    """Graph and complete sidecar; IDs are in explicit N-to-C order.

    Each role binds one graph edge by its unordered pair of complete endpoints.
    Tuple order of units, edges and roles has no directional interpretation.
    Frozen containers prevent ordinary modification, not deliberate mutation of
    objects via low-level Python mechanisms; transitions revalidate the input.
    """

    graph: UnitGraph
    n_to_c_unit_ids: Tuple[str, ...]
    roles: Tuple[EdgeRole, ...]

    def __post_init__(self):
        _validate_state(self)


@dataclass(frozen=True)
class AppendResidue:
    """Append ``unit`` using explicit current-C and new-unit endpoints.

    The declared edge has role ``backbone``; naming an endpoint C or N is an
    assembly declaration, not a chemical test. Unit IDs must be new.
    """

    unit: Unit
    c_endpoint: Endpoint
    new_endpoint: Endpoint
    rule: str


@dataclass(frozen=True)
class CloseMacrocycle:
    """Connect two currently unused explicit endpoints with a closure role."""

    first: Endpoint
    second: Endpoint
    rule: str
    role: str  # 'head_to_tail' or 'disulfide_bridge'


@dataclass(frozen=True)
class AssemblyTerminalResult:
    """The exact checked state and the existing policy's conditional result.

    This is not a transferable admission token: no callback provenance or
    chemistry authenticity is established, and callback side effects cannot be
    undone. The state is not copied or normalized.
    """

    state: AssemblyState
    policy: BackbonePolicyResult


AssemblyAction = Union[AppendResidue, CloseMacrocycle]


def _validate_graph(graph: UnitGraph) -> None:
    """Re-run underlying immutable constructors, including nested values."""
    if not isinstance(graph, UnitGraph):
        raise ValueError("graph must be a UnitGraph")
    if not isinstance(graph.units, tuple) or not isinstance(graph.edges, tuple):
        raise ValueError("graph units and edges must be tuples")
    for unit in graph.units:
        if not isinstance(unit, Unit):
            raise ValueError("invalid unit")
        Unit(unit.id, unit.template, unit.stereochemistry, unit.ports, unit.is_residue)
    for edge in graph.edges:
        if not isinstance(edge, Edge):
            raise ValueError("invalid edge")
        if not isinstance(edge.first, Endpoint) or not isinstance(edge.second, Endpoint):
            raise ValueError("invalid edge endpoint")
        Endpoint(edge.first.unit, edge.first.port)
        Endpoint(edge.second.unit, edge.second.port)
        Edge(edge.first, edge.second, edge.rule)
    # In particular, re-check port existence, uniqueness and unit IDs.
    UnitGraph(graph.units, graph.edges)


def _validate_state(state: AssemblyState) -> None:
    """Validate prefix or complete topology; raise AssemblyStateError if invalid.

    Kept separate from action errors so callers can filter illegal candidates
    without hiding corrupt state. A complete path plus one inter-unit closure is
    connected and has exactly one cycle, including the two-unit parallel case.
    """
    if not isinstance(state, AssemblyState):
        raise AssemblyStateError("state must be an AssemblyState")
    try:
        _validate_graph(state.graph)
        graph, order, roles = state.graph, state.n_to_c_unit_ids, state.roles
        if not isinstance(order, tuple) or not order:
            raise ValueError("N-to-C order must be a nonempty tuple")
        if any(not isinstance(item, str) or not item for item in order):
            raise ValueError("unit IDs must be nonempty strings")
        if len(set(order)) != len(order) or set(order) != {u.id for u in graph.units}:
            raise ValueError("order must contain every graph unit exactly once")
        if any(not unit.is_residue for unit in graph.units):
            raise ValueError("all units must be residues")
        if not isinstance(roles, tuple) or any(not isinstance(r, EdgeRole) for r in roles):
            raise ValueError("roles must be a tuple of EdgeRole instances")
        edges = {frozenset((e.first, e.second)): e for e in graph.edges}
        if len(edges) != len(graph.edges):
            raise ValueError("duplicate edge endpoint pair")
        assignments = {}
        for item in roles:
            if not isinstance(item.first, Endpoint) or not isinstance(item.second, Endpoint):
                raise ValueError("invalid role endpoints")
            Endpoint(item.first.unit, item.first.port)
            Endpoint(item.second.unit, item.second.port)
            if item.first == item.second:
                raise ValueError("role endpoints must be distinct")
            if type(item.role) is not str or item.role not in {
                "backbone", "head_to_tail", "disulfide_bridge"
            }:
                raise ValueError("unsupported edge role")
            key = frozenset((item.first, item.second))
            if key in assignments or key not in edges:
                raise ValueError("duplicate or unknown edge role assignment")
            assignments[key] = item.role
        if len(assignments) != len(graph.edges):
            raise ValueError("every graph edge must have exactly one role")

        expected = {frozenset((a, b)) for a, b in zip(order, order[1:])}
        backbone = []
        closures = []
        for key, role in assignments.items():
            edge = edges[key]
            if edge.first.unit == edge.second.unit:
                raise ValueError("single-unit self-edges are unsupported by V1 policy")
            if role == "backbone":
                backbone.append(frozenset((edge.first.unit, edge.second.unit)))
            else:
                closures.append((edge, role))
        if len(backbone) != len(expected) or set(backbone) != expected:
            raise ValueError("backbone must contain exactly consecutive N-to-C pairs")
        if len(closures) > 1:
            raise ValueError("at most one closure is permitted")
        if closures:
            edge, role = closures[0]
            if role == "head_to_tail" and {edge.first.unit, edge.second.unit} != {
                order[0], order[-1]
            }:
                raise ValueError("head-to-tail closure must connect first and last units")
            # Self-edges were rejected above, also enforcing distinct units for
            # disulfides and the existing policy's conservative limitation.
    except (ValueError, TypeError, AttributeError) as exc:
        raise AssemblyStateError(str(exc)) from exc


def start_assembly(unit: Unit) -> AssemblyState:
    """Start a one-residue prefix from a caller-supplied explicit Unit."""
    if not isinstance(unit, Unit):
        raise ValueError("initial unit must be a Unit")
    return AssemblyState(UnitGraph((unit,), ()), (unit.id,), ())


def apply_assembly_action(state: AssemblyState, action: AssemblyAction) -> AssemblyState:
    """Return a newly validated state; neither input is ordinarily modified.

    Head-to-tail closure ends appendability; disulfide closure permits further
    C-terminal appends. A second closure, reused/unknown ports, self-closure,
    non-residue units and changes inconsistent with the explicit path are illegal.
    Errors from the old state are AssemblyStateError, while malformed or illegal
    actions on a valid state raise AssemblyActionError. No chemistry is checked.
    """
    _validate_state(state)
    graph = state.graph
    closures = [r for r in state.roles if r.role != "backbone"]
    try:
        if isinstance(action, AppendResidue):
            if closures and closures[0].role == "head_to_tail":
                raise ValueError("cannot append after head-to-tail closure")
            if not isinstance(action.unit, Unit):
                raise ValueError("append requires a Unit")
            unit = action.unit
            Unit(unit.id, unit.template, unit.stereochemistry, unit.ports, unit.is_residue)
            if not unit.is_residue or unit.id in state.n_to_c_unit_ids:
                raise ValueError("appended unit must be a new residue")
            if not isinstance(action.c_endpoint, Endpoint) or not isinstance(action.new_endpoint, Endpoint):
                raise ValueError("append requires two endpoints")
            if action.c_endpoint.unit != state.n_to_c_unit_ids[-1]:
                raise ValueError("append endpoint must belong to current C-terminal unit")
            if action.new_endpoint.unit != unit.id:
                raise ValueError("new endpoint must belong to the appended unit")
            edge = Edge(action.c_endpoint, action.new_endpoint, action.rule)
            new_graph = UnitGraph(graph.units + (unit,), graph.edges + (edge,))
            new_order = state.n_to_c_unit_ids + (unit.id,)
            new_role = EdgeRole(edge.first, edge.second, "backbone")
        elif isinstance(action, CloseMacrocycle):
            if closures:
                raise ValueError("a closure already exists")
            if type(action.role) is not str or action.role not in {
                "head_to_tail", "disulfide_bridge"
            }:
                raise ValueError("invalid closure role")
            edge = Edge(action.first, action.second, action.rule)
            if edge.first.unit == edge.second.unit:
                raise ValueError("single-unit closure is unsupported by V1 policy")
            if action.role == "head_to_tail" and {edge.first.unit, edge.second.unit} != {
                state.n_to_c_unit_ids[0], state.n_to_c_unit_ids[-1]
            }:
                raise ValueError("head-to-tail closure must join first and last units")
            new_graph = UnitGraph(graph.units, graph.edges + (edge,))
            new_order = state.n_to_c_unit_ids
            new_role = EdgeRole(edge.first, edge.second, action.role)
        else:
            raise ValueError("unknown assembly action")
        return AssemblyState(new_graph, new_order, state.roles + (new_role,))
    except (ValueError, TypeError, AttributeError) as exc:
        raise AssemblyActionError(str(exc)) from exc


def check_assembly_terminal(
    state: AssemblyState,
    *,
    edge_semantics: EdgeSemanticValidator,
    graph_semantics: GraphSemanticValidator,
    backbone_direction: BackboneDirectionValidator,
) -> AssemblyTerminalResult:
    """Apply the existing full policy only to a closed, revalidated state.

    All callbacks must be callable, pure and trusted. They receive the exact
    supplied graph/order/roles as described by the underlying policy. Literal
    True is only a conditional declaration, never evidence of actual chemistry.
    Exceptions propagate and side effects cannot be rolled back. Non-callable
    configuration raises ValueError rather than a silent rejection.
    """
    _validate_state(state)
    if not any(role.role != "backbone" for role in state.roles):
        raise AssemblyStateError("terminal policy requires a closure")
    for name, callback in (("edge_semantics", edge_semantics),
                           ("graph_semantics", graph_semantics),
                           ("backbone_direction", backbone_direction)):
        if not callable(callback):
            raise ValueError(f"{name} must be callable")
    result = evaluate_backbone_policy(state.graph, state.n_to_c_unit_ids, state.roles,
                                      edge_semantics, graph_semantics, backbone_direction)
    return AssemblyTerminalResult(state, result)
