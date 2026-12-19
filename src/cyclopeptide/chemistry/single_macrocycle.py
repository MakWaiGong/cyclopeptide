"""Optional V1 single-macrocycle policy for a caller-supplied unit graph.

Roles are assembly declarations, not chemical identity: neither this module
nor its sidecar changes an Edge, UnitGraph, or molecular identity.  The same
chemical rule may be used for both backbone and head-to-tail connections.

The policy checks explicit inter-unit topology, not atoms within templates.
Role declarations, templates, rules, ports, and validator answers are external,
unauthenticated inputs.  Acceptance is conditional on the caller's truthful
validators and does not prove actual chemistry, valence, stereochemistry, 3-D
closure, model generation, or absence of unknown intra-unit cross-port paths.
Ordinary template-internal rings are not counted as peptide macrocycles.

Validators must be pure and trusted. This module does not freeze or otherwise
protect graph and unit objects passed to them. Validator side effects cannot be
rolled back here; exceptions propagate rather than being treated as acceptance.
"""

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

from .subgraph import Endpoint, Unit, UnitGraph
from .topology import analyze_topology


@dataclass(frozen=True)
class EdgeRole:
    """An undirected complete endpoint pair and its declared assembly role."""

    first: Endpoint
    second: Endpoint
    role: str


@dataclass(frozen=True)
class SingleMacrocycleResult:
    """Conditional decision: status is accepted, rejected, or unsupported.

    ``reason`` is a stable machine-readable code; ``closure_role`` is present
    only on acceptance.  Accepted means only that these checks and the external
    declarations agreed, not that chemical validity has been established.
    """

    status: str
    reason: str
    closure_role: Optional[str] = None


# Like subgraph.CompatibilityValidator, but explicitly includes assembly role.
EdgeSemanticValidator = Callable[[Unit, str, Unit, str, str, str], bool]
GraphSemanticValidator = Callable[[UnitGraph, Tuple[EdgeRole, ...]], bool]


def evaluate_single_macrocycle(
    graph: UnitGraph,
    roles: Tuple[EdgeRole, ...],
    edge_semantics: EdgeSemanticValidator,
    graph_semantics: GraphSemanticValidator,
) -> SingleMacrocycleResult:
    """Check the V1 policy without modifying the graph or its identity.

    ``roles`` must bind every edge exactly once by its two complete endpoints.
    Internal endpoint-pair matching is undirected, but callbacks receive the
    original order and must themselves be invariant to endpoint ordering. If a
    callback depends on ordering, the overall result can change. Supported roles
    are ``backbone``, ``head_to_tail`` and ``disulfide_bridge``. Exactly one of
    the latter two must be declared, and that edge must lie on the unique
    inter-unit cycle. Self-edges are reported unsupported, since the existing
    conservative topology cannot establish their peptide-cycle semantics.

    ``edge_semantics`` receives (first unit, first port, second unit, second
    port, actual edge rule, declared role) in the graph edge's stored order.
    It must check that combination against the caller's trusted chemistry and
    role interpretation. ``graph_semantics`` receives the whole graph and the
    sidecar in its original order and must confirm, using the caller's
    information, that hidden template-internal cross-port connectivity does not
    invalidate the claimed single peptide macrocycle and that any other
    necessary whole-graph semantic requirements are satisfied. Both callbacks
    must be pure and trusted, and must return literal True; truthy non-bools and
    False are rejected. This module does not freeze or otherwise protect graph
    and unit objects passed to callbacks. Their answers are declarations, not
    independent authentication of the external data or chemical validity.

    Invalid policy inputs and failed checks return structured decisions.  A
    callback exception propagates, and already performed callback side effects
    cannot be undone. Callbacks are invoked only after structural checks pass.
    """
    def rejected(reason: str) -> SingleMacrocycleResult:
        return SingleMacrocycleResult("rejected", reason)

    if not isinstance(graph, UnitGraph):
        return rejected("invalid_graph")
    if not isinstance(roles, tuple) or any(not isinstance(item, EdgeRole) for item in roles):
        return rejected("invalid_role_sidecar")
    if not callable(edge_semantics) or not callable(graph_semantics):
        return rejected("missing_semantic_validator")

    if not graph.units:
        return rejected("empty_graph")
    # UnitGraph validates endpoints and prevents endpoint reuse, making each
    # complete unordered endpoint pair an unambiguous key for a graph edge.
    graph_edges = {frozenset((edge.first, edge.second)): edge for edge in graph.edges}
    assignments = {}
    supported = {"backbone", "head_to_tail", "disulfide_bridge"}
    for item in roles:
        if not isinstance(item.first, Endpoint) or not isinstance(item.second, Endpoint):
            return rejected("invalid_role_endpoints")
        if item.first == item.second:
            return rejected("invalid_role_endpoints")
        if type(item.role) is not str or item.role not in supported:
            return rejected("unsupported_role")
        key = frozenset((item.first, item.second))
        if key in assignments:
            return rejected("duplicate_role_assignment")
        if key not in graph_edges:
            return rejected("unknown_role_edge")
        assignments[key] = item.role
    if len(assignments) != len(graph_edges):
        return rejected("missing_role_assignment")

    if any(edge.first.unit == edge.second.unit for edge in graph.edges):
        return SingleMacrocycleResult("unsupported", "self_edge_peptide_semantics_unknown")

    closures = [(key, role) for key, role in assignments.items() if role != "backbone"]
    if len(closures) != 1:
        return rejected("closure_count_not_one")

    topology = analyze_topology(graph)
    if not topology.connected:
        return rejected("disconnected_graph")
    if topology.inter_unit_cycle_rank != 1:
        return rejected("inter_unit_cycle_rank_not_one")
    if not topology.has_peptide_cycle:
        return rejected("no_conservative_peptide_cycle")

    closure_key, closure_role = closures[0]
    remaining_edges = tuple(edge for edge in graph.edges
                            if frozenset((edge.first, edge.second)) != closure_key)
    if not analyze_topology(UnitGraph(graph.units, remaining_edges)).connected:
        return rejected("closure_edge_not_on_cycle")

    units = {unit.id: unit for unit in graph.units}
    for edge in graph.edges:
        role = assignments[frozenset((edge.first, edge.second))]
        answer = edge_semantics(units[edge.first.unit], edge.first.port,
                                units[edge.second.unit], edge.second.port,
                                edge.rule, role)
        if answer is not True:
            return rejected("edge_semantics_not_confirmed")
    if graph_semantics(graph, roles) is not True:
        return rejected("graph_semantics_not_confirmed")
    return SingleMacrocycleResult("accepted", "conditional_acceptance", closure_role)
