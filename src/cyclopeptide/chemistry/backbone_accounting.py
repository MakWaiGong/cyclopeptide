"""Read-only accounting for a caller-declared V1 N-to-C backbone.

This module is not connected to generation or molecular identity. The explicit
unit order and edge roles are assembly declarations, not evidence of chemical
identity, amide or disulfide chemistry, valence, stereochemistry, or geometry.
Matching an unordered edge to a pair of units does not establish which port is
N-terminal or C-terminal, or that the declared order agrees with the chemistry.
In particular, the chosen start of a head-to-tail cycle is not canonical.

All graph units must be residues because each unit is counted as one residue;
non-residue units cannot be assigned a residue count by this interface. No
minimum ring size is imposed beyond the stated structural constraints.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

from .single_macrocycle import EdgeRole
from .subgraph import Endpoint, UnitGraph


@dataclass(frozen=True)
class BackboneAccounting:
    """Counts and segments in the supplied assembly order, not an identity.

    For a disulfide closure, ``closure_positions`` is the pair of 1-based
    positions in N-to-C order. For head-to-tail closure it is None. Segment
    tuples contain unit IDs in N-to-C order and partition the entire backbone.
    """

    unit_ids: Tuple[str, ...]
    closure_role: str
    closure_positions: Optional[Tuple[int, int]]
    ring_unit_ids: Tuple[str, ...]
    n_tail_unit_ids: Tuple[str, ...]
    c_tail_unit_ids: Tuple[str, ...]
    ring_length: int
    n_tail_length: int
    c_tail_length: int


def account_backbone(
    graph: UnitGraph,
    n_to_c_unit_ids: Tuple[str, ...],
    roles: Tuple[EdgeRole, ...],
) -> BackboneAccounting:
    """Validate declared topology and count its ring and two tails.

    The caller must supply every graph unit exactly once in explicit N-to-C
    order and every graph edge exactly once in ``roles``, keyed by its complete
    unordered endpoint pair. The sole closure role must be ``head_to_tail``
    or ``disulfide_bridge``; all other edges must be ``backbone``. Backbone
    edges must be exactly the consecutive pairs in the supplied order, with no
    duplicates or extra edges. The head-to-tail closure joins the first and last
    units; the disulfide closure joins two distinct units, whose positions in
    that explicit order determine the ring and tail counts.

    No direction is inferred from graph tuple order, endpoint order, ports or
    IDs. The edge role and its endpoints are caller declarations; neither this
    structural check nor a successful result verifies the declared chemistry or
    the orientation of the ports. A trusted chemistry-aware check of the stated
    direction is still required before use in generation.
    A one-unit head-to-tail closure is structurally representable as an edge
    between different ports of that unit. Parallel unit-pair edges are permitted
    only when one is the required backbone edge and the other is the closure.
    This standalone accounting may represent cases that the existing
    single-macrocycle policy reports unsupported; neither result replaces the
    other policy or a chemical admission decision. All invalid or unsupported
    inputs raise ValueError; inputs are not modified.
    """
    if not isinstance(graph, UnitGraph):
        raise ValueError("graph must be a UnitGraph")
    if not isinstance(n_to_c_unit_ids, tuple) or not n_to_c_unit_ids:
        raise ValueError("N-to-C unit IDs must be a nonempty tuple")
    if any(not isinstance(unit_id, str) or not unit_id for unit_id in n_to_c_unit_ids):
        raise ValueError("N-to-C unit IDs must be nonempty strings")
    if len(set(n_to_c_unit_ids)) != len(n_to_c_unit_ids):
        raise ValueError("N-to-C unit IDs must not repeat")
    if set(n_to_c_unit_ids) != {unit.id for unit in graph.units}:
        raise ValueError("N-to-C unit IDs must cover exactly the graph units")
    if any(not unit.is_residue for unit in graph.units):
        raise ValueError("all graph units must be residues for residue accounting")
    if not isinstance(roles, tuple) or any(not isinstance(item, EdgeRole) for item in roles):
        raise ValueError("roles must be a tuple of EdgeRole instances")

    # Complete endpoint pairs identify edges without using edge or endpoint order.
    graph_edges = {frozenset((edge.first, edge.second)): edge for edge in graph.edges}
    assignments = {}
    for item in roles:
        if not isinstance(item.first, Endpoint) or not isinstance(item.second, Endpoint):
            raise ValueError("role must have two complete endpoints")
        if item.first == item.second:
            raise ValueError("role endpoints must be distinct")
        if type(item.role) is not str or item.role not in {
            "backbone", "head_to_tail", "disulfide_bridge"
        }:
            raise ValueError("unsupported edge role")
        key = frozenset((item.first, item.second))
        if key in assignments:
            raise ValueError("duplicate edge role assignment")
        if key not in graph_edges:
            raise ValueError("role references an unknown edge")
        assignments[key] = item.role
    if len(assignments) != len(graph.edges):
        raise ValueError("every graph edge must have exactly one role")

    closures = [graph_edges[key] for key, role in assignments.items() if role != "backbone"]
    if len(closures) != 1:
        raise ValueError("exactly one closure edge is required")
    closure = closures[0]
    closure_role = assignments[frozenset((closure.first, closure.second))]

    expected = {
        frozenset((left, right))
        for left, right in zip(n_to_c_unit_ids, n_to_c_unit_ids[1:])
    }
    backbone = [
        frozenset((graph_edges[key].first.unit, graph_edges[key].second.unit))
        for key, role in assignments.items() if role == "backbone"
    ]
    if len(backbone) != len(expected) or set(backbone) != expected:
        raise ValueError("backbone edges must be exactly the consecutive N-to-C pairs")

    if closure_role == "head_to_tail":
        if frozenset((closure.first.unit, closure.second.unit)) != frozenset(
            (n_to_c_unit_ids[0], n_to_c_unit_ids[-1])
        ):
            raise ValueError("head-to-tail closure must connect the first and last units")
        start, end = 0, len(n_to_c_unit_ids) - 1
        positions = None
    else:
        if closure.first.unit == closure.second.unit:
            raise ValueError("disulfide closure must connect two distinct units")
        index = {unit_id: i for i, unit_id in enumerate(n_to_c_unit_ids)}
        start, end = sorted((index[closure.first.unit], index[closure.second.unit]))
        positions = (start + 1, end + 1)

    n_tail = n_to_c_unit_ids[:start]
    ring = n_to_c_unit_ids[start:end + 1]
    c_tail = n_to_c_unit_ids[end + 1:]
    return BackboneAccounting(
        unit_ids=n_to_c_unit_ids,
        closure_role=closure_role,
        closure_positions=positions,
        ring_unit_ids=ring,
        n_tail_unit_ids=n_tail,
        c_tail_unit_ids=c_tail,
        ring_length=len(ring),
        n_tail_length=len(n_tail),
        c_tail_length=len(c_tail),
    )
