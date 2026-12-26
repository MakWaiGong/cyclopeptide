"""Conservative unit-graph topology admission, not chemical validation.

Only explicit ``UnitGraph.edges`` are examined.  An edge between different
units is an inter-unit link; parallel links with distinct ports are distinct
edges, so two such links form a cycle.  A self-edge joins two *different*
ports of the same unit: it is an explicit link, not an implicit template
atom ring.  It contributes one to the full graph cycle rank, but is excluded
from the conservative peptide-cycle criterion, which requires a cycle made
entirely of inter-unit links and containing a residue unit.

In particular, having a residue somewhere in a connected component containing
a cycle is insufficient: the residue must itself lie on that cycle.  This
deliberately conservative condition may reject valid single-unit cyclizations.
Connectivity and cycle rank are topological only: neither port compatibility,
atom expansion, valence, stereochemistry, nor 3-D closure is validated here.
"""

from dataclasses import dataclass
from typing import Tuple

from .subgraph import UnitGraph


@dataclass(frozen=True)
class ComponentTopology:
    """One maximal connected component, including isolated units.

    Ranks are independent-cycle counts, not counts of all simple cycles.
    ``cycle_rank`` includes self-edges; ``inter_unit_cycle_rank`` does not.
    Unit IDs appear in the original graph's unit order.
    """

    unit_ids: Tuple[str, ...]
    edge_count: int
    self_edge_count: int
    cycle_rank: int
    inter_unit_cycle_rank: int
    has_peptide_cycle: bool


@dataclass(frozen=True)
class TopologyResult:
    """Topology evidence and its deliberately limited admission decision.

    ``connected`` is false for the empty graph. ``has_peptide_cycle`` reports
    evidence even for disconnected graphs; ``admitted`` requires both a
    nonempty connected graph and such evidence. Component order follows the
    first unit of each component in the input order.
    """

    components: Tuple[ComponentTopology, ...]
    connected: bool
    cycle_rank: int
    inter_unit_cycle_rank: int
    has_peptide_cycle: bool
    admitted: bool


def analyze_topology(graph: UnitGraph) -> TopologyResult:
    """Analyze a validated UnitGraph in O(|units| + |edges|) time and space.

    For each component, full multigraph rank is E - V + 1, and inter-unit
    rank is E - self_edges - V + 1.  A residue lies on an inter-unit cycle
    exactly when it is incident to an inter-unit non-bridge edge.  An
    iterative low-link traversal identifies bridges by edge identity rather
    than by neighboring vertex, which is essential for parallel links.

    Raises ValueError for a non-UnitGraph input. Structural unit/endpoint/port
    validation is performed by UnitGraph construction, not duplicated here.
    """
    if not isinstance(graph, UnitGraph):
        raise ValueError("graph must be a UnitGraph instance")

    n = len(graph.units)
    index = {unit.id: i for i, unit in enumerate(graph.units)}
    adjacency = [[] for _ in range(n)]
    endpoints = []
    for edge_id, edge in enumerate(graph.edges):
        a, b = index[edge.first.unit], index[edge.second.unit]
        endpoints.append((a, b))
        if a != b:
            adjacency[a].append((b, edge_id))
            adjacency[b].append((a, edge_id))

    discovered = [-1] * n
    low = [0] * n
    component_of = [-1] * n
    bridges = set()
    component_count = 0
    clock = 0
    for root in range(n):
        if discovered[root] != -1:
            continue
        component = component_count
        component_count += 1
        discovered[root] = low[root] = clock
        clock += 1
        component_of[root] = component
        # Each frame stores vertex, parent vertex, parent edge and next index.
        stack = [[root, -1, -1, 0]]
        while stack:
            vertex, parent, parent_edge, next_index = stack[-1]
            if next_index == len(adjacency[vertex]):
                stack.pop()
                if parent != -1:
                    if low[vertex] > discovered[parent]:
                        bridges.add(parent_edge)
                    low[parent] = min(low[parent], low[vertex])
                continue
            neighbor, edge_id = adjacency[vertex][next_index]
            stack[-1][3] += 1
            if edge_id == parent_edge:
                continue
            if discovered[neighbor] == -1:
                discovered[neighbor] = low[neighbor] = clock
                clock += 1
                component_of[neighbor] = component
                stack.append([neighbor, vertex, edge_id, 0])
            else:
                low[vertex] = min(low[vertex], discovered[neighbor])

    unit_ids = [[] for _ in range(component_count)]
    edge_counts = [0] * component_count
    self_counts = [0] * component_count
    peptide = [False] * component_count
    for i, unit in enumerate(graph.units):
        unit_ids[component_of[i]].append(unit.id)
    for edge_id, (a, b) in enumerate(endpoints):
        component = component_of[a]
        edge_counts[component] += 1
        if a == b:
            self_counts[component] += 1
        elif edge_id not in bridges and (graph.units[a].is_residue or graph.units[b].is_residue):
            peptide[component] = True

    components = tuple(
        ComponentTopology(tuple(unit_ids[i]), edge_counts[i], self_counts[i],
                          edge_counts[i] - len(unit_ids[i]) + 1,
                          edge_counts[i] - self_counts[i] - len(unit_ids[i]) + 1,
                          peptide[i])
        for i in range(component_count)
    )
    connected = component_count == 1
    has_peptide_cycle = any(peptide)
    return TopologyResult(components, connected,
                          sum(c.cycle_rank for c in components),
                          sum(c.inter_unit_cycle_rank for c in components),
                          has_peptide_cycle, connected and has_peptide_cycle)
