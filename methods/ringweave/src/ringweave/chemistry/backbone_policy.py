"""Compose V1 single-macrocycle admission with explicit backbone accounting.

The result is conditional on caller-supplied semantic declarations, not proof
of chemical validity. The supplied order is an assembly declaration, not a
canonical molecular identity; no IDs, graph, or roles are normalized.
"""

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

from .backbone_accounting import BackboneAccounting, account_backbone
from .single_macrocycle import (
    EdgeRole,
    EdgeSemanticValidator,
    GraphSemanticValidator,
    SingleMacrocycleResult,
    evaluate_single_macrocycle,
)
from .subgraph import UnitGraph


BackboneDirectionValidator = Callable[[UnitGraph, Tuple[str, ...], Tuple[EdgeRole, ...]], bool]


@dataclass(frozen=True)
class BackbonePolicyResult:
    """Conditional decision and, only on acceptance, declared-order counts.

    ``status`` and ``reason`` are machine-readable. ``macrocycle`` is the
    underlying decision; ``accounting`` is present only when all three
    semantic checks and both structural policies pass. Neither is a molecular
    identity or evidence that the supplied callbacks are scientifically sound.
    The result is not bound to a graph, role sidecar, templates, or validator
    version and must not be reused as an admission token for another graph.
    """

    status: str
    reason: str
    macrocycle: SingleMacrocycleResult
    accounting: Optional[BackboneAccounting] = None


def evaluate_backbone_policy(
    graph: UnitGraph,
    n_to_c_unit_ids: Tuple[str, ...],
    roles: Tuple[EdgeRole, ...],
    edge_semantics: EdgeSemanticValidator,
    graph_semantics: GraphSemanticValidator,
    backbone_direction: BackboneDirectionValidator,
) -> BackbonePolicyResult:
    """Apply both existing V1 policies and an explicit N-to-C direction check.

    ``account_backbone`` first validates the complete, unbranched N-to-C
    declaration and calculates head-to-tail or disulfide ring and tail counts.
    Its ValueError and any other exceptions propagate. This happens before any
    semantic callback. Next ``evaluate_single_macrocycle`` performs its own
    checks and invokes the explicitly supplied edge and graph validators. Its
    rejected/unsupported result is returned unchanged inside this result, with
    no accounting. Finally ``backbone_direction`` receives the very same
    ``graph``, ``n_to_c_unit_ids`` and ``roles`` objects and must confirm that
    the order and port directions agree with the caller's chemistry. Only the
    literal singleton True accepts; any other return rejects with reason
    ``backbone_direction_not_confirmed``. A non-callable direction validator
    raises ValueError before accounting or invoking any callback.

    The other validators have the same literal-True requirement and failure
    semantics as ``evaluate_single_macrocycle``. Every callback must be pure:
    graph and units are not protected from deliberate mutation, side effects
    cannot be rolled back, and callback exceptions propagate. Answers are
    unauthenticated declarations, not proof of chemistry, stereochemistry,
    geometry or a valid molecule. Self-edge cases retain the single-macrocycle
    policy's unsupported status when accounting permits reaching that policy.
    No ordering is inferred, rotated, reversed, or used to canonicalize identity.
    """
    if not callable(backbone_direction):
        raise ValueError("backbone_direction must be callable")

    accounting = account_backbone(graph, n_to_c_unit_ids, roles)
    macrocycle = evaluate_single_macrocycle(graph, roles, edge_semantics, graph_semantics)
    if macrocycle.status != "accepted":
        return BackbonePolicyResult(macrocycle.status, macrocycle.reason, macrocycle)
    if backbone_direction(graph, n_to_c_unit_ids, roles) is not True:
        return BackbonePolicyResult("rejected", "backbone_direction_not_confirmed", macrocycle)
    return BackbonePolicyResult("accepted", "conditional_acceptance", macrocycle, accounting)
