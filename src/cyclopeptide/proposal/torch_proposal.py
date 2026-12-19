"""A small differentiable graph/action scorer, not a chemical validity model.

The caller supplies the current *partial* UnitGraph, type IDs in graph.units
order, finite extra node features and a fixed-dimensional invariant environment
vector. The environment must come from the target interface alone (e.g. a
precomputed pooled pocket descriptor); it must not encode a clean peptide,
its endpoint, future actions, or the training label. Provenance and invariance
are caller obligations, not properties that can be inferred from numbers.

Candidates are (category, pointer) pairs. The pointer is either None or an
index into the current graph.units, never an index into a future graph. Category
zero is STOP and requires pointer=None; the caller owns all other semantics,
legality, transitions, and complete-graph validation. Duplicate pairs are
forbidden. Every graph edge contributes a message in both directions; port
occupancy is derived from the actual graph in each unit's declared port order.
The graph encoder does not encode edge connection rules or the port pairing
on each edge: it uses only unit adjacency and per-unit port occupancy. These
edge details can affect scores only if the caller supplies them in features.
No 3D rotational invariance of arbitrary supplied features is promised.
"""
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

from cyclopeptide.chemistry.subgraph import UnitGraph


@dataclass(frozen=True)
class Action:
    category: int
    pointer: Optional[int] = None


class TorchGraphProposal(nn.Module):
    """Score a single graph and variable-length set of candidate actions.

    Inputs: type_ids [N] int64, node_features [N,F] float, condition [C]
    float, legal_mask [A] bool; all tensors on the model's device and float
    dtype. The condition must be detached and is treated as read-only. Returns
    [A] logits with -inf for illegal actions; illegal actions are never scored.
    """
    def __init__(self, num_unit_types, num_action_categories, node_feature_dim,
                 condition_dim, max_ports, hidden_dim=32):
        super().__init__()
        dims = (num_unit_types, num_action_categories, node_feature_dim,
                condition_dim, max_ports, hidden_dim)
        if any(type(x) is not int for x in dims) or num_unit_types < 1 or num_action_categories < 1 or node_feature_dim < 0 or condition_dim < 0 or max_ports < 0 or hidden_dim < 1:
            raise ValueError("invalid model dimensions")
        self.num_unit_types = num_unit_types
        self.num_action_categories = num_action_categories
        self.node_feature_dim = node_feature_dim
        self.condition_dim = condition_dim
        self.max_ports = max_ports
        self.type_embedding = nn.Embedding(num_unit_types, hidden_dim)
        self.action_embedding = nn.Embedding(num_action_categories, hidden_dim)
        self.node_encoder = nn.Linear(hidden_dim + max_ports + node_feature_dim, hidden_dim)
        self.message = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.update = nn.Linear(2 * hidden_dim, hidden_dim)
        self.score = nn.Sequential(nn.Linear(3 * hidden_dim + condition_dim, hidden_dim),
                                   nn.Tanh(), nn.Linear(hidden_dim, 1))

    def forward(self, graph, type_ids, node_features, condition, candidates, legal_mask):
        if not isinstance(graph, UnitGraph):
            raise ValueError("graph must be a UnitGraph")
        n = len(graph.units)
        device = self.type_embedding.weight.device
        dtype = self.type_embedding.weight.dtype
        if not isinstance(type_ids, torch.Tensor) or type_ids.dtype != torch.long or type_ids.device != device or type_ids.shape != (n,):
            raise ValueError("type_ids must be int64 [N] on the model device")
        if bool(((type_ids < 0) | (type_ids >= self.num_unit_types)).any()):
            raise ValueError("unit type out of bounds")
        for tensor, shape, name in ((node_features, (n, self.node_feature_dim), "node_features"),
                                    (condition, (self.condition_dim,), "condition")):
            if not isinstance(tensor, torch.Tensor) or tensor.shape != shape or tensor.device != device or tensor.dtype != dtype or not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"{name} must be finite, correctly shaped and match the model device/dtype")
        if condition.requires_grad:
            raise ValueError("condition must be a detached external descriptor")
        if any(len(unit.ports) > self.max_ports for unit in graph.units):
            raise ValueError("unit has more than max_ports")
        if not isinstance(candidates, (tuple, list)) or not candidates:
            raise ValueError("candidates must be a nonempty list or tuple")
        if not isinstance(legal_mask, torch.Tensor) or legal_mask.dtype != torch.bool or legal_mask.device != device or legal_mask.shape != (len(candidates),) or not bool(legal_mask.any()):
            raise ValueError("legal_mask must be bool [A] with at least one legal action")
        seen = set()
        for action in candidates:
            if not isinstance(action, Action) or type(action.category) is not int or not 0 <= action.category < self.num_action_categories:
                raise ValueError("invalid action category")
            if action.pointer is not None and (type(action.pointer) is not int or not 0 <= action.pointer < n):
                raise ValueError("action pointer out of bounds")
            if action.category == 0 and action.pointer is not None:
                raise ValueError("STOP cannot point to a unit")
            if action in seen:
                raise ValueError("duplicate action")
            seen.add(action)
        lookup = {unit.id: i for i, unit in enumerate(graph.units)}
        ports = [{port: j for j, port in enumerate(unit.ports)} for unit in graph.units]
        occupancy = node_features.new_zeros((n, self.max_ports))
        sources, destinations = [], []
        for edge in graph.edges:
            a, b = lookup[edge.first.unit], lookup[edge.second.unit]
            occupancy[a, ports[a][edge.first.port]] = 1
            occupancy[b, ports[b][edge.second.port]] = 1
            sources.extend((a, b))
            destinations.extend((b, a))
        nodes = torch.tanh(self.node_encoder(torch.cat((self.type_embedding(type_ids), occupancy, node_features), dim=1)))
        aggregate = torch.zeros_like(nodes)
        if sources:
            src = torch.tensor(sources, dtype=torch.long, device=device)
            dst = torch.tensor(destinations, dtype=torch.long, device=device)
            aggregate = aggregate.index_add(0, dst, self._edge_messages(graph, nodes, ports, src))
        nodes = torch.tanh(self.update(torch.cat((nodes, aggregate), dim=1)))
        pooled = nodes.sum(dim=0) if n else self.type_embedding.weight.new_zeros(self.type_embedding.embedding_dim)
        legal_indices = legal_mask.nonzero(as_tuple=True)[0]
        selected = [candidates[i] for i in legal_indices.tolist()]
        categories = torch.tensor([a.category for a in selected], dtype=torch.long, device=device)
        zero = pooled.new_zeros(pooled.shape)
        pointed = torch.stack([zero if a.pointer is None else nodes[a.pointer] for a in selected])
        inputs = torch.cat((self.action_embedding(categories), pointed,
                            pooled.expand(len(selected), -1), condition.expand(len(selected), -1)), dim=1)
        values = self.score(inputs).squeeze(-1)
        if not bool(torch.isfinite(values).all()):
            raise ValueError("nonfinite legal logits")
        return values.new_full((len(candidates),), -torch.inf).index_copy(0, legal_indices, values)

    def _edge_messages(self, graph, nodes, ports, src):
        """Return directed edge messages in the order constructed in forward."""
        return self.message(nodes[src])


def masked_cross_entropy(logits, legal_mask, target):
    """Stable differentiable scalar CE for one legal candidate index.

    Duplicate candidates are rejected by the scorer; this function operates on
    already-validated logits. Masked entries may have arbitrary values and
    receive exactly zero gradient. Supports float16, bfloat16, float32 and
    float64 logits; a nonrepresentable loss is rejected.
    """
    if not isinstance(logits, torch.Tensor) or logits.ndim != 1 or not logits.is_floating_point() or logits.numel() == 0:
        raise ValueError("logits must be a nonempty floating vector")
    if logits.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("unsupported logits dtype")
    if not isinstance(legal_mask, torch.Tensor) or legal_mask.dtype != torch.bool or legal_mask.device != logits.device or legal_mask.shape != logits.shape or not bool(legal_mask.any()):
        raise ValueError("invalid legal mask")
    if type(target) is not int or not 0 <= target < logits.numel() or not bool(legal_mask[target]):
        raise ValueError("target must be a legal candidate index")
    legal_logits = logits[legal_mask]
    if not bool(torch.isfinite(legal_logits).all()):
        raise ValueError("legal logits must be finite")
    # Accumulate lower-precision inputs in float64, including differences that
    # could overflow in their input dtype. Keep the returned dtype unchanged.
    legal_target = int(legal_mask[:target].sum().item())
    work = legal_logits.to(torch.float64)
    target_logit = work[legal_target]
    others = torch.cat((work[:legal_target], work[legal_target + 1:]))
    if others.numel() == 0:
        loss = target_logit * 0
    else:
        # Isolate the target so softplus preserves tiny losses and gradients.
        # A detached shift avoids cancellation in the max class's gradient;
        # the shifted exponent sum includes 1 and cannot underflow to zero.
        shift = others.detach().max()
        log_other = torch.log(torch.exp(others - shift).sum())
        # A negative-infinite gap means an unrepresentably tiny loss; a
        # positive-infinite gap is rejected by the finite check below.
        loss = F.softplus((shift - target_logit) + log_other)
    loss = loss.to(logits.dtype)
    if not bool(torch.isfinite(loss)):
        raise ValueError("cross entropy exceeds finite range")
    return loss
