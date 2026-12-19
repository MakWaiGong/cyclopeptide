"""Single-partial-graph, edge-aware multi-head Transformer action scorer.

This is a scoring prototype, not a generator or a chemical validator. It uses
only the current graph, its caller-supplied type IDs and node features, and the
caller's declared precomputed target-interface descriptor. The model cannot
verify the descriptor's provenance, invariance, or absence of information about
the final peptide, future actions or labels. The caller must prevent such
leakage in *all* features and callbacks, including during teacher forcing.
Template names, ordered port slots, rule vocabulary and endpoint-order policy
are explicitly bound; no chemistry is inferred from their spelling. They do
not bind stereochemistry, residue flags, feature meanings or action meanings.

For destination i and each incoming directed edge j -> i, construct e_ji from
one-hot source and destination slots, one-hot rule, and a direction one-hot.
Each node also gets a separate self entry (j=i), with zero slot/rule fields and
the self direction. In ordered mode the two edge entries are forward (first to
second) and reverse; in undirected mode both have the undirected direction.
For each layer and head, independent linear maps of [h_i, h_j, e_ji] produce
q_ji, k_ji and v_ji of width d=hidden_dim/num_heads. Thus all three depend on
both nodes and edge identity; the self entry uses the same maps. Per i and head,
alpha_ji = softmax_j(dot(q_ji, k_ji)/sqrt(d)), over self and incoming entries.
Concatenated head sums are linearly projected, added to h_i and layer-normalized;
an independent two-linear GELU feed-forward block then has residual + norm.
Dot products and softmax accumulate in float64 and attention weights are
cast back to the model dtype. This local attention is not global all-pairs
attention; multiple layers expand the structural receptive field by one hop.

The initial node vector is tanh(linear([type embedding, port occupancy, supplied
features])). Sum pooling accumulates in float64 and rejects a nonfinite sum or
one not representable in model dtype; an empty graph uses a zero pooled vector.
The pooled vector, a pointed node or a zero vector, action embedding and the
condition feed a per-legal-action MLP. Unmasked entries alone are scored;
others are -inf. The supplied condition is detached but detachment proves no
leakage properties. The only built-in action structure is (category, pointer),
with category 0 / pointer None denoting STOP; two independent dynamic endpoint
pointers for a general ring-closing action cannot be represented losslessly by
this contract. The caller owns enumeration, masks, transitions, chemistry,
complete-graph checks and any interpretation of categories.

This file documents an architecture and information budget, not trained weights
or experimental results. The trajectory loss and inference adapter have a
compatible superclass/forward contract; the trajectory trainer also includes
an explicit structure-checking path for this class. Their integration, any
training, split, condition construction and evaluation have not been run here.
"""

import math

import torch
from torch import nn

from cyclopeptide.chemistry.subgraph import Edge, Endpoint, Unit, UnitGraph
from .torch_bound_proposal import TorchBoundGraphProposal
from .torch_proposal import Action


def _same_typed_value(left, right):
    """Compare metadata without treating bool as an integer or list as tuple."""
    if type(left) is not type(right):
        return False
    if type(right) is dict:
        return (left.keys() == right.keys() and
                all(_same_typed_value(left[key], value)
                    for key, value in right.items()))
    if type(right) is tuple:
        return (len(left) == len(right) and
                all(_same_typed_value(a, b) for a, b in zip(left, right)))
    return left == right


class _GraphAttentionLayer(nn.Module):
    """One local multi-head graph attention block; edges are per-entry inputs."""

    def __init__(self, hidden_dim, num_heads, edge_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        pair_dim = 2 * hidden_dim + edge_dim
        self.query = nn.Linear(pair_dim, hidden_dim)
        self.key = nn.Linear(pair_dim, hidden_dim)
        self.value = nn.Linear(pair_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, hidden_dim)
        self.norm_attention = nn.LayerNorm(hidden_dim)
        self.feed_forward = nn.Sequential(nn.Linear(hidden_dim, 4 * hidden_dim),
                                          nn.GELU(),
                                          nn.Linear(4 * hidden_dim, hidden_dim))
        self.norm_ff = nn.LayerNorm(hidden_dim)

    def forward(self, nodes, incoming):
        # Every list contains a self entry, so no softmax is over an empty set.
        outputs = []
        for destination, (sources, edge_features) in enumerate(incoming):
            neighbors = nodes[sources]
            target = nodes[destination].expand(len(sources), -1)
            pair = torch.cat((target, neighbors, edge_features), dim=1)
            shape = (len(sources), self.num_heads, self.head_dim)
            q = self.query(pair).reshape(shape)
            k = self.key(pair).reshape(shape)
            v = self.value(pair).reshape(shape)
            if not all(bool(torch.isfinite(t).all()) for t in (q, k, v)):
                raise ValueError("nonfinite attention projection")
            logits = (q.to(torch.float64) * k.to(torch.float64)).sum(dim=-1)
            logits = logits / math.sqrt(self.head_dim)
            if not bool(torch.isfinite(logits).all()):
                raise ValueError("nonfinite attention logits")
            weights = torch.softmax(logits, dim=0).to(nodes.dtype)
            outputs.append((weights.unsqueeze(-1) * v).sum(dim=0).reshape(-1))
        if not outputs:
            return nodes
        attended = self.output(torch.stack(outputs))
        nodes = self.norm_attention(nodes + attended)
        nodes = self.norm_ff(nodes + self.feed_forward(nodes))
        if not bool(torch.isfinite(nodes).all()):
            raise ValueError("nonfinite graph representation")
        return nodes


class TorchGraphTransformerProposal(TorchBoundGraphProposal):
    """Edge-aware Transformer with the existing single-graph proposal API.

    ``rules``, ``edge_order_semantics``, ``template_ports`` and
    ``template_type_ids`` have the same explicit, copied contracts as
    TorchBoundGraphProposal. ``num_layers`` and ``num_heads`` are positive
    integers; hidden_dim must be at least 2 and divisible by num_heads. A
    scalar hidden state would be constant after LayerNorm. All architectural
    dimensions and these vocabularies are persisted in extra state. Missing or
    incompatible metadata is rejected even in nested loads with strict=False,
    before this module's own parameters are copied. As in ordinary PyTorch,
    loading is not a transaction over a parent module or other tensor errors:
    discard an instance after a failed load because weights may have changed.
    With strict=False, missing or unexpected weights may still be accepted;
    callers must check the returned missing_keys and unexpected_keys. Matching
    metadata does not authenticate feature semantics or weight provenance.
    """

    def __init__(self, num_unit_types, num_action_categories, node_feature_dim,
                 condition_dim, max_ports, hidden_dim=32, *, rules,
                 edge_order_semantics, template_ports, template_type_ids,
                 num_layers, num_heads):
        if (type(num_layers) is not int or num_layers < 1 or
                type(num_heads) is not int or num_heads < 1 or
                type(hidden_dim) is not int or hidden_dim < 2 or
                hidden_dim % num_heads):
            raise ValueError("layers and heads must be positive; hidden_dim must be at least 2 and divisible by heads")
        super().__init__(num_unit_types, num_action_categories, node_feature_dim,
                         condition_dim, max_ports, hidden_dim, rules=rules,
                         edge_order_semantics=edge_order_semantics,
                         template_ports=template_ports,
                         template_type_ids=template_type_ids)
        # The parent establishes the interface, input and vocabulary bindings;
        # none of its message-passing modules participate in this architecture.
        del self.message, self.update, self.edge_encoder
        self.num_layers = num_layers
        self.num_heads = num_heads
        edge_dim = 2 * max_ports + len(self._rules) + 4
        self.layers = nn.ModuleList(_GraphAttentionLayer(hidden_dim, num_heads, edge_dim)
                                    for _ in range(num_layers))

    def get_extra_state(self):
        return {"version": "graph-transformer-v1", "rules": self._rules,
                "max_ports": self.max_ports,
                "edge_order_semantics": self._edge_order_semantics,
                "template_ports": self._ports_state,
                "template_type_ids": self._type_ids_state,
                "num_unit_types": self.num_unit_types,
                "num_action_categories": self.num_action_categories,
                "node_feature_dim": self.node_feature_dim,
                "condition_dim": self.condition_dim,
                "hidden_dim": self.type_embedding.embedding_dim,
                "num_layers": self.num_layers, "num_heads": self.num_heads}

    def _validate_edge_state(self, state):
        # The inherited _load_from_state_dict calls this before its own copies,
        # including for nested modules and irrespective of strict=False.
        if not _same_typed_value(state, self.get_extra_state()):
            raise RuntimeError("missing or incompatible graph Transformer metadata")

    def _validate_graph_inputs(self, graph, type_ids, node_features, condition):
        if (type(graph) is not UnitGraph or type(graph.units) is not tuple or
                type(graph.edges) is not tuple or
                any(type(unit) is not Unit for unit in graph.units) or
                any(type(edge) is not Edge or type(edge.first) is not Endpoint or
                    type(edge.second) is not Endpoint for edge in graph.edges)):
            raise ValueError("graph must contain exact UnitGraph, Unit, Edge and Endpoint values")
        # Revalidate structure, including unique units and single-use ports.
        UnitGraph(graph.units, graph.edges)
        n = len(graph.units)
        device, dtype = self.type_embedding.weight.device, self.type_embedding.weight.dtype
        if (type(type_ids) is not torch.Tensor or type_ids.dtype != torch.long or
                type_ids.device != device or type_ids.shape != (n,)):
            raise ValueError("type_ids must be int64 [N] on the model device")
        ports_by_template = dict(self._ports_state)
        types_by_template = dict(self._type_ids_state)
        for unit, type_id in zip(graph.units, type_ids.tolist()):
            if (type(unit.id) is not str or type(unit.template) is not str or
                    unit.template not in ports_by_template or type(unit.ports) is not tuple or
                    any(type(port) is not str for port in unit.ports) or
                    unit.ports != ports_by_template[unit.template] or
                    type_id != types_by_template[unit.template]):
                raise ValueError("unit template, ordered port slots or type ID mismatch")
        for tensor, shape, name in ((node_features, (n, self.node_feature_dim), "node_features"),
                                    (condition, (self.condition_dim,), "condition")):
            if (not isinstance(tensor, torch.Tensor) or tensor.shape != shape or
                    tensor.device != device or tensor.dtype != dtype or
                    not bool(torch.isfinite(tensor).all())):
                raise ValueError(f"{name} must be finite and match model shape, device and dtype")
        if condition.requires_grad:
            raise ValueError("condition must be a detached external descriptor")
        return n, device, dtype

    def forward(self, graph, type_ids, node_features, condition, candidates, legal_mask):
        # Preserve the original graph/input-before-candidates error precedence;
        # encode_graph validates again when called as an independent entry point.
        n, device, _ = TorchGraphTransformerProposal._validate_graph_inputs(
            self, graph, type_ids, node_features, condition)
        if not isinstance(candidates, (tuple, list)) or not candidates:
            raise ValueError("candidates must be a nonempty list or tuple")
        if (not isinstance(legal_mask, torch.Tensor) or legal_mask.dtype != torch.bool or
                legal_mask.device != device or legal_mask.shape != (len(candidates),) or
                not bool(legal_mask.any())):
            raise ValueError("legal_mask must be bool [A] with at least one legal action")
        seen = set()
        for action in candidates:
            if (type(action) is not Action or type(action.category) is not int or
                    not 0 <= action.category < self.num_action_categories or
                    (action.pointer is not None and
                     (type(action.pointer) is not int or not 0 <= action.pointer < n)) or
                    (action.category == 0 and action.pointer is not None)):
                raise ValueError("invalid action category or pointer")
            if action in seen:
                raise ValueError("duplicate action")
            seen.add(action)

        nodes, pooled = TorchGraphTransformerProposal.encode_graph(
            self, graph, type_ids, node_features, condition)
        legal_indices = legal_mask.nonzero(as_tuple=True)[0]
        selected = [candidates[i] for i in legal_indices.tolist()]
        categories = torch.tensor([action.category for action in selected],
                                  dtype=torch.long, device=device)
        zero = pooled.new_zeros(pooled.shape)
        pointed = torch.stack([zero if action.pointer is None else nodes[action.pointer]
                               for action in selected])
        inputs = torch.cat((self.action_embedding(categories), pointed,
                            pooled.expand(len(selected), -1),
                            condition.expand(len(selected), -1)), dim=1)
        values = self.score(inputs).squeeze(-1)
        if not bool(torch.isfinite(values).all()):
            raise ValueError("nonfinite legal logits")
        return values.new_full((len(candidates),), -torch.inf).index_copy(0, legal_indices, values)

    def encode_graph(self, graph, type_ids, node_features, condition):
        """Encode the current graph as node [N, H] and pooled [H] tensors.

        Returned tensors retain their autograd connections when available. For an
        empty graph the pooled vector is a model-dtype zero, as in forward.
        Condition is validated for the scorer contract but does not influence
        these representations; it is used only by the final scoring head.
        This interface does not validate chemistry or feature provenance.
        Overriding this method or the validation helper to alter the inherited
        forward path is not part of the original proposal contract; forward
        uses this class's implementations directly.
        """
        n, device, dtype = TorchGraphTransformerProposal._validate_graph_inputs(
            self, graph, type_ids, node_features, condition)
        lookup = {unit.id: i for i, unit in enumerate(graph.units)}
        slots = [{port: i for i, port in enumerate(unit.ports)} for unit in graph.units]
        occupancy = node_features.new_zeros((n, self.max_ports))
        # Each tuple is (source index, source slot, destination slot, rule, direction).
        entries = [[(i, None, None, None, 3)] for i in range(n)]
        rule_ids = {rule: i for i, rule in enumerate(self._rules)}
        for edge in graph.edges:
            if (type(edge.rule) is not str or edge.rule not in rule_ids or
                    any(type(endpoint.unit) is not str or type(endpoint.port) is not str
                        for endpoint in (edge.first, edge.second))):
                raise ValueError("unknown rule or invalid endpoint")
            a, b = lookup[edge.first.unit], lookup[edge.second.unit]
            pa, pb = slots[a][edge.first.port], slots[b][edge.second.port]
            occupancy[a, pa] = 1
            occupancy[b, pb] = 1
            forward = 0 if self._edge_order_semantics == "ordered" else 2
            reverse = 1 if self._edge_order_semantics == "ordered" else 2
            entries[b].append((a, pa, pb, rule_ids[edge.rule], forward))
            entries[a].append((b, pb, pa, rule_ids[edge.rule], reverse))

        edge_dim = 2 * self.max_ports + len(self._rules) + 4
        incoming = []
        for group in entries:
            features = node_features.new_zeros((len(group), edge_dim))
            for row, (_, source_slot, destination_slot, rule, direction) in enumerate(group):
                if rule is not None:
                    features[row, source_slot] = 1
                    features[row, self.max_ports + destination_slot] = 1
                    features[row, 2 * self.max_ports + rule] = 1
                features[row, 2 * self.max_ports + len(self._rules) + direction] = 1
            incoming.append((torch.tensor([item[0] for item in group], dtype=torch.long,
                                          device=device), features))
        nodes = torch.tanh(self.node_encoder(torch.cat((self.type_embedding(type_ids),
                                                       occupancy, node_features), dim=1)))
        for layer in self.layers:
            nodes = layer(nodes, incoming)
        if n:
            pooled_wide = nodes.to(torch.float64).sum(dim=0)
            if not bool(torch.isfinite(pooled_wide).all()):
                raise ValueError("nonfinite pooled graph representation")
            pooled = pooled_wide.to(dtype)
            if not bool(torch.isfinite(pooled).all()):
                raise ValueError("pooled graph representation exceeds model dtype")
        else:
            pooled = self.type_embedding.weight.new_zeros(self.type_embedding.embedding_dim)
        return nodes, pooled
