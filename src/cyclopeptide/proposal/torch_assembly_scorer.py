"""Learned two-endpoint assembly logits; no sampling or chemistry validation.

The caller explicitly supplies the exact encoder object; it is registered as a
child, not copied. Optimizers, mode changes, device/dtype moves and checkpoint
loads affecting this scorer also affect that shared object. Coordinate ownership
with every other user of the encoder. No encoder parameters are frozen or changed
by construction. A separate adapter can supply it to the assembly sampler;
integration remains explicit rather than automatic.

The encoder's graph messages do not see stereovariant, N/C, edge-role or
role/port-slot embeddings: these are added *after* encoding to each node, then
passed through a learned nonlinear node projection before sum pooling. This
permits contextual interactions but does not guarantee an injective encoding.
N/C and edge roles are declarations, not proof of chemical direction or role.
The encoder and this scorer use float64 intermediates, requiring backend float64
support; some backends, including MPS, may not support these operations.
The supplied external
features and detached condition have unauthenticated provenance and may leak
future information. Template, stereochemistry, port, rule and role bindings do
not establish chemistry or candidate completeness. STOP only requires a closure;
the sampler is responsible for terminal policy checks.

Checkpoint metadata is checked before this module or its children copy weights,
even under strict=False. Loading an entire module tree is not transactional:
other modules may already have changed on failure. Discard/reload affected models
as appropriate. Under strict=False callers must inspect missing_keys and
unexpected_keys; metadata does not authenticate weights or feature provenance.
If a parent registers the same encoder first under another path, it may have
already changed before this scorer's preflight fails; multiple aliases may also
overwrite it in sequence. Before use, inspect complete loaded weights and alias
conflicts, and discard affected objects after a failed load. This scorer's
preflight is not a parent-level transaction.
The attention-layout check covers declared layer count, class and head widths;
it does not authenticate weights, prevent monkeypatching or validate every
mutable runtime attribute.

An explicitly undirected closure is reoriented only in the encoder input graph
according to the state's declared N-to-C unit order; the actual state is never
changed. This equivalence is appropriate only when the declared policy really
is symmetric; callbacks and their semantics are not authenticated. Calling the
class's encoder method directly bypasses the encoder root module's forward
hooks, while child-module hooks may still run; callers must trust and audit hooks.
The scorer similarly calls individual head layers rather than the Sequential
container, so container hooks are bypassed but individual layer hooks can run.
"""

from collections.abc import Mapping
from copy import deepcopy

import torch
from torch import nn

from cyclopeptide.chemistry.subgraph import Edge, Endpoint, Unit, UnitGraph
from .assembly_proposal import StopAssembly
from .backbone_assembly import (
    AppendResidue, AssemblyActionError, AssemblyState, CloseMacrocycle,
    apply_assembly_action,
)
from .torch_graph_transformer import (
    TorchGraphTransformerProposal, _GraphAttentionLayer, _same_typed_value,
)


_ROLES = ("backbone", "head_to_tail", "disulfide_bridge")
_CLOSURE_ROLES = _ROLES[1:]


def _check_encoder_layout(encoder):
    """Check the declared per-layer attention layout without changing it."""
    h = getattr(getattr(encoder, "type_embedding", None), "embedding_dim", None)
    layers = getattr(encoder, "num_layers", None)
    heads = getattr(encoder, "num_heads", None)
    blocks = getattr(encoder, "layers", None)
    if (type(h) is not int or h < 2 or type(layers) is not int or layers < 1 or
            type(heads) is not int or heads < 1 or h % heads or
            type(blocks) is not nn.ModuleList or len(blocks) != layers):
        raise RuntimeError("incompatible graph Transformer attention layout")
    seen_layers = set()
    for layer in blocks:
        if (type(layer) is not _GraphAttentionLayer or
                id(layer) in seen_layers or
                type(getattr(layer, "hidden_dim", None)) is not int or layer.hidden_dim != h or
                type(getattr(layer, "num_heads", None)) is not int or layer.num_heads != heads or
                type(getattr(layer, "head_dim", None)) is not int or layer.head_dim != h // heads):
            raise RuntimeError("incompatible graph Transformer attention layer")
        seen_layers.add(id(layer))
    # The trainer's analogous audit additionally mandates CPU and training
    # assumptions; keep this focused check independent of the training loop.
    identities, storages = set(), set()
    for _, parameter in encoder.named_parameters(remove_duplicate=False):
        if id(parameter) in identities:
            raise RuntimeError("shared encoder parameter identity")
        identities.add(id(parameter))
        try:
            storage = parameter.untyped_storage()
            pointer = storage.data_ptr()
            size = storage.nbytes()
        except (RuntimeError, NotImplementedError, AttributeError) as exc:
            raise RuntimeError("encoder parameter storage cannot be checked") from exc
        if size:
            if not pointer:
                raise RuntimeError("encoder parameter storage cannot be checked")
            key = (parameter.device, pointer)
            if key in storages:
                raise RuntimeError("shared encoder parameter storage")
            storages.add(key)


def _pairs(value, name):
    if isinstance(value, Mapping):
        entries = value.items()
    elif type(value) is tuple:
        entries = value
    else:
        raise ValueError(f"{name} must be a mapping or tuple of pairs")
    result = {}
    for pair in entries:
        if type(pair) not in (tuple, list) or len(pair) != 2:
            raise ValueError(f"invalid {name} entry")
        key, val = pair
        if (type(key) is not tuple or len(key) != 2 or
                any(type(part) is not str for part in key)):
            raise ValueError(f"invalid {name} key")
        if key in result:
            raise ValueError(f"duplicate {name} key")
        result[key] = val
    if not result:
        raise ValueError(f"{name} must not be empty")
    return result


class TorchAssemblyActionScorer(nn.Module):
    """Score exact assembly candidates using two independently addressed ends.

    Args:
        encoder: Exact TorchGraphTransformerProposal instance, shared by identity.
        stereovariant_ids: Nonempty mapping (template, stereochemistry) -> unique
            contiguous IDs 0..V-1. Empty stereochemistry is an explicit key.
        closure_policies: Nonempty mapping (encoder rule, closure role) to
            'ordered' or 'undirected'. No policy is inferred for missing pairs.
        head_hidden_dim: Positive hidden width of the shared two-layer MLP.

    Inputs use encoder shapes: type_ids [N], node_features [N,F], condition [C],
    candidate sequence [A], bool mask [A]. All candidates, even masked ones,
    must be well-formed, bound and unique, with existing endpoints free and valid.
    Structurally illegal but otherwise well-formed candidates may be masked;
    a mask claiming one is legal is rejected. An undirected closure and its
    reverse cannot coexist anywhere in the candidate sequence. Only legal
    actions are passed to the head; others return negative infinity.

    The head input width is 4H + 2P + R + 6 + C: augmented first and second
    nodes, append-only bound type embedding, augmented pooled graph, two port
    one-hots, rule one-hot, kind and role one-hots, and condition. For append,
    second node is its new-unit variant embedding; close uses the second current
    node; absent fields are zero. Ordered closure preserves endpoint order;
    undirected closure averages the shared head on both endpoint arrangements.
    Node augmentation adds the variant, declared N and C marker embeddings and
    a sum of incident role and joint role/port-slot embeddings. A one-unit state
    gets both N and C. A learned affine projection and tanh then act on each
    augmented node before pooling; this is not guaranteed to be injective. The
    role is matched to an edge by its complete endpoint
    pair, not tuple position. A zero max_ports uses an unused embedding slot.
    """

    def __init__(self, encoder, *, stereovariant_ids, closure_policies,
                 head_hidden_dim):
        super().__init__()
        if type(encoder) is not TorchGraphTransformerProposal:
            raise ValueError("encoder must be an exact TorchGraphTransformerProposal")
        _check_encoder_layout(encoder)
        if type(head_hidden_dim) is not int or head_hidden_dim < 1:
            raise ValueError("head_hidden_dim must be a positive integer")
        variants = _pairs(stereovariant_ids, "stereovariant_ids")
        templates = dict(encoder._ports_state)
        if any(not template or template not in templates
               for template, stereo in variants):
            raise ValueError("variant template must be bound by the encoder")
        ids = list(variants.values())
        if (any(type(i) is not int for i in ids) or
                set(ids) != set(range(len(ids)))):
            raise ValueError("variant IDs must be unique contiguous integers from zero")
        policies = _pairs(closure_policies, "closure_policies")
        for (rule, role), policy in policies.items():
            if (rule not in encoder._rules or role not in _CLOSURE_ROLES or
                    type(policy) is not str or policy not in ("ordered", "undirected")):
                raise ValueError("invalid closure rule, role or order policy")
        self.encoder = encoder
        # Copy metadata only, never the encoder or its parameters.
        self._encoder_state = deepcopy(encoder.get_extra_state())
        self._variants = tuple(sorted(variants.items(), key=lambda pair: pair[1]))
        self._policies = tuple(((rule, role), policies[(rule, role)])
                               for rule in encoder._rules for role in _CLOSURE_ROLES
                               if (rule, role) in policies)
        self.head_hidden_dim = head_hidden_dim
        self.hidden_dim = encoder.type_embedding.embedding_dim
        self.input_dim = (4 * self.hidden_dim + 2 * encoder.max_ports +
                          len(encoder._rules) + 6 + encoder.condition_dim)
        device = encoder.type_embedding.weight.device
        dtype = encoder.type_embedding.weight.dtype
        self.variant_embedding = nn.Embedding(len(variants), self.hidden_dim).to(device=device, dtype=dtype)
        self.terminal_embedding = nn.Embedding(2, self.hidden_dim).to(device=device, dtype=dtype)
        self.edge_role_embedding = nn.Embedding(len(_ROLES), self.hidden_dim).to(device=device, dtype=dtype)
        self.role_slot_stride = max(1, encoder.max_ports)
        self.edge_role_slot_embedding = nn.Embedding(
            len(_ROLES) * self.role_slot_stride, self.hidden_dim
        ).to(device=device, dtype=dtype)
        self.node_context = nn.Linear(self.hidden_dim, self.hidden_dim).to(device=device, dtype=dtype)
        self.head = nn.Sequential(nn.Linear(self.input_dim, head_hidden_dim),
                                  nn.Tanh(), nn.Linear(head_hidden_dim, 1)).to(device=device, dtype=dtype)

    def get_extra_state(self):
        _check_encoder_layout(self.encoder)
        expected_stride = max(1, self.encoder.max_ports)
        embedding = self.edge_role_slot_embedding
        if (type(self.role_slot_stride) is not int or self.role_slot_stride != expected_stride or
                type(embedding) is not nn.Embedding or
                embedding.num_embeddings != len(_ROLES) * expected_stride or
                embedding.embedding_dim != self.hidden_dim or
                tuple(embedding.weight.shape) != (len(_ROLES) * expected_stride, self.hidden_dim) or
                type(self.node_context) is not nn.Linear or
                self.node_context.in_features != self.hidden_dim or
                self.node_context.out_features != self.hidden_dim):
            raise RuntimeError("incompatible assembly scorer sidecar layout")
        if not _same_typed_value(self.encoder.get_extra_state(), self._encoder_state):
            raise RuntimeError("shared encoder metadata changed")
        return {"version": "assembly-action-v1", "encoder": deepcopy(self._encoder_state),
                "stereovariant_ids": self._variants, "closure_policies": self._policies,
                "node_sidecar_schema": "variant-ends-role-slots-linear-tanh-v3",
                "encoder_graph_schema": "undirected-closure-n-to-c-v1",
                "terminal_markers": ("N", "C"), "edge_roles": _ROLES,
                "role_slot_stride": self.role_slot_stride,
                "hidden_dim": self.hidden_dim, "head_hidden_dim": self.head_hidden_dim,
                "input_dim": self.input_dim}

    def _validate_metadata(self, value):
        if not _same_typed_value(value, self.get_extra_state()):
            raise RuntimeError("missing or incompatible assembly scorer metadata")
        if not _same_typed_value(self.encoder.get_extra_state(), self._encoder_state):
            raise RuntimeError("shared encoder metadata changed")

    def set_extra_state(self, state):
        self._validate_metadata(state)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        self._validate_metadata(state_dict.get(prefix + "_extra_state"))
        if not _same_typed_value(state_dict.get(prefix + "encoder._extra_state"),
                                 self._encoder_state):
            raise RuntimeError("missing or incompatible shared encoder metadata")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def forward(self, state, type_ids, node_features, condition, candidates, legal_mask):
        if type(state) is not AssemblyState:
            raise ValueError("state must be an exact AssemblyState")
        # State errors propagate and are never converted into action masks.
        AssemblyState(state.graph, state.n_to_c_unit_ids, state.roles)
        self._validate_metadata(self.get_extra_state())
        graph = state.graph
        device = self.encoder.type_embedding.weight.device
        dtype = self.encoder.type_embedding.weight.dtype
        for parameter in self.parameters():
            if parameter.device != device or parameter.dtype != dtype:
                raise ValueError("all scorer and shared encoder parameters must match device and dtype")
        if not isinstance(candidates, (tuple, list)) or not candidates:
            raise ValueError("candidates must be a nonempty list or tuple")
        if (not isinstance(legal_mask, torch.Tensor) or legal_mask.dtype != torch.bool or
                legal_mask.device != device or legal_mask.shape != (len(candidates),) or
                not bool(legal_mask.any())):
            raise ValueError("legal_mask must be bool [A] on model device with a legal action")
        variants = dict(self._variants)
        templates = dict(self.encoder._ports_state)
        types = dict(self.encoder._type_ids_state)
        policies = dict(self._policies)
        lookup = {unit.id: i for i, unit in enumerate(graph.units)}
        used = {endpoint for edge in graph.edges for endpoint in (edge.first, edge.second)}

        def variant(unit):
            if (type(unit) is not Unit or type(unit.id) is not str or not unit.id or
                    type(unit.template) is not str or unit.template not in templates or
                    type(unit.stereochemistry) is not str or type(unit.ports) is not tuple or
                    type(unit.is_residue) is not bool or
                    unit.ports != templates[unit.template] or
                    (unit.template, unit.stereochemistry) not in variants):
                raise ValueError("unit template, ports or stereovariant binding mismatch")
            Unit(unit.id, unit.template, unit.stereochemistry, unit.ports, unit.is_residue)
            return variants[(unit.template, unit.stereochemistry)]

        variant_ids = [variant(unit) for unit in graph.units]

        def endpoint_slot(endpoint, unit):
            if (type(endpoint) is not Endpoint or type(endpoint.unit) is not str or
                    type(endpoint.port) is not str or endpoint.unit != unit.id or
                    endpoint.port not in unit.ports):
                raise ValueError("invalid endpoint or endpoint-to-unit binding")
            return unit.ports.index(endpoint.port)

        def existing(endpoint):
            if (type(endpoint) is not Endpoint or type(endpoint.unit) is not str or
                    type(endpoint.port) is not str or endpoint.unit not in lookup):
                raise ValueError("endpoint must reference a current unit")
            unit = graph.units[lookup[endpoint.unit]]
            slot = endpoint_slot(endpoint, unit)
            if endpoint in used:
                raise ValueError("endpoint must be free")
            return lookup[endpoint.unit], slot

        seen, undirected = set(), set()
        records = []
        mask = legal_mask.tolist()
        closed = any(role.role != "backbone" for role in state.roles)
        for action, legal in zip(candidates, mask):
            if type(action) not in (AppendResidue, CloseMacrocycle, StopAssembly):
                raise ValueError("unsupported exact assembly action")
            if type(action) is StopAssembly:
                record = (2, None, None, None, None, None, None, None, False)
                if legal and not closed:
                    raise ValueError("legal STOP requires a closure")
            elif type(action) is AppendResidue:
                vid = variant(action.unit)
                a, pa = existing(action.c_endpoint)
                pb = endpoint_slot(action.new_endpoint, action.unit)
                if type(action.rule) is not str or action.rule not in self.encoder._rules:
                    raise ValueError("append rule must be bound by encoder")
                record = (0, a, pa, None, pb, action.rule, "backbone", vid, False)
            else:
                a, pa = existing(action.first)
                b, pb = existing(action.second)
                if (type(action.rule) is not str or type(action.role) is not str or
                        (action.rule, action.role) not in policies):
                    raise ValueError("closure rule and role require an explicit policy")
                symmetric = policies[(action.rule, action.role)] == "undirected"
                if symmetric:
                    key = (action.rule, action.role, frozenset((action.first, action.second)))
                    if key in undirected:
                        raise ValueError("duplicate undirected closure")
                    undirected.add(key)
                record = (1, a, pa, b, pb, action.rule, action.role, None, symmetric)
            try:
                if action in seen:
                    raise ValueError("duplicate action")
                seen.add(action)
            except TypeError:
                raise ValueError("action must be hashable") from None
            if type(action) is not StopAssembly:
                try:
                    apply_assembly_action(state, action)
                except AssemblyActionError:
                    if legal:
                        raise ValueError("legal mask includes structurally illegal action") from None
            records.append(record)

        # Validate the original graph before constructing any normalized view,
        # so the view cannot hide malformed graph members or tensor inputs.
        TorchGraphTransformerProposal._validate_graph_inputs(
            self.encoder, graph, type_ids, node_features, condition)
        roles_by_endpoints = {
            frozenset((item.first, item.second)): item.role for item in state.roles
        }
        order = {unit_id: i for i, unit_id in enumerate(state.n_to_c_unit_ids)}
        encoded_edges = []
        for edge in graph.edges:
            role = roles_by_endpoints[frozenset((edge.first, edge.second))]
            if role != "backbone":
                policy = policies.get((edge.rule, role))
                if policy is None:
                    raise ValueError("existing closure requires an explicit rule/role policy")
                if policy == "undirected" and order[edge.first.unit] > order[edge.second.unit]:
                    edge = Edge(edge.second, edge.first, edge.rule)
            encoded_edges.append(edge)
        encoder_graph = UnitGraph(graph.units, tuple(encoded_edges))
        nodes, encoder_pooled = TorchGraphTransformerProposal.encode_graph(
            self.encoder, encoder_graph, type_ids, node_features, condition)
        n, h = len(graph.units), self.hidden_dim
        if (nodes.shape != (n, h) or encoder_pooled.shape != (h,) or
                nodes.device != device or encoder_pooled.device != device or
                nodes.dtype != dtype or encoder_pooled.dtype != dtype or
                not bool(torch.isfinite(nodes).all()) or
                not bool(torch.isfinite(encoder_pooled).all())):
            raise ValueError("invalid encoder output")
        indices = torch.tensor(variant_ids, dtype=torch.long, device=device)
        nodes = nodes + self.variant_embedding(indices)
        # Revalidated roles identify edges by both complete endpoints. Do not
        # infer role from edge order, rule spelling or endpoint/unit identity.
        edges = {frozenset((edge.first, edge.second)): edge for edge in graph.edges}
        incident = [[] for _ in graph.units]
        for assignment in state.roles:
            edge = edges[frozenset((assignment.first, assignment.second))]
            role_index = _ROLES.index(assignment.role)
            for endpoint in (edge.first, edge.second):
                index = lookup[endpoint.unit]
                slot = endpoint_slot(endpoint, graph.units[index])
                incident[index].append((role_index, slot))
        enriched = []
        for i, unit in enumerate(graph.units):
            node = nodes[i]
            if unit.id == state.n_to_c_unit_ids[0]:
                node = node + self.terminal_embedding.weight[0]
            if unit.id == state.n_to_c_unit_ids[-1]:
                node = node + self.terminal_embedding.weight[1]
            for role_index, slot in incident[i]:
                node = node + self.edge_role_embedding.weight[role_index]
                node = node + self.edge_role_slot_embedding.weight[
                    role_index * self.role_slot_stride + slot]
            enriched.append(node)
        nodes = torch.stack(enriched)
        nodes = self.node_context(nodes)
        if not bool(torch.isfinite(nodes).all()):
            raise ValueError("nonfinite node context projection")
        nodes = torch.tanh(nodes)
        pooled = nodes.to(torch.float64).sum(dim=0).to(dtype)
        if not bool(torch.isfinite(nodes).all()) or not bool(torch.isfinite(pooled).all()):
            raise ValueError("nonfinite stereovariant node or pooled representation")
        zero = pooled.new_zeros(h)

        def features(record, action, swap=False):
            kind, a, pa, b, pb, rule, role, vid, _ = record
            first = zero if a is None else nodes[a]
            if kind == 0:
                second = self.variant_embedding.weight[vid]
                new_type = self.encoder.type_embedding.weight[types[action.unit.template]]
            else:
                second = zero if b is None else nodes[b]
                new_type = zero
            if swap:
                first, second, pa, pb = second, first, pb, pa
            fixed = pooled.new_zeros(2 * self.encoder.max_ports + len(self.encoder._rules) + 6)
            p = self.encoder.max_ports
            if pa is not None:
                fixed[pa] = 1
            if pb is not None:
                fixed[p + pb] = 1
            if rule is not None:
                fixed[2 * p + self.encoder._rules.index(rule)] = 1
            base = 2 * p + len(self.encoder._rules)
            fixed[base + kind] = 1
            if role is not None:
                fixed[base + 3 + _ROLES.index(role)] = 1
            return torch.cat((first, second, new_type, pooled, fixed, condition))

        def score_head(inputs):
            hidden = self.head[0](inputs)
            if not bool(torch.isfinite(hidden).all()):
                raise ValueError("nonfinite action head linear projection")
            activated = self.head[1](hidden)
            if not bool(torch.isfinite(activated).all()):
                raise ValueError("nonfinite action head activation")
            value = self.head[2](activated).squeeze(-1)
            if not bool(torch.isfinite(value).all()):
                raise ValueError("nonfinite action head output")
            return value

        legal_indices = legal_mask.nonzero(as_tuple=True)[0]
        output = []
        for current in legal_indices.tolist():
            record = records[current]
            value = score_head(features(record, candidates[current]))
            if record[-1]:
                reverse = score_head(features(record, candidates[current], swap=True))
                # Halve before summing to avoid overflow of finite float64 inputs;
                # subnormal halves can round before the addition.
                value = (value.to(torch.float64) * 0.5 +
                         reverse.to(torch.float64) * 0.5).to(dtype)
            output.append(value)
        values = torch.stack(output)
        if not bool(torch.isfinite(values).all()):
            raise ValueError("nonfinite legal logits")
        return values.new_full((len(candidates),), -torch.inf).index_copy(0, legal_indices, values)
