"""V3 scorer binding template names to ordered port slots and type IDs.

Only those two mappings, V2 edge rule order/direction and max_ports are bound.
Template names do not bind stereochemistry, residue flags, action or feature
semantics, or chemical validity. The mappings are copied at construction.
Loading incompatible or absent V3 metadata is rejected before this module's
parameters are loaded, even when nested or strict=False. This is not a parent
transaction, nor does it make ordinary PyTorch tensor loading transactional.
"""
from collections.abc import Mapping
import torch

from cyclopeptide.chemistry.subgraph import Edge, Endpoint, Unit, UnitGraph
from .torch_edge_proposal import TorchEdgeGraphProposal


def _entries(value, label):
    """Accept mappings or explicit tuple pairs, rejecting repeated aliases."""
    if isinstance(value, Mapping):
        pairs = value.items()
    elif type(value) is tuple:
        pairs = value
    else:
        raise ValueError(f"{label} must be a mapping or tuple of pairs")
    result = {}
    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"invalid {label} entry")
        name, item = pair
        if type(name) is not str or not name or name in result:
            raise ValueError(f"invalid or duplicate template alias in {label}")
        result[name] = item
    if not result:
        raise ValueError(f"{label} must not be empty")
    return result


class TorchBoundGraphProposal(TorchEdgeGraphProposal):
    """V2 architecture with a frozen one-to-one template/type vocabulary.

    ``template_ports`` and ``template_type_ids`` have identical template keys;
    IDs are unique integers in [0, num_unit_types). Unused IDs are allowed.
    A port vocabulary is an ordered tuple of unique nonempty strings, with at
    most max_ports entries. Explicit tuple-of-pairs input detects duplicate
    template aliases; ordinary dictionaries cannot represent duplicate keys.
    """

    def __init__(self, num_unit_types, num_action_categories, node_feature_dim,
                 condition_dim, max_ports, hidden_dim=32, *, rules,
                 edge_order_semantics, template_ports, template_type_ids):
        super().__init__(num_unit_types, num_action_categories, node_feature_dim,
                         condition_dim, max_ports, hidden_dim, rules=rules,
                         edge_order_semantics=edge_order_semantics)
        ports = _entries(template_ports, "template_ports")
        ids = _entries(template_type_ids, "template_type_ids")
        if ports.keys() != ids.keys():
            raise ValueError("template mapping keys must match")
        for name, names in ports.items():
            if (type(names) is not tuple or len(names) > max_ports or
                    any(type(port) is not str or not port for port in names) or
                    len(set(names)) != len(names)):
                raise ValueError(f"invalid ordered ports for template {name!r}")
        if (any(type(index) is not int or not 0 <= index < num_unit_types
                for index in ids.values()) or len(set(ids.values())) != len(ids)):
            raise ValueError("template type IDs must be unique integers in range")
        self._ports_state = tuple(sorted(ports.items()))
        self._type_ids_state = tuple(sorted(ids.items()))

    def get_extra_state(self):
        return {"version": 3, "rules": self._rules, "max_ports": self.max_ports,
                "edge_order_semantics": self._edge_order_semantics,
                "template_ports": self._ports_state,
                "template_type_ids": self._type_ids_state}

    def _validate_edge_state(self, state):
        # V2 invokes this method dynamically in both its pre-load hook and
        # set_extra_state; validate a V2 projection explicitly, never via a
        # dynamic super().set_extra_state call.
        keys = {"version", "rules", "max_ports", "edge_order_semantics",
                "template_ports", "template_type_ids"}
        if (type(state) is not dict or set(state) != keys or
                type(state["version"]) is not int or state["version"] != 3):
            raise RuntimeError("missing or incompatible bound encoder metadata")
        edge = {key: state[key] for key in ("rules", "max_ports", "edge_order_semantics")}
        edge["version"] = 2
        TorchEdgeGraphProposal._validate_edge_state(self, edge)
        ports, ids = state["template_ports"], state["template_type_ids"]
        if (type(ports) is not tuple or type(ids) is not tuple or
                any(type(pair) is not tuple or len(pair) != 2 or
                    type(pair[0]) is not str or type(pair[1]) is not tuple or
                    any(type(port) is not str for port in pair[1]) for pair in ports) or
                any(type(pair) is not tuple or len(pair) != 2 or
                    type(pair[0]) is not str or type(pair[1]) is not int for pair in ids) or
                ports != self._ports_state or ids != self._type_ids_state):
            raise RuntimeError("missing or incompatible bound encoder metadata")

    def forward(self, graph, type_ids, node_features, condition, candidates, legal_mask):
        if (type(graph) is not UnitGraph or type(graph.units) is not tuple or
                type(graph.edges) is not tuple):
            raise ValueError("graph must be an exact UnitGraph with exact tuples")
        if (any(type(unit) is not Unit for unit in graph.units) or
                any(type(edge) is not Edge or type(edge.first) is not Endpoint or
                    type(edge.second) is not Endpoint for edge in graph.edges)):
            raise ValueError("graph members must be exact Unit, Edge and Endpoint objects")
        if (type(type_ids) is not torch.Tensor or type_ids.dtype != torch.long or
                type_ids.device != self.type_embedding.weight.device or
                type_ids.shape != (len(graph.units),)):
            raise ValueError("type_ids must be int64 [N] on the model device")
        ports = dict(self._ports_state)
        ids = dict(self._type_ids_state)
        for unit, index in zip(graph.units, type_ids.tolist()):
            if type(unit.id) is not str:
                raise ValueError("unit id must be an exact str")
            if type(unit.template) is not str or unit.template not in ports:
                raise ValueError(f"unknown template: {unit.template!r}")
            if (type(unit.ports) is not tuple or
                    any(type(port) is not str for port in unit.ports) or
                    unit.ports != ports[unit.template]):
                raise ValueError(f"ordered ports mismatch for template {unit.template!r}")
            if index != ids[unit.template]:
                raise ValueError(f"type ID mismatch for template {unit.template!r}")
        for edge in graph.edges:
            if type(edge.rule) is not str:
                raise ValueError("edge rule must be an exact str")
            for endpoint in (edge.first, edge.second):
                if type(endpoint.unit) is not str or type(endpoint.port) is not str:
                    raise ValueError("endpoint unit and port must be exact str")
        return super().forward(graph, type_ids, node_features, condition, candidates, legal_mask)
