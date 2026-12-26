"""Versioned edge-aware scorer; structural encoding is not chemical validation.

Port slots are positions in each Unit.ports tuple, not globally interpreted
chemical labels. The caller must keep template port ordering stable. Rules use
an explicit ordered vocabulary shared by training and inference. In "ordered"
mode, first-to-second and second-to-first are distinct directions. "undirected"
mode deliberately treats swapping an edge's endpoints as equivalent; it must
only be used when the caller's rule semantics justify that assumption.
"""

import torch
from torch import nn
import torch.nn.functional as F

from .torch_proposal import TorchGraphProposal


class TorchEdgeGraphProposal(TorchGraphProposal):
    """V2 scorer with the V1 forward API and explicit edge vocabulary."""

    def __init__(self, num_unit_types, num_action_categories, node_feature_dim,
                 condition_dim, max_ports, hidden_dim=32, *, rules,
                 edge_order_semantics):
        super().__init__(num_unit_types, num_action_categories, node_feature_dim,
                         condition_dim, max_ports, hidden_dim)
        if (not isinstance(rules, tuple) or not rules or
                any(type(rule) is not str or not rule for rule in rules) or
                len(set(rules)) != len(rules)):
            raise ValueError("rules must be a nonempty tuple of unique nonempty strings")
        if edge_order_semantics not in ("ordered", "undirected"):
            raise ValueError("edge_order_semantics must be ordered or undirected")
        self._rules = rules
        self._edge_order_semantics = edge_order_semantics
        # Jointly encode the source node and both slots, rule and direction
        # before summing: source-to-edge assignments must not be marginalized.
        self.edge_encoder = nn.Sequential(
            nn.Linear(hidden_dim + 2 * max_ports + len(rules) + 2, hidden_dim),
            nn.Tanh(), nn.Linear(hidden_dim, hidden_dim, bias=False))

    def get_extra_state(self):
        return {"version": 2, "rules": self._rules, "max_ports": self.max_ports,
                "edge_order_semantics": self._edge_order_semantics}

    def _validate_edge_state(self, state):
        if (type(state) is not dict or set(state) != {"version", "rules", "max_ports", "edge_order_semantics"}
                or type(state["version"]) is not int or state["version"] != 2
                or type(state["rules"]) is not tuple
                or any(type(rule) is not str for rule in state["rules"])
                or state["rules"] != self._rules
                or type(state["max_ports"]) is not int or state["max_ports"] != self.max_ports
                or type(state["edge_order_semantics"]) is not str
                or state["edge_order_semantics"] != self._edge_order_semantics):
            raise RuntimeError("missing or incompatible edge encoder metadata")

    def set_extra_state(self, state):
        self._validate_edge_state(state)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # This method is called for nested modules too, before this module's
        # own parameters and all its children are copied, even strict=False.
        self._validate_edge_state(state_dict.get(prefix + "_extra_state"))
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def _edge_messages(self, graph, nodes, ports, src):
        lookup = {unit.id: i for i, unit in enumerate(graph.units)}
        source_slots, destination_slots, rules, directions = [], [], [], []
        for edge in graph.edges:
            if edge.rule not in self._rules:
                raise ValueError(f"unknown edge rule: {edge.rule!r}")
            first = ports[lookup[edge.first.unit]][edge.first.port]
            second = ports[lookup[edge.second.unit]][edge.second.port]
            source_slots.extend((first, second))
            destination_slots.extend((second, first))
            rules.extend((self._rules.index(edge.rule),) * 2)
            directions.extend((0, 1 if self._edge_order_semantics == "ordered" else 0))
        def one_hot(values, size):
            indices = torch.tensor(values, device=nodes.device, dtype=torch.long)
            return F.one_hot(indices, num_classes=size).to(dtype=nodes.dtype)
        edge_features = torch.cat((one_hot(source_slots, self.max_ports),
                                   one_hot(destination_slots, self.max_ports),
                                   one_hot(rules, len(self._rules)),
                                   one_hot(directions, 2)), dim=1)
        return self.message(nodes[src]) + self.edge_encoder(torch.cat((nodes[src], edge_features), dim=1))
