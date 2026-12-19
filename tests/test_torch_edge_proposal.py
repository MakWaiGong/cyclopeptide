"""Deterministic synthetic checks, not evidence of chemistry or performance."""
import copy
import io
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from cyclopeptide.chemistry.subgraph import Unit, Endpoint, Edge, UnitGraph
    from cyclopeptide.proposal.torch_proposal import Action, TorchGraphProposal, masked_cross_entropy
    from cyclopeptide.proposal.torch_edge_proposal import TorchEdgeGraphProposal
    from cyclopeptide.proposal.torch_adapter import TorchGraphLogits


@unittest.skipIf(torch is None, "PyTorch is not installed")
class EdgeProposalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.units = (Unit("a", "A", "", ("x", "y")), Unit("b", "B", "", ("x", "y")))
        self.actions = [Action(0), Action(1, 0)]
        self.types = torch.tensor([0, 0])
        self.features = torch.empty(2, 0)
        self.condition = torch.empty(0)
        self.mask = torch.tensor([True, True])

    def model(self, semantics="undirected", rules=("r", "s")):
        model = TorchEdgeGraphProposal(1, 2, 0, 0, 2, 4, rules=rules,
                                       edge_order_semantics=semantics)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            layer = model.edge_encoder[0]
            layer.weight[0, 4] = 1  # source slot x
            layer.weight[0, 6] = 1  # destination slot x
            layer.bias[0] = -0.5
            layer.weight[1, 9] = 1  # rule s
            layer.weight[2, 11] = 1  # reverse direction in ordered mode
            for i in range(3):
                model.edge_encoder[2].weight[i, i] = 1
                model.update.weight[i, 4 + i] = 1
                model.score[0].weight[0, 4 + i] = 1  # pointed node
            model.score[2].weight[0, 0] = 1
        return model

    def graph(self, pairs, rule="r"):
        return UnitGraph(self.units, tuple(Edge(Endpoint("a", a), Endpoint("b", b), rule)
                                           for a, b in pairs))

    def score(self, model, graph, actions=None, types=None, features=None):
        return model(graph, self.types if types is None else types,
                     self.features if features is None else features, self.condition,
                     self.actions if actions is None else actions, self.mask)

    def test_rule_pairing_and_determinism(self):
        model = self.model()
        straight = self.graph((("x", "x"), ("y", "y")))
        crossed = self.graph((("x", "y"), ("y", "x")))
        changed = self.graph((("x", "x"), ("y", "y")), "s")
        a = self.score(model, straight)
        self.assertFalse(torch.equal(a, self.score(model, crossed)))
        self.assertFalse(torch.equal(a, self.score(model, changed)))
        self.assertTrue(torch.equal(a, self.score(model, straight)))
        reordered = UnitGraph(straight.units, tuple(reversed(straight.edges)))
        torch.testing.assert_close(a, self.score(model, reordered), rtol=0, atol=0)

    def test_permutation_and_endpoint_semantics(self):
        graph = self.graph((("x", "y"),))
        swapped = UnitGraph(graph.units, (Edge(graph.edges[0].second, graph.edges[0].first, "r"),))
        undirected = self.model()
        torch.testing.assert_close(self.score(undirected, graph), self.score(undirected, swapped), rtol=0, atol=0)
        ordered = self.model("ordered")
        self.assertFalse(torch.equal(self.score(ordered, graph), self.score(ordered, swapped)))
        permuted = UnitGraph(tuple(reversed(graph.units)), graph.edges)
        actions = [Action(0), Action(1, 1)]
        torch.testing.assert_close(self.score(ordered, graph), self.score(ordered, permuted, actions,
                                   self.types.flip(0), self.features.flip(0)), rtol=0, atol=0)

    def test_source_node_and_edge_pairing_is_joint(self):
        units = (Unit("a", "A", "", ("x", "y")), Unit("b", "B", "", ("x",)),
                 Unit("c", "C", "", ("x",)))
        def graph(b_port, c_port):
            return UnitGraph(units, (Edge(Endpoint("a", b_port), Endpoint("b", "x"), "r"),
                                     Edge(Endpoint("a", c_port), Endpoint("c", "x"), "r")))
        model = TorchEdgeGraphProposal(3, 2, 0, 0, 2, 4, rules=("r",),
                                       edge_order_semantics="undirected")
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.type_embedding.weight[1, 0] = 1
            model.type_embedding.weight[2, 0] = -1
            model.node_encoder.weight[0, 0] = 1
            model.edge_encoder[0].weight[0, 0] = 1  # neighbor representation
            model.edge_encoder[0].weight[0, 6] = 1  # destination slot x
            model.edge_encoder[0].bias[0] = 0.2
            model.edge_encoder[2].weight[0, 0] = 1
            model.update.weight[0, 4] = 1
            model.score[0].weight[0, 4] = 1
            model.score[2].weight[0, 0] = 1
        types = torch.tensor([0, 1, 2])
        features = torch.empty(3, 0)
        first = self.score(model, graph("x", "y"), types=types, features=features)
        second = self.score(model, graph("y", "x"), types=types, features=features)
        self.assertFalse(torch.equal(first, second))

    def test_checkpoint_metadata_nested_strict_false_and_atomicity(self):
        model = self.model()
        state = copy.deepcopy(model.state_dict())
        self.model().load_state_dict(state)
        buffer = io.BytesIO()
        torch.save(state, buffer)
        buffer.seek(0)
        self.model().load_state_dict(torch.load(buffer, weights_only=True))
        for modified in (None, {**state["_extra_state"], "rules": ("s", "r")},
                         {**state["_extra_state"], "edge_order_semantics": "ordered"},
                         {**state["_extra_state"], "max_ports": 3}):
            wrapper = torch.nn.Module()
            wrapper.child = self.model()
            before = copy.deepcopy(wrapper.child.state_dict())
            incoming = copy.deepcopy(wrapper.state_dict())
            incoming["child.type_embedding.weight"].fill_(33)
            if modified is None:
                del incoming["child._extra_state"]
            else:
                incoming["child._extra_state"] = modified
            with self.assertRaises(RuntimeError):
                wrapper.load_state_dict(incoming, strict=False)
            after = wrapper.child.state_dict()
            for key, value in before.items():
                if isinstance(value, torch.Tensor):
                    self.assertTrue(torch.equal(value, after[key]), key)
                else:
                    self.assertEqual(value, after[key])

    def test_nested_metadata_failure_does_not_roll_back_parent(self):
        # Metadata validation protects the V2 subtree, not the parent that
        # PyTorch has already loaded before descending to the child.
        wrapper = torch.nn.Module()
        wrapper.parent_weight = torch.nn.Parameter(torch.tensor([1.0]))
        wrapper.child = self.model()
        original_child_weight = wrapper.child.type_embedding.weight.detach().clone()
        incoming = copy.deepcopy(wrapper.state_dict())
        incoming["parent_weight"].fill_(7)
        incoming["child.type_embedding.weight"].fill_(9)
        incoming["child._extra_state"]["rules"] = ("s", "r")
        with self.assertRaises(RuntimeError):
            wrapper.load_state_dict(incoming, strict=False)
        self.assertEqual(wrapper.parent_weight.item(), 7.0)
        self.assertTrue(torch.equal(wrapper.child.type_embedding.weight, original_child_weight))

    def test_strict_false_missing_edge_weight_partially_loads(self):
        # Metadata is compatible, so normal PyTorch strict=False behavior
        # permits missing tensor keys and copies other tensors in the model.
        model = self.model()
        original_edge_weight = model.edge_encoder[0].weight.detach().clone()
        incoming = copy.deepcopy(model.state_dict())
        del incoming["edge_encoder.0.weight"]
        incoming["type_embedding.weight"].fill_(9)
        result = model.load_state_dict(incoming, strict=False)
        self.assertEqual(result.missing_keys, ["edge_encoder.0.weight"])
        self.assertEqual(result.unexpected_keys, [])
        self.assertTrue(torch.equal(model.type_embedding.weight,
                                    torch.full_like(model.type_embedding.weight, 9)))
        self.assertTrue(torch.equal(model.edge_encoder[0].weight, original_edge_weight))

    def test_errors_gradient_and_adapter(self):
        model = self.model()
        with self.assertRaises(ValueError):
            self.score(model, self.graph((("x", "x"),), "unknown"))
        for rules in ((), ("r", "r"), ("",), ["r"]):
            with self.assertRaises(ValueError):
                self.model(rules=rules)
        graph = self.graph((("x", "y"),))
        output = self.score(model, graph)
        masked_cross_entropy(output, self.mask, 0).backward()
        self.assertGreater(model.edge_encoder[0].weight.grad.abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(model.edge_encoder[0].weight.grad).all())
        adapter = TorchGraphLogits(model, lambda *args: (self.types, self.features, self.condition))
        self.assertEqual(adapter(graph, self.actions, None, None), tuple(output.detach().tolist()))

    def test_empty_graph_and_self_loop(self):
        model = self.model()
        empty = model(UnitGraph((), ()), torch.empty(0, dtype=torch.long), torch.empty(0, 0),
                      self.condition, [Action(0)], torch.tensor([True]))
        self.assertTrue(torch.isfinite(empty).all())
        graph = UnitGraph((self.units[0],), (Edge(Endpoint("a", "x"), Endpoint("a", "y"), "r"),))
        swapped = UnitGraph(graph.units, (Edge(graph.edges[0].second, graph.edges[0].first, "r"),))
        args = (torch.tensor([0]), torch.empty(1, 0), self.condition, [Action(1, 0)], torch.tensor([True]))
        torch.testing.assert_close(model(graph, *args), model(swapped, *args), rtol=0, atol=0)

    def test_v1_reference_and_state_dict(self):
        torch.manual_seed(4)
        model = TorchGraphProposal(1, 2, 0, 0, 2, 4)
        graph = self.graph((("x", "y"),))
        actual = self.score(model, graph)
        # Independent expression for the original V1 forward path.
        occupancy = torch.tensor([[1., 0.], [0., 1.]])
        nodes = torch.tanh(model.node_encoder(torch.cat((model.type_embedding(self.types), occupancy, self.features), 1)))
        aggregate = torch.zeros_like(nodes).index_add(0, torch.tensor([1, 0]), model.message(nodes[torch.tensor([0, 1])]))
        nodes = torch.tanh(model.update(torch.cat((nodes, aggregate), 1)))
        pooled = nodes.sum(0)
        inputs = torch.cat((model.action_embedding(torch.tensor([0, 1])),
                            torch.stack((torch.zeros_like(pooled), nodes[0])),
                            pooled.expand(2, -1), self.condition.expand(2, -1)), 1)
        self.assertTrue(torch.equal(actual, model.score(inputs).squeeze(-1)))
        expected = {"type_embedding.weight", "action_embedding.weight", "node_encoder.weight", "node_encoder.bias",
                    "message.weight", "update.weight", "update.bias", "score.0.weight", "score.0.bias",
                    "score.2.weight", "score.2.bias"}
        self.assertEqual(set(model.state_dict()), expected)
        TorchGraphProposal(1, 2, 0, 0, 2, 4).load_state_dict(model.state_dict(), strict=True)


if __name__ == "__main__":
    unittest.main()
