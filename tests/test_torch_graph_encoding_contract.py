"""Graph encoding and scorer interface consistency, not an independent math oracle.

The score reconstruction deliberately shares encode_graph and learned modules with
forward. It can expose interface, ordering and masking regressions, but cannot
establish that the attention equations or the learned representation are correct.
These synthetic inputs also establish no chemical validity or feature provenance.
"""

import copy
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from cyclopeptide.chemistry.subgraph import Edge, Endpoint, Unit, UnitGraph
    from cyclopeptide.proposal.torch_graph_transformer import TorchGraphTransformerProposal
    from cyclopeptide.proposal.torch_proposal import Action


@unittest.skipIf(torch is None, "PyTorch is not installed")
class GraphEncodingContractTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.random.fork_rng(devices=[])
        self.rng.__enter__()
        self.addCleanup(self.rng.__exit__, None, None, None)
        torch.random.default_generator.manual_seed(7291)
        self.model = TorchGraphTransformerProposal(
            3, 3, 2, 2, 2, 8, rules=("r", "s"),
            edge_order_semantics="ordered",
            template_ports={"A": ("x", "y"), "B": ("p", "q"), "C": ("i", "j")},
            template_type_ids={"A": 0, "B": 1, "C": 2},
            num_layers=2, num_heads=2,
        ).double()
        self.units = (
            Unit("a", "A", "L", ("x", "y")),
            Unit("b", "B", "D", ("p", "q")),
            Unit("c", "C", "", ("i", "j")),
        )
        self.edges = (
            Edge(Endpoint("a", "y"), Endpoint("b", "p"), "r"),
            Edge(Endpoint("b", "q"), Endpoint("c", "i"), "s"),
        )
        self.graph = UnitGraph(self.units, self.edges)
        self.types = torch.tensor([0, 1, 2], dtype=torch.long)
        self.features = torch.tensor([[0.2, -0.4], [0.7, 0.3], [-0.6, 0.8]],
                                     dtype=torch.float64)
        self.condition = torch.tensor([0.1, -0.2], dtype=torch.float64)

    def encode(self, graph=None, types=None, features=None, condition=None):
        return self.model.encode_graph(
            self.graph if graph is None else graph,
            self.types if types is None else types,
            self.features if features is None else features,
            self.condition if condition is None else condition,
        )

    def test_shape_dtype_condition_independence_and_autograd(self):
        features = self.features.clone().requires_grad_()
        nodes, pooled = self.encode(features=features)
        self.assertEqual(tuple(nodes.shape), (3, 8))
        self.assertEqual(tuple(pooled.shape), (8,))
        self.assertEqual(nodes.dtype, torch.float64)
        self.assertEqual(pooled.dtype, torch.float64)
        self.assertEqual(nodes.device, self.model.type_embedding.weight.device)
        self.assertEqual(pooled.device, nodes.device)
        self.assertTrue(nodes.requires_grad)
        self.assertTrue(pooled.requires_grad)
        torch.testing.assert_close(pooled, nodes.sum(dim=0))
        other_nodes, other_pooled = self.encode(
            features=features, condition=torch.tensor([-3.0, 4.0], dtype=torch.float64))
        torch.testing.assert_close(nodes, other_nodes)
        torch.testing.assert_close(pooled, other_pooled)
        weights = torch.arange(1, 9, dtype=torch.float64)
        ((nodes[0] * weights).sum() + (pooled * weights.flip(0)).sum()).backward()
        for grad in (features.grad, self.model.node_encoder.weight.grad,
                     self.model.layers[0].value.weight.grad):
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all().item())
            self.assertGreater(grad.abs().sum().item(), 0.0)

    def test_empty_graph_returns_empty_nodes_and_zero_pool(self):
        nodes, pooled = self.encode(
            graph=UnitGraph((), ()), types=torch.empty(0, dtype=torch.long),
            features=torch.empty((0, 2), dtype=torch.float64))
        self.assertEqual(tuple(nodes.shape), (0, 8))
        self.assertEqual(tuple(pooled.shape), (8,))
        self.assertEqual(nodes.dtype, torch.float64)
        self.assertEqual(pooled.dtype, torch.float64)
        self.assertTrue(torch.equal(pooled, torch.zeros(8, dtype=torch.float64)))
        logits = self.model(UnitGraph((), ()), torch.empty(0, dtype=torch.long),
                            torch.empty((0, 2), dtype=torch.float64), self.condition,
                            [Action(0)], torch.tensor([True]))
        stop_input = torch.cat((self.model.action_embedding(torch.tensor(0)),
                                torch.zeros_like(pooled), pooled, self.condition))
        torch.testing.assert_close(logits[0], self.model.score(stop_input).squeeze())

    def test_forward_matches_per_candidate_public_head_and_mask_mapping(self):
        # Explicit candidate-to-node mapping, not derived from forward's selection.
        actions = [Action(1, 2), Action(0), Action(2, 0), Action(1, 1), Action(2)]
        nodes, pooled = self.encode()
        points = [nodes[2], torch.zeros_like(pooled), nodes[0], nodes[1],
                  torch.zeros_like(pooled)]
        categories = [1, 0, 2, 1, 2]
        expected = torch.stack([
            self.model.score(torch.cat((self.model.action_embedding(torch.tensor(category)),
                                        point, pooled, self.condition))).squeeze()
            for category, point in zip(categories, points)
        ])
        all_legal = torch.ones(5, dtype=torch.bool)
        full = self.model(self.graph, self.types, self.features, self.condition,
                          actions, all_legal)
        torch.testing.assert_close(full, expected)
        mask = torch.tensor([True, False, True, False, True])
        masked = self.model(self.graph, self.types, self.features, self.condition,
                            actions, mask)
        torch.testing.assert_close(masked[mask], expected[[0, 2, 4]])
        self.assertTrue(torch.isneginf(masked[~mask]).all().item())
        order = [3, 0, 4, 1, 2]
        reordered = self.model(self.graph, self.types, self.features, self.condition,
                               [actions[i] for i in order], mask[order])
        torch.testing.assert_close(reordered, masked[order])

    def test_invalid_direct_inputs_and_forward_validation(self):
        bad_graph = UnitGraph(self.units, (
            Edge(Endpoint("a", "y"), Endpoint("b", "p"), "unknown"),))
        bad_inputs = (
            {"graph": bad_graph},
            {"types": torch.tensor([0, 1, 2], dtype=torch.int32)},
            {"types": torch.tensor([1, 0, 2], dtype=torch.long)},
            {"types": torch.tensor([0, 1], dtype=torch.long)},
            {"features": torch.zeros((3, 1), dtype=torch.float64)},
            {"features": torch.zeros((3, 2), dtype=torch.float32)},
            {"features": torch.full((3, 2), float("nan"), dtype=torch.float64)},
            {"condition": torch.zeros(1, dtype=torch.float64)},
            {"condition": torch.tensor([float("inf"), 0.0], dtype=torch.float64)},
            {"condition": self.condition.clone().requires_grad_()},
        )
        for inputs in bad_inputs:
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                self.encode(**inputs)
        actions = [Action(0), Action(1, 0)]
        for candidates, mask in (
            ([], torch.empty(0, dtype=torch.bool)),
            (actions, torch.tensor([False, False])),
            (actions, torch.tensor([True, False, True])),
            (actions, torch.ones(2)),
            ([Action(0), Action(1, 3)], torch.tensor([True, False])),
            ([Action(0), Action(0)], torch.tensor([True, False])),
        ):
            with self.subTest(candidates=candidates, mask=mask), self.assertRaises(ValueError):
                self.model(self.graph, self.types, self.features, self.condition,
                           candidates, mask)

    def test_frozen_state_dict_keys_and_metadata_unchanged_by_encoding(self):
        before = copy.deepcopy(self.model.state_dict())
        expected_keys = {
            "_extra_state", "type_embedding.weight", "action_embedding.weight",
            "node_encoder.weight", "node_encoder.bias", "score.0.weight",
            "score.0.bias", "score.2.weight", "score.2.bias",
        }
        for layer in (0, 1):
            for name in ("query", "key", "value", "output", "norm_attention",
                         "feed_forward.0", "feed_forward.2", "norm_ff"):
                for suffix in ("weight", "bias"):
                    expected_keys.add(f"layers.{layer}.{name}.{suffix}")
        expected_metadata = {
            "version": "graph-transformer-v1", "rules": ("r", "s"),
            "max_ports": 2, "edge_order_semantics": "ordered",
            "template_ports": (("A", ("x", "y")), ("B", ("p", "q")),
                               ("C", ("i", "j"))),
            "template_type_ids": (("A", 0), ("B", 1), ("C", 2)),
            "num_unit_types": 3, "num_action_categories": 3,
            "node_feature_dim": 2, "condition_dim": 2, "hidden_dim": 8,
            "num_layers": 2, "num_heads": 2,
        }
        self.assertEqual(set(before), expected_keys)
        self.assertEqual(before["_extra_state"], expected_metadata)
        self.encode()
        self.model(self.graph, self.types, self.features, self.condition,
                   [Action(0), Action(1, 2)], torch.tensor([True, False]))
        after = self.model.state_dict()
        self.assertEqual(set(after), expected_keys)
        self.assertEqual(after["_extra_state"], expected_metadata)
        self.assertEqual(before._metadata, after._metadata)
        for key in expected_keys - {"_extra_state"}:
            self.assertTrue(torch.equal(before[key], after[key]), key)


if __name__ == "__main__":
    unittest.main()
