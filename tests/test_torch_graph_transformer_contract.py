"""Synthetic scorer contract tests; these do not establish chemical validity."""

import copy
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from cyclopeptide.chemistry.subgraph import Edge, Endpoint, Unit, UnitGraph
    from cyclopeptide.proposal.torch_adapter import TorchGraphLogits
    from cyclopeptide.proposal.torch_graph_transformer import TorchGraphTransformerProposal
    from cyclopeptide.proposal.torch_proposal import Action


@unittest.skipIf(torch is None, "PyTorch is not installed")
class GraphTransformerContractTests(unittest.TestCase):
    def setUp(self):
        # Isolate initialization RNG from the caller and restore it even on failure.
        self.rng = torch.random.fork_rng(devices=[])
        self.rng.__enter__()
        self.addCleanup(self.rng.__exit__, None, None, None)
        torch.random.default_generator.manual_seed(9341)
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
        self.features = torch.tensor([[0.2, -0.4], [0.7, 0.3], [-0.6, 0.8]])
        self.condition = torch.tensor([0.1, -0.2])
        self.actions = [Action(0), Action(1, 0), Action(1, 1), Action(1, 2)]
        self.mask = torch.tensor([True, True, True, True])

    def model(self, hidden_dim=8, **overrides):
        options = dict(
            rules=("r", "s"), edge_order_semantics="undirected",
            template_ports={"A": ("x", "y"), "B": ("p", "q"), "C": ("i", "j")},
            template_type_ids={"A": 0, "B": 1, "C": 2},
            num_layers=2, num_heads=2,
        )
        options.update(overrides)
        return TorchGraphTransformerProposal(3, 3, 2, 2, 2, hidden_dim, **options)

    def score(self, model, *, graph=None, types=None, features=None,
              actions=None, mask=None):
        return model(self.graph if graph is None else graph,
                     self.types if types is None else types,
                     self.features if features is None else features,
                     self.condition, self.actions if actions is None else actions,
                     self.mask if mask is None else mask)

    def test_hidden_dim_lower_bound(self):
        # One head divides every tested dimension, including the regression at 1.
        for hidden_dim in (-1, 0, 1):
            with self.subTest(hidden_dim=hidden_dim), self.assertRaises(ValueError):
                self.model(hidden_dim=hidden_dim, num_heads=1)
        for num_heads in (1, 2):
            with self.subTest(hidden_dim=2, num_heads=num_heads):
                model = self.model(hidden_dim=2, num_heads=num_heads)
                self.assertTrue(torch.isfinite(self.score(model)).all().item())

    def test_legal_logits_are_finite_and_illegal_logits_are_negative_infinity(self):
        model = self.model()
        mask = torch.tensor([True, False, True, False])
        logits = self.score(model, mask=mask)
        self.assertEqual(tuple(logits.shape), (4,))
        self.assertTrue(torch.isfinite(logits[mask]).all().item())
        self.assertTrue(torch.isneginf(logits[~mask]).all().item())
        # Same category with different pointers is valid, unlike duplicate pairs.
        self.assertTrue(torch.isfinite(self.score(model)).all().item())
        adapter = TorchGraphLogits(model, lambda *_: (self.types, self.features, self.condition))
        self.assertEqual(adapter(self.graph, self.actions, None, None),
                         tuple(self.score(model).detach().tolist()))

    def test_invalid_masks_and_action_pairs_rejected_even_when_masked(self):
        model = self.model()
        for mask in (torch.tensor([False] * 4), torch.ones(3, dtype=torch.bool),
                     torch.ones(4)):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                self.score(model, mask=mask)
        bad_actions = (
            [Action(0), Action(1, 0), Action(1, 0)],
            [Action(0), Action(-1)],
            [Action(0), Action(3)],
            [Action(0), Action(True)],
            [Action(0), Action(1, -1)],
            [Action(0), Action(1, 3)],
            [Action(0), Action(1, True)],
            [Action(0), Action(0, 0)],
        )
        for actions in bad_actions:
            # First candidate is legal; malformed/duplicate entries are masked.
            mask = torch.tensor([True] + [False] * (len(actions) - 1))
            with self.subTest(actions=actions), self.assertRaises(ValueError):
                self.score(model, actions=actions, mask=mask)

    def test_empty_graph_accepts_stop(self):
        logits = self.score(self.model(), graph=UnitGraph((), ()),
                            types=torch.empty(0, dtype=torch.long),
                            features=torch.empty((0, 2)), actions=[Action(0)],
                            mask=torch.tensor([True]))
        self.assertEqual(tuple(logits.shape), (1,))
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_checkpoint_metadata_preflight_strict_false_direct_and_nested(self):
        for nested in (False, True):
            for mutation in ("missing", "rules", "ports", "type_ids", "heads", "missing_field"):
                with self.subTest(nested=nested, mutation=mutation):
                    target = self.model()
                    root = torch.nn.Module() if nested else target
                    if nested:
                        root.child = target
                    prefix = "child." if nested else ""
                    incoming = copy.deepcopy(root.state_dict())
                    metadata_key = prefix + "_extra_state"
                    metadata = incoming[metadata_key]
                    if mutation == "missing":
                        del incoming[metadata_key]
                    elif mutation == "rules":
                        metadata["rules"] = ("s", "r")
                    elif mutation == "ports":
                        metadata["template_ports"] = (("A", ("y", "x")),
                                                      ("B", ("p", "q")), ("C", ("i", "j")))
                    elif mutation == "type_ids":
                        metadata["template_type_ids"] = (("A", 1), ("B", 0), ("C", 2))
                    elif mutation == "heads":
                        metadata["num_heads"] = 4
                    else:
                        del metadata["num_heads"]
                    before = target.type_embedding.weight.detach().clone()
                    incoming[prefix + "type_embedding.weight"].fill_(7)
                    with self.assertRaises(RuntimeError):
                        root.load_state_dict(incoming, strict=False)
                    self.assertTrue(torch.equal(before, target.type_embedding.weight))
        # Compatible metadata is accepted, not merely every load rejected.
        source, target = self.model(), self.model()
        target.load_state_dict(copy.deepcopy(source.state_dict()), strict=False)
        torch.testing.assert_close(self.score(source), self.score(target))

    def test_unit_permutation_reorders_pointer_outputs(self):
        model = self.model()
        original = self.score(model)
        # New unit order c,a,b; pointers 0,1,2 therefore refer to old 2,0,1.
        order = [2, 0, 1]
        graph = UnitGraph(tuple(self.units[i] for i in order), self.edges)
        permuted = self.score(model, graph=graph, types=self.types[order],
                              features=self.features[order])
        torch.testing.assert_close(permuted, original[[0, 3, 1, 2]])

    def test_undirected_endpoint_swap_preserves_scores(self):
        model = self.model(edge_order_semantics="undirected")
        reversed_edges = tuple(Edge(edge.second, edge.first, edge.rule) for edge in self.edges)
        swapped = UnitGraph(self.units, reversed_edges)
        torch.testing.assert_close(self.score(model, graph=swapped), self.score(model))

    def test_backward_reaches_attention_parameters(self):
        model = self.model()
        logits = self.score(model)
        loss = (logits * torch.tensor([0.2, -0.7, 0.4, 1.1])).sum()
        loss.backward()
        for layer in model.layers:
            # Value projection participates even when attention weights coincide;
            # no assertion relies on perturbations changing an arbitrary score.
            gradient = layer.value.weight.grad
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all().item())
            self.assertGreater(gradient.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
