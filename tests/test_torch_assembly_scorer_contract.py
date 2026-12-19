"""Synthetic assembly scorer contracts, not chemistry or experimental evidence."""

import copy
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from cyclopeptide.chemistry.single_macrocycle import EdgeRole
    from cyclopeptide.chemistry.subgraph import Edge, Endpoint, Unit, UnitGraph
    from cyclopeptide.proposal.assembly_proposal import STOP
    from cyclopeptide.proposal.backbone_assembly import (
        AppendResidue, AssemblyState, AssemblyStateError, CloseMacrocycle,
    )
    from cyclopeptide.proposal.torch_assembly_scorer import TorchAssemblyActionScorer
    from cyclopeptide.proposal.torch_graph_transformer import TorchGraphTransformerProposal


@unittest.skipIf(torch is None, "PyTorch is not installed")
class AssemblyScorerContractTests(unittest.TestCase):
    def setUp(self):
        # Construction consumes RNG; restore caller's CPU state even on failure.
        self.rng = torch.random.fork_rng(devices=[])
        self.rng.__enter__()
        self.addCleanup(self.rng.__exit__, None, None, None)
        torch.random.default_generator.manual_seed(9472)
        self.ports = ("p0", "p1", "p2", "p3")
        self.units = tuple(Unit(name, "A", "L", self.ports) for name in ("a", "b", "c"))
        self.edges = (Edge(Endpoint("a", "p0"), Endpoint("b", "p0"), "r"),
                      Edge(Endpoint("b", "p1"), Endpoint("c", "p0"), "r"))
        self.state = AssemblyState(UnitGraph(self.units, self.edges), ("a", "b", "c"),
                                   tuple(EdgeRole(e.first, e.second, "backbone") for e in self.edges))
        self.types = torch.tensor([0, 0, 0], dtype=torch.long)
        self.features = torch.tensor([[0.2, -0.4], [0.7, 0.3], [-0.6, 0.8]])
        self.condition = torch.tensor([0.1, -0.2])
        self.close = CloseMacrocycle(Endpoint("a", "p1"), Endpoint("c", "p1"),
                                     "r", "head_to_tail")
        self.reverse = CloseMacrocycle(self.close.second, self.close.first, "r", "head_to_tail")
        self.append = AppendResidue(Unit("d", "A", "D", self.ports),
                                    Endpoint("c", "p1"), Endpoint("d", "p0"), "r")

    def model(self, policy="ordered", edge_order="undirected"):
        encoder = TorchGraphTransformerProposal(
            1, 2, 2, 2, 4, 8, rules=("r",), edge_order_semantics=edge_order,
            template_ports={"A": self.ports}, template_type_ids={"A": 0},
            num_layers=1, num_heads=2)
        return TorchAssemblyActionScorer(
            encoder, stereovariant_ids={("A", "L"): 0, ("A", "D"): 1},
            closure_policies={("r", "head_to_tail"): policy,
                              ("r", "disulfide_bridge"): "ordered"},
            head_hidden_dim=4)

    def score(self, model, actions, mask=None, *, state=None, types=None, features=None):
        if mask is None:
            mask = [True] * len(actions)
        return model(self.state if state is None else state,
                     self.types if types is None else types,
                     self.features if features is None else features,
                     self.condition, actions, torch.tensor(mask, dtype=torch.bool))

    def head_inputs(self, model, actions, **kwargs):
        captured = []
        handle = model.head[0].register_forward_pre_hook(
            lambda _module, args: captured.append(args[0].detach().clone()))
        try:
            values = self.score(model, actions, **kwargs)
        finally:
            handle.remove()
        return values, captured

    def node_context_input(self, model, actions, **kwargs):
        captured = []
        handle = model.node_context.register_forward_pre_hook(
            lambda _module, args: captured.append(args[0].detach().clone()))
        try:
            self.score(model, actions, **kwargs)
        finally:
            handle.remove()
        return captured[0]

    def test_two_endpoints_mask_and_structural_legality(self):
        model = self.model()
        illegal = CloseMacrocycle(Endpoint("a", "p1"), Endpoint("b", "p2"),
                                  "r", "head_to_tail")
        values = self.score(model, [self.close, self.append, illegal, STOP],
                            [True, True, False, False])
        self.assertEqual(tuple(values.shape), (4,))
        self.assertTrue(torch.isfinite(values[:2]).all().item())
        self.assertTrue(torch.isneginf(values[2:]).all().item())
        with self.assertRaisesRegex(ValueError, "structurally illegal"):
            self.score(model, [self.close, illegal], [True, True])
        with self.assertRaisesRegex(ValueError, "STOP requires"):
            self.score(model, [self.close, STOP])

    def test_ordered_features_and_independent_port_slots(self):
        model = self.model()
        first_changed = CloseMacrocycle(Endpoint("a", "p2"), self.close.second,
                                        "r", "head_to_tail")
        second_changed = CloseMacrocycle(self.close.first, Endpoint("c", "p2"),
                                         "r", "head_to_tail")
        _, observed = self.head_inputs(model, [self.close, first_changed, second_changed, self.reverse])
        start = 4 * model.hidden_dim
        # Check the independent feature fields directly, not random logits.
        expected = ([0, 1, 0, 0, 0, 1, 0, 0],
                    [0, 0, 1, 0, 0, 1, 0, 0],
                    [0, 1, 0, 0, 0, 0, 1, 0])
        for row, slots in zip(observed, expected):
            torch.testing.assert_close(row[start:start + 8], torch.tensor(slots, dtype=row.dtype))
        h = model.hidden_dim
        torch.testing.assert_close(observed[0][:h], observed[3][h:2*h])
        torch.testing.assert_close(observed[0][h:2*h], observed[3][:h])
        # Distinguishable slot controls produce independently distinguishable scores.
        with torch.no_grad():
            model.head[0].weight.zero_(); model.head[0].bias.zero_()
            model.head[2].weight.zero_(); model.head[2].bias.zero_()
            model.head[0].weight[0, start + 2] = 1
            model.head[0].weight[1, start + 4 + 2] = 1
            model.head[2].weight[0, 0] = 1
            model.head[2].weight[0, 1] = 2
        result = self.score(model, [self.close, first_changed, second_changed])
        torch.testing.assert_close(result, torch.tensor([0.0, torch.tanh(torch.tensor(1.)).item(),
                                                         2 * torch.tanh(torch.tensor(1.)).item()]))

    def test_undirected_reverse_equal_and_pair_rejected_even_masked(self):
        model = self.model("undirected")
        a, seen_a = self.head_inputs(model, [self.close])
        b, seen_b = self.head_inputs(model, [self.reverse])
        torch.testing.assert_close(a, b)
        self.assertEqual(len(seen_a), 2)
        torch.testing.assert_close(seen_a[0], seen_b[1])
        torch.testing.assert_close(seen_a[1], seen_b[0])
        with self.assertRaisesRegex(ValueError, "duplicate undirected"):
            self.score(model, [self.close, self.reverse], [True, False])

    def test_unit_permutation_and_id_renaming(self):
        model = self.model()
        reference = self.score(model, [self.close, self.append])
        perm = [2, 0, 1]
        reordered = AssemblyState(UnitGraph(tuple(self.units[i] for i in perm), self.edges),
                                  self.state.n_to_c_unit_ids, tuple(reversed(self.state.roles)))
        torch.testing.assert_close(reference, self.score(model, [self.close, self.append],
            state=reordered, types=self.types[perm], features=self.features[perm]))
        names = {"a": "alpha", "b": "beta", "c": "gamma", "d": "delta"}
        def ep(e):
            return Endpoint(names[e.unit], e.port)
        units = tuple(Unit(names[u.id], u.template, u.stereochemistry, u.ports) for u in self.units)
        edges = tuple(Edge(ep(e.first), ep(e.second), e.rule) for e in self.edges)
        state = AssemblyState(UnitGraph(units, edges), tuple(names[x] for x in self.state.n_to_c_unit_ids),
                              tuple(EdgeRole(ep(r.first), ep(r.second), r.role) for r in self.state.roles))
        actions = [CloseMacrocycle(ep(self.close.first), ep(self.close.second), "r", "head_to_tail"),
                   AppendResidue(Unit("delta", "A", "D", self.ports), ep(self.append.c_endpoint),
                                 ep(self.append.new_endpoint), "r")]
        torch.testing.assert_close(reference, self.score(model, actions, state=state))

    def test_variant_terminal_and_candidate_role_features(self):
        model = self.model()
        with torch.no_grad():
            model.variant_embedding.weight.zero_()
            model.variant_embedding.weight[1, 0] = 3
            model.terminal_embedding.weight.zero_()
            model.terminal_embedding.weight[0, 0] = 1
            model.terminal_embedding.weight[1, 0] = 3
        h = model.hidden_dim
        _, original = self.head_inputs(model, [self.close, self.append])
        original_nodes = self.node_context_input(model, [self.close])
        changed_units = (Unit("a", "A", "D", self.ports),) + self.units[1:]
        changed = AssemblyState(UnitGraph(changed_units, self.edges),
                                self.state.n_to_c_unit_ids, self.state.roles)
        stereo = self.node_context_input(model, [self.close], state=changed)
        torch.testing.assert_close(stereo[0, 0] - original_nodes[0, 0], torch.tensor(3.))
        # New-unit variant occupies the second node field for append.
        torch.testing.assert_close(original[1][h], torch.tensor(3.))
        reversed_order = AssemblyState(self.state.graph, ("c", "b", "a"), self.state.roles)
        reversed_ends = self.node_context_input(model, [self.close], state=reversed_order)
        torch.testing.assert_close(reversed_ends[0, 0] - original_nodes[0, 0], torch.tensor(2.))
        bridge = CloseMacrocycle(self.close.first, self.close.second, "r", "disulfide_bridge")
        _, roles = self.head_inputs(model, [self.close, bridge])
        base = 4 * h + 2 * len(self.ports) + 1
        torch.testing.assert_close(roles[0][base + 3:base + 6], torch.tensor([0., 1., 0.]))
        torch.testing.assert_close(roles[1][base + 3:base + 6], torch.tensor([0., 0., 1.]))
        single = AssemblyState(UnitGraph(self.units[:1], ()), ("a",), ())
        append = AppendResidue(Unit("d", "A", "D", self.ports), Endpoint("a", "p1"),
                               Endpoint("d", "p0"), "r")
        one = self.node_context_input(model, [append], state=single,
                                      types=self.types[:1], features=self.features[:1])
        encoded, _ = model.encoder.encode_graph(single.graph, self.types[:1],
                                                 self.features[:1], self.condition)
        torch.testing.assert_close(one[0, 0] - encoded[0, 0], torch.tensor(4.))

    def test_parallel_edges_keep_role_and_port_association(self):
        model = self.model()
        edges = (Edge(Endpoint("a", "p0"), Endpoint("b", "p1"), "r"),
                 Edge(Endpoint("a", "p1"), Endpoint("b", "p0"), "r"))
        graph = UnitGraph(self.units[:2], edges)
        def state(first_role, second_role):
            return AssemblyState(graph, ("a", "b"),
                (EdgeRole(edges[0].first, edges[0].second, first_role),
                 EdgeRole(edges[1].first, edges[1].second, second_role)))
        with torch.no_grad():
            for parameter in model.encoder.parameters():
                parameter.zero_()
            model.variant_embedding.weight.zero_()
            model.edge_role_embedding.weight.zero_()
            model.terminal_embedding.weight.zero_()
            model.terminal_embedding.weight[0, 0] = 10
            model.terminal_embedding.weight[1, 0] = -10
            model.edge_role_slot_embedding.weight.zero_()
            # Only backbone at slot 0 contributes; crossing edges exchange it.
            model.edge_role_slot_embedding.weight[0, 0] = 1
            model.node_context.weight.zero_()
            model.node_context.bias.zero_()
            model.node_context.weight[0, 0] = 0.1
        kwargs = dict(types=self.types[:2], features=self.features[:2])
        _, a = self.head_inputs(model, [STOP], state=state("backbone", "head_to_tail"), **kwargs)
        _, b = self.head_inputs(model, [STOP], state=state("head_to_tail", "backbone"), **kwargs)
        pooled = 3 * model.hidden_dim
        expected_a = torch.tanh(torch.tensor(1.1)) + torch.tanh(torch.tensor(-1.0))
        expected_b = torch.tanh(torch.tensor(1.0)) + torch.tanh(torch.tensor(-0.9))
        torch.testing.assert_close(a[0][pooled], expected_a)
        torch.testing.assert_close(b[0][pooled], expected_b)
        self.assertGreater(abs((a[0][pooled] - b[0][pooled]).item()), 1e-3)

    def test_closed_undirected_normalizes_encoder_view_not_state(self):
        model = self.model("undirected", edge_order="ordered")
        edge = Edge(self.close.first, self.close.second, "r")
        reversed_edge = Edge(edge.second, edge.first, edge.rule)
        def closed(last):
            return AssemblyState(UnitGraph(self.units, self.edges + (last,)),
                self.state.n_to_c_unit_ids,
                self.state.roles + (EdgeRole(last.first, last.second, "head_to_tail"),))
        a, b = closed(edge), closed(reversed_edge)
        before_a, before_b = copy.deepcopy(a), copy.deepcopy(b)
        torch.testing.assert_close(self.score(model, [STOP], state=a),
                                   self.score(model, [STOP], state=b))
        self.assertEqual(a, before_a)
        self.assertEqual(b, before_b)
        self.assertEqual(b.graph.edges[-1], reversed_edge)
        missing_policy = TorchAssemblyActionScorer(
            model.encoder, stereovariant_ids={("A", "L"): 0, ("A", "D"): 1},
            closure_policies={("r", "disulfide_bridge"): "ordered"}, head_hidden_dim=4)
        with self.assertRaisesRegex(ValueError, "existing closure requires"):
            self.score(missing_policy, [STOP], state=a)

    def test_nonfinite_head_projection_rejected(self):
        model = self.model()
        with torch.no_grad():
            model.head[0].bias.fill_(float("inf"))
        with self.assertRaisesRegex(ValueError, "nonfinite action head linear projection"):
            self.score(model, [self.close])

    def test_layout_preflight_rejects_aliases_and_sidecar_corruption(self):
        for kind in ("identity", "storage", "stride", "embedding"):
            with self.subTest(kind=kind):
                model = self.model()
                incoming = copy.deepcopy(model.state_dict())
                if kind == "identity":
                    model.encoder.layers[0].key.weight = model.encoder.layers[0].query.weight
                elif kind == "storage":
                    model.encoder.layers[0].key.weight = torch.nn.Parameter(
                        model.encoder.layers[0].query.weight.detach())
                elif kind == "stride":
                    model.role_slot_stride += 1
                else:
                    model.edge_role_slot_embedding = torch.nn.Embedding(1, model.hidden_dim)
                for operation in (lambda: self.score(model, [self.close]),
                                  model.state_dict,
                                  lambda: model.load_state_dict(incoming, strict=False)):
                    with self.assertRaises(RuntimeError):
                        operation()
                if kind in ("identity", "storage"):
                    with self.assertRaises(RuntimeError):
                        TorchAssemblyActionScorer(
                            model.encoder, stereovariant_ids={("A", "L"): 0},
                            closure_policies={("r", "head_to_tail"): "ordered"},
                            head_hidden_dim=4)

    def test_unknown_bindings_and_used_port_rejected_even_when_masked(self):
        model = self.model()
        invalid = [
            CloseMacrocycle(Endpoint("a", "bad"), self.close.second, "r", "head_to_tail"),
            CloseMacrocycle(Endpoint("a", "p0"), self.close.second, "r", "head_to_tail"),
            CloseMacrocycle(self.close.first, self.close.second, "unknown", "head_to_tail"),
            CloseMacrocycle(self.close.first, self.close.second, "r", "unknown"),
            AppendResidue(Unit("d", "unknown", "L", self.ports), Endpoint("c", "p1"), Endpoint("d", "p0"), "r"),
            AppendResidue(Unit("d", "A", "unknown", self.ports), Endpoint("c", "p1"), Endpoint("d", "p0"), "r"),
            AppendResidue(Unit("d", "A", "L", tuple(reversed(self.ports))), Endpoint("c", "p1"), Endpoint("d", "p0"), "r"),
        ]
        for action in invalid:
            with self.subTest(action=action), self.assertRaises(ValueError):
                self.score(model, [self.close, action], [True, False])
        with self.assertRaisesRegex(ValueError, "type ID mismatch"):
            self.score(model, [self.close], types=torch.tensor([0, 1, 0]))
        bad_edge = Edge(self.edges[0].first, self.edges[0].second, "unknown")
        bad_graph = UnitGraph(self.units, (bad_edge, self.edges[1]))
        bad_rule_state = AssemblyState(bad_graph, self.state.n_to_c_unit_ids, self.state.roles)
        with self.assertRaisesRegex(ValueError, "unknown rule"):
            self.score(model, [self.close], state=bad_rule_state)
        bad_state = copy.deepcopy(self.state)
        object.__setattr__(bad_state, "roles", ())
        with self.assertRaises(AssemblyStateError):
            self.score(model, [self.close], state=bad_state)
        self.assertEqual(len(self.state.roles), 2)

    def test_checkpoint_metadata_preflight_and_partial_load(self):
        for nested in (False, True):
            for key, mutation in (("_extra_state", "missing"), ("_extra_state", "mismatch"),
                                  ("encoder._extra_state", "missing"), ("encoder._extra_state", "mismatch")):
                with self.subTest(nested=nested, key=key, mutation=mutation):
                    target = self.model()
                    root = torch.nn.Module() if nested else target
                    if nested:
                        root.child = target
                    prefix = "child." if nested else ""
                    incoming = copy.deepcopy(root.state_dict())
                    metadata_key = prefix + key
                    if mutation == "missing":
                        del incoming[metadata_key]
                    else:
                        incoming[metadata_key]["version"] = "wrong"
                    incoming[prefix + "head.0.weight"].fill_(7)
                    incoming[prefix + "encoder.type_embedding.weight"].fill_(7)
                    before_head = target.head[0].weight.detach().clone()
                    before_encoder = target.encoder.type_embedding.weight.detach().clone()
                    with self.assertRaises(RuntimeError):
                        root.load_state_dict(incoming, strict=False)
                    self.assertTrue(torch.equal(before_head, target.head[0].weight))
                    self.assertTrue(torch.equal(before_encoder, target.encoder.type_embedding.weight))
        source, target = self.model(), self.model()
        incoming = copy.deepcopy(source.state_dict())
        del incoming["head.0.weight"]
        incoming["unexpected.weight"] = torch.ones(1)
        incoming["head.2.bias"].fill_(3)
        result = target.load_state_dict(incoming, strict=False)
        self.assertIn("head.0.weight", result.missing_keys)
        self.assertIn("unexpected.weight", result.unexpected_keys)
        self.assertTrue(torch.equal(target.head[2].bias, incoming["head.2.bias"]))

    def test_gradient_path_to_shared_encoder_and_sidecars(self):
        model = self.model()
        self.assertIsInstance(model.encoder, TorchGraphTransformerProposal)
        with torch.no_grad():
            model.node_context.weight.copy_(torch.eye(model.hidden_dim))
            model.node_context.bias.zero_()
            model.head[0].weight.zero_(); model.head[0].bias.zero_()
            model.head[0].weight[0, 0] = 1
            model.head[2].weight.zero_(); model.head[2].bias.zero_()
            model.head[2].weight[0, 0] = 1
        features = self.features.clone().requires_grad_()
        values = self.score(model, [self.close, self.append], features=features)
        values.sum().backward()
        for parameter in (model.head[0].weight, model.head[2].weight,
                          model.variant_embedding.weight, model.terminal_embedding.weight,
                          model.edge_role_embedding.weight, model.edge_role_slot_embedding.weight,
                          model.node_context.weight, model.encoder.node_encoder.weight):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all().item())
        for parameter in (model.variant_embedding.weight, model.terminal_embedding.weight,
                          model.edge_role_embedding.weight, model.edge_role_slot_embedding.weight):
            self.assertGreater(parameter.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(features.grad)
        self.assertTrue(torch.isfinite(features.grad).all().item())
        with self.assertRaisesRegex(ValueError, "detached"):
            model(self.state, self.types, self.features,
                  self.condition.clone().requires_grad_(), [self.close], torch.tensor([True]))


if __name__ == "__main__":
    unittest.main()
