"""Synthetic V3 contract tests; not chemical or model-performance evidence."""
import copy
import io
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from cyclopeptide.chemistry.subgraph import Unit, Endpoint, Edge, UnitGraph
    from cyclopeptide.proposal.torch_proposal import Action, TorchGraphProposal
    from cyclopeptide.proposal.torch_edge_proposal import TorchEdgeGraphProposal
    from cyclopeptide.proposal.torch_bound_proposal import TorchBoundGraphProposal
    from cyclopeptide.proposal.torch_adapter import TorchGraphLogits


@unittest.skipIf(torch is None, "PyTorch is not installed")
class BoundProposalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.units = (Unit("a", "A", "L", ("x", "y")),
                      Unit("b", "B", "D", ("p",)))
        self.graph = UnitGraph(self.units, (Edge(Endpoint("a", "y"),
                                                Endpoint("b", "p"), "r"),))
        self.actions = [Action(0), Action(1, 0)]
        self.types = torch.tensor([0, 1], dtype=torch.long)
        self.features = torch.zeros(2, 1)
        self.condition = torch.tensor([0.1])
        self.mask = torch.tensor([True, True])

    def model(self, **overrides):
        options = dict(rules=("r", "s"), edge_order_semantics="ordered",
                       template_ports={"A": ("x", "y"), "B": ("p",)},
                       template_type_ids={"A": 0, "B": 1})
        options.update(overrides)
        return TorchBoundGraphProposal(3, 2, 1, 1, 2, 4, **options)

    def score(self, model, graph=None, types=None):
        return model(self.graph if graph is None else graph,
                     self.types if types is None else types, self.features,
                     self.condition, self.actions, self.mask)

    def test_empty_and_permuted_graph_and_stereo_not_bound(self):
        model = self.model()
        empty = model(UnitGraph((), ()), torch.empty(0, dtype=torch.long),
                      torch.empty(0, 1), self.condition, [Action(0)], torch.tensor([True]))
        self.assertTrue(torch.isfinite(empty).all())
        expected = self.score(model)
        graph = UnitGraph(tuple(reversed(self.units)), self.graph.edges)
        actual = model(graph, self.types.flip(0), self.features.flip(0), self.condition,
                       [Action(0), Action(1, 1)], self.mask)
        torch.testing.assert_close(expected, actual)
        a = self.units[0]
        graph = UnitGraph((Unit(a.id, a.template, "different", a.ports), self.units[1]), self.graph.edges)
        torch.testing.assert_close(expected, self.score(model, graph))

    def test_constructor_and_snapshot(self):
        ports = {"A": ("x", "y"), "B": ("p",)}
        ids = {"A": 0, "B": 1}
        model = self.model(template_ports=ports, template_type_ids=ids)
        original = copy.deepcopy(model.get_extra_state())
        ports["A"] = ("y", "x")
        ids["A"] = 2
        self.assertEqual(original, model.get_extra_state())
        self.assertTrue(torch.isfinite(self.score(model)).all())
        with self.assertRaises(TypeError):
            model._ports_state[0] = ("A", ())
        cloned = copy.deepcopy(model)
        self.assertEqual(original, cloned.get_extra_state())
        torch.testing.assert_close(self.score(model), self.score(cloned))
        same = self.model(template_ports=(("B", ("p",)), ("A", ("x", "y"))),
                          template_type_ids=(("B", 1), ("A", 0)))
        self.assertEqual(original, same.get_extra_state())
        bad = [
            {"template_ports": (("A", ("x",)), ("A", ("y",)))},
            {"template_type_ids": (("A", 0), ("A", 1))},
            {"template_ports": {"A": ("x",)}},
            {"template_ports": {"A": ["x"], "B": ("p",)}},
            {"template_ports": {"A": ("x", "x"), "B": ("p",)}},
            {"template_ports": {"A": ("",), "B": ("p",)}},
            {"template_ports": {"A": ("x", "y", "z"), "B": ("p",)}},
            {"template_ports": {"": (), "B": ("p",)}},
            {"template_type_ids": {"A": 0, "B": 0}},
            {"template_type_ids": {"A": True, "B": 1}},
            {"template_type_ids": {"A": -1, "B": 1}},
            {"template_type_ids": {"A": 3, "B": 1}},
            {"template_ports": {}, "template_type_ids": {}},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.model(**kwargs)

    def test_forward_rejects_unknown_wrong_ports_wrong_ids(self):
        model = self.model()
        class Alias(str):
            pass
        for bad_unit, bad_types in [
            (Unit("a", "unknown", "", ("x", "y")), self.types),
            (Unit("a", Alias("A"), "", ("x", "y")), self.types),
            (Unit("a", "A", "", (Alias("x"), "y")), self.types),
            (Unit("a", "A", "", ("y", "x")), self.types),
            (Unit("a", "A", "", ("x",)), self.types),
            (self.units[0], torch.tensor([1, 0])),
            (self.units[0], torch.tensor([0., 1.])),
            (self.units[0], torch.tensor([0])),
        ]:
            graph = UnitGraph((bad_unit, self.units[1]), ())
            with self.subTest(unit=bad_unit, types=bad_types), self.assertRaises(ValueError):
                self.score(model, graph, bad_types)
        bad_edge = UnitGraph(self.units, (Edge(Endpoint("a", "x"), Endpoint("b", "p"), "unknown"),))
        with self.assertRaises(ValueError):
            self.score(model, bad_edge)

    def test_edge_rule_str_subclass_spoof_is_rejected(self):
        class Fake(str):
            def __eq__(self, other):
                return True

        fake = Fake("not-a-rule")
        self.assertIn(fake, ("r", "s"))
        edge = self.graph.edges[0]
        spoofed = UnitGraph(self.units, (Edge(edge.first, edge.second, fake),))
        model = self.model()
        self.assertTrue(torch.isfinite(self.score(model, self.graph)).all())
        with self.assertRaisesRegex(ValueError, "edge rule must be an exact str"):
            self.score(model, spoofed)
        unknown = UnitGraph(self.units, (Edge(edge.first, edge.second, "not-a-rule"),))
        with self.assertRaisesRegex(ValueError, "unknown edge rule"):
            self.score(model, unknown)
        # V2 behavior remains unchanged; it accepts the subclass by equality.
        v2 = TorchEdgeGraphProposal(3, 2, 1, 1, 2, 4, rules=("r", "s"), edge_order_semantics="ordered")
        torch.testing.assert_close(self.score(v2, self.graph), self.score(v2, spoofed))

    def test_unit_and_endpoint_str_subclass_spoof_is_rejected(self):
        class Fake(str):
            def __new__(cls, expected):
                obj = super().__new__(cls, "not-" + expected)
                obj.expected = expected
                return obj

            def __hash__(self):
                return hash(self.expected)

            def __eq__(self, other):
                return other == self.expected

        a, b = self.units
        graph = UnitGraph((Unit(Fake("a"), a.template, a.stereochemistry, a.ports), b), self.graph.edges)
        model = self.model()
        with self.assertRaisesRegex(ValueError, "unit id must be an exact str"):
            self.score(model, graph)
        edge = self.graph.edges[0]
        for side in ("first", "second"):
            for field in ("unit", "port"):
                endpoint = getattr(edge, side)
                spoof = Endpoint(Fake(endpoint.unit) if field == "unit" else endpoint.unit,
                                 Fake(endpoint.port) if field == "port" else endpoint.port)
                modified = Edge(spoof if side == "first" else edge.first,
                                spoof if side == "second" else edge.second, edge.rule)
                graph = UnitGraph(self.units, (modified,))
                with self.subTest(side=side, field=field), self.assertRaisesRegex(
                        ValueError, "endpoint unit and port must be exact str"):
                    self.score(model, graph)

    def test_type_id_tensor_subclass_spoof_is_rejected(self):
        class FakeTensor(torch.Tensor):
            def tolist(self):
                return [0, 1]

        forged = torch.Tensor._make_subclass(FakeTensor, torch.tensor([1, 0]))
        self.assertEqual(forged.tolist(), [0, 1])
        self.assertTrue(torch.equal(forged.as_subclass(torch.Tensor), torch.tensor([1, 0])))
        with self.assertRaisesRegex(ValueError, "type_ids must be int64"):
            self.score(self.model(), types=forged)
        self.assertTrue(torch.isfinite(self.score(self.model())).all())

    def test_graph_member_subclasses_and_tuple_subclasses_are_rejected(self):
        class DynamicUnit(Unit):
            def __getattribute__(self, name):
                if name == "ports":
                    count = object.__getattribute__(self, "reads")
                    object.__setattr__(self, "reads", count + 1)
                    return ("x", "y") if count % 2 == 0 else ("y", "x")
                return super().__getattribute__(name)

        class GraphSubclass(UnitGraph):
            pass

        class EdgeSubclass(Edge):
            pass

        class EndpointSubclass(Endpoint):
            pass

        class TupleSubclass(tuple):
            pass

        unit = object.__new__(DynamicUnit)
        object.__setattr__(unit, "reads", 0)
        Unit.__init__(unit, "a", "A", "", ("x", "y"))
        object.__setattr__(unit, "reads", 0)
        self.assertEqual(unit.ports, ("x", "y"))
        self.assertEqual(unit.ports, ("y", "x"))
        graph = UnitGraph((unit, self.units[1]), ())
        edge = self.graph.edges[0]
        variants = (
            graph,
            GraphSubclass(self.graph.units, self.graph.edges),
            UnitGraph(TupleSubclass(self.graph.units), self.graph.edges),
            UnitGraph(self.graph.units, TupleSubclass(self.graph.edges)),
            UnitGraph(self.units, (EdgeSubclass(edge.first, edge.second, edge.rule),)),
            UnitGraph(self.units, (Edge(EndpointSubclass("a", "y"), edge.second, edge.rule),)),
            UnitGraph(self.units, (Edge(edge.first, EndpointSubclass("b", "p"), edge.rule),)),
        )
        for bad_graph in variants:
            with self.subTest(graph_type=type(bad_graph), edges_type=type(bad_graph.edges)):
                with self.assertRaises(ValueError):
                    self.score(self.model(), bad_graph)
        self.assertTrue(torch.isfinite(self.score(self.model())).all())

    def test_checkpoint_preflight_direct_nested_and_strict_false(self):
        model = self.model()
        state = copy.deepcopy(model.state_dict())
        self.model().load_state_dict(state)
        buffer = io.BytesIO()
        torch.save(state, buffer)
        buffer.seek(0)
        self.model().load_state_dict(torch.load(buffer, weights_only=True))
        mutations = [None, {**state["_extra_state"], "version": 2},
                     {**state["_extra_state"], "rules": ("s", "r")},
                     {**state["_extra_state"], "edge_order_semantics": "undirected"},
                     {**state["_extra_state"], "max_ports": 3},
                     {**state["_extra_state"], "template_ports": (("A", ("y", "x")), ("B", ("p",)))},
                     {**state["_extra_state"], "template_type_ids": (("A", 1), ("B", 0))},
                     {**state["_extra_state"], "template_type_ids": (("A", False), ("B", 1))},
                     {k: v for k, v in state["_extra_state"].items() if k != "template_ports"},
                     {**state["_extra_state"], "extra": 1}]
        for nested in (False, True):
            for strict in (False, True):
                for metadata in mutations:
                    target = self.model()
                    root = torch.nn.Module() if nested else target
                    if nested:
                        root.parent_weight = torch.nn.Parameter(torch.tensor([1.]))
                        root.child = target
                    incoming = copy.deepcopy(root.state_dict())
                    prefix = "child." if nested else ""
                    before = target.type_embedding.weight.detach().clone()
                    incoming[prefix + "type_embedding.weight"].fill_(7)
                    if nested:
                        incoming["parent_weight"].fill_(9)
                    if metadata is None:
                        del incoming[prefix + "_extra_state"]
                    else:
                        incoming[prefix + "_extra_state"] = metadata
                    with self.subTest(nested=nested, strict=strict, metadata=metadata):
                        with self.assertRaises(RuntimeError):
                            root.load_state_dict(incoming, strict=strict)
                        self.assertTrue(torch.equal(before, target.type_embedding.weight))
                        if nested:
                            self.assertEqual(root.parent_weight.item(), 9)

    def test_partial_load_and_version_compatibility(self):
        v3 = self.model()
        state = copy.deepcopy(v3.state_dict())
        del state["edge_encoder.0.weight"]
        state["type_embedding.weight"].fill_(5)
        report = v3.load_state_dict(state, strict=False)
        self.assertEqual(report.missing_keys, ["edge_encoder.0.weight"])
        self.assertTrue(torch.all(v3.type_embedding.weight == 5))
        v2 = TorchEdgeGraphProposal(3, 2, 1, 1, 2, 4, rules=("r", "s"), edge_order_semantics="ordered")
        v1 = TorchGraphProposal(3, 2, 1, 1, 2, 4)
        for source in (v1, v2):
            for strict in (False, True):
                with self.assertRaises(RuntimeError):
                    self.model().load_state_dict(source.state_dict(), strict=strict)
        # No change to V1/V2 round-trips and their forward APIs.
        for source in (v1, v2):
            clone = copy.deepcopy(source)
            clone.load_state_dict(source.state_dict())
            torch.testing.assert_close(self.score(source), self.score(clone))
        # A V1 strict=False target has no metadata hook: reverse loading is
        # not protected and reports V3-only keys as unexpected.
        report = v1.load_state_dict(self.model().state_dict(), strict=False)
        self.assertIn("_extra_state", report.unexpected_keys)
        with self.assertRaises(RuntimeError):
            v2.load_state_dict(self.model().state_dict(), strict=False)

    def test_adapter_and_gradient(self):
        model = self.model()
        expected = self.score(model)
        adapter = TorchGraphLogits(model, lambda *args: (self.types, self.features, self.condition))
        self.assertEqual(adapter(self.graph, self.actions, None, None), tuple(expected.detach().tolist()))
        expected.sum().backward()
        self.assertIsNotNone(model.edge_encoder[0].weight.grad)
        self.assertTrue(torch.isfinite(model.edge_encoder[0].weight.grad).all())


if __name__ == "__main__":
    unittest.main()
