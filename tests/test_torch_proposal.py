"""Synthetic tests only: no claim of chemical legality or model performance."""
import math
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from cyclopeptide.chemistry.subgraph import Unit, Endpoint, Edge, UnitGraph
    from cyclopeptide.proposal.torch_proposal import Action, TorchGraphProposal, masked_cross_entropy


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TorchProposalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.units = (Unit("a", "A", "", ("x", "y")),
                      Unit("b", "B", "", ("x", "y")),
                      Unit("c", "C", "", ("x", "y")))
        self.edge = Edge(Endpoint("a", "y"), Endpoint("b", "x"), "r")
        self.graph = UnitGraph(self.units, (self.edge,))
        self.types = torch.tensor([0, 1, 2])
        self.features = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
        self.condition = torch.tensor([0.2, -0.3])
        self.actions = [Action(0), Action(1, 0), Action(1, 1), Action(2, 2), Action(2)]
        self.mask = torch.tensor([True, True, False, True, True])
        self.model = TorchGraphProposal(3, 3, 2, 2, 2, 12)

    def score(self, graph=None, types=None, features=None, condition=None, actions=None, mask=None):
        return self.model(self.graph if graph is None else graph,
                          self.types if types is None else types,
                          self.features if features is None else features,
                          self.condition if condition is None else condition,
                          self.actions if actions is None else actions,
                          self.mask if mask is None else mask)

    def test_mask_gradients_and_stable_loss(self):
        logits = self.score()
        self.assertEqual(logits[2].item(), -float("inf"))
        self.assertEqual(torch.softmax(logits, 0)[2].item(), 0)
        loss = masked_cross_entropy(logits, self.mask, 0)
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in self.model.parameters()))
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in self.model.parameters()))
        # Even if an external caller supplies enormous masked logits, no gradient leaks.
        raw = torch.tensor([10000., -10000., 1e30], requires_grad=True)
        mask = torch.tensor([True, True, False])
        loss = masked_cross_entropy(raw, mask, 1)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertEqual(raw.grad[2].item(), 0.)
        self.assertAlmostEqual(loss.item(), 20000.)
        huge = torch.tensor([1e30, 1e30], requires_grad=True)
        equal_loss = masked_cross_entropy(huge, torch.tensor([True, True]), 0)
        self.assertAlmostEqual(equal_loss.item(), 0.69314718, places=6)
        equal_loss.backward()
        torch.testing.assert_close(huge.grad, torch.tensor([-0.5, 0.5]))

    def test_cross_entropy_quantitative_loss_and_gradient(self):
        # Independent scalar reference: remove the target from the sum and
        # use fsum/log1p, rather than torch's cross entropy or softmax.
        cases = [
            (torch.float32, [0., 20.], 1),
            (torch.float32, [-20., 0., -21., -23.], 1),
            (torch.float64, [0., -40.], 0),
            (torch.float64, [-40., 0., -41., -44.], 1),
            (torch.float64, [2., -3., 1., 2.], 2),
            (torch.float32, [1e30, 1e30, 1e30], 0),
            (torch.float64, [1e300, 1e300, 1e300], 1),
            (torch.float32, [0., 103.], 1),
            (torch.float64, [0., 744.], 1),
        ]
        for dtype, values, target in cases:
            with self.subTest(dtype=dtype, values=values, target=target):
                logits = torch.tensor(values, dtype=dtype, requires_grad=True)
                # Read back the actual represented input values.
                actual_values = logits.detach().tolist()
                maximum = max(actual_values)
                terms = [math.exp(x - maximum) for x in actual_values]
                total = math.fsum(terms)
                other_sum = math.fsum(terms[i] for i in range(len(terms)) if i != target)
                if actual_values[target] == maximum:
                    expected_loss = math.log1p(other_sum)
                else:
                    expected_loss = (maximum - actual_values[target]) + math.log(total)
                expected_grad = [t / total for t in terms]
                expected_grad[target] = -other_sum / total
                loss = masked_cross_entropy(logits, torch.ones(len(values), dtype=torch.bool), target)
                loss.backward()
                expected_loss = torch.tensor(expected_loss, dtype=dtype)
                expected_grad = torch.tensor(expected_grad, dtype=dtype)
                self.assertGreater(loss.item(), 0.)
                self.assertLess(logits.grad[target].item(), 0.)
                torch.testing.assert_close(loss, expected_loss, rtol=2e-6, atol=0)
                torch.testing.assert_close(logits.grad, expected_grad, rtol=2e-6, atol=0)

    def test_cross_entropy_masks_single_and_extreme_ranges(self):
        for dtype in (torch.float32, torch.float64):
            for invalid in (-float('inf'), float('inf'), float('nan'), 1e30):
                with self.subTest(dtype=dtype, invalid=invalid):
                    logits = torch.tensor([invalid, 0., 20., invalid], dtype=dtype, requires_grad=True)
                    loss = masked_cross_entropy(logits, torch.tensor([False, True, True, False]), 2)
                    loss.backward()
                    expected = math.log1p(math.exp(-20.))
                    self.assertAlmostEqual(loss.item() / expected, 1., places=6)
                    self.assertEqual(logits.grad[[0, 3]].tolist(), [0., 0.])
                    self.assertLess(logits.grad[2].item(), 0.)
            single = torch.tensor([float('nan'), 5., -float('inf')], dtype=dtype, requires_grad=True)
            loss = masked_cross_entropy(single, torch.tensor([False, True, False]), 1)
            loss.backward()
            self.assertEqual(loss.item(), 0.)
            self.assertEqual(single.grad.tolist(), [0., 0., 0.])

            limit = torch.finfo(dtype).max
            for values, target, expected_grad in (
                ([limit, limit], 0, [-0.5, 0.5]),
                ([limit, -limit], 0, [0., 0.]),
                ([limit, 0.], 1, [1., -1.]),
                ([limit, limit, 0.], 2, [0.5, 0.5, -1.]),
            ):
                with self.subTest(dtype=dtype, values=values, target=target):
                    logits = torch.tensor(values, dtype=dtype, requires_grad=True)
                    loss = masked_cross_entropy(logits, torch.ones(len(values), dtype=torch.bool), target)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    torch.testing.assert_close(logits.grad, torch.tensor(expected_grad, dtype=dtype), rtol=0, atol=0)
            logits = torch.tensor([limit, -limit], dtype=dtype, requires_grad=True)
            with self.assertRaisesRegex(ValueError, "exceeds finite range"):
                masked_cross_entropy(logits, torch.tensor([True, True]), 1)

    def test_cross_entropy_low_precision_cpu_and_float8_rejection(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                logits = torch.tensor([0., 5., float('nan')], dtype=dtype, requires_grad=True)
                loss = masked_cross_entropy(logits, torch.tensor([True, True, False]), 1)
                loss.backward()
                expected = math.exp(-5.) / (1. + math.exp(-5.))
                self.assertEqual(loss.dtype, dtype)
                torch.testing.assert_close(loss, torch.tensor(math.log1p(math.exp(-5.)), dtype=dtype), rtol=0, atol=0)
                torch.testing.assert_close(logits.grad, torch.tensor([expected, -expected, 0.], dtype=dtype), rtol=0, atol=0)
        for name in ("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz"):
            dtype = getattr(torch, name, None)
            if dtype is not None:
                with self.subTest(dtype=dtype):
                    logits = torch.tensor([0., 1.]).to(dtype)
                    with self.assertRaisesRegex(ValueError, "unsupported logits dtype"):
                        masked_cross_entropy(logits, torch.tensor([True, True]), 1)

    def test_permutations_and_equivalent_graph_edge_order(self):
        original = self.score()
        order = [2, 0, 1]  # new index -> old index
        inverse = {old: new for new, old in enumerate(order)}
        graph = UnitGraph(tuple(self.units[i] for i in order), (self.edge,))
        actions = [Action(a.category, None if a.pointer is None else inverse[a.pointer]) for a in self.actions]
        permutation = [3, 2, 0, 4, 1]
        reordered = self.score(graph, self.types[order], self.features[order],
                               actions=[actions[i] for i in permutation], mask=self.mask[permutation])
        torch.testing.assert_close(reordered, original[permutation], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(torch.softmax(reordered, 0), torch.softmax(original, 0)[permutation])

    def test_stop_empty_graph_and_occupancy_connectivity(self):
        empty = UnitGraph((), ())
        result = self.score(empty, torch.empty(0, dtype=torch.long), torch.empty(0, 2),
                            actions=[Action(0), Action(2)], mask=torch.tensor([True, False]))
        self.assertEqual(torch.softmax(result, 0).tolist(), [1., 0.])
        no_edges = UnitGraph(self.units, ())
        self.assertFalse(torch.allclose(self.score(), self.score(no_edges)))
        with self.assertRaises(ValueError):
            self.score(actions=[Action(0, 0)], mask=torch.tensor([True]))

    def test_edge_rules_and_port_pairings_not_encoded(self):
        # Same adjacency and occupied ports; only the port-to-port pairing or
        # a connection rule differs. Supplied features remain identical.
        def edge(a_port, b_port, rule="r"):
            return Edge(Endpoint("a", a_port), Endpoint("b", b_port), rule)

        original = UnitGraph(self.units, (edge("x", "x"), edge("y", "y")))
        paired_differently = UnitGraph(self.units, (edge("x", "y"), edge("y", "x")))
        different_rule = UnitGraph(self.units, (edge("x", "x", "other"), edge("y", "y")))
        expected = self.score(original)
        for graph in (paired_differently, different_rule):
            with self.subTest(graph=graph):
                self.assertNotEqual(graph, original)
                torch.testing.assert_close(self.score(graph), expected, rtol=0, atol=0)

    def test_bad_inputs(self):
        bad_calls = [
            lambda: self.score(types=torch.tensor([0, 1, 3])),
            lambda: self.score(types=torch.tensor([0., 1., 2.])),
            lambda: self.score(features=torch.zeros(3, 1)),
            lambda: self.score(features=torch.full((3, 2), float('nan'))),
            lambda: self.score(condition=torch.tensor([0., float('inf')])),
            lambda: self.score(condition=self.condition.clone().requires_grad_()),
            lambda: self.score(mask=torch.ones(5)),
            lambda: self.score(mask=torch.zeros(5, dtype=torch.bool)),
            lambda: self.score(actions=[Action(1, 3)], mask=torch.tensor([True])),
            lambda: self.score(actions=[Action(3)], mask=torch.tensor([True])),
            lambda: self.score(actions=[Action(1, True)], mask=torch.tensor([True])),
            lambda: self.score(actions=[Action(1), Action(1)], mask=torch.tensor([True, False])),
            lambda: self.score(actions=[], mask=torch.tensor([], dtype=torch.bool)),
        ]
        for call in bad_calls:
            with self.subTest(call=call), self.assertRaises(ValueError):
                call()
        logits = self.score()
        for target in (-1, 5, 2, True, 0.0):
            with self.subTest(target=target), self.assertRaises(ValueError):
                masked_cross_entropy(logits, self.mask, target)
        with self.assertRaises(ValueError):
            masked_cross_entropy(torch.tensor([float('nan')]), torch.tensor([True]), 0)

    def test_external_condition_is_used_but_no_endpoint_argument(self):
        # Fixed partial state, actions and mask; only permitted pocket vector changes.
        # This demonstrates numerical usage, not external provenance certification.
        before = self.score()
        after = self.score(condition=torch.tensor([9., -5.]))
        self.assertFalse(torch.allclose(before[self.mask], after[self.mask]))
        with self.assertRaises(TypeError):
            self.model(self.graph, self.types, self.features, self.condition,
                       self.actions, self.mask, clean_peptide=self.graph)

    def test_train_same_synthetic_path(self):
        # Two observed partial states and an explicit STOP; fixed caller-owned
        # legality and supervision, not teacher access to any complete endpoint.
        one = UnitGraph(self.units[:1], ())
        path = [
            (one, self.types[:1], self.features[:1], [Action(0), Action(1, 0)], 1),
            (self.graph, self.types, self.features, [Action(0), Action(1, 1)], 0),
        ]
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.02)
        def path_loss():
            losses = []
            for graph, types, features, actions, target in path:
                mask = torch.ones(len(actions), dtype=torch.bool)
                logits = self.model(graph, types, features, self.condition, actions, mask)
                losses.append(masked_cross_entropy(logits, mask, target))
            return torch.stack(losses).sum()
        initial = path_loss().item()
        for _ in range(45):
            optimizer.zero_grad()
            loss = path_loss()
            loss.backward()
            optimizer.step()
        self.assertLess(path_loss().item(), initial * 0.2)


if __name__ == '__main__':
    unittest.main()
