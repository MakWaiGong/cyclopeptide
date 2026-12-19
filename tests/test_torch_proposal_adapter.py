"""Synthetic interface tests, not evidence of chemistry or model quality."""

import random
import types
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from cyclopeptide.chemistry.subgraph import Unit, UnitGraph
    from cyclopeptide.proposal.graph import (ProposalCallbacks, ProposalStatus,
                                             masked_distribution, propose_graph)
    from cyclopeptide.proposal.torch_adapter import TorchGraphLogits
    from cyclopeptide.proposal.torch_proposal import Action, TorchGraphProposal, masked_cross_entropy


@unittest.skipIf(torch is None, 'requires optional PyTorch')
class TorchGraphAdapterTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng():
            torch.manual_seed(23)
            self.model = TorchGraphProposal(2, 4, 1, 1, 0, hidden_dim=8)
        self.empty = UnitGraph((), ())
        self.stop, self.a, self.b, self.blocked = (Action(0), Action(1), Action(2), Action(3))
        self.features_calls = []

    def features(self, graph, protein, region):
        self.features_calls.append((protein, region))
        n = len(graph.units)
        return (torch.zeros(n, dtype=torch.long), torch.zeros(n, 1),
                torch.tensor([protein + region], dtype=torch.float))

    def callbacks(self, adapter):
        def transition(graph, action):
            self.assertIn(action, (self.a, self.b))
            return UnitGraph((Unit('u', 'A' if action == self.a else 'B', '', ()),), ())
        return ProposalCallbacks(
            candidates=lambda graph, protein, region: (self.stop, self.a, self.b, self.blocked)
                if not graph.units else (self.stop, self.blocked),
            legal=lambda graph, action, protein, region: action != self.blocked,
            transition=transition, logits=adapter,
            validate_complete=lambda graph: len(graph.units) == 1,
            stop_action=self.stop)

    def test_trained_scorer_replays_through_sampler_and_filters_actions(self):
        # A tiny synthetic optimizer step only checks the trained-object interface.
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)
        types, features, condition = self.features(self.empty, 1., 2.)
        scores = self.model(self.empty, types, features, condition, [self.a, self.b],
                            torch.tensor([True, True]))
        loss = masked_cross_entropy(scores, torch.tensor([True, True]), 0)
        loss.backward()
        optimizer.step()
        before_grads = [None if p.grad is None else p.grad.clone() for p in self.model.parameters()]
        seen = []
        def observe(module, inputs):
            seen.append((module.training, torch.is_grad_enabled(), tuple(inputs[4])))
        hook = self.model.register_forward_pre_hook(observe)
        self.model.train()
        self.model.message.eval()  # mixed flags must be restored, not flattened
        prior_flags = [m.training for m in self.model.modules()]
        adapter = TorchGraphLogits(self.model, self.features)
        cb = self.callbacks(adapter)
        try:
            actions, probabilities = masked_distribution(self.empty, 1., 2., cb)
            self.assertEqual(actions, (self.a, self.b))
            self.assertAlmostEqual(sum(probabilities), 1.)
            first = [propose_graph(self.empty, 1., 2., cb, random.Random(seed), 2)
                     for seed in range(20)]
            second = [propose_graph(self.empty, 1., 2., cb, random.Random(seed), 2)
                      for seed in range(20)]
        finally:
            hook.remove()
        self.assertEqual(first, second)
        self.assertTrue(all(r.status == ProposalStatus.SUCCESS and r.actions[-1] == self.stop
                            and self.blocked not in r.actions for r in first))
        self.assertTrue(all(not training and not grad and self.blocked not in actions
                            for training, grad, actions in seen))
        self.assertEqual([m.training for m in self.model.modules()], prior_flags)
        for p, grad in zip(self.model.parameters(), before_grads):
            if grad is None:
                self.assertIsNone(p.grad)
            else:
                torch.testing.assert_close(p.grad, grad)
        self.assertTrue(all(call == (1., 2.) for call in self.features_calls[1:]))

    def test_exact_logit_order_and_restore_on_invalid_features(self):
        adapter = TorchGraphLogits(self.model, self.features)
        actions = (self.b, self.a)
        types, features, condition = self.features(self.empty, 0., 0.)
        self.model.eval()
        with torch.no_grad():
            expected = self.model(self.empty, types, features, condition, actions,
                                  torch.ones(2, dtype=torch.bool)).tolist()
        self.model.train()
        self.model.message.eval()
        flags = [m.training for m in self.model.modules()]
        self.assertEqual(adapter(self.empty, actions, 0., 0.), tuple(expected))
        self.assertEqual([m.training for m in self.model.modules()], flags)
        bad = TorchGraphLogits(self.model, lambda *args: (torch.zeros(1, dtype=torch.long),
                                                           torch.zeros(1, 1), torch.zeros(1)))
        with self.assertRaises(ValueError):
            bad(self.empty, actions, 0., 0.)
        self.assertEqual([m.training for m in self.model.modules()], flags)
        with self.assertRaises(ValueError):
            adapter(self.empty, (), 0., 0.)

    def test_restores_mixed_flags_on_feature_and_forward_hook_exceptions(self):
        self.model.train()
        self.model.message.eval()
        flags = [m.training for m in self.model.modules()]

        def fail_features(*args):
            self.assertTrue(all(not m.training for m in self.model.modules()))
            self.assertFalse(torch.is_grad_enabled())
            raise RuntimeError('feature failure')

        with self.assertRaisesRegex(RuntimeError, 'feature failure'):
            TorchGraphLogits(self.model, fail_features)(self.empty, (self.a,), 0., 0.)
        self.assertEqual([m.training for m in self.model.modules()], flags)

        def fail_hook(module, inputs):
            self.assertTrue(all(not m.training for m in self.model.modules()))
            self.assertFalse(torch.is_grad_enabled())
            raise RuntimeError('hook failure')

        hook = self.model.register_forward_pre_hook(fail_hook)
        try:
            with self.assertRaisesRegex(RuntimeError, 'hook failure'):
                TorchGraphLogits(self.model, self.features)(self.empty, (self.a,), 0., 0.)
        finally:
            hook.remove()
        self.assertEqual([m.training for m in self.model.modules()], flags)

    def test_rejects_custom_train_before_features_or_state_changes(self):
        class SideEffectModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.train_calls = 0

            def train(self, mode=True):
                self.train_calls += 1
                return super().train(mode)

        adapter = TorchGraphLogits(self.model, self.features)
        # Attach after adapter creation: the check must run on every call.
        self.model.extra = SideEffectModule()
        flags = [m.training for m in self.model.modules()]
        with self.assertRaisesRegex(ValueError, 'must not override train'):
            adapter(self.empty, (self.a,), 0., 0.)
        self.assertEqual(self.model.extra.train_calls, 0)
        self.assertEqual([m.training for m in self.model.modules()], flags)
        self.assertEqual(self.features_calls, [])

    def test_rejects_instance_train_override_and_bypasses_custom_eval(self):
        calls = []

        def custom_train(module, mode=True):
            calls.append(mode)
            return torch.nn.Module.train(module, mode)

        self.model.train = types.MethodType(custom_train, self.model)
        flags = [m.training for m in self.model.modules()]
        adapter = TorchGraphLogits(self.model, self.features)
        with self.assertRaisesRegex(ValueError, 'must not override train'):
            adapter(self.empty, (self.a,), 0., 0.)
        self.assertEqual(calls, [])
        self.assertEqual(self.features_calls, [])
        self.assertEqual([m.training for m in self.model.modules()], flags)

        del self.model.train
        self.model.eval = lambda: self.fail('custom eval must not be called')
        self.assertEqual(len(adapter(self.empty, (self.a,), 0., 0.)), 1)
        self.assertEqual([m.training for m in self.model.modules()], flags)


if __name__ == '__main__':
    unittest.main()
