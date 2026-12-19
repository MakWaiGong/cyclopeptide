import copy
import unittest
from dataclasses import replace
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

from cyclopeptide.chemistry.subgraph import Unit, UnitGraph
from cyclopeptide.proposal.graph import ProposalCallbacks

if torch is not None:
    from cyclopeptide.proposal.torch_proposal import Action, TorchGraphProposal
    from cyclopeptide.proposal.torch_edge_proposal import TorchEdgeGraphProposal
    from cyclopeptide.proposal.torch_bound_proposal import TorchBoundGraphProposal
    from cyclopeptide.proposal.torch_trajectory import Trajectory, trajectory_loss
    from cyclopeptide.proposal.torch_trajectory_training import TrajectoryRecord, train_trajectory
    import cyclopeptide.proposal.torch_trajectory_training as training
    STOP, ADD, ALT = Action(0), Action(1), Action(2)

EMPTY = UnitGraph((), ())


def make_model(version=1):
    args = (1, 3, 1, 1, 1)
    if version == 1:
        return TorchGraphProposal(*args, hidden_dim=4)
    kw = dict(rules=("bond",), edge_order_semantics="ordered")
    if version == 2:
        return TorchEdgeGraphProposal(*args, hidden_dim=4, **kw)
    return TorchBoundGraphProposal(*args, hidden_dim=4, **kw,
                                   template_ports={"t": ()}, template_type_ids={"t": 0})


def features(graph, protein, region):
    assert protein == "protein" and region == "region"
    n = len(graph.units)
    return torch.zeros(n, dtype=torch.long), torch.full((n, 1), 0.25), torch.tensor([0.5])


def transition(graph, action):
    return UnitGraph(graph.units + (Unit(str(len(graph.units)), "t", "", ()),), graph.edges)


def callbacks():
    return ProposalCallbacks(lambda g, p, r: (ADD, ALT, STOP),
                             lambda g, a, p, r: a != STOP or len(g.units) >= 1,
                             transition, lambda *args: None, lambda g: len(g.units) >= 1, STOP)


def record(parent, source, action):
    return TrajectoryRecord(parent, source, Trajectory(EMPTY, (action, STOP), "protein", "region"))


def run(model, train=None, val=None, **kwargs):
    if train is None:
        train = [record("p1", "s1", ADD)]
    if val is None:
        val = [record("p2", "s2", ALT)]
    config = dict(learning_rate=0.1, epochs=3, seed=17)
    config.update(kwargs)
    return train_trajectory(model, train, val, callbacks(), features, **config)


def snapshot(model):
    return (copy.deepcopy(model.state_dict()), [m.training for m in model.modules()],
            [None if p.grad is None else p.grad.clone() for p in model.parameters()])


def assert_snapshot(test, model, saved):
    state, flags, grads = saved
    for key, value in state.items():
        if isinstance(value, torch.Tensor):
            test.assertTrue(torch.equal(value, model.state_dict()[key]), key)
        else:
            test.assertEqual(value, model.state_dict()[key])
    test.assertEqual(flags, [m.training for m in model.modules()])
    for a, p in zip(grads, model.parameters()):
        test.assertTrue((a is None and p.grad is None) or
                        (a is not None and p.grad is not None and torch.equal(a, p.grad)))


@unittest.skipIf(torch is None, "torch is not installed")
class TestTrajectoryTraining(unittest.TestCase):
    def test_global_module_hooks_fail_closed_without_side_effects(self):
        module = torch.nn.modules.module
        cases = (
            ("register_module_forward_pre_hook", "_global_forward_pre_hooks"),
            ("register_module_forward_hook", "_global_forward_hooks"),
            ("register_module_full_backward_pre_hook", "_global_backward_pre_hooks"),
            ("register_module_full_backward_hook", "_global_backward_hooks"),
            ("register_module_module_registration_hook", "_global_module_registration_hooks"),
            ("register_module_parameter_registration_hook", "_global_parameter_registration_hooks"),
            ("register_module_buffer_registration_hook", "_global_buffer_registration_hooks"),
        )
        for version in (1, 2, 3):
            for register_name, registry_name in cases:
                with self.subTest(version=version, hook=register_name):
                    model = make_model(version)
                    model.eval()
                    next(model.parameters()).grad = torch.ones_like(next(model.parameters()))
                    saved = snapshot(model)
                    external = torch.nn.Parameter(torch.tensor([0.25]))
                    external.grad = torch.tensor([3.0])
                    rng = torch.get_rng_state().clone()
                    calls = []
                    def hook(*args):
                        calls.append(args)
                        # A global forward hook could otherwise connect this leaf.
                        if register_name == "register_module_forward_hook":
                            return args[-1] + external
                    handle = getattr(module, register_name)(hook)
                    try:
                        registry = getattr(module, registry_name)
                        self.assertIs(registry[handle.id], hook)
                        with patch.object(training, "trajectory_loss") as loss, \
                             patch.object(torch.optim.SGD, "step") as step:
                            with self.assertRaisesRegex(ValueError, "global module hooks"):
                                run(model)
                        loss.assert_not_called()
                        step.assert_not_called()
                        self.assertEqual(calls, [])
                        self.assertIs(registry[handle.id], hook)
                        self.assertTrue(torch.equal(external.detach(), torch.tensor([0.25])))
                        self.assertTrue(torch.equal(external.grad, torch.tensor([3.0])))
                        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                        assert_snapshot(self, model, saved)
                    finally:
                        handle.remove()

    def test_hooks_registered_during_input_copy_are_rejected(self):
        model = make_model()
        saved = snapshot(model)
        rng = torch.get_rng_state().clone()
        handles = []
        def hook(*args):
            raise AssertionError("hook must not run")
        class CopyRegistersHook:
            def __deepcopy__(self, memo):
                torch.rand(1)
                handles.append(torch.nn.modules.module.register_module_forward_hook(hook))
                return self
        train = record("a", "x", ADD)
        train = replace(train, trajectory=replace(train.trajectory, protein=CopyRegistersHook()))
        try:
            with patch.object(training, "trajectory_loss") as loss:
                with self.assertRaisesRegex(ValueError, "global module hooks"):
                    run(model, train=[train])
            loss.assert_not_called()
            self.assertEqual(len(handles), 1)
            self.assertIs(torch.nn.modules.module._global_forward_hooks[handles[0].id], hook)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            assert_snapshot(self, model, saved)
        finally:
            for handle in handles:
                handle.remove()

    def test_missing_global_hook_registry_fails_closed(self):
        model = make_model()
        saved = snapshot(model)
        rng = torch.get_rng_state().clone()
        with patch.object(torch.nn.modules.module, "_global_forward_hooks", None):
            with self.assertRaisesRegex(RuntimeError, "cannot inspect"):
                run(model)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        assert_snapshot(self, model, saved)

    def test_versions_selection_replay_and_unchanged_inputs(self):
        for version in (1, 2, 3):
            with self.subTest(version=version):
                torch.manual_seed(3)
                model = make_model(version)
                model.eval()
                model.score.train()
                next(model.parameters()).grad = torch.ones_like(next(model.parameters()))
                saved = snapshot(model)
                train = [record("a", "x", ADD)]
                val = [record("b", "y", ALT)]
                original = copy.deepcopy((train, val))
                rng = torch.get_rng_state().clone()
                result = run(model, train, val)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                again = run(model, train, val)
                self.assertEqual(result.train_losses, again.train_losses)
                self.assertEqual(result.val_losses, again.val_losses)
                self.assertEqual(len(result.val_losses), 4)
                self.assertEqual(result.best_epoch, result.val_losses.index(min(result.val_losses)))
                self.assertIsNot(result.best_model, model)
                self.assertEqual((train, val), original)
                assert_snapshot(self, model, saved)
                measured = trajectory_loss(result.best_model, [val[0].trajectory], callbacks(), features)
                self.assertAlmostEqual(measured.item(), min(result.val_losses), places=6)
                if version == 3:
                    self.assertEqual(result.best_model.get_extra_state(), model.get_extra_state())
                    cloned = copy.deepcopy(result.best_model)
                    self.assertEqual(cloned.get_extra_state(), model.get_extra_state())

    def test_validation_selects_best_not_final_against_train_updates(self):
        torch.manual_seed(7)
        model = make_model()
        # Opposing labels guarantee explicit verification rather than assuming
        # that the final epoch is the best one.
        result = run(model, epochs=4, learning_rate=0.05)
        self.assertLess(result.train_losses[-1], result.train_losses[0])
        self.assertGreater(result.val_losses[-1], result.val_losses[0])
        self.assertLess(result.best_epoch, 4)
        self.assertAlmostEqual(trajectory_loss(result.best_model,
            [record("b", "y", ALT).trajectory], callbacks(), features).item(),
            min(result.val_losses), places=6)

    def test_patience_stops_and_ties_keep_first(self):
        model = make_model()
        # Constant scoring isolates tie handling from numerical convergence.
        with patch.object(training, "_score", return_value=1.0):
            result = run(model, epochs=8, patience=2)
        self.assertEqual(result.best_epoch, 0)
        self.assertEqual(result.val_losses, (1.0, 1.0, 1.0))
        assert_snapshot(self, result.best_model, snapshot(model))
        for bad in (0, -1, True, 1.5):
            with self.subTest(patience=bad), self.assertRaisesRegex(ValueError, "patience"):
                run(model, patience=bad)

    def test_val_targets_do_not_change_training_updates_for_pure_callbacks(self):
        torch.manual_seed(21)
        model = make_model()
        original_step = torch.optim.SGD.step
        observed = []
        def capture_step(optimizer, *args, **kwargs):
            result = original_step(optimizer, *args, **kwargs)
            observed.append(tuple(p.detach().clone() for group in optimizer.param_groups
                                  for p in group["params"]))
            return result
        with patch.object(torch.optim.SGD, "step", capture_step):
            same = run(model, val=[record("v", "s", ADD)], epochs=3)
            first, observed = observed, []
            opposite = run(model, val=[record("v", "s", ALT)], epochs=3)
        self.assertEqual(len(first), 3)
        self.assertEqual(len(observed), 3)
        for a, b in zip(first, observed):
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)))
        self.assertNotEqual(same.val_losses, opposite.val_losses)

    def test_overlap_and_validation_guards(self):
        model = make_model()
        for other, name in ((record("p1", "z", ALT), "parent_id"),
                            (record("z", "s1", ALT), "source_id")):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                run(model, val=[other])
        for kwargs in (dict(learning_rate=float("nan")), dict(learning_rate=0),
                       dict(seed=True), dict(epochs=-1), dict(epochs=True)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run(model, **kwargs)
        model.score[1] = torch.nn.Dropout()
        with self.assertRaisesRegex(ValueError, "standard deterministic"):
            run(model)

    def test_callbacks_receive_only_current_graph_and_context(self):
        observed = []
        cb = callbacks()
        def candidates(g, p, r):
            self.assertIsInstance(g, UnitGraph)
            self.assertEqual((p, r), ("protein", "region"))
            observed.append(len(g.units))
            return cb.candidates(g, p, r)
        wrapped = replace(cb, candidates=candidates)
        model = make_model()
        train_trajectory(model, [record("a", "x", ADD)], [record("b", "y", ALT)],
                         wrapped, features, learning_rate=0.1, epochs=1, seed=2)
        self.assertTrue(observed)
        self.assertEqual(set(observed), {0, 1})

    def test_external_feature_autograd_is_rejected_without_side_effects(self):
        for version in (1, 2, 3):
            for feature in ("nodes", "condition"):
                with self.subTest(version=version, feature=feature):
                    model = make_model(version)
                    saved = snapshot(model)
                    rng = torch.get_rng_state().clone()
                    external = torch.nn.Parameter(torch.tensor([0.25]))
                    external.grad = torch.tensor([3.0])
                    def connected(graph, protein, region):
                        ids, nodes, cond = features(graph, protein, region)
                        if feature == "nodes":
                            nodes = (external * 2).expand(len(graph.units), 1)
                        else:
                            cond = external
                        return ids, nodes, cond
                    with self.assertRaisesRegex(ValueError, "autograd graph"):
                        train_trajectory(model, [record("a", "x", ADD)],
                                         [record("b", "y", ALT)], callbacks(), connected,
                                         learning_rate=0.1, epochs=2, seed=4)
                    self.assertTrue(torch.equal(external.detach(), torch.tensor([0.25])))
                    self.assertTrue(torch.equal(external.grad, torch.tensor([3.0])))
                    self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                    assert_snapshot(self, model, saved)

    def test_val_only_connected_feature_rejected_before_any_update(self):
        for version in (1, 2, 3):
            with self.subTest(version=version):
                model = make_model(version)
                model.eval()
                next(model.parameters()).grad = torch.ones_like(next(model.parameters()))
                saved = snapshot(model)
                rng = torch.get_rng_state().clone()
                external = torch.nn.Parameter(torch.tensor([0.25]))
                external.grad = torch.tensor([3.0])
                train = record("a", "x", ADD)
                val = record("b", "y", ALT)
                val = replace(val, trajectory=replace(val.trajectory, region="validation"))
                seen = []
                def split_features(graph, protein, region):
                    seen.append(region)
                    ids, nodes, cond = features(graph, protein, "region")
                    if region == "validation":
                        nodes = (external * 2).expand(len(graph.units), 1)
                    return ids, nodes, cond
                with patch.object(torch.optim.SGD, "step") as step:
                    with self.assertRaisesRegex(ValueError, "autograd graph"):
                        train_trajectory(model, [train], [val], callbacks(), split_features,
                                         learning_rate=0.1, epochs=2, seed=4)
                self.assertEqual(seen, ["region", "region", "validation"])
                step.assert_not_called()
                self.assertTrue(torch.equal(external.detach(), torch.tensor([0.25])))
                self.assertTrue(torch.equal(external.grad, torch.tensor([3.0])))
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                assert_snapshot(self, model, saved)

    def test_caller_detached_features_do_not_mutate_external_leaf(self):
        for version in (1, 2, 3):
            with self.subTest(version=version):
                model = make_model(version)
                saved = snapshot(model)
                rng = torch.get_rng_state().clone()
                external = torch.nn.Parameter(torch.tensor([0.25]))
                external.grad = torch.tensor([3.0])
                def detached(graph, protein, region):
                    ids, _, cond = features(graph, protein, region)
                    return ids, external.detach().expand(len(graph.units), 1), cond
                result = train_trajectory(model, [record("a", "x", ADD)],
                                          [record("b", "y", ALT)], callbacks(), detached,
                                          learning_rate=0.1, epochs=2, seed=4)
                self.assertEqual(len(result.train_losses), 3)
                self.assertTrue(torch.equal(external.detach(), torch.tensor([0.25])))
                self.assertTrue(torch.equal(external.grad, torch.tensor([3.0])))
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                assert_snapshot(self, model, saved)

    def test_nonfinite_grad_failure_restores_model_and_rng(self):
        model = make_model(3)
        saved = snapshot(model)
        rng = torch.get_rng_state().clone()
        real = training.trajectory_loss
        calls = []
        def broken(*args):
            loss = real(*args)
            calls.append(None)
            if len(calls) == 3:
                loss.register_hook(lambda grad: grad * float("nan"))
            return loss
        with patch.object(training, "trajectory_loss", broken):
            with self.assertRaisesRegex(ValueError, "non-finite gradient"):
                run(model)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        assert_snapshot(self, model, saved)

    def test_callback_exception_and_nonfinite_parameter_restore(self):
        model = make_model()
        saved = snapshot(model)
        rng = torch.get_rng_state().clone()
        def fail(*args):
            torch.rand(1)
            raise RuntimeError("synthetic failure")
        with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
            train_trajectory(model, [record("a", "x", ADD)], [record("b", "y", ALT)],
                             callbacks(), fail, learning_rate=0.1, epochs=1, seed=4)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        assert_snapshot(self, model, saved)
        with torch.no_grad():
            next(model.parameters()).fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "non-finite parameter"):
            run(model)

    def test_nonfinite_loss_and_post_step_parameter_failure(self):
        model = make_model()
        saved = snapshot(model)
        rng = torch.get_rng_state().clone()
        real_loss = training.trajectory_loss
        with patch.object(training, "trajectory_loss",
                          side_effect=lambda *args: real_loss(*args) * float("nan")):
            with self.assertRaisesRegex(ValueError, "non-finite loss"):
                run(model)
        original_step = torch.optim.SGD.step
        def bad_step(optimizer, *args, **kwargs):
            result = original_step(optimizer, *args, **kwargs)
            with torch.no_grad():
                optimizer.param_groups[0]["params"][0].fill_(float("inf"))
            return result
        with patch.object(torch.optim.SGD, "step", bad_step):
            with self.assertRaisesRegex(ValueError, "non-finite parameter"):
                run(model)
        assert_snapshot(self, model, saved)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_no_updates_tie_and_disabled_autograd(self):
        model = make_model()
        result = run(model, epochs=0)
        self.assertEqual(result.best_epoch, 0)
        self.assertEqual(len(result.val_losses), 1)
        with torch.no_grad(), self.assertRaisesRegex(ValueError, "autograd"):
            run(model)


if __name__ == "__main__":
    unittest.main()
