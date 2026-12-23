"""Synthetic dynamics tests; no real dataset, catalog download, or training run."""
from dataclasses import replace
from pathlib import Path
import math
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

try:
    import torch
except ImportError:
    torch = None

from cyclopeptide.flow.joint_schema import JointLayout

if torch is not None:
    from cyclopeptide.flow.joint_dynamics import (
        ModelCallBudgetExceeded, joint_flow_loss, make_joint_path, sample_joint_flow,
    )


def layout():
    # A deliberately tiny slot alphabet: these tests do not claim chemistry.
    return JointLayout(max_residues=2, min_residues=1,
                       residue_codes=('ALA', 'CYS'),
                       atom_keys=(('ALA', 'CA'), ('CYS', 'SG')),
                       catalog_sha256='a' * 64)


if torch is not None:
    class FakeJointModel(torch.nn.Module):
        """Implements only the shared forward/catalog protocol, not the real model."""

        def __init__(self, *, coupled=False, deterministic=False, random_forward=False):
            super().__init__()
            self.catalog = SimpleNamespace(layout=layout())
            self.scale = torch.nn.Parameter(torch.tensor(0., dtype=torch.float64))
            self.child = torch.nn.Sequential(torch.nn.Dropout(.5))
            self.records = []
            self.coupled = coupled
            self.deterministic = deterministic
            self.random_forward = random_forward
            self.fail_at = None
            self.nonfinite = False

        def forward(self, *, tokens, x, t, target_coordinates, target_elements,
                    target_residues, interface_mask, mode='glob',
                    retained_positions=None, retained_mask=None):
            self.records.append(dict(tokens=tokens.detach().clone(), x=x.detach().clone(),
                                     time=t.item(), mode=mode, grad=torch.is_grad_enabled(),
                                     flags=tuple(m.training for m in self.modules())))
            if self.random_forward:
                torch.rand(())  # The sampler also isolates accidental forward RNG use.
            if self.fail_at == len(self.records):
                raise RuntimeError('intentional fake-model failure')
            d = self.catalog.layout
            known = (tokens[:-1] != d.residue_mask_token).sum() + (tokens[-1] != d.closure_mask_token)
            velocity = self.scale.expand_as(x) + (known.to(x.dtype) if self.coupled else 0.)
            residue_logits = self.scale * torch.arange(d.pad_token + 1, dtype=x.dtype, device=x.device)
            residue_logits = residue_logits.expand(d.max_residues, -1)
            closure_logits = self.scale * torch.arange(d.closure_mask_token, dtype=x.dtype, device=x.device)
            if self.deterministic:
                # Strongly dependent events: each next choice changes when an
                # earlier token is revealed, but all finite logits remain valid.
                chosen = int(known.item()) % (d.pad_token + 1)
                residue_logits = x.new_full((d.max_residues, d.pad_token + 1), -10000.)
                residue_logits[:, chosen] = 0.
                closure_logits = x.new_full((d.closure_mask_token,), -10000.)
                closure_logits[int(known.item()) % d.closure_mask_token] = 0.
            if self.nonfinite:
                velocity = velocity * float('nan')
            return SimpleNamespace(velocity=velocity, residue_logits=residue_logits,
                                   closure_logits=closure_logits,
                                   geometry_valid=torch.empty(0, dtype=torch.bool, device=x.device))


@unittest.skipIf(torch is None, 'optional PyTorch is not installed')
class JointDynamicsTests(unittest.TestCase):
    def setUp(self):
        self.layout = layout()
        self.x = torch.zeros((self.layout.num_atom_slots, 3), dtype=torch.float64)
        self.labels = torch.tensor([0, self.layout.pad_token, 0], dtype=torch.long)
        self.context = dict(target_coordinates=torch.tensor([[2., 0., 0.], [3., 0., 0.]], dtype=self.x.dtype),
                            target_elements=torch.tensor([0, 1]), target_residues=torch.tensor([0, 0]),
                            interface_mask=torch.tensor([True, False]))

    def path(self, *, endpoint=None, uniforms=None, mode='glob', time=.5):
        return make_joint_path(self.labels, self.x if endpoint is None else endpoint, self.x,
                               t=time, reveal_uniforms=self.x.new_tensor([.75] * 3 if uniforms is None else uniforms),
                               layout=self.layout, mode=mode)

    def loss(self, model, path, **options):
        weights = dict(coordinate_weight=1., discrete_weight=1.)
        weights.update(options)
        return joint_flow_loss(model, path, self.context, **weights)

    def sample(self, model, **options):
        kwargs = dict(initial_x=self.x, seed=19, max_step=1., max_model_calls=100)
        kwargs.update(options)
        return sample_joint_flow(model, self.context, **kwargs)

    def test_path_interpolation_and_inclusive_reveal_threshold(self):
        endpoint = self.x + 2.
        path = self.path(endpoint=endpoint, uniforms=[.25, .5, .75])
        self.assertTrue(torch.equal(path.state.tokens, torch.tensor([0, 2, 2])))
        self.assertTrue(torch.equal(path.state.x, self.x + 1.))
        self.assertTrue(torch.equal(path.target_velocity, self.x + 2.))
        self.assertTrue(torch.equal(path.endpoint_tokens, self.labels))
        path.state.tokens[0] = 1
        self.assertEqual(path.endpoint_tokens[0].item(), 0)
        self.assertEqual(self.labels[0].item(), 0)

    def test_unrevealed_truth_never_reaches_forward(self):
        model = FakeJointModel()
        first = self.path()
        changed_labels = self.labels.clone()
        changed_labels[0] = 1
        second = make_joint_path(changed_labels, self.x, self.x, t=.5,
                                 reveal_uniforms=self.x.new_full((3,), .75),
                                 layout=self.layout, mode='glob')
        self.loss(model, first)
        self.loss(model, second)
        self.assertTrue(torch.equal(model.records[0]['tokens'], torch.tensor([3, 3, 2])))
        for key in ('tokens', 'x'):
            self.assertTrue(torch.equal(model.records[0][key], model.records[1][key]))
        self.assertEqual(model.records[0]['time'], model.records[1]['time'])

    def test_all_slot_coordinate_loss_responds_to_ghost_and_uses_3k(self):
        model = FakeJointModel()
        baseline = self.loss(model, self.path())
        endpoint = self.x.clone()
        # Slot 3 is a CYS atom in the PAD residue: explicitly a ghost here.
        endpoint[-1, 2] = 6.
        changed = self.loss(model, self.path(endpoint=endpoint))
        self.assertEqual(baseline.coordinate.item(), 0.)
        self.assertEqual(changed.coordinate.item(), 36. / self.x.numel())
        full_length = make_joint_path(torch.tensor([0, 1, 0]), endpoint, self.x, t=.5,
                                     reveal_uniforms=self.x.new_full((3,), .75),
                                     layout=self.layout, mode='glob')
        self.assertEqual(self.loss(model, full_length).coordinate.item(), changed.coordinate.item())

    def test_masked_ce_has_fixed_num_tokens_denominator(self):
        model = FakeJointModel()
        all_masked = self.loss(model, self.path())
        one_masked = self.loss(model, self.path(uniforms=[.75, .25, .25]))
        closure_only = self.loss(model, self.path(uniforms=[.25, .25, .75]))
        self.assertAlmostEqual(all_masked.discrete.item(), (2 * math.log(3) + math.log(2)) / 3)
        self.assertAlmostEqual(one_masked.discrete.item(), math.log(3) / 3)
        self.assertAlmostEqual(closure_only.discrete.item(), math.log(2) / 3)

    def test_known_and_repair_ce_zero_with_coordinate_motion(self):
        model = FakeJointModel()
        known = self.loss(model, self.path(uniforms=[.25] * 3))
        repair = self.loss(model, self.path(mode='repair', endpoint=self.x + 2.))
        self.assertEqual(known.discrete.item(), 0.)
        self.assertEqual(repair.discrete.item(), 0.)
        self.assertEqual(repair.coordinate.item(), 4.)
        self.assertTrue(torch.equal(model.records[-1]['tokens'], self.labels))

    def test_both_losses_have_finite_nonzero_shared_gradients(self):
        model = FakeJointModel()
        with torch.no_grad():
            model.scale.fill_(.2)
        result = self.loss(model, self.path(endpoint=self.x + 1.))
        for objective in (result.coordinate, result.discrete, result.total):
            gradient, = torch.autograd.grad(objective, (model.scale,), retain_graph=True)
            self.assertTrue(torch.isfinite(gradient).item())
            self.assertNotEqual(gradient.item(), 0.)
        self.assertTrue(model.training)
        self.assertTrue(model.records[-1]['grad'])

    def test_loss_rejects_bad_weights_path_and_catalog(self):
        model = FakeJointModel()
        for weights in ((0., 0.), (-1., 1.), (1., float('nan')), (True, 1.)):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                self.loss(model, self.path(), coordinate_weight=weights[0], discrete_weight=weights[1])
        changed = replace(self.layout, catalog_sha256='b' * 64)
        with self.assertRaisesRegex(ValueError, 'layout'):
            self.loss(model, replace(self.path(), layout=changed))
        path = self.path(uniforms=[.25] * 3)
        path.state.tokens[0] = 1
        with self.assertRaisesRegex(ValueError, 'known path tokens'):
            self.loss(model, path)
        self.assertEqual(len(model.records), 0)

    def test_event_order_left_limit_calls_and_joint_motion(self):
        model = FakeJointModel(coupled=True, deterministic=True)
        result = self.sample(model, event_times={0: .5, 1: .25, 2: .75})
        self.assertEqual([e.token_index for e in result.events], [1, 0, 2])
        self.assertEqual([e.model_call for e in result.events], [2, 4, 6])
        self.assertEqual(result.model_calls, 7)
        self.assertEqual(len(model.records), 7)
        self.assertEqual([r['time'] for r in model.records], [0., .25, .25, .5, .5, .75, .75])
        self.assertEqual(result.tokens.tolist(), [1, 0, 0])
        self.assertTrue(torch.equal(result.x, self.x + 1.5))
        self.assertTrue(torch.equal(model.records[0]['tokens'], torch.tensor([3, 3, 2])))
        for event in result.events:
            before = model.records[event.model_call - 1]
            after = model.records[event.model_call]
            mask_value = self.layout.residue_mask_token if event.token_index < 2 else self.layout.closure_mask_token
            self.assertEqual(before['tokens'][event.token_index].item(), mask_value)
            self.assertEqual(after['tokens'][event.token_index].item(), event.token)
            self.assertTrue(torch.equal(before['x'], after['x']))
        self.assertEqual(result.final_time, 1.)
        self.assertEqual(result.integrator, 'euler')

    def test_small_steps_never_cross_event_and_do_not_use_full_graph_first(self):
        model = FakeJointModel(coupled=True)
        result = self.sample(model, max_step=.125, event_times=[.3, .55, .8])
        for step in result.steps:
            self.assertGreater(step.end_time, step.start_time)
            self.assertLessEqual(step.end_time - step.start_time, .125)
            self.assertFalse(any(step.start_time < e.time < step.end_time for e in result.events))
            expected = model.records[step.model_call - 1]['tokens'].tolist()
            self.assertEqual(step.tokens, tuple(expected))
        first_event = result.events[0]
        self.assertTrue(any(step.end_time == first_event.time for step in result.steps))
        self.assertGreater(len(result.steps), 4)
        self.assertEqual(result.model_calls, len(result.steps) + len(result.events))
        self.assertTrue(torch.equal(model.records[0]['tokens'], torch.tensor([3, 3, 2])))

    def test_event_logits_use_integrated_coordinates_not_start_coordinates(self):
        class CoordinateConditional(FakeJointModel):
            def forward(self, **kwargs):
                result = super().forward(**kwargs)
                result.velocity = torch.ones_like(kwargs['x'])
                chosen = int(kwargs['x'][0, 0].item() >= .5)
                result.residue_logits = kwargs['x'].new_full((2, 3), -10000.)
                result.residue_logits[:, chosen] = 0.
                return result

        result = self.sample(CoordinateConditional(), event_times=[.25, .75, .875])
        self.assertEqual(result.tokens[:2].tolist(), [0, 1])
        self.assertTrue(torch.equal(result.x, self.x + 1.))

    def test_nonbinary_step_bound_is_not_exceeded_by_rounding(self):
        result = self.sample(FakeJointModel(), max_step=.1, event_times=[.3, .6, .9])
        for step in result.steps:
            self.assertLessEqual(step.end_time - step.start_time, .1)
            self.assertFalse(any(step.start_time < e.time < step.end_time for e in result.events))
        self.assertEqual(result.final_time, 1.)

    def test_ties_are_sequentially_reconditioned_by_token_index(self):
        model = FakeJointModel(coupled=True, deterministic=True)
        result = self.sample(model, event_times={2: .5, 1: .5, 0: .5})
        self.assertEqual([e.token_index for e in result.events], [0, 1, 2])
        self.assertEqual([e.token for e in result.events], [0, 1, 0])
        self.assertEqual(result.model_calls, 5)
        self.assertEqual(len(result.steps), 2)
        self.assertIn('coordinate dtype', result.tie_rule)
        self.assertTrue(torch.equal(result.x, self.x + 1.5))

    def test_partial_known_tokens_absorb_and_invalid_generated_chemistry_is_not_projected(self):
        model = FakeJointModel(coupled=True, deterministic=True)
        partial = torch.tensor([2, 3, 2])  # Revealed PAD followed by unknown.
        result = self.sample(model, initial_tokens=partial, event_times={1: .25, 2: .5})
        self.assertEqual(result.tokens[0].item(), 2)
        self.assertEqual([e.token_index for e in result.events], [1, 2])
        self.assertEqual(result.tokens.tolist(), [2, 1, 0])
        self.assertEqual(result.final_time, 1.)
        with self.assertRaisesRegex(ValueError, 'PAD'):
            self.layout.validate_tokens(tuple(result.tokens.tolist()), allow_mask=False)
        self.assertEqual(partial.tolist(), [2, 3, 2])

    def test_repair_all_known_still_integrates_all_slots_and_retained_atoms(self):
        model = FakeJointModel(coupled=True)
        context = dict(self.context, mode='repair', retained_positions=self.x.clone(),
                       retained_mask=torch.ones(self.x.shape[0], dtype=torch.bool))
        result = sample_joint_flow(model, context, initial_x=self.x, seed=4,
                                   initial_tokens=self.labels, event_times=[],
                                   max_step=.25, max_model_calls=4)
        self.assertEqual(result.events, ())
        self.assertEqual(result.model_calls, 4)
        self.assertEqual(len(result.steps), 4)
        self.assertTrue(torch.equal(result.tokens, self.labels))
        self.assertTrue(torch.equal(result.x, self.x + 3.))
        self.assertTrue(all(torch.equal(row['tokens'], self.labels) for row in model.records))
        self.assertTrue(torch.equal(context['retained_positions'], self.x))

    def test_budget_is_reserved_before_every_call_and_modes_restore_on_failure(self):
        for budget in (0, 1, 2, 4, 6):
            model = FakeJointModel()
            model.train()
            model.child.eval()
            old_flags = tuple(module.training for module in model.modules())
            with self.subTest(budget=budget), self.assertRaises(ModelCallBudgetExceeded) as caught:
                self.sample(model, max_model_calls=budget, event_times=[.25, .5, .75])
            self.assertEqual(caught.exception.model_calls, budget)
            self.assertEqual(len(model.records), budget)
            self.assertEqual(tuple(module.training for module in model.modules()), old_flags)

    def test_eval_no_grad_and_rng_isolation_on_success_and_exception(self):
        for fail_at in (None, 3):
            model = FakeJointModel(random_forward=True)
            model.train()
            model.child.eval()
            model.child[0].train()
            flags = tuple(module.training for module in model.modules())
            model.fail_at = fail_at
            rng = torch.random.get_rng_state().clone()
            with self.subTest(fail_at=fail_at):
                if fail_at is None:
                    result = self.sample(model)
                    self.assertFalse(result.x.requires_grad)
                    self.assertIsNone(result.x.grad_fn)
                else:
                    with self.assertRaisesRegex(RuntimeError, 'intentional'):
                        self.sample(model)
            self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
            self.assertEqual(tuple(module.training for module in model.modules()), flags)
            self.assertTrue(all(not row['grad'] and not any(row['flags']) for row in model.records))

    def test_private_generator_replay_and_caller_generator_advances(self):
        model = FakeJointModel()
        first = self.sample(model, seed=987)
        second = self.sample(model, seed=987)
        self.assertEqual(first.events, second.events)
        self.assertTrue(torch.equal(first.x, second.x))
        self.assertTrue(torch.equal(first.rng_state_after, second.rng_state_after))
        generator = torch.Generator().manual_seed(987)
        before = generator.get_state().clone()
        third = self.sample(model, seed=None, generator=generator)
        self.assertEqual(first.events, third.events)
        self.assertFalse(torch.equal(generator.get_state(), before))
        self.assertTrue(torch.equal(third.rng_state_before, before))
        for options in (dict(seed=None), dict(generator=generator),
                        dict(seed=None, generator=torch.default_generator), dict(seed=True)):
            with self.subTest(options=list(options)), self.assertRaises((ValueError, TypeError)):
                self.sample(model, **options)

    def test_zero_uniform_draw_is_resampled_not_clamped(self):
        generator = torch.Generator().manual_seed(1)
        real_rand = torch.rand
        calls = []

        def rand(*args, **kwargs):
            calls.append(args)
            if len(calls) == 1:
                return self.x.new_tensor([0., .5, .75])
            if len(calls) == 2:
                return self.x.new_tensor([.25])
            return real_rand(*args, **kwargs)

        with patch('cyclopeptide.flow.joint_dynamics.torch.rand', side_effect=rand):
            result = self.sample(FakeJointModel(), seed=None, generator=generator)
        self.assertEqual([e.time for e in result.events], [.25, .5, .75])
        self.assertEqual(len(calls), 2)

    def test_zero_uniform_redraws_are_bounded_and_last_attempt_can_succeed(self):
        for recover in (False, True):
            calls = []

            def rand(shape, *, dtype, device, generator):
                calls.append(shape)
                fill = .5 if recover and len(calls) == 129 else 0.
                return torch.full(shape, fill, dtype=dtype, device=device)

            model = FakeJointModel()
            state = torch.random.get_rng_state().clone()
            with self.subTest(recover=recover), patch(
                    'cyclopeptide.flow.joint_dynamics.torch.rand', side_effect=rand):
                if recover:
                    result = self.sample(model)
                    self.assertEqual([event.time for event in result.events], [.5] * 3)
                else:
                    with self.assertRaisesRegex(RuntimeError, 'random source unavailable.*128'):
                        self.sample(model)
                    self.assertEqual(model.records, [])
            self.assertEqual(len(calls), 129)  # Initial draw plus at most 128 redraws.
            self.assertTrue(torch.equal(torch.random.get_rng_state(), state))
            self.assertTrue(model.training)

    def test_schedule_rejects_endpoints_nonfinite_and_malformed_entries_before_calls(self):
        for times in ([0., .5, .75], [1., .5, .75], [float('nan'), .5, .75],
                      [float('inf'), .5, .75], [.5, .75], {0: .5, 1: .75},
                      {False: .25, 1: .5, 2: .75}):
            model = FakeJointModel()
            with self.subTest(times=times), self.assertRaises(ValueError):
                self.sample(model, event_times=times)
            self.assertEqual(model.records, [])

    def test_float_time_rounding_is_explicit_and_tiny_step_raises_without_epsilon(self):
        model = FakeJointModel().float()
        context = {key: value.float() if value.is_floating_point() else value for key, value in self.context.items()}
        with self.assertRaisesRegex(ValueError, 'coordinate dtype'):
            sample_joint_flow(model, context, initial_x=self.x.float(), seed=7,
                              event_times=[1. - 1e-10, .5, .75], max_step=1., max_model_calls=20)
        self.assertEqual(model.records, [])
        result = sample_joint_flow(model, context, initial_x=self.x.float(), seed=7,
                                   event_times=[.5 + 1e-10, .5, .75], max_step=1., max_model_calls=20)
        self.assertEqual([e.token_index for e in result.events], [0, 1, 2])
        self.assertEqual(result.events[0].time, result.events[1].time)
        with self.assertRaisesRegex(ValueError, 'too small'):
            sample_joint_flow(model, context, initial_x=self.x.float(), seed=7,
                              event_times=[.25, .5, .75], max_step=1e-50, max_model_calls=20)

    def test_context_rejects_state_truth_and_malformed_tensor_fields(self):
        for forbidden in ('tokens', 'x', 't', 'endpoint_tokens', 'endpoint_x_extended',
                          'occupancy', 'bonds', 'lookahead_events'):
            with self.subTest(field=forbidden), self.assertRaises(ValueError):
                joint_flow_loss(FakeJointModel(), self.path(), dict(self.context, **{forbidden: None}),
                                coordinate_weight=1., discrete_weight=1.)
        bad_contexts = [dict(self.context, target_coordinates=self.context['target_coordinates'].float()),
                        dict(self.context, target_elements=torch.tensor([-1, 0])),
                        dict(self.context, target_residues=torch.tensor([0., 1.])),
                        dict(self.context, interface_mask=torch.tensor([False, False])),
                        dict(self.context, retained_mask=torch.zeros(self.x.shape[0], dtype=torch.bool)),
                        dict(self.context, retained_positions=self.x, retained_mask=torch.ones(self.x.shape[0], dtype=torch.bool)),
                        dict(self.context, target_elements=torch.empty(2, dtype=torch.long, device='meta'))]
        for context in bad_contexts:
            with self.subTest(keys=list(context)), self.assertRaises((TypeError, ValueError)):
                sample_joint_flow(FakeJointModel(), context, initial_x=self.x, seed=1,
                                  max_step=1., max_model_calls=20)

    def test_loss_passes_normalized_tensor_time_to_model(self):
        model = FakeJointModel()
        path = self.path()
        scalar_path = replace(path, state=replace(path.state, t=.5))
        original = self.loss(model, path)
        normalized = self.loss(model, scalar_path)
        self.assertEqual(original.total.item(), normalized.total.item())
        self.assertEqual(model.records[-1]['time'], .5)

    def test_unselected_context_values_do_not_change_loss_or_sample(self):
        class SelectedContextModel(FakeJointModel):
            def forward(self, **kwargs):
                result = super().forward(**kwargs)
                selected = kwargs['interface_mask']
                signal = kwargs['target_coordinates'][selected].mean()
                signal = signal + kwargs['target_elements'][selected].to(kwargs['x'].dtype).mean()
                signal = signal + kwargs['target_residues'][selected].to(kwargs['x'].dtype).mean()
                retained = kwargs.get('retained_mask')
                if retained is not None and retained.any().item():
                    signal = signal + kwargs['retained_positions'][retained].mean()
                result.velocity = result.velocity + signal
                return result

        for mode in ('glob', 'repair'):
            selected = torch.zeros(self.x.shape[0], dtype=torch.bool)
            if mode == 'repair':
                selected[0] = True
            context = dict(self.context, mode=mode, retained_positions=self.x.clone(), retained_mask=selected)
            dirty = {key: value.clone() if isinstance(value, torch.Tensor) else value
                     for key, value in context.items()}
            dirty['target_coordinates'][1] = float('nan')
            dirty['target_elements'][1] = -17
            dirty['target_residues'][1] = -29
            dirty['retained_positions'][~selected] = float('nan')
            model = SelectedContextModel()
            path = self.path(mode=mode)
            kwargs = dict(coordinate_weight=1., discrete_weight=1.)
            first_loss = joint_flow_loss(model, path, context, **kwargs)
            second_loss = joint_flow_loss(model, path, dirty, **kwargs)
            self.assertEqual(first_loss.total.item(), second_loss.total.item())
            sample_args = dict(initial_x=self.x, seed=13, max_step=.25, max_model_calls=32,
                               initial_tokens=self.labels if mode == 'repair' else None)
            first = sample_joint_flow(model, context, **sample_args)
            second = sample_joint_flow(model, dirty, **sample_args)
            with self.subTest(mode=mode):
                self.assertTrue(torch.equal(first.x, second.x))
                self.assertTrue(torch.equal(first.tokens, second.tokens))
                self.assertEqual(first.events, second.events)

    def test_selected_context_nonfinite_or_negative_values_still_fail_before_call(self):
        for field in ('target_coordinates', 'target_elements', 'target_residues', 'retained_positions'):
            context = {key: value.clone() for key, value in self.context.items()}
            mode = 'repair' if field == 'retained_positions' else 'glob'
            if mode == 'repair':
                context.update(mode=mode, retained_positions=self.x.clone(),
                               retained_mask=torch.tensor([True, False, False, False]))
            context[field][0] = float('nan') if context[field].is_floating_point() else -1
            model = FakeJointModel()
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    joint_flow_loss(model, self.path(mode=mode), context,
                                    coordinate_weight=1., discrete_weight=1.)
                with self.assertRaises(ValueError):
                    sample_joint_flow(model, context, initial_x=self.x, seed=1,
                                      initial_tokens=self.labels if mode == 'repair' else None,
                                      max_step=1., max_model_calls=20)
            self.assertEqual(model.records, [])

    def test_invalid_state_repair_and_prediction_rejected(self):
        for value in (0., 1., float('nan')):
            with self.subTest(t=value), self.assertRaises(ValueError):
                self.path(time=value)
        for uniforms in ([0., .5, .75], [1., .5, .75]):
            with self.assertRaises(ValueError):
                self.path(uniforms=uniforms)
        for tokens in (torch.tensor([4, 3, 2]), torch.tensor([3, 3, 3]), torch.tensor([3., 3., 2.])):
            with self.assertRaises((TypeError, ValueError)):
                self.sample(FakeJointModel(), initial_tokens=tokens)
        context = dict(self.context, mode='repair')
        for tokens in (None, torch.tensor([3, 3, 2]), torch.tensor([2, 0, 0])):
            with self.assertRaises(ValueError):
                sample_joint_flow(FakeJointModel(), context, initial_x=self.x,
                                  initial_tokens=tokens, seed=1, max_step=1., max_model_calls=20)
        model = FakeJointModel()
        model.nonfinite = True
        with self.assertRaisesRegex(ValueError, 'finite'):
            self.sample(model)
        self.assertTrue(model.training)
        self.assertEqual(len(model.records), 1)
        for options in (dict(max_step=0.), dict(max_step=float('inf')),
                        dict(max_model_calls=True), dict(max_model_calls=-1), dict(method='heun')):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.sample(FakeJointModel(), **options)

    def test_nonfinite_inputs_and_overflow_fail_without_complete_result(self):
        bad_x = self.x.clone()
        bad_x[-1, -1] = float('nan')
        model = FakeJointModel()
        with self.assertRaisesRegex(ValueError, 'finite'):
            self.sample(model, initial_x=bad_x)
        with self.assertRaisesRegex(ValueError, 'finite'):
            self.path(endpoint=bad_x)
        self.assertEqual(model.records, [])

        class OverflowVelocity(FakeJointModel):
            def forward(self, **kwargs):
                result = super().forward(**kwargs)
                result.velocity = torch.full_like(kwargs['x'], torch.finfo(kwargs['x'].dtype).max)
                return result

        model = OverflowVelocity()
        with self.assertRaisesRegex(ValueError, 'integrated coordinates'):
            self.sample(model, initial_x=self.x.new_full(self.x.shape, torch.finfo(self.x.dtype).max),
                        event_times=[.25, .5, .75])
        self.assertTrue(model.training)
        self.assertEqual(len(model.records), 1)


if __name__ == '__main__':
    unittest.main()
