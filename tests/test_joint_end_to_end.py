"""Real-component integration on synthetic declarations, not real-data evidence.

No model, loss, trainer, optimizer, sampler or catalog is mocked. The existing
synthetic reference-library helper supplies a tiny explicit catalog; its ideal
coordinates are test labels, NOT a chemically admitted macrocycle or benchmark.
One optimizer step below is solely a bounded synthetic implementation check.
"""

from copy import deepcopy
import io
import math
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_joint_catalog import synthetic_library
from cyclopeptide.data.joint_catalog import (
    InvalidJointEndpoint, build_explicit_joint_catalog,
)
from cyclopeptide.data.joint_loading import (
    JointTrainingRecord, record_from_json, record_to_json,
    validate_joint_training_record,
)
from cyclopeptide.flow.split_scoped_loading import ManifestEntry

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from cyclopeptide.data.chiral_loading import fixed_vocabularies
    from cyclopeptide.flow.joint_dynamics import (
        joint_flow_loss, make_joint_path, sample_joint_flow,
    )
    from cyclopeptide.flow.torch_joint_flow import TorchJointFlow
    from cyclopeptide.flow.torch_joint_training import (
        JointTrainingOptions, preflight_joint_flow, train_joint_flow,
    )


@unittest.skipIf(torch is None, 'PyTorch is not installed')
class JointEndToEndTests(unittest.TestCase):
    def setUp(self):
        self.catalog = self.make_catalog()
        self.layout = self.catalog.layout
        vocabularies = fixed_vocabularies()
        self.encoding = dict(target_elements=vocabularies['target_elements'],
                             target_residues=vocabularies['target_residues'], coordinate_unit='angstrom')
        self.config = dict(hidden=8, num_target_elements=len(self.encoding['target_elements']),
                           num_target_residues=len(self.encoding['target_residues']),
                           coordinate_scale=2., length_eps=1e-8, area_eps=1e-8, volume_eps=1e-8)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(701)
            self.model = TorchJointFlow(self.catalog, **self.config).double()
        self.model.bind_target_encoding(**self.encoding)
        self.options = JointTrainingOptions(
            epochs=1, lr=.0001, batch_size=1, seed=319, device='cpu',
            coordinate_weight=.8, discrete_weight=.7, alpha=.35,
            noise_scale=1.2, ghost_scale=.9, repair_noise_scale=.2,
            retained_fraction=.5, max_grad_norm=10.,
            max_staging_records=2, max_staging_bytes=2_000_000)
        self.manifest = (ManifestEntry('synthetic-train', 'synthetic-parent-a', 'train'),
                         ManifestEntry('synthetic-test', 'synthetic-parent-test', 'test'),
                         ManifestEntry('synthetic-val', 'synthetic-parent-b', 'val'))
        self.records = {entry.source_id: self.make_record(entry.source_id, entry.parent_id, entry.split, offset)
                        for entry, offset in ((self.manifest[0], 0.), (self.manifest[2], .2))}
        self.fetched = []
        self.record = self.records['synthetic-train']
        self.context = self.target_context(self.record)
        self.initial_x = self.random_slots(seed=907)

    @staticmethod
    def make_catalog():
        codes = ('ALA', 'CYS')
        return build_explicit_joint_catalog(synthetic_library(codes), residue_codes=codes,
                                            min_residues=2, max_residues=2)

    def make_record(self, source, parent, split, offset):
        tokens = (self.layout.residue_codes.index('ALA'), self.layout.residue_codes.index('CYS'), 0)
        decoded = self.catalog.decode_endpoint(tokens)
        templates = {template.code: template for template in self.catalog.templates}
        coordinates = []
        for atom, slot in zip(decoded.graph.atoms, decoded.slot_indices):
            ideal = next(row.ideal for row in templates[atom.unit_template].atoms if row.name == atom.name)
            position = slot // len(self.layout.atom_keys)
            coordinates.append((ideal[0] + 2.5 * position + offset, ideal[1], ideal[2]))
        return JointTrainingRecord(
            source_id=source, parent_id=parent, layout_fingerprint=self.layout.fingerprint(),
            tokens=tokens, slot_indices=decoded.slot_indices, coordinates=tuple(coordinates),
            target_coordinates=((1., -2., .5), (-1., .5, 2.), (100., 101., -100.)),
            target_elements=tuple(self.encoding['target_elements'][name] for name in ('C', 'N', 'O')),
            target_residues=tuple(self.encoding['target_residues'][name] for name in ('ALA', 'CYS', 'GLY')),
            interface_mask=(True, True, False),
            provenance={'synthetic': True, 'catalog_sha256': self.layout.catalog_sha256,
                        'coordinate_unit': 'angstrom', 'coordinate_frame': 'synthetic-joint-target-frame',
                        'source_split': split, 'target_encoding': self.encoding,
                        'scope': 'test declarations only; no chemical or real-data admission'})

    @staticmethod
    def target_context(record):
        return dict(target_coordinates=torch.tensor(record.target_coordinates, dtype=torch.double),
                    target_elements=torch.tensor(record.target_elements, dtype=torch.long),
                    target_residues=torch.tensor(record.target_residues, dtype=torch.long),
                    interface_mask=torch.tensor(record.interface_mask, dtype=torch.bool), mode='glob')

    def random_slots(self, *, seed):
        center = self.context['target_coordinates'][self.context['interface_mask']].mean(dim=0)
        return center + torch.randn((self.layout.num_atom_slots, 3), dtype=torch.double,
                                     generator=torch.Generator().manual_seed(seed))

    def fetch(self, source):
        self.fetched.append(source)
        # There is deliberately no test body: fetching it is a hard error.
        return self.records[source]

    def assert_model_state_equal(self, model, expected):
        state = model.state_dict()
        self.assertEqual(set(state), set(expected))
        for key, value in expected.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(state[key], value, atol=0, rtol=0)
            else:
                self.assertEqual(state[key], value)

    def assert_event_trace(self, sample):
        self.assertEqual(sample.final_time, 1.)
        self.assertEqual(tuple(sample.x.shape), (self.layout.num_atom_slots, 3))
        self.assertTrue(torch.isfinite(sample.x).all().item())
        self.assertFalse(sample.x.requires_grad)
        self.assertEqual(len(sample.events), self.layout.num_tokens)
        self.assertEqual([event.token_index for event in sample.events], [0, 1, 2])
        self.assertEqual([event.time for event in sample.events], [.25, .25, .75])
        self.assertEqual(sample.model_calls, len(sample.events) + len(sample.steps))
        self.assertLessEqual(sample.model_calls, sample.max_model_calls)
        self.assertTrue((sample.tokens[:-1] <= self.layout.pad_token).all().item())
        self.assertLess(sample.tokens[-1].item(), self.layout.closure_mask_token)
        for step in sample.steps:
            self.assertLess(step.start_time, step.end_time)
            self.assertLessEqual(step.end_time - step.start_time, sample.max_step)
            expected = [self.layout.residue_mask_token] * self.layout.max_residues + [self.layout.closure_mask_token]
            for event in sample.events:
                self.assertFalse(step.start_time < event.time < step.end_time)
                if event.time <= step.start_time:
                    expected[event.token_index] = event.token
            self.assertEqual(step.tokens, tuple(expected))
        for event in sample.events:
            # Reveals use independent fresh calls, not an integration-call cache.
            self.assertNotIn(event.model_call, [step.model_call for step in sample.steps])
        self.assertEqual(sample.steps[-1].tokens, tuple(sample.tokens.tolist()))

    def sample_global(self, model):
        return sample_joint_flow(model, self.context, initial_x=self.initial_x, seed=311,
                                 event_times=(.25, .25, .75), max_step=.25, max_model_calls=12)

    def test_real_catalog_record_roundtrip_and_target_only_condition_boundary(self):
        validate_joint_training_record(self.record, catalog=self.catalog)
        restored = record_from_json(record_to_json(self.record))
        self.assertEqual(restored, self.record)
        validate_joint_training_record(restored, catalog=self.make_catalog())
        self.assertLess(len(restored.slot_indices), self.layout.num_atom_slots)
        self.assertTrue(restored.provenance['synthetic'])
        self.assertIn('not-chemical-admission', self.catalog.scope)
        self.assertEqual(set(self.context), {'target_coordinates', 'target_elements',
                                             'target_residues', 'interface_mask', 'mode'})
        self.assertFalse({'tokens', 'coordinates', 'endpoint', 'endpoint_tokens', 'occupancy',
                          'bonds', 'tetrahedra', 'target_sign'} & set(self.context))
        self.assertEqual(self.catalog.decode_endpoint(restored.tokens).slot_indices, restored.slot_indices)

    def test_preflight_one_synthetic_step_checkpoint_reload_then_sample(self):
        before = deepcopy(self.model.state_dict())
        self.model.residue_head.eval()
        modes = tuple(module.training for module in self.model.modules())
        torch_rng, python_rng = torch.random.get_rng_state().clone(), random.getstate()
        preflight = preflight_joint_flow(self.manifest, self.fetch, self.model, self.options)
        self.assertEqual(preflight.optimizer_steps, 0)
        for name in ('coordinate', 'discrete', 'shared_coordinate', 'shared_discrete'):
            self.assertTrue(math.isfinite(preflight.gradient_norms[name]))
            self.assertGreater(preflight.gradient_norms[name], 0.)
        self.assert_model_state_equal(self.model, before)
        result = train_joint_flow(self.manifest, self.fetch, self.model, self.options)
        self.assertEqual(result.optimizer_steps, 1)
        self.assertGreater(result.final_parameter_delta_linf, 0.)
        self.assertTrue(math.isfinite(result.final_parameter_delta_linf))
        self.assertIsNot(result.best_model, self.model)
        self.assertEqual(result.layout_fingerprint, self.layout.fingerprint())
        self.assertEqual(len(result.train), 2)
        self.assertEqual(len(result.val), 2)
        for score in (*result.train, *result.val):
            self.assertGreater(score.coordinate, 0.)
            self.assertGreaterEqual(score.discrete, 0.)  # A random probe may reveal every token.
            self.assertAlmostEqual(score.total, self.options.coordinate_weight * score.coordinate +
                                   self.options.discrete_weight * score.discrete, places=10)
            self.assertAlmostEqual(score.total, (1 - self.options.alpha) * score.glob +
                                   self.options.alpha * score.repair, places=10)
        self.assertEqual(self.fetched, ['synthetic-train', 'synthetic-val'] * 2)
        self.assert_model_state_equal(self.model, before)
        self.assertEqual(tuple(module.training for module in self.model.modules()), modes)
        # Validation may legitimately retain epoch zero: do not call the selected
        # best checkpoint 'updated' merely because the final working copy changed.
        selected_delta = max(float((parameter.detach() - before[name]).abs().max())
                             for name, parameter in result.best_model.named_parameters())
        self.assertIn(result.best_epoch, (0, 1))
        if result.best_epoch == 0:
            self.assertEqual(selected_delta, 0.)
        else:
            self.assertGreater(selected_delta, 0.)

        buffer = io.BytesIO()
        torch.save(result.best_model.state_dict(), buffer)
        buffer.seek(0)
        weights = torch.load(buffer, map_location='cpu', weights_only=True)
        with torch.random.fork_rng(devices=[]):
            reloaded = TorchJointFlow(self.make_catalog(), **weights['_extra_state']['config']).double()
        reloaded.load_state_dict(weights, strict=True)
        self.assertEqual(reloaded.get_extra_state()['target_encoding'], self.encoding)
        all_mask = torch.tensor([self.layout.residue_mask_token] * self.layout.max_residues +
                                [self.layout.closure_mask_token])
        for tokens in (all_mask, torch.tensor(self.record.tokens)):
            kwargs = dict(tokens=tokens, x=self.initial_x, t=self.initial_x.new_tensor(.4), **self.context)
            original, restored = result.best_model(**kwargs), reloaded(**kwargs)
            for name in ('velocity', 'residue_logits', 'closure_logits', 'geometry_valid'):
                torch.testing.assert_close(getattr(original, name), getattr(restored, name), atol=0, rtol=0)
        sample = self.sample_global(reloaded)
        self.assert_event_trace(sample)
        self.assertTrue(torch.equal(torch_rng, torch.random.get_rng_state()))
        self.assertEqual(python_rng, random.getstate())
        self.assertIn('not endpoint quality', result.probe_description)

    def test_joint_path_loss_has_both_objectives_and_shared_finite_gradients(self):
        extended = self.random_slots(seed=101)
        actual_slots = torch.tensor(self.record.slot_indices)
        extended[actual_slots] = torch.tensor(self.record.coordinates, dtype=torch.double)
        path = make_joint_path(torch.tensor(self.record.tokens), extended, self.initial_x,
                               t=self.initial_x.new_tensor(.4),
                               reveal_uniforms=self.initial_x.new_full((self.layout.num_tokens,), .9),
                               layout=self.layout, mode='glob')
        result = joint_flow_loss(self.model, path, self.context,
                                 coordinate_weight=self.options.coordinate_weight,
                                 discrete_weight=self.options.discrete_weight)
        self.assertGreater(result.coordinate.item(), 0.)
        self.assertGreater(result.discrete.item(), 0.)
        torch.testing.assert_close(result.total, .8 * result.coordinate + .7 * result.discrete)
        squared = (result.prediction.velocity - path.target_velocity).square()
        torch.testing.assert_close(result.coordinate, squared.sum() / (3 * self.layout.num_atom_slots))
        ghost = torch.ones(self.layout.num_atom_slots, dtype=torch.bool)
        ghost[actual_slots] = False
        self.assertGreater(squared[ghost].sum().item(), 0.)
        manual_ce = (torch.nn.functional.cross_entropy(result.prediction.residue_logits,
                                                       path.endpoint_tokens[:-1], reduction='sum') +
                     torch.nn.functional.cross_entropy(result.prediction.closure_logits[None],
                                                       path.endpoint_tokens[-1:], reduction='sum')) / self.layout.num_tokens
        torch.testing.assert_close(result.discrete, manual_ce)
        shared = tuple(self.model.shared_trunk.parameters())
        for objective in (result.coordinate, result.discrete):
            gradients = torch.autograd.grad(objective, shared, retain_graph=True)
            self.assertTrue(all(torch.isfinite(gradient).all().item() for gradient in gradients))
            self.assertGreater(sum(gradient.abs().sum().item() for gradient in gradients), 0.)
        for key, value in (('endpoint_tokens', path.endpoint_tokens), ('endpoint_x_extended', extended),
                           ('occupancy', ~ghost)):
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, 'unsupported fields'):
                joint_flow_loss(self.model, path, dict(self.context, **{key: value}),
                                coordinate_weight=.8, discrete_weight=.7)

    def test_untrained_event_sample_is_not_silently_projected_to_valid_graph(self):
        state = deepcopy(self.model.state_dict())
        initial = self.initial_x.clone()
        sample = self.sample_global(self.model)
        self.assert_event_trace(sample)
        torch.testing.assert_close(self.initial_x, initial, atol=0, rtol=0)
        self.assert_model_state_equal(self.model, state)
        generated_tokens = tuple(sample.tokens.tolist())
        # A random endpoint is not promised to be valid; when it is invalid,
        # decoding must reject the very sampled tokens rather than repair them.
        try:
            self.layout.validate_tokens(generated_tokens, allow_mask=False)
        except ValueError:
            with self.assertRaises(InvalidJointEndpoint):
                self.catalog.decode_endpoint(generated_tokens)
        else:
            decoded = self.catalog.decode_endpoint(generated_tokens)
            self.assertEqual(self.catalog.graph_to_tokens(
                decoded.graph, unit_order=tuple(f'residue:{i}' for i in range(len(decoded.residue_codes)))),
                generated_tokens)
        self.assertEqual(tuple(sample.tokens.tolist()), generated_tokens)
        # Exercise rejection deterministically without forcing model logits or
        # presuming a particular categorical RNG implementation across platforms.
        invalid_tokens = torch.tensor([self.layout.pad_token] * self.layout.max_residues + [0])
        invalid = sample_joint_flow(self.model, self.context, initial_x=self.initial_x,
                                    initial_tokens=invalid_tokens, seed=312,
                                    max_step=.25, max_model_calls=8)
        self.assertTrue(torch.equal(invalid.tokens, invalid_tokens))
        self.assertEqual(invalid.events, ())
        self.assertTrue(torch.isfinite(invalid.x).all().item())
        with self.assertRaises(InvalidJointEndpoint):
            self.catalog.decode_endpoint(tuple(invalid.tokens.tolist()))

    def test_repair_uses_valid_child_graph_but_moves_retained_and_ghost_slots(self):
        cys = self.layout.residue_codes.index('CYS')
        closure = self.layout.closure_choices.index(('SS', 0, 1))
        child_tokens = torch.tensor([cys, cys, closure])
        child = self.catalog.decode_endpoint(tuple(child_tokens.tolist()))
        retained = torch.zeros(self.layout.num_atom_slots, dtype=torch.bool)
        retained[list(child.slot_indices[:3])] = True
        # References come from the supplied child start, never from an alleged
        # parent's coordinates or the distinct training endpoint above.
        references = torch.full_like(self.initial_x, float('nan'))
        references[retained] = self.initial_x[retained]
        context = dict(self.context, mode='repair', retained_positions=references, retained_mask=retained)
        state = deepcopy(self.model.state_dict())
        result = sample_joint_flow(self.model, context, initial_x=self.initial_x,
                                   initial_tokens=child_tokens, seed=313,
                                   max_step=.25, max_model_calls=8)
        self.assertEqual(result.events, ())
        self.assertTrue(torch.equal(result.tokens, child_tokens))
        self.assertEqual(result.final_time, 1.)
        self.assertEqual(result.model_calls, len(result.steps))
        self.assertTrue(all(step.tokens == tuple(child_tokens.tolist()) for step in result.steps))
        self.assertEqual(result.x.shape, self.initial_x.shape)
        self.assertTrue(torch.isfinite(result.x).all().item())
        moved = torch.linalg.vector_norm(result.x - self.initial_x, dim=1)
        self.assertTrue((moved > 1e-10).all().item())
        self.assertTrue((moved[retained] > 1e-10).all().item())
        ghost = torch.ones_like(retained)
        ghost[list(child.slot_indices)] = False
        self.assertTrue((moved[ghost] > 1e-10).all().item())
        self.assertEqual(self.catalog.decode_endpoint(tuple(result.tokens.tolist())).slot_indices, child.slot_indices)
        self.assert_model_state_equal(self.model, state)
        self.assertFalse({'endpoint_tokens', 'endpoint_x_extended', 'true_graph', 'occupancy'} & set(context))


if __name__ == '__main__':
    unittest.main()
