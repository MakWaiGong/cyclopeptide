"""Synthetic joint-model contracts; no real data or chemical admission claims."""

import copy
from dataclasses import replace
import io
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cyclopeptide.flow.joint_schema import JointLayout

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from cyclopeptide.data.chiral_loading import fixed_vocabularies
    from cyclopeptide.flow.torch_joint_flow import JointPrediction, TorchJointFlow
    from cyclopeptide.flow.torch_velocity import TorchAtomVelocity


class TinyCatalog:
    """Local protocol fixture, not an alternative production schema/catalog."""

    def __init__(self, digest='a' * 64):
        codes = ('ALA', 'CYS')
        keys = tuple((code, atom) for code in codes for atom in ('CA', 'N', 'C', 'CB'))
        self.layout = JointLayout(max_residues=3, min_residues=2,
                                  residue_codes=codes, atom_keys=keys, catalog_sha256=digest)
        self.calls = []

    @property
    def endpoint(self):
        raise AssertionError('the model must never request an endpoint')

    @property
    def templates(self):
        raise AssertionError('the model must never infer current stereo from ideal endpoints')

    def current_chemistry(self, tokens):
        self.layout.validate_tokens(tokens, allow_mask=True)
        self.calls.append(tokens)
        bonds, tetrahedra, signs = [], [], []
        for position, token in enumerate(tokens[:-1]):
            if token >= len(self.layout.residue_codes):
                continue
            first = position * len(self.layout.atom_keys) + token * 4
            bonds.extend((first, first + j, 1) for j in (1, 2, 3))
            tetrahedra.append(tuple(first + j for j in range(4)))
            signs.append((1, -1)[token])
        return SimpleNamespace(bonds=tuple(bonds), tetrahedra=tuple(tetrahedra), signs=tuple(signs))


@unittest.skipIf(torch is None, 'PyTorch is not installed')
class TorchJointFlowTests(unittest.TestCase):
    def setUp(self):
        self.catalog = TinyCatalog()
        self.layout = self.catalog.layout
        self.model = self.make_model(self.catalog)
        self.generator = torch.Generator().manual_seed(1701)
        self.x = torch.randn((self.layout.num_atom_slots, 3), dtype=torch.double,
                             generator=self.generator)
        self.target = torch.tensor([[2., -.2, .4], [3., 1., -.4], [-1., .5, 2.],
                                    [.1, -2., 1.]], dtype=torch.double)
        self.condition = dict(target_coordinates=self.target, target_elements=torch.tensor([0, 1, 2, 0]),
                              target_residues=torch.tensor([0, 1, 2, 3]),
                              interface_mask=torch.tensor([True, False, True, False]))
        self.masked = torch.tensor([self.layout.residue_mask_token] * self.layout.max_residues +
                                   [self.layout.closure_mask_token])
        self.known = torch.tensor([0, 1, 0, 0])
        self.t = torch.tensor(.37, dtype=torch.double)

    @staticmethod
    def make_model(catalog=None, **updates):
        config = dict(hidden=12, num_target_elements=3, num_target_residues=4,
                      coordinate_scale=2., length_eps=1e-8, area_eps=1e-8, volume_eps=1e-8)
        config.update(updates)
        # Test initialization does not leak its seed into other test cases.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(103)
            return TorchJointFlow(catalog or TinyCatalog(), **config).double()

    def predict(self, model=None, **updates):
        kwargs = dict(tokens=self.masked, x=self.x, t=self.t, **self.condition)
        kwargs.update(updates)
        return (self.model if model is None else model)(**kwargs)

    def assert_prediction_close(self, left, right, **kwargs):
        for field in ('velocity', 'residue_logits', 'closure_logits'):
            torch.testing.assert_close(getattr(left, field), getattr(right, field), **kwargs)
        self.assertTrue(torch.equal(left.geometry_valid, right.geometry_valid))

    def test_shapes_have_all_slots_and_no_mask_output_category(self):
        result = self.predict()
        self.assertIsInstance(result, JointPrediction)
        self.assertEqual(result.velocity.shape, self.x.shape)
        self.assertEqual(result.residue_logits.shape, (3, 3))
        self.assertEqual(result.closure_logits.shape, (len(self.layout.closure_choices),))
        self.assertEqual(result.geometry_valid.dtype, torch.bool)
        self.assertEqual(result.geometry_valid.shape, (0,))

    def test_all_mask_geometry_changes_both_token_heads(self):
        reference = self.predict()
        changed = self.x.clone()
        changed[4] += torch.tensor([1.2, -.8, .3], dtype=self.x.dtype)
        result = self.predict(x=changed)
        for field in ('residue_logits', 'closure_logits'):
            self.assertGreater((getattr(result, field) - getattr(reference, field)).abs().max().item(), 1e-10)
        x = self.x.clone().requires_grad_()
        for field in ('residue_logits', 'closure_logits'):
            output = getattr(self.predict(x=x), field)
            grad, = torch.autograd.grad(output.square().sum(), x)
            self.assertTrue(torch.isfinite(grad).all().item())
            self.assertGreater(grad[4].abs().sum().item(), 0.)

    def test_residue_and_closure_tokens_each_change_velocity(self):
        baseline = self.predict().velocity
        for index, value in ((0, 0), (-1, 0), (-1, 1)):
            tokens = self.masked.clone()
            tokens[index] = value
            self.assertGreater((self.predict(tokens=tokens).velocity - baseline).abs().max().item(), 1e-9)

    def test_ce_and_cfm_each_train_the_shared_geometry_parameters(self):
        for task in ('ce', 'cfm'):
            self.model.zero_grad(set_to_none=True)
            result = self.predict()
            if task == 'ce':
                loss = (torch.nn.functional.cross_entropy(result.residue_logits, torch.tensor([0, 1, 2])) +
                        torch.nn.functional.cross_entropy(result.closure_logits[None], torch.tensor([0])))
            else:
                desired = torch.randn(self.x.shape, dtype=self.x.dtype, generator=self.generator)
                loss = (result.velocity - desired).square().mean()
            loss.backward()
            for name in ('shared_trunk.0.weight', 'target_message.0.weight', 'node.0.weight'):
                grad = dict(self.model.named_parameters())[name].grad
                self.assertIsNotNone(grad, (task, name))
                self.assertTrue(torch.isfinite(grad).all().item(), (task, name))
                self.assertGreater(grad.abs().sum().item(), 0., (task, name))
            for parameter in self.model.parameters():
                if parameter.grad is not None:
                    self.assertTrue(torch.isfinite(parameter.grad).all().item())
            if task == 'cfm':
                self.assertGreater(self.model.residue_embedding.weight.grad.abs().sum().item(), 0.)
                self.assertGreater(self.model.closure_embedding.weight.grad.abs().sum().item(), 0.)

    def test_pad_unknown_and_other_template_slots_are_not_zeroed(self):
        all_pad = torch.tensor([self.layout.pad_token] * 3 + [0])
        for tokens in (self.masked, all_pad, self.known):
            velocity = self.predict(tokens=tokens).velocity
            self.assertTrue((torch.linalg.vector_norm(velocity, dim=1) > 1e-9).all().item())
        # Slot 4 belongs to an absent CYS template in the ALA residue at position 0.
        x = self.x.clone().requires_grad_()
        loss = self.predict(tokens=self.known, x=x).velocity.square().mean()
        grad, = torch.autograd.grad(loss, x)
        self.assertGreater(grad[4].abs().sum().item(), 0.)

    def test_se3_equivariance_with_unknown_and_known_ordered_stereo(self):
        rotation = torch.tensor([[.36, -.48, .8], [.8, .6, 0.], [-.48, .64, .6]], dtype=self.x.dtype)
        shift = torch.tensor([1.2, -.4, 2.1], dtype=self.x.dtype)
        self.assertAlmostEqual(torch.linalg.det(rotation).item(), 1.)
        for tokens in (self.masked, self.known):
            reference = self.predict(tokens=tokens)
            result = self.predict(tokens=tokens, x=self.x @ rotation.T + shift,
                                  target_coordinates=self.target @ rotation.T + shift)
            torch.testing.assert_close(result.velocity, reference.velocity @ rotation.T, atol=1e-10, rtol=1e-10)
            torch.testing.assert_close(result.residue_logits, reference.residue_logits, atol=1e-10, rtol=1e-10)
            torch.testing.assert_close(result.closure_logits, reference.closure_logits, atol=1e-10, rtol=1e-10)
            self.assertTrue(torch.equal(result.geometry_valid, reference.geometry_valid))

    def test_only_selected_target_rows_are_inspected_and_receive_gradients(self):
        reference = self.predict()
        target = self.target.clone()
        target[~self.condition['interface_mask']] = float('nan')
        elements = self.condition['target_elements'].clone()
        residues = self.condition['target_residues'].clone()
        elements[~self.condition['interface_mask']] = -999
        residues[~self.condition['interface_mask']] = 999
        result = self.predict(target_coordinates=target, target_elements=elements, target_residues=residues)
        self.assert_prediction_close(result, reference, atol=0, rtol=0)
        target = target.requires_grad_()
        loss = self.predict(target_coordinates=target).velocity.square().sum()
        gradient, = torch.autograd.grad(loss, target)
        self.assertTrue(torch.isfinite(gradient).all().item())
        self.assertEqual(gradient[~self.condition['interface_mask']].abs().sum().item(), 0.)
        self.assertGreater(gradient[self.condition['interface_mask']].abs().sum().item(), 0.)

    def test_empty_retained_condition_ignores_all_reference_values(self):
        result = self.predict(retained_positions=torch.full_like(self.x, float('nan')),
                              retained_mask=torch.zeros(self.x.shape[0], dtype=torch.bool))
        self.assert_prediction_close(result, self.predict(), atol=0, rtol=0)

    def test_repair_reference_is_movable_and_is_an_actual_condition(self):
        mask = torch.zeros(self.x.shape[0], dtype=torch.bool)
        mask[:4] = True
        references = self.x.clone()
        reference = self.predict(tokens=self.known, mode='repair', retained_positions=references,
                                 retained_mask=mask)
        self.assertTrue((torch.linalg.vector_norm(reference.velocity[mask], dim=1) > 1e-9).all().item())
        moved = references.clone()
        moved[mask] += torch.tensor([.6, .3, -.4], dtype=self.x.dtype)
        moved[~mask] = float('nan')
        result = self.predict(tokens=self.known, mode='repair', retained_positions=moved, retained_mask=mask)
        self.assertGreater((result.velocity - reference.velocity).abs().max().item(), 1e-9)
        self.assertGreater((result.residue_logits - reference.residue_logits).abs().max().item(), 1e-10)
        rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], dtype=self.x.dtype)
        shift = self.x.new_tensor([2., -1., .5])
        transformed = self.predict(tokens=self.known, mode='repair', retained_positions=moved @ rotation.T + shift,
                                   retained_mask=mask, x=self.x @ rotation.T + shift,
                                   target_coordinates=self.target @ rotation.T + shift)
        torch.testing.assert_close(transformed.velocity, result.velocity @ rotation.T, atol=1e-10, rtol=1e-10)

    def test_unknown_tokens_never_activate_future_chemistry(self):
        result = self.predict()
        self.assertEqual(self.catalog.calls, [tuple(self.masked.tolist())])
        self.assertEqual(result.geometry_valid.numel(), 0)
        tokens = self.masked.clone()
        tokens[1] = 1
        result = self.predict(tokens=tokens)
        self.assertEqual(result.geometry_valid.numel(), 1)
        chemistry = self.catalog.current_chemistry(tuple(tokens.tolist()))
        self.assertEqual(chemistry.tetrahedra, ((12, 13, 14, 15),))
        self.assertEqual(chemistry.signs, (-1,))
        with self.assertRaises(TypeError):
            self.predict(endpoint=self.x)

    def test_degenerate_stereo_is_masked_with_finite_first_order_gradients(self):
        for coordinates in (torch.zeros_like(self.x), self.x * self.x.new_tensor([1., 1., 0.])):
            coordinates = coordinates.requires_grad_()
            result = self.predict(tokens=self.known, x=coordinates)
            self.assertEqual(result.geometry_valid.tolist(), [False, False, False])
            loss = result.velocity.square().sum() + result.residue_logits.square().sum()
            gradient, = torch.autograd.grad(loss, coordinates)
            self.assertTrue(torch.isfinite(gradient).all().item())

    def test_ordered_neighbor_sign_flip_preserves_stereo_features(self):
        rows = torch.tensor([[0, 1, 2, 3]])
        signs = self.x.new_tensor([1.])
        original = self.model._stereo_geometry(self.x, rows, signs)
        swapped = self.model._stereo_geometry(self.x, rows[:, [0, 2, 1, 3]], -signs)
        self.assertEqual(original[0].tolist(), [True])
        for first, second in zip(original, swapped):
            torch.testing.assert_close(first, second)

    def test_global_invalid_endpoint_combinations_are_not_projected_or_rejected(self):
        # Non-suffix PAD and an incompatible SS are legal *current* states.
        for tokens in (torch.tensor([2, 0, 1, 0]), torch.tensor([0, 0, 0, 1])):
            self.assertEqual(self.predict(tokens=tokens).velocity.shape, self.x.shape)
            with self.assertRaises(ValueError):
                self.predict(tokens=tokens, mode='repair')
        with self.assertRaises(ValueError):
            self.predict(mode='repair')

    def test_chunked_target_reduction_matches_dense_scalar_reference(self):
        reference = self.predict(tokens=self.known)
        self.model._slot_chunk = 5
        self.model._target_chunk = 1
        result = self.predict(tokens=self.known)
        self.assert_prediction_close(result, reference, atol=1e-12, rtol=1e-12)
        loss = result.velocity.square().mean() + result.residue_logits.square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(self.model.shared_trunk[0].weight.grad).all().item())

    def test_forward_preserves_global_rng_and_inputs(self):
        torch_state, python_state = torch.random.get_rng_state().clone(), random.getstate()
        x, tokens, target = self.x.clone(), self.masked.clone(), self.target.clone()
        one, two = self.predict(), self.predict()
        self.assertTrue(torch.equal(torch_state, torch.random.get_rng_state()))
        self.assertEqual(python_state, random.getstate())
        self.assertTrue(torch.equal(x, self.x))
        self.assertTrue(torch.equal(tokens, self.masked))
        self.assertTrue(torch.equal(target, self.target))
        self.assert_prediction_close(one, two, atol=0, rtol=0)

    def test_checkpoint_roundtrip_binds_full_architecture_config_and_catalog(self):
        buffer = io.BytesIO()
        torch.save(self.model.state_dict(), buffer)
        buffer.seek(0)
        state = torch.load(buffer, weights_only=True)
        clone = self.make_model()
        clone.load_state_dict(state)
        self.assert_prediction_close(self.predict(model=clone), self.predict(), atol=0, rtol=0)
        metadata = state['_extra_state']
        self.assertEqual(metadata['architecture_version'], self.model.architecture_version)
        self.assertEqual(metadata['layout_fingerprint'], self.layout.fingerprint())
        self.assertEqual(metadata['catalog_sha256'], self.layout.catalog_sha256)
        for model in (self.make_model(TinyCatalog('b' * 64)), self.make_model(coordinate_scale=3.),
                      self.make_model(hidden=13)):
            before = model.slot_embedding.weight.detach().clone()
            with self.assertRaises(ValueError):
                model.load_state_dict(state, strict=False)
            torch.testing.assert_close(model.slot_embedding.weight, before, atol=0, rtol=0)
        other_layout = TinyCatalog()
        other_layout.layout = replace(other_layout.layout, min_residues=1)
        with self.assertRaises(ValueError):
            self.make_model(other_layout).load_state_dict(state)

    def test_checkpoint_rejects_old_missing_unexpected_and_nonfinite_weights(self):
        state = self.model.state_dict()
        bad_states = [TorchAtomVelocity(2, 2, 12).double().state_dict()]
        for key in ('_extra_state', 'shared_trunk.0.weight', 'closure_head.2.bias'):
            bad = copy.deepcopy(state)
            del bad[key]
            bad_states.append(bad)
        bad = copy.deepcopy(state)
        bad['old_model.weight'] = torch.zeros(1)
        bad_states.append(bad)
        bad = copy.deepcopy(state)
        bad['slot_embedding.weight'][0, 0] = float('nan')
        bad_states.append(bad)
        bad = copy.deepcopy(state)
        bad['_extra_state']['architecture_version'] = 0
        bad_states.append(bad)
        for strict in (True, False):
            for bad in bad_states:
                with self.subTest(strict=strict, keys=list(bad)):
                    with self.assertRaises(ValueError):
                        self.model.load_state_dict(bad, strict=strict)

    def test_nested_loading_cannot_bypass_joint_metadata(self):
        parent = torch.nn.Module()
        parent.add_module('joint', self.model)
        state = parent.state_dict()
        del state['joint._extra_state']
        with self.assertRaises(ValueError):
            parent.load_state_dict(state, strict=False)

    def fixed_encoding_model(self, *, bound=True):
        vocabularies = fixed_vocabularies()
        encoding = dict(target_elements=vocabularies['target_elements'],
                        target_residues=vocabularies['target_residues'], coordinate_unit='angstrom')
        model = self.make_model(num_target_elements=len(encoding['target_elements']),
                                num_target_residues=len(encoding['target_residues']))
        if bound:
            model.bind_target_encoding(**encoding)
        return model, encoding

    def test_target_encoding_binding_is_defensive_idempotent_and_numeric_noop(self):
        model, encoding = self.fixed_encoding_model(bound=False)
        before = self.predict(model=model)
        model.bind_target_encoding(**encoding)
        frozen = copy.deepcopy(encoding)
        model.bind_target_encoding(**copy.deepcopy(encoding))
        self.assert_prediction_close(before, self.predict(model=model), atol=0, rtol=0)
        encoding['target_elements'].clear()
        self.assertEqual(model.get_extra_state()['target_encoding'], frozen)
        snapshot = model.get_extra_state()
        snapshot['target_encoding']['target_residues'].clear()
        self.assertEqual(model.get_extra_state()['target_encoding'], frozen)

    def test_target_encoding_rejects_same_size_permutation_rebinding_and_loading(self):
        model, encoding = self.fixed_encoding_model()
        permuted = copy.deepcopy(encoding)
        first, second = list(permuted['target_elements'])[:2]
        permuted['target_elements'][first], permuted['target_elements'][second] = (
            permuted['target_elements'][second], permuted['target_elements'][first])
        with self.assertRaisesRegex(ValueError, 'frozen model binding'):
            model.bind_target_encoding(**permuted)
        other, _ = self.fixed_encoding_model(bound=False)
        other.bind_target_encoding(**permuted)
        before = other.slot_embedding.weight.detach().clone()
        with self.assertRaisesRegex(ValueError, 'frozen model binding'):
            other.load_state_dict(model.state_dict(), strict=False)
        torch.testing.assert_close(other.slot_embedding.weight, before, atol=0, rtol=0)
        self.assertEqual(model.get_extra_state()['target_encoding'], encoding)

    def test_target_encoding_weights_only_restore_and_missing_binding_rejection(self):
        model, encoding = self.fixed_encoding_model()
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        state = torch.load(buffer, weights_only=True)
        restored, _ = self.fixed_encoding_model(bound=False)
        self.assertIsNone(restored.get_extra_state()['target_encoding'])
        restored.load_state_dict(state)
        self.assertEqual(restored.get_extra_state()['target_encoding'], encoding)
        self.assert_prediction_close(self.predict(model=restored), self.predict(model=model), atol=0, rtol=0)
        state['_extra_state']['target_encoding']['target_elements'].clear()
        self.assertEqual(restored.get_extra_state()['target_encoding'], encoding)
        for strict in (True, False):
            missing = copy.deepcopy(model.state_dict())
            del missing['_extra_state']['target_encoding']
            fresh, _ = self.fixed_encoding_model(bound=False)
            with self.assertRaises(ValueError):
                fresh.load_state_dict(missing, strict=strict)
            unbound = copy.deepcopy(model.state_dict())
            unbound['_extra_state']['target_encoding'] = None
            with self.assertRaises(ValueError):
                model.load_state_dict(unbound, strict=strict)

    def test_target_encoding_requires_full_contiguous_unique_named_angstrom_maps(self):
        model, encoding = self.fixed_encoding_model(bound=False)
        first, second = list(encoding['target_elements'])[:2]
        invalid = []
        for field, value in (('coordinate_unit', 'nm'), ('target_elements', {}),
                             ('target_residues', {'ALA': 0})):
            bad = copy.deepcopy(encoding)
            bad[field] = value
            invalid.append(bad)
        for value in (True, -1, 1.5, len(encoding['target_elements']),
                      encoding['target_elements'][second]):
            bad = copy.deepcopy(encoding)
            bad['target_elements'][first] = value
            invalid.append(bad)
        bad = copy.deepcopy(encoding)
        bad['target_elements'][''] = bad['target_elements'].pop(first)
        invalid.append(bad)
        for bad in invalid:
            with self.subTest(encoding=bad), self.assertRaises(ValueError):
                model.bind_target_encoding(**bad)
            self.assertIsNone(model.get_extra_state()['target_encoding'])

    def test_changed_catalog_binding_is_rejected(self):
        self.catalog.layout = replace(self.catalog.layout, catalog_sha256='b' * 64)
        with self.assertRaises(ValueError):
            self.predict()
        with self.assertRaises(ValueError):
            self.model.state_dict()

    def test_constructor_requires_explicit_positive_finite_configuration(self):
        for name, value in (('hidden', 0), ('hidden', True), ('num_target_elements', 0),
                            ('num_target_residues', 1.5), ('coordinate_scale', 0),
                            ('coordinate_scale', float('inf')), ('length_eps', float('nan')),
                            ('area_eps', -1), ('volume_eps', 0), ('volume_eps', 1)):
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                self.make_model(**{name: value})
        with self.assertRaises(TypeError):
            TorchJointFlow(self.catalog)

    def test_invalid_tensor_shapes_types_devices_categories_and_values(self):
        invalid = [dict(x=self.x.tolist()), dict(x=self.x[:-1]), dict(x=self.x.long()),
                   dict(x=self.x.float()), dict(x=torch.full_like(self.x, float('nan'))),
                   dict(x=self.x.to('meta')), dict(tokens=self.masked.float()),
                   dict(tokens=self.masked[:, None]), dict(tokens=self.masked.to('meta')),
                   dict(tokens=torch.tensor([-1, 0, 0, 0])), dict(tokens=torch.tensor([4, 0, 0, 0])),
                   dict(tokens=torch.tensor([0, 0, 0, 5])), dict(t=self.t[None]),
                   dict(t=torch.tensor(1.1, dtype=self.x.dtype)), dict(t=torch.tensor(-.1, dtype=self.x.dtype)),
                   dict(t=torch.tensor(float('nan'), dtype=self.x.dtype)), dict(t=self.t.float()),
                   dict(mode='unknown'), dict(target_coordinates=self.target.float()),
                   dict(target_coordinates=self.target[:, :2]),
                   dict(target_coordinates=torch.full_like(self.target, float('nan'))),
                   dict(target_elements=torch.tensor([3, 0, 0, 0])),
                   dict(target_elements=self.condition['target_elements'].float()),
                   dict(target_residues=torch.tensor([4, 0, 0, 0])),
                   dict(interface_mask=torch.zeros(4, dtype=torch.bool)),
                   dict(interface_mask=torch.ones(4)), dict(interface_mask=torch.ones(3, dtype=torch.bool)),
                   dict(retained_positions=self.x), dict(retained_mask=torch.zeros(24, dtype=torch.bool)),
                   dict(retained_positions=self.x, retained_mask=torch.ones(24, dtype=torch.bool)),
                   dict(retained_positions=self.x[:-1], retained_mask=torch.zeros(24, dtype=torch.bool)),
                   dict(retained_positions=self.x, retained_mask=torch.zeros(24)),
                   dict(tokens=self.known, mode='repair', retained_positions=torch.full_like(self.x, float('nan')),
                        retained_mask=torch.ones(24, dtype=torch.bool))]
        for update in invalid:
            with self.subTest(fields=list(update)), self.assertRaises((TypeError, ValueError)):
                self.predict(**update)


if __name__ == '__main__':
    unittest.main()
