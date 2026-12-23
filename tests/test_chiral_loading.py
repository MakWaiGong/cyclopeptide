"""Focused wiring tests, not independent chemistry or split-admission evidence."""
import copy
from dataclasses import fields, replace
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from cyclopeptide.chemistry.coordinates import AtomCoordinate, bind_atom_coordinates
    from cyclopeptide.chemistry.expansion import Atom, AtomGraph, Bond
    from cyclopeptide.data import chiral_loading as loading
    from cyclopeptide.data.chemical_bridge import ChemicalComplex, REFERENCE_CODES
    from cyclopeptide.flow.chiral_pair_encoding import build_paired_chiral_sample
    from cyclopeptide.flow.stereo_condition import StereoCenterDeclaration, StereoCondition
    from cyclopeptide.flow.torch_chiral_adapter import ChiralDiagnosticSink, DIRECTION_SEMANTICS
    from cyclopeptide.flow.torch_chiral_loss import ChiralCondition, chiral_cfm_loss
    from cyclopeptide.flow.torch_chiral_velocity import TorchChiralAtomVelocity
    from cyclopeptide.flow.typed_target import TypedTarget


@unittest.skipIf(torch is None, 'PyTorch is not installed')
class ChiralLoadingTests(unittest.TestCase):
    def setUp(self):
        self.graph = AtomGraph(
            tuple(Atom(i, 'peptide:1', name, element, 0, '', '', 'ALA')
                  for i, (name, element) in enumerate((('CA', 'C'), ('N', 'N'),
                                                      ('C', 'C'), ('CB', 'C')))),
            tuple(Bond(0, i, 1., 'test-fixture', 'template') for i in (1, 2, 3)))
        points = ((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
        # Bind permuted atom-labelled records rather than asserting raw row order.
        self.endpoint = bind_atom_coordinates(self.graph, tuple(
            AtomCoordinate(self.graph.atoms[i], points[i]) for i in (3, 1, 0, 2)))
        center = StereoCenterDeclaration(
            0, (1, 2, 3), 1, DIRECTION_SEMANTICS, 'fixture declaration',
            'verified', 'synthetic declaration, not independent CIP review')
        self.stereo = StereoCondition(4, 'fixture graph', 'bound atom order', (center,))
        self.target = TypedTarget(
            coordinates=((3., 2., 1.), (100., 100., 100.), (5., 2., 3.)),
            coordinate_unit='angstrom', coordinate_frame='fixture-frame',
            elements=('C', 'N', 'O'), residue_types=('ALA', 'ARG', 'NME'),
            interface_mask=(True, False, True), interface_source='user-declared',
            atom_ids=None, residue_ids=None, main_side_chain=None, bonds=None,
            formal_charges=None, aromatic=None, hydrogen_bond_donor=None,
            hydrogen_bond_acceptor=None)
        self.chemical = ChemicalComplex(
            graph=self.graph, endpoint=self.endpoint, stereo=self.stereo,
            target=self.target, provenance={'source': 'synthetic-test-only'},
            coordinate_unit='angstrom', coordinate_frame='fixture-frame')
        # Initialization is explicit and isolated in the test host, not a loader
        # side effect. No optimizer or training routine is called by these tests.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(12)
            self.model = TorchChiralAtomVelocity(
                **loading.fixed_model_dimensions(), hidden=8, length_eps=1e-6,
                area_eps=1e-6, volume_eps=1e-6, coordinate_unit='angstrom').double()
        self.sink = ChiralDiagnosticSink()
        self.adapter = loading.create_chemical_adapter(self.model, self.chemical, sink=self.sink)

    def build(self, chemical=None, adapter=None, **changes):
        options = dict(seed=29, source_id='fixture:one', parent_id='fixture-parent',
                       retained_indices=(0, 2), t_global=.25, t_repair=.6,
                       noise_scale=1.2, training_endpoint_corruption=True)
        options.update(changes)
        return loading.build_chemical_pair(
            self.adapter if adapter is None else adapter,
            self.chemical if chemical is None else chemical, **options)

    def test_fixed_support_is_independent_and_returned_mappings_are_copies(self):
        vocab = loading.fixed_vocabularies()
        self.assertEqual(len(vocab['target_residues']), 46)
        self.assertEqual(set(vocab['target_residues']), set(REFERENCE_CODES))
        self.assertNotIn('UNK', vocab['target_residues'])
        self.assertNotIn('UNK', vocab['atoms'])
        self.assertEqual(vocab['atoms'], vocab['target_elements'])
        self.assertEqual(list(vocab['target_residues']), sorted(REFERENCE_CODES))
        self.assertEqual(loading.fixed_bond_categories(),
                         {1: 'single', 1.5: 'aromatic', 2: 'double', 3: 'triple'})
        for mapping in vocab.values():
            self.assertEqual(set(mapping.values()), set(range(len(mapping))))
        vocab['atoms']['invented'] = 999
        vocab['target_residues'].clear()
        categories = loading.fixed_bond_categories()
        categories.clear()
        self.assertNotIn('invented', loading.fixed_vocabularies()['atoms'])
        self.assertEqual(len(loading.fixed_vocabularies()['target_residues']), 46)
        self.assertEqual(len(loading.fixed_bond_categories()), 4)

    def test_binding_reuses_model_without_rng_weight_or_mode_changes(self):
        python_rng, torch_rng = random.getstate(), torch.random.get_rng_state().clone()
        weights = [p.detach().clone() for p in self.model.parameters()]
        mode = self.model.training
        self.assertIs(loading.bind_chemical_model(self.model), self.model)
        second = loading.create_chemical_adapter(self.model, self.chemical,
                                                  sink=ChiralDiagnosticSink())
        self.assertIs(second.model, self.model)
        self.assertEqual(self.model.get_extra_state()['vocabularies'], loading.fixed_vocabularies())
        self.assertEqual(self.model.get_extra_state()['bond_categories'], loading.fixed_bond_categories())
        self.assertEqual(random.getstate(), python_rng)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_rng))
        self.assertEqual(self.model.training, mode)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(weights, self.model.parameters())))

    def test_pair_is_deterministic_order_independent_and_rng_isolated(self):
        python_rng, torch_rng = random.getstate(), torch.random.get_rng_state().clone()
        first = self.build()
        changed_seed = self.build(seed=30)
        changed_source = self.build(source_id='fixture:other')
        changed_parent = self.build(parent_id='other-parent')
        again = self.build()
        for name in ('start_global', 'start_repair', 'endpoint', 't_global', 't_repair', 'retained_mask'):
            self.assertTrue(torch.equal(getattr(first, name), getattr(again, name)), name)
        for other in (changed_seed, changed_source, changed_parent):
            self.assertFalse(torch.equal(first.start_global, other.start_global))
        self.assertFalse(torch.equal(first.start_global[1], first.start_repair[1]))
        self.assertEqual(random.getstate(), python_rng)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_rng))
        self.assertEqual(self.sink.records, ())

    def test_atom_mapping_conditions_and_no_raw_endpoint_assertion(self):
        with patch.object(loading, 'build_paired_chiral_sample',
                          wraps=build_paired_chiral_sample) as builder, \
             patch.object(self.model, 'forward') as forward:
            pair = self.build()
        forward.assert_not_called()
        kwargs = builder.call_args.kwargs
        self.assertIs(kwargs['endpoint'], self.endpoint)
        self.assertNotIn('raw_endpoint_order_matches_graph', kwargs)
        for name, mode in (('condition_global', 'glob'), ('condition_repair', 'repair')):
            condition = kwargs[name]
            self.assertEqual(set(condition.data), {'mode', 'target', 'stereo', 'retained_positions'})
            self.assertEqual(condition.data['mode'], mode)
            self.assertEqual(condition.graph, self.graph)
            self.assertEqual(condition.data['target'], self.target)
            self.assertEqual(condition.data['stereo'], self.stereo)
        self.assertEqual(kwargs['condition_global'].data['retained_positions'], {})
        self.assertEqual(kwargs['condition_repair'].data['retained_positions'],
                         {i: self.endpoint.coordinates[i] for i in (0, 2)})
        self.assertEqual(pair.endpoint.tolist(), [list(p) for p in self.endpoint.coordinates])
        self.assertEqual(pair.retained_mask.tolist(), [True, False, True, False])
        self.assertEqual(pair.start_repair[pair.retained_mask].tolist(),
                         pair.endpoint[pair.retained_mask].tolist())
        self.assertEqual((pair.source_id, pair.parent_id), ('fixture:one', 'fixture-parent'))
        self.assertEqual(pair.t_global.item(), .25)
        self.assertEqual(pair.t_repair.item(), .6)
        for tensor in [pair.start_global, pair.start_repair, pair.endpoint,
                       pair.t_global, pair.t_repair, pair.retained_mask] + [
                           getattr(pair.condition, f.name) for f in fields(ChiralCondition)]:
            self.assertTrue(tensor.is_leaf)
            self.assertFalse(tensor.requires_grad)

    def test_endpoint_change_only_affects_retained_repair_positions(self):
        first = self.build()
        moved = bind_atom_coordinates(self.graph, tuple(
            AtomCoordinate(atom, tuple(x + 11 for x in point))
            for atom, point in zip(self.graph.atoms, self.endpoint.coordinates)))
        second = self.build(chemical=replace(self.chemical, endpoint=moved))
        self.assertTrue(torch.equal(first.start_global, second.start_global))
        free = ~first.retained_mask
        self.assertTrue(torch.equal(first.start_repair[free], second.start_repair[free]))
        self.assertTrue(torch.equal(second.start_repair[~free], second.endpoint[~free]))
        # Retained order has no influence on private branch RNG draws.
        reordered = self.build(retained_indices=(2, 0))
        self.assertTrue(torch.equal(first.start_repair, reordered.start_repair))

    def test_noise_translation_uses_selected_receptor_center_only(self):
        first = self.build()
        points = tuple(tuple(x + 7 for x in p) for p in self.target.coordinates)
        shifted = replace(self.chemical, target=replace(self.target, coordinates=points))
        second = self.build(chemical=shifted)
        self.assertTrue(torch.allclose(second.start_global - first.start_global,
                                       torch.full_like(first.start_global, 7)))
        mask = ~first.retained_mask
        self.assertTrue(torch.allclose(second.start_repair[mask] - first.start_repair[mask],
                                       torch.full_like(first.start_repair[mask], 7)))
        self.assertTrue(torch.equal(first.start_repair[~mask], second.start_repair[~mask]))
        unselected = replace(self.target, coordinates=(self.target.coordinates[0],
                             (-9000., 4000., 3000.), self.target.coordinates[2]))
        third = self.build(chemical=replace(self.chemical, target=unselected))
        self.assertTrue(torch.equal(first.start_global, third.start_global))
        self.assertTrue(torch.equal(first.start_repair, third.start_repair))

    def test_explicit_identity_seed_times_noise_and_corruption_contract(self):
        bad = [dict(seed=x) for x in (True, -1, 2**63, 1.5)]
        bad += [dict(source_id=x) for x in ('', ' ', None)]
        bad += [dict(parent_id=x) for x in ('', ' ', 7)]
        bad += [dict(t_global=x) for x in (-.1, 1.1, float('nan'), True)]
        bad += [dict(t_repair=x) for x in (-.1, 1.1, float('inf'))]
        bad += [dict(noise_scale=x) for x in (0, -1, float('nan'), float('inf'), True)]
        bad += [dict(training_endpoint_corruption=x) for x in (False, None, 1)]
        for options in bad:
            with self.subTest(options=options), self.assertRaises((TypeError, ValueError)):
                self.build(**options)
        for missing in ('seed', 'parent_id', 'source_id', 't_global', 't_repair',
                        'noise_scale', 'training_endpoint_corruption', 'retained_indices'):
            options = dict(seed=1, parent_id='p', source_id='s', t_global=.2, t_repair=.3,
                           noise_scale=1., training_endpoint_corruption=True, retained_indices=(0,))
            del options[missing]
            with self.subTest(missing=missing), self.assertRaises(TypeError):
                loading.build_chemical_pair(self.adapter, self.chemical, **options)

    def test_retained_indices_are_explicit_nonempty_proper_unique_integer_subset(self):
        for indices in ((), [], (0, 1, 2, 3), (0, 0), (-1,), (4,), (True,),
                        (1.0,), {0, 1}, '01', None):
            with self.subTest(indices=indices), self.assertRaisesRegex(ValueError, 'retained_indices'):
                self.build(retained_indices=indices)
        self.assertEqual(self.build(retained_indices=[3]).retained_mask.tolist(),
                         [False, False, False, True])

    def test_raw_or_mismatched_bound_endpoint_rejected(self):
        with self.assertRaisesRegex(ValueError, 'BoundCoordinates'):
            self.build(chemical=replace(self.chemical, endpoint=self.endpoint.coordinates))
        different = replace(self.graph, atoms=(replace(self.graph.atoms[0], unit='different'),)
                            + self.graph.atoms[1:])
        wrong = replace(self.endpoint, graph=different)
        with self.assertRaisesRegex(ValueError, 'bound endpoint graph'):
            self.build(chemical=replace(self.chemical, endpoint=wrong))

    def test_unknown_vocabulary_and_bond_orders_fail_instead_of_unk(self):
        unknowns = [replace(self.chemical, target=replace(self.target,
                    residue_types=('ALA', 'UNSUPPORTED', 'NME'))),
                    replace(self.chemical, target=replace(self.target,
                    elements=('C', 'XX', 'O')))]
        graph = replace(self.graph, atoms=(replace(self.graph.atoms[0], element='XX'),)
                        + self.graph.atoms[1:])
        unknowns.append(replace(self.chemical, graph=graph,
                               endpoint=replace(self.endpoint, graph=graph)))
        for chemical in unknowns:
            with self.subTest(chemical=chemical), self.assertRaisesRegex(ValueError, 'vocabulary'):
                loading.create_chemical_adapter(self.model, chemical, sink=self.sink)
            with self.assertRaisesRegex(ValueError, 'vocabulary'):
                self.build(chemical=chemical)
        graph = replace(self.graph, bonds=(replace(self.graph.bonds[0], order=4),)
                        + self.graph.bonds[1:])
        with self.assertRaisesRegex(ValueError, 'bond order'):
            self.build(chemical=replace(self.chemical, graph=graph,
                                        endpoint=replace(self.endpoint, graph=graph)))

    def test_model_binding_mismatch_and_pair_adapter_mismatch_fail(self):
        self.model._vocabularies['target_residues']['ALA'] = 999
        with self.assertRaisesRegex(ValueError, 'frozen binding'):
            loading.bind_chemical_model(self.model)
        # Restore metadata only; this test never updates weights.
        self.model._vocabularies = loading.fixed_vocabularies()
        changed = replace(self.stereo, centers=(replace(self.stereo.centers[0], direction=-1),))
        with self.assertRaisesRegex(ValueError, 'stereo'):
            self.build(chemical=replace(self.chemical, stereo=changed))

    def test_lazy_chemical_iteration_holds_no_model_and_propagates_failure(self):
        seen = []
        records = [object(), object(), object()]
        library, policy = object(), object()
        def source():
            for i, sample in enumerate(records):
                seen.append(i)
                yield sample
        with patch.object(loading, 'build_chemical_complex', side_effect=[
                self.chemical, ValueError('second bridge failed')]) as bridge:
            iterator = loading.iter_chemical_complexes(source(), library, policy=policy)
            self.assertEqual(seen, [])
            bridge.assert_not_called()
            self.assertIs(next(iterator), self.chemical)
            self.assertEqual(seen, [0])
            bridge.assert_called_once_with(records[0], library, policy=policy)
            with self.assertRaisesRegex(ValueError, 'second bridge failed'):
                next(iterator)
            self.assertEqual(seen, [0, 1])
            self.assertEqual(bridge.call_count, 2)

    def test_forward_paired_loss_backward_has_finite_gradients_no_optimizer(self):
        pair = self.build()
        before = [p.detach().clone() for p in self.model.parameters()]
        python_rng, torch_rng = random.getstate(), torch.random.get_rng_state().clone()
        with patch.object(self.model, 'forward', wraps=self.model.forward) as forward:
            losses = chiral_cfm_loss(
                self.model, condition=pair.condition,
                vocabularies=loading.fixed_vocabularies(),
                bond_categories=loading.fixed_bond_categories(),
                start_global=pair.start_global, endpoint_global=pair.endpoint,
                t_global=pair.t_global, start_repair=pair.start_repair,
                endpoint_repair=pair.endpoint, t_repair=pair.t_repair,
                retained_mask=pair.retained_mask, alpha=.4)
        self.assertEqual(forward.call_count, 2)
        self.assertTrue(all(torch.isfinite(v).item() for v in (losses.glob, losses.repair, losses.total)))
        losses.total.backward()
        gradients = [p.grad for p in self.model.parameters() if p.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(g).all().item() for g in gradients))
        self.assertTrue(any(torch.count_nonzero(g).item() for g in gradients))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, self.model.parameters())))
        self.assertEqual(self.sink.records, ())
        self.assertEqual(random.getstate(), python_rng)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_rng))


if __name__ == '__main__':
    unittest.main()
