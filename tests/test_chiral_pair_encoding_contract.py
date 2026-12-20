"""Contracts for declared pair encoding; not chemical or provenance validation."""

import copy
import inspect
import sys
import unittest
from dataclasses import fields, replace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from cyclopeptide.chemistry.coordinates import BoundCoordinates
    from cyclopeptide.chemistry.expansion import Atom, AtomGraph, Bond
    from cyclopeptide.flow.chiral_encoding_binding import ChiralEncodingBinding
    from cyclopeptide.flow.chiral_pair_encoding import build_paired_chiral_sample
    from cyclopeptide.flow.core import FlowCondition
    from cyclopeptide.flow.split_scoped_loading import ManifestEntry
    from cyclopeptide.flow.stereo_condition import StereoCenterDeclaration, StereoCondition
    from cyclopeptide.flow.torch_chiral_adapter import (
        ChiralDiagnosticSink, DIRECTION_SEMANTICS, TorchChiralVelocityAdapter,
    )
    from cyclopeptide.flow.torch_chiral_loss import ChiralCondition, chiral_cfm_loss
    from cyclopeptide.flow.torch_chiral_training import _objective, train_torch_chiral_velocity
    from cyclopeptide.flow.torch_chiral_velocity import TorchChiralAtomVelocity
    from cyclopeptide.flow.typed_target import TypedTarget


@unittest.skipIf(torch is None, 'PyTorch is not installed')
class ChiralPairEncodingContractTests(unittest.TestCase):
    def setUp(self):
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(12)
        self.graph = AtomGraph(
            tuple(Atom(i, 'unit', str(i), 'C', 0, '', '', 'template')
                  for i in range(4)),
            tuple(Bond(0, i, 1, 'test', 'test') for i in (1, 2, 3)),
        )
        center = StereoCenterDeclaration(
            0, (1, 2, 3), 1, DIRECTION_SEMANTICS,
            'caller declaration', 'verified', 'caller assertion')
        self.stereo = StereoCondition(4, 'graph claim', 'row order claim', (center,))
        self.target = TypedTarget(
            coordinates=((2, 1, 1), (9, 8, 7), (-1, 2, 1)),
            coordinate_unit='angstrom', coordinate_frame='frame',
            elements=('C', 'N', 'N'), residue_types=('A', 'A', 'B'),
            interface_mask=(True, False, True), interface_source='user-declared',
            atom_ids=None, residue_ids=None, main_side_chain=None, bonds=None,
            formal_charges=None, aromatic=None, hydrogen_bond_donor=None,
            hydrogen_bond_acceptor=None,
        )
        self.vocab = {
            'atoms': {'C': 0}, 'bonds': {'single': 0},
            'target_elements': {'C': 0, 'N': 1},
            'target_residues': {'A': 0, 'B': 1},
        }
        self.categories = {1: 'single'}
        self.model = TorchChiralAtomVelocity(
            num_atom_types=2, num_bond_types=2, num_target_elements=2,
            num_target_residues=2, hidden=8, length_eps=1e-8,
            area_eps=1e-8, volume_eps=1e-8, coordinate_unit='angstrom',
        ).double()
        self.model.bind_vocabularies(**self.vocab)
        self.model.bind_bond_categories(self.categories)
        self.sink = ChiralDiagnosticSink()
        self.adapter = TorchChiralVelocityAdapter(
            self.model, graph=self.graph, stereo=self.stereo,
            coordinate_unit='angstrom', coordinate_frame='frame',
            **self.vocab, bond_categories=self.categories,
            required_center_indices=(0,), sink=self.sink,
        )
        self.start_global = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
        self.start_repair = ((.2, .1, 0), (1.2, .1, 0), (.2, 1.1, 0), (.2, .1, 1))
        self.endpoint = ((.3, .1, .2), (1.3, .1, .2), (.3, 1.1, .2), (.3, .1, 1.2))
        self.global_condition = self.condition('glob', {})
        self.repair_condition = self.condition(
            'repair', {0: self.start_repair[0], 2: self.start_repair[2]})

    def condition(self, mode, retained, target=None, stereo=None, graph=None):
        return FlowCondition(self.graph if graph is None else graph, {
            'mode': mode, 'target': self.target if target is None else target,
            'stereo': self.stereo if stereo is None else stereo,
            'retained_positions': retained,
        })

    def build(self, *, adapter=None, **changes):
        options = dict(
            source_id='source', parent_id='parent',
            condition_global=self.global_condition, condition_repair=self.repair_condition,
            start_global=self.start_global, start_repair=self.start_repair,
            endpoint=self.endpoint, t_global=.25, t_repair=.5,
            raw_endpoint_order_matches_graph=True,
        )
        options.update(changes)
        return build_paired_chiral_sample(self.adapter if adapter is None else adapter, **options)

    def test_builder_binding_is_independent_adapter_encoding_snapshot(self):
        sample = self.build()
        independently_constructed = ChiralEncodingBinding(
            coordinate_unit='angstrom', vocabularies=copy.deepcopy(self.vocab),
            bond_categories=dict(self.categories))
        adapter_binding = ChiralEncodingBinding(
            coordinate_unit=self.adapter._unit,
            vocabularies=copy.deepcopy(self.adapter._vocabularies),
            bond_categories=dict(self.adapter._bond_categories))
        self.assertEqual(sample.encoding_binding, independently_constructed)
        self.assertEqual(sample.encoding_binding, adapter_binding)
        self.assertIsNot(sample.encoding_binding.vocabularies, self.adapter._vocabularies)
        self.assertIsNot(sample.encoding_binding.bond_categories, self.adapter._bond_categories)

        # Mutating the caller's dictionaries, a model metadata copy, and later
        # the adapter's own dictionaries cannot rewrite an existing sample.
        metadata = self.model.get_extra_state()
        self.vocab['atoms']['C'] = 1
        self.vocab['target_residues']['A'] = 1
        self.categories[1] = 'changed'
        metadata['vocabularies']['target_elements']['C'] = 1
        metadata['bond_categories'][1] = 'changed'
        self.adapter._vocabularies['target_elements']['C'] = 1
        self.adapter._bond_categories[1] = 'changed'
        self.assertEqual(sample.encoding_binding, independently_constructed)
        self.assertEqual(sample.encoding_binding, adapter_binding)

    def test_builder_rechecks_adapter_model_metadata_before_binding(self):
        metadata = self.model.get_extra_state()
        metadata['vocabularies']['target_elements'] = {'C': 1, 'N': 0}
        with patch.object(self.model, 'get_extra_state', return_value=metadata), \
             patch.object(self.model, 'forward') as forward:
            with self.assertRaisesRegex(ValueError, 'vocabulary binding.*adapter'):
                self.build()
        forward.assert_not_called()
        self.assertEqual(self.sink.records, ())

    def test_builder_rejects_boolean_model_metadata_before_forward_or_sink(self):
        for corruption in ('boolean-index', 'boolean-bond-order'):
            with self.subTest(corruption=corruption):
                original_vocab = copy.deepcopy(self.model._vocabularies)
                original_categories = dict(self.model._bond_categories)
                try:
                    if corruption == 'boolean-index':
                        self.model._vocabularies['target_elements']['N'] = True
                        self.assertIs(self.model._vocabularies['target_elements']['N'], True)
                        self.assertEqual(self.model._vocabularies, self.vocab)
                    else:
                        category = self.model._bond_categories.pop(1)
                        self.model._bond_categories[True] = category
                        self.assertTrue(any(type(order) is bool
                                            for order in self.model._bond_categories))
                        self.assertEqual(self.model._bond_categories, self.categories)
                    with patch.object(self.model, 'forward') as forward:
                        with self.assertRaises((TypeError, ValueError)) as error:
                            self.build()
                    self.assertTrue(str(error.exception).strip())
                    forward.assert_not_called()
                    self.assertEqual(self.sink.records, ())
                finally:
                    self.model._vocabularies = original_vocab
                    self.model._bond_categories = original_categories

    def test_builder_accepts_equal_integral_float_model_bond_order(self):
        self.model._bond_categories = {1.0: 'single'}
        self.assertIs(type(next(iter(self.model._bond_categories))), float)
        self.assertEqual(self.model._bond_categories, self.categories)
        sample = self.build()
        self.assertEqual(sample.encoding_binding, ChiralEncodingBinding(
            coordinate_unit='angstrom', vocabularies=self.vocab,
            bond_categories=self.categories))
        self.assertEqual(self.sink.records, ())

    def test_builder_a_sample_rejected_by_differently_bound_trainer_b(self):
        # Build real records from two independently bound adapters. The target
        # labels are permuted, while their integer range is identical.
        vocab_b = copy.deepcopy(self.vocab)
        vocab_b['target_elements'] = {'C': 1, 'N': 0}
        self.assertEqual(set(vocab_b['target_elements'].values()),
                         set(self.vocab['target_elements'].values()))
        model_b = TorchChiralAtomVelocity(
            num_atom_types=2, num_bond_types=2, num_target_elements=2,
            num_target_residues=2, hidden=8, length_eps=1e-8,
            area_eps=1e-8, volume_eps=1e-8, coordinate_unit='angstrom').double()
        model_b.bind_vocabularies(**vocab_b)
        model_b.bind_bond_categories(self.categories)
        adapter_b = TorchChiralVelocityAdapter(
            model_b, graph=self.graph, stereo=self.stereo,
            coordinate_unit='angstrom', coordinate_frame='frame',
            **vocab_b, bond_categories=self.categories,
            required_center_indices=(0,), sink=ChiralDiagnosticSink())
        sample_a, sample_b = self.build(), self.build(adapter=adapter_b)
        self.assertNotEqual(sample_a.encoding_binding, sample_b.encoding_binding)
        self.assertEqual(sample_a.condition.target_elements.tolist(), [0, 1])
        self.assertEqual(sample_b.condition.target_elements.tolist(), [1, 0])
        self.assertEqual(sample_b.encoding_binding, ChiralEncodingBinding(
            coordinate_unit='angstrom', vocabularies=vocab_b,
            bond_categories=self.categories))
        manifest = (ManifestEntry('train-id', 'train-parent', 'train'),
                    ManifestEntry('test-id', 'test-parent', 'test'),
                    ManifestEntry('val-id', 'val-parent', 'val'))

        # Positive wiring control only: this deliberately reuses a synthetic
        # pair with two declared identities and is not evidence of split quality.
        records = {
            source: replace(sample_b, source_id=source, parent_id=parent)
            for source, parent in (('train-id', 'train-parent'), ('val-id', 'val-parent'))
        }
        calls = []

        def fetch_b(source_id):
            calls.append(source_id)
            return records[source_id]

        result = train_torch_chiral_velocity(
            manifest, fetcher=fetch_b, model=model_b, vocabularies=vocab_b,
            bond_categories=self.categories, epochs=1, learning_rate=.01, alpha=.4)
        self.assertEqual(calls, ['train-id', 'val-id'])
        self.assertEqual(len(result.train), result.epochs + 1)

        for wrong_id in ('train-id', 'val-id'):
            with self.subTest(wrong_id=wrong_id):
                records = {
                    source: replace(sample_a if source == wrong_id else sample_b,
                                    source_id=source, parent_id=parent)
                    for source, parent in (('train-id', 'train-parent'),
                                           ('val-id', 'val-parent'))
                }
                calls = []

                def fetch(source_id):
                    calls.append(source_id)
                    return records[source_id]

                with patch.object(TorchChiralAtomVelocity, 'forward',
                                  side_effect=AssertionError('forward was called')) as forward, \
                     patch.object(torch.optim.SGD, 'step',
                                  side_effect=AssertionError('optimizer step was called')) as step, \
                     patch.object(torch.optim, 'SGD',
                                  side_effect=AssertionError('optimizer was constructed')) as optimizer:
                    with self.assertRaisesRegex(ValueError, 'encoding.*binding'):
                        train_torch_chiral_velocity(
                            manifest, fetcher=fetch, model=model_b, vocabularies=vocab_b,
                            bond_categories=self.categories, epochs=1, learning_rate=.01, alpha=.4)
                self.assertEqual(calls, ['train-id'] if wrong_id == 'train-id'
                                 else ['train-id', 'val-id'])
                forward.assert_not_called()
                optimizer.assert_not_called()
                step.assert_not_called()

    def test_pair_values_selected_rows_and_no_model_or_sink_side_effect(self):
        with patch.object(self.model, 'forward', wraps=self.model.forward) as forward:
            sample = self.build()
        forward.assert_not_called()
        self.assertEqual(self.sink.records, ())
        self.assertEqual((sample.source_id, sample.parent_id), ('source', 'parent'))
        for actual, expected in ((sample.start_global, self.start_global),
                                 (sample.start_repair, self.start_repair),
                                 (sample.endpoint, self.endpoint)):
            self.assertTrue(torch.equal(actual, torch.tensor(expected, dtype=actual.dtype)))
        self.assertEqual(sample.t_global.item(), .25)
        self.assertEqual(sample.t_repair.item(), .5)
        self.assertEqual(sample.retained_mask.tolist(), [True, False, True, False])
        c = sample.condition
        self.assertEqual(c.atom_types.tolist(), [0, 0, 0, 0])
        self.assertEqual(c.bond_index.tolist(), [[0, 0, 0], [1, 2, 3]])
        self.assertEqual(c.bond_types.tolist(), [0, 0, 0])
        self.assertEqual(c.target_coordinates.tolist(), [list(self.target.coordinates[i]) for i in (0, 2)])
        self.assertEqual(c.target_elements.tolist(), [self.vocab['target_elements'][self.target.elements[i]] for i in (0, 2)])
        self.assertEqual(c.target_residues.tolist(), [self.vocab['target_residues'][self.target.residue_types[i]] for i in (0, 2)])
        self.assertEqual(c.interface_mask.tolist(), [True, True])
        self.assertEqual(c.tetrahedra.tolist(), [[0, 1, 2, 3]])
        self.assertEqual(c.target_sign.tolist(), [1])
        for tensor in [sample.start_global, sample.start_repair, sample.endpoint,
                       sample.t_global, sample.t_repair, sample.retained_mask] + [
                           getattr(c, field.name) for field in fields(ChiralCondition)]:
            self.assertTrue(tensor.is_leaf)
            self.assertFalse(tensor.requires_grad)

    def test_endpoint_order_assertion_and_graph_binding(self):
        for assertion in (None, False, 1):
            with self.subTest(assertion=assertion), self.assertRaisesRegex(ValueError, 'graph-order'):
                self.build(raw_endpoint_order_matches_graph=assertion)
        equal_graph = copy.deepcopy(self.graph)
        bound = self.build(endpoint=BoundCoordinates(equal_graph, self.endpoint),
                           raw_endpoint_order_matches_graph=None)
        raw = self.build()
        self.assertTrue(torch.equal(bound.endpoint, raw.endpoint))
        different = replace(equal_graph, atoms=(replace(equal_graph.atoms[0], element='N'),)
                            + equal_graph.atoms[1:])
        with self.assertRaisesRegex(ValueError, 'bound endpoint graph'):
            self.build(endpoint=BoundCoordinates(different, self.endpoint))
        self.assertEqual(self.sink.records, ())

    def test_mismatched_conditions_and_retained_position_are_rejected(self):
        changed_target = replace(self.target, coordinates=((3, 1, 1),) + self.target.coordinates[1:])
        changed_center = replace(self.stereo.centers[0], neighbors=(2, 1, 3))
        changed_stereo = replace(self.stereo, centers=(changed_center,))
        bad_conditions = (
            (self.condition('repair', {0: self.start_repair[0]}, target=changed_target), 'share'),
            (self.condition('repair', {0: self.start_repair[0]}, stereo=changed_stereo), 'stereo'),
            (self.condition('repair', {0: (99, 0, 0)}), 'retained positions'),
        )
        for condition, message in bad_conditions:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.build(condition_repair=condition)
        with self.assertRaisesRegex(ValueError, 'glob and repair'):
            self.build(condition_global=self.repair_condition, start_global=self.start_repair)
        self.assertEqual(self.sink.records, ())

    def test_complete_endpoint_in_full_target_counts_duplicates_even_if_unselected(self):
        # This is a narrow exact-inclusion heuristic, not a leakage detector.
        endpoint = (self.endpoint[0], self.endpoint[0], self.endpoint[2], self.endpoint[3])
        retained = {0: self.start_repair[0], 2: self.start_repair[2]}

        def make_target(rows, mask):
            return replace(self.target, coordinates=rows,
                           elements=('C',) * len(rows), residue_types=('A',) * len(rows),
                           interface_mask=mask)

        def build_with(target):
            return self.build(endpoint=endpoint,
                              condition_global=self.condition('glob', {}, target=target),
                              condition_repair=self.condition('repair', retained, target=target))

        # All distinct endpoint coordinates appear, but one copy is missing.
        partial = make_target((endpoint[3], endpoint[0], endpoint[2], (8, 8, 8)),
                              (True, True, True, True))
        sample = build_with(partial)
        self.assertTrue(torch.equal(sample.endpoint, torch.tensor(endpoint, dtype=sample.endpoint.dtype)))
        # Complete multiset, permuted, with its endpoint rows unselected.
        complete = make_target(((8, 8, 8), endpoint[2], endpoint[0], endpoint[3], endpoint[0]),
                               (True, False, False, False, False))
        with self.assertRaisesRegex(ValueError, 'target contains every clean endpoint'):
            build_with(complete)
        self.assertEqual(self.sink.records, ())

    def test_selected_target_includes_endpoint_after_float32_conversion(self):
        # Exact source coordinates differ, but all selected rows round identically.
        self.model.float()
        endpoint = ((1., 0., 0.), (2., 0., 0.), (3., 0., 0.), (4., 0., 0.))
        rows = tuple((row[0] + 1e-9, row[1], row[2]) for row in reversed(endpoint))
        target = replace(self.target, coordinates=rows, elements=('C',) * 4,
                         residue_types=('A',) * 4, interface_mask=(True,) * 4)
        retained = {0: self.start_repair[0], 2: self.start_repair[2]}
        self.assertNotEqual(set(endpoint), set(rows))
        with self.assertRaisesRegex(ValueError, 'selected target contains every endpoint.*model dtype'):
            self.build(endpoint=endpoint,
                       condition_global=self.condition('glob', {}, target=target),
                       condition_repair=self.condition('repair', retained, target=target))
        self.assertEqual(self.sink.records, ())

    def test_training_and_adapter_share_encoded_forward_inputs(self):
        sample = self.build()
        original_forward = self.model.forward
        calls = []

        def capture(*args, **kwargs):
            bound = inspect.signature(original_forward).bind(*args, **kwargs)
            result = original_forward(*args, **kwargs)
            calls.append((bound.arguments, result))
            return result

        with patch.object(self.model, 'forward', side_effect=capture):
            with patch('cyclopeptide.flow.torch_chiral_training.chiral_cfm_loss',
                       wraps=chiral_cfm_loss) as loss:
                _objective(self.model, (sample,), self.vocab, self.categories, .4)
            self.assertIs(loss.call_args.kwargs['endpoint_global'], sample.endpoint)
            self.assertIs(loss.call_args.kwargs['endpoint_repair'], sample.endpoint)
            self.assertEqual(len(calls), 2)
            self.assertEqual(self.sink.records, ())
            training_calls = list(calls)
            for (training, _), condition in zip(training_calls,
                                                (self.global_condition, self.repair_condition)):
                self.adapter(training['coordinates'].detach().tolist(),
                             training['t'].item(), condition)

        self.assertEqual(len(calls), 4)
        self.assertEqual(len(self.sink.records), 2)
        for (train, train_result), (inference, inference_result) in zip(training_calls, calls[2:]):
            for field in fields(ChiralCondition):
                self.assertTrue(torch.equal(train[field.name], inference[field.name]), field.name)
            for name in ('coordinates', 't', 'retained_mask'):
                self.assertTrue(torch.equal(train[name], inference[name]), name)
            self.assertEqual(train['mode'], inference['mode'])
            mask = train['retained_mask']
            self.assertTrue(torch.equal(train['retained_positions'][mask],
                                        inference['retained_positions'][mask]))
            self.assertTrue(torch.allclose(train_result[0], inference_result[0]))
            self.assertTrue(torch.equal(train_result[1], inference_result[1]))


if __name__ == '__main__':
    unittest.main()
