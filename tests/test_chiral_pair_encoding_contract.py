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
    from cyclopeptide.flow.chiral_pair_encoding import build_paired_chiral_sample
    from cyclopeptide.flow.core import FlowCondition
    from cyclopeptide.flow.stereo_condition import StereoCenterDeclaration, StereoCondition
    from cyclopeptide.flow.torch_chiral_adapter import (
        ChiralDiagnosticSink, DIRECTION_SEMANTICS, TorchChiralVelocityAdapter,
    )
    from cyclopeptide.flow.torch_chiral_loss import ChiralCondition, chiral_cfm_loss
    from cyclopeptide.flow.torch_chiral_training import _objective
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

    def build(self, **changes):
        options = dict(
            source_id='source', parent_id='parent',
            condition_global=self.global_condition, condition_repair=self.repair_condition,
            start_global=self.start_global, start_repair=self.start_repair,
            endpoint=self.endpoint, t_global=.25, t_repair=.5,
            raw_endpoint_order_matches_graph=True,
        )
        options.update(changes)
        return build_paired_chiral_sample(self.adapter, **options)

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
