"""Synthetic orchestration contracts, not chemistry or performance evidence.

These tests were not executed for this static contract update. If run, the
positive and normal-failure cases use the real scalar proposal sampler on
fictional assembly actions. Most replace the *downstream* clash bridge; one runs
that bridge's input validation with only its generation pipeline replaced. No
model, admission, numerical integration or clash diagnostic runs in these tests.
The explicitly labelled fake-proposal tests exercise defensive checks only and
are not evidence that STOP was sampled. Deliberately stateful/mutating callbacks
are negative probes of trusted-caller obligations, not supported production use.
Neither snapshot comparisons nor these tests prove resistance to hidden or
temporary mutations, concurrent changes, leakage, or authentic chemistry.
"""

import copy
import sys
import unittest
from pathlib import Path
from random import Random
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

try:
    import torch  # noqa: F401 - the downstream bridge has an optional torch dependency
except ImportError:
    torch = None

if torch is not None:
    from cyclopeptide.chemistry.expansion import Atom
    from cyclopeptide.chemistry.subgraph import Endpoint, Unit
    from cyclopeptide.flow.assembly_chiral_clash import CandidateRowBinding
    from cyclopeptide.flow.sampled_assembly_chiral import (
        PreparedSampledAssembly,
        SampledAssemblyError,
        SampledAssemblyResult,
        run_sampled_assembly_chiral_with_clash,
    )
    from cyclopeptide.flow.target_interface import project_target_interface
    from cyclopeptide.flow.torch_chiral_adapter import ChiralDiagnosticSink
    from cyclopeptide.flow.typed_target import TargetBond, TypedTarget
    from cyclopeptide.proposal.assembly_proposal import (
        STOP,
        AssemblyProposalCallbacks,
        AssemblyProposalResult,
        AssemblyProposalStatus,
    )
    from cyclopeptide.proposal.backbone_assembly import (
        AppendResidue,
        CloseMacrocycle,
        apply_assembly_action,
        start_assembly,
    )
    from cyclopeptide.scoring.full_target_clash import RowRadius


BRIDGE = 'cyclopeptide.flow.sampled_assembly_chiral.'
CLASH = 'cyclopeptide.flow.assembly_chiral_clash.'


class FixedRandom(Random):
    """Count controlled draws without depending on Python's RNG sequence."""

    def __init__(self, draws):
        super().__init__(0)
        self.draws = tuple(draws)
        self.count = 0

    def random(self):
        value = self.draws[self.count]
        self.count += 1
        return value


def _unit(name):
    return Unit(name, 'fictional-template', 'unverified', ('in', 'out', 'link'), True)


def _endpoint(name, port):
    return Endpoint(name, port)


def _append(previous, name):
    return AppendResidue(_unit(name), _endpoint(previous, 'out'),
                         _endpoint(name, 'in'), 'fictional-backbone')


def _initial():
    return apply_assembly_action(start_assembly(_unit('a')), _append('a', 'b'))


def _close():
    return CloseMacrocycle(_endpoint('c', 'link'), _endpoint('a', 'link'),
                           'fictional-closure', 'head_to_tail')


def _target():
    # Noncontiguous, non-lexical selected IDs expose sorting or use of all rows.
    return TypedTarget(
        coordinates=((90, 0, 0), (1, 2, 3), (80, 0, 0), (4, 5, 6)),
        coordinate_unit='declared-unit', coordinate_frame='declared-frame',
        elements=('X', 'N', 'Y', 'O'), residue_types=('X0', 'R1', 'X2', 'R3'),
        interface_mask=(False, True, False, True), interface_source='user-declared',
        atom_ids=('outside-z', 'm19', 'outside-a', 'a01'),
        residue_ids=('same', 'same', 'other', 'same'),
        main_side_chain=(None, None, None, 'side'),
        formal_charges=(3, None, -2, 0), aromatic=(True, False, None, True),
        hydrogen_bond_donor=(False, None, True, False),
        hydrogen_bond_acceptor=(None, True, False, None),
        bonds=(TargetBond(3, 1, 2), TargetBond(0, 1, 1)),
    )


def _callbacks(events, *, mode='success', graph_answers=None):
    answers = iter(graph_answers) if graph_answers is not None else None

    def record(name, state, protein, region, *details):
        events.append((name, state, protein, region, details))

    def candidates(state, protein, region):
        record('candidates', state, protein, region)
        if mode == 'no_legal':
            return (STOP,)  # STOP is structurally masked on this open prefix.
        if len(state.n_to_c_unit_ids) == 2:
            return (_append('b', 'd'), _append('b', 'c'), STOP)
        if len(state.roles) == 2:
            return (_close(), STOP)
        return (STOP,)

    def key(state, action, protein, region):
        record('key', state, protein, region, action)
        return action

    def legal(state, action, protein, region):
        record('legal', state, protein, region, action)
        return True

    def logits(state, actions, protein, region):
        record('logits', state, protein, region, actions)
        return (0.0,) * len(actions)

    def edge(state, u1, p1, u2, p2, rule, role, protein, region):
        record('edge', state, protein, region, u1, p1, u2, p2, rule, role)
        return True

    def graph(state, protein, region):
        record('graph', state, protein, region)
        return True if answers is None else next(answers)

    def direction(state, protein, region):
        record('direction', state, protein, region)
        return True

    return AssemblyProposalCallbacks(candidates, key, legal, logits,
                                     edge, graph, direction)


@unittest.skipIf(torch is None, 'PyTorch is not installed')
class SampledAssemblyChiralContractTests(unittest.TestCase):
    def setUp(self):
        self.initial = _initial()
        self.target = _target()
        self.initial_witness = copy.deepcopy(self.initial)
        self.target_witness = copy.deepcopy(self.target)
        self.events = []
        self.callbacks = _callbacks(self.events)
        self.rng = FixedRandom((0.75, 0.25, 0.50))
        self.sink = ChiralDiagnosticSink()
        self.model_marker = object()
        self.generation_args = {'sink': self.sink, 'model': self.model_marker}
        atoms = (Atom(0, 'u', 'one', 'C', 0, '', '', 'fictional'),
                 Atom(1, 'u', 'two', 'N', 0, '', '', 'fictional'))
        self.bindings = (CandidateRowBinding(atoms[0], 'candidate-z'),
                         CandidateRowBinding(atoms[1], 'candidate-a'))
        self.candidate_radii = (RowRadius('candidate-z', 0.5),
                                RowRadius('candidate-a', 0.25))
        self.target_ids = ('outside-z', 'm19', 'outside-a', 'a01')
        self.target_radii = tuple(RowRadius(row_id, radius) for row_id, radius in zip(
            self.target_ids, (0.75, 1.0, 1.25, 1.5)))
        self.prepared = PreparedSampledAssembly(
            self.generation_args, self.bindings, self.candidate_radii)
        self.prepare = Mock(return_value=self.prepared)

    def options(self, **changes):
        options = dict(
            initial=self.initial, target=self.target, callbacks=self.callbacks,
            rng=self.rng, max_steps=3, prepare=self.prepare,
            target_row_ids=self.target_ids, target_radii=self.target_radii,
            tolerance=0.0, comparison='lt', cross_binding='unknown',
        )
        options.update(changes)
        return options

    def assert_real_stop(self, proposal):
        self.assertIs(proposal.status, AssemblyProposalStatus.SUCCESS)
        self.assertEqual(proposal.actions, (_append('b', 'c'), _close(), STOP))
        self.assertEqual(tuple(step.selected for step in proposal.steps), proposal.actions)
        self.assertIs(proposal.steps[0].state, self.initial)
        self.assertEqual(proposal.steps[0].actions, (_append('b', 'd'), _append('b', 'c')))
        self.assertEqual(proposal.steps[0].probabilities, (0.5, 0.5))
        self.assertIs(proposal.steps[-1].state, proposal.state)
        self.assertIs(proposal.terminal_check.state, proposal.state)
        self.assertEqual(proposal.terminal_check.policy.status, 'accepted')
        self.assertEqual(proposal.state.n_to_c_unit_ids, ('a', 'b', 'c'))

    def assert_wrapped(self, error, stage, cause=None):
        self.assertEqual(error.stage, stage)
        self.assertIsNotNone(error.__cause__)
        self.assertIs(error.cause, error.__cause__)
        if cause is not None:
            self.assertIs(error.__cause__, cause)

    def test_real_sampled_actions_and_stop_reach_preparation_and_mock_downstream(self):
        marker = object()
        with patch(BRIDGE + 'run_assembly_chiral_with_clash', return_value=marker) as downstream:
            result = run_sampled_assembly_chiral_with_clash(**self.options())

        self.assertIs(type(result), SampledAssemblyResult)
        self.assertEqual(result.stage, 'downstream_returned')
        self.assertIs(result.downstream, marker)  # a returned object, not success evidence
        self.assert_real_stop(result.proposal)
        self.assertIsNot(result.state_snapshot, result.proposal.state)
        self.assertIsNot(result.state_snapshot.graph, result.proposal.state.graph)
        self.assertEqual(result.state_snapshot, result.proposal.state)
        self.assertIsNot(result.proposal_snapshot, result.proposal)
        self.assertIsNot(result.proposal_snapshot.state, result.proposal.state)
        self.assertEqual(result.proposal_snapshot, result.proposal)
        self.assertIsNot(result.projection_snapshot, result.projection)
        self.assertEqual(result.projection_snapshot, result.projection)
        self.assertEqual(self.rng.count, 3)
        projection = result.projection
        self.assertEqual(projection.original_row_indices, (1, 3))
        self.assertEqual(projection.target_snapshot, self.target_witness)
        self.assertIsNot(projection.target_snapshot, self.target)
        self.assertEqual(projection.interface.atom_ids, ('m19', 'a01'))
        self.assertEqual(projection.interface.coordinates, ((1., 2., 3.), (4., 5., 6.)))
        self.assertEqual(projection.interface.elements, ('N', 'O'))
        self.assertEqual(projection.interface.bonds, (TargetBond(1, 0, 2),))
        self.assertEqual(projection.interface.aromatic, (False, True))
        self.assertTrue(self.events)
        for _, _, protein, region, _ in self.events:
            self.assertIs(protein, projection.interface)
            self.assertIsNot(protein, projection.target_snapshot)
            self.assertIsNone(region)
        self.prepare.assert_called_once_with(result.proposal.state, projection.interface)
        self.assertIs(self.prepare.call_args.args[0], result.proposal.state)
        self.assertIs(self.prepare.call_args.args[1], projection.interface)
        downstream.assert_called_once()
        call = downstream.call_args.kwargs
        self.assertIs(call['target'], projection.target_snapshot)
        self.assertIs(call['generation_args']['state'], result.proposal.state)
        self.assertIsNot(call['generation_args'], self.generation_args)
        self.assertIs(call['generation_args']['sink'], self.sink)
        self.assertIs(call['generation_args']['model'], self.model_marker)
        self.assertEqual(call['candidate_bindings'], self.bindings)
        self.assertEqual(call['candidate_radii'], self.candidate_radii)
        self.assertEqual(call['target_row_ids'], self.target_ids)
        self.assertEqual(call['target_radii'], self.target_radii)
        self.assertEqual((call['tolerance'], call['comparison'], call['cross_binding']),
                         (0.0, 'lt', 'unknown'))
        self.assertEqual(self.generation_args, {'sink': self.sink, 'model': self.model_marker})
        self.assertEqual(self.initial, self.initial_witness)
        self.assertEqual(self.target, self.target_witness)

    def test_semantics_adapter_reuses_exact_sampled_state_interface_and_none(self):
        marker = object()
        adapted = []

        def mock_downstream(**kwargs):
            args = kwargs['generation_args']
            state = args['state']
            first, second = state.graph.units[:2]
            adapted.append(args['edge_semantics'](first, 'out', second, 'in',
                                                  'fictional-backbone', 'backbone'))
            adapted.append(args['graph_semantics'](state.graph, state.roles))
            adapted.append(args['backbone_direction'](state.graph, state.n_to_c_unit_ids,
                                                      state.roles))
            return marker

        with patch(BRIDGE + 'run_assembly_chiral_with_clash', side_effect=mock_downstream):
            result = run_sampled_assembly_chiral_with_clash(**self.options())
        self.assert_real_stop(result.proposal)
        self.assertEqual(adapted, [True, True, True])
        self.assertEqual([event[0] for event in self.events[-3:]],
                         ['edge', 'graph', 'direction'])
        for _, state, protein, region, _ in self.events[-3:]:
            self.assertIs(state, result.proposal.state)
            self.assertIs(protein, result.projection.interface)
            self.assertIsNone(region)
        self.assertEqual(self.events[-3][4],
                         (result.proposal.state.graph.units[0], 'out',
                          result.proposal.state.graph.units[1], 'in',
                          'fictional-backbone', 'backbone'))
        self.assertIs(result.downstream, marker)
        self.assertEqual(self.generation_args, {'sink': self.sink, 'model': self.model_marker})

    def test_real_exhaustion_empty_mask_and_stop_revalidation_never_prepare(self):
        # The changing graph answer is intentionally impure, solely to expose
        # the sampler's fresh post-STOP check; production callbacks must be pure.
        cases = (
            ('max_steps', _callbacks([]), FixedRandom((0.75,)), 1,
             AssemblyProposalStatus.MAX_STEPS),
            ('no_legal', _callbacks([], mode='no_legal'), FixedRandom(()), 3,
             AssemblyProposalStatus.NO_LEGAL_ACTIONS),
            ('stop_recheck', _callbacks([], graph_answers=(True, False)),
             FixedRandom((0.75, 0.25, 0.5)), 3,
             AssemblyProposalStatus.STOP_REVALIDATION_FAILED),
        )
        for label, callbacks, rng, max_steps, expected in cases:
            with self.subTest(case=label):
                prepare = Mock(return_value=self.prepared)
                with patch(BRIDGE + 'run_assembly_chiral_with_clash') as downstream:
                    result = run_sampled_assembly_chiral_with_clash(**self.options(
                        callbacks=callbacks, rng=rng, max_steps=max_steps, prepare=prepare))
                self.assertEqual(result.stage, 'proposal_not_success')
                self.assertIs(result.proposal.status, expected)
                self.assertIsNone(result.downstream)
                self.assertIsNot(result.state_snapshot, result.proposal.state)
                self.assertEqual(result.state_snapshot, result.proposal.state)
                self.assertIsNot(result.proposal_snapshot, result.proposal)
                self.assertEqual(result.proposal_snapshot, result.proposal)
                self.assertIsNot(result.projection_snapshot, result.projection)
                self.assertEqual(result.projection_snapshot, result.projection)
                prepare.assert_not_called()
                downstream.assert_not_called()
                self.assertEqual(result.projection.target_snapshot, self.target_witness)
                if label == 'max_steps':
                    self.assertEqual(result.proposal.actions, (_append('b', 'c'),))
                    self.assertIsNone(result.proposal.terminal_check)
                    self.assertEqual(rng.count, 1)
                elif label == 'no_legal':
                    self.assertEqual(result.proposal.actions, ())
                    self.assertIs(result.proposal.state, self.initial)
                    self.assertIsNone(result.proposal.terminal_check)
                    self.assertEqual(rng.count, 0)
                else:
                    self.assertEqual(result.proposal.actions, (_append('b', 'c'), _close(), STOP))
                    self.assertEqual(result.proposal.terminal_check.policy.status, 'rejected')
                    self.assertIs(result.proposal.terminal_check.state, result.proposal.state)
                    self.assertEqual(rng.count, 3)
        self.assertEqual(self.initial, self.initial_witness)
        self.assertEqual(self.target, self.target_witness)

    def test_invalid_preparation_and_reserved_injection_keys_keep_real_proposal(self):
        class DictSubclass(dict):
            pass

        invalids = [('wrong prepared type', object(), TypeError),
                    ('wrong generation args type',
                     PreparedSampledAssembly([], self.bindings, self.candidate_radii), TypeError),
                    ('dict subclass', PreparedSampledAssembly(
                        DictSubclass(), self.bindings, self.candidate_radii), TypeError)]
        for key in ('state', 'target', 'edge_semantics', 'graph_semantics',
                    'backbone_direction'):
            invalids.append((key, PreparedSampledAssembly(
                {key: self.model_marker}, self.bindings, self.candidate_radii), ValueError))

        for label, prepared, cause_type in invalids:
            with self.subTest(case=label):
                rng = FixedRandom((0.75, 0.25, 0.5))
                prepare = Mock(return_value=prepared)
                with patch(BRIDGE + 'run_assembly_chiral_with_clash') as downstream:
                    with self.assertRaises(SampledAssemblyError) as caught:
                        run_sampled_assembly_chiral_with_clash(**self.options(
                            rng=rng, prepare=prepare))
                error = caught.exception
                self.assert_wrapped(error, 'prepare_validation')
                self.assertIsInstance(error.__cause__, cause_type)
                self.assert_real_stop(error.proposal)
                prepare.assert_called_once_with(error.proposal.state, error.projection.interface)
                self.assertIs(prepare.call_args.args[0], error.proposal.state)
                self.assertIs(prepare.call_args.args[1], error.projection.interface)
                downstream.assert_not_called()
                self.assertEqual(error.projection.target_snapshot, self.target_witness)
                if label in ('state', 'target', 'edge_semantics', 'graph_semantics',
                             'backbone_direction'):
                    self.assertEqual(set(prepared.generation_args), {label})
                    self.assertIs(prepared.generation_args[label], self.model_marker)
                self.assertEqual(rng.count, 3)

    def test_actual_downstream_rejection_is_returned_as_rejection_not_success(self):
        # If run, the clash bridge checks snapshot/IDs/radii, but its generation
        # pipeline is faked: no admission, model inference, integration, or
        # clash diagnostic runs. This update did not execute this test and does
        # not prove real model behavior or chemistry.
        rejected = SimpleNamespace(status='terminal_rejected')
        with patch(CLASH + 'run_assembly_chiral_pipeline', return_value=rejected) as generation:
            result = run_sampled_assembly_chiral_with_clash(**self.options())
        self.assert_real_stop(result.proposal)
        self.assertEqual(result.stage, 'downstream_returned')
        self.assertIs(result.downstream.generation, rejected)
        self.assertEqual(result.downstream.generation.status, 'terminal_rejected')
        self.assertEqual(result.downstream.clash_status, 'not_evaluated')
        self.assertIsNone(result.downstream.clash)
        self.assertEqual(result.downstream.target_snapshot, self.target_witness)
        self.assertEqual(result.downstream.target_snapshot, result.projection.target_snapshot)
        self.assertIs(result.downstream.target_snapshot,
                      result.downstream.target_projection.target_snapshot)
        self.assertEqual(result.downstream.target_snapshot.atom_ids, self.target_ids)
        self.assertEqual(result.downstream.clash_inputs.target_row_ids, self.target_ids)
        self.assertEqual(result.downstream.clash_inputs.target_radii, self.target_radii)
        self.assertEqual(result.downstream.clash_inputs.candidate_radii, self.candidate_radii)
        generation.assert_called_once()
        self.assertEqual(result.downstream.target_projection.original_row_indices, (1, 3))
        self.assertEqual(generation.call_args.kwargs['target'], result.projection.interface)
        self.assertIs(generation.call_args.kwargs['target'],
                      result.downstream.target_projection.interface)
        self.assertIs(generation.call_args.kwargs['state'], result.proposal.state)
        self.assertEqual(self.generation_args, {'sink': self.sink, 'model': self.model_marker})

    def test_real_callback_prepare_and_downstream_errors_keep_stage_cause_and_effects(self):
        sampling_error = RuntimeError('sample callback failed')
        sampling_effects = []

        def fail_sampling(state, protein, region):
            sampling_effects.append((state, protein, region))
            raise sampling_error

        callbacks = _callbacks([])
        object.__setattr__(callbacks, 'candidates', fail_sampling)
        with patch(BRIDGE + 'run_assembly_chiral_with_clash') as downstream:
            with self.assertRaises(SampledAssemblyError) as caught:
                run_sampled_assembly_chiral_with_clash(**self.options(callbacks=callbacks))
        self.assert_wrapped(caught.exception, 'proposal', sampling_error)
        self.assertIsNone(caught.exception.proposal)
        self.assertIs(sampling_effects[0][0], self.initial)
        self.assertIs(sampling_effects[0][1], caught.exception.projection.interface)
        self.assertIsNone(sampling_effects[0][2])
        self.assertEqual(self.rng.count, 0)
        self.prepare.assert_not_called()
        downstream.assert_not_called()

        prepare_error = RuntimeError('preparation failed')
        prepare_effects = []

        def fail_prepare(state, interface):
            prepare_effects.append((state, interface))
            raise prepare_error

        rng = FixedRandom((0.75, 0.25, 0.5))
        with patch(BRIDGE + 'run_assembly_chiral_with_clash') as downstream:
            with self.assertRaises(SampledAssemblyError) as caught:
                run_sampled_assembly_chiral_with_clash(**self.options(
                    rng=rng, prepare=fail_prepare))
        error = caught.exception
        self.assert_wrapped(error, 'prepare', prepare_error)
        self.assert_real_stop(error.proposal)
        self.assertIs(prepare_effects[0][0], error.proposal.state)
        self.assertIs(prepare_effects[0][1], error.projection.interface)
        self.assertEqual(rng.count, 3)
        downstream.assert_not_called()

        # The mock writes to the actual caller-owned sink and raises a nested
        # exception. This models a downstream side effect; it does not run a model.
        root_cause = OSError('synthetic sink failure')
        downstream_error = RuntimeError('synthetic downstream failure')

        def fail_downstream(**kwargs):
            self.assertIs(kwargs['generation_args']['sink'], self.sink)
            self.sink._record(0.5, ((0, 1, 2, 3),), (1,), (True,))
            raise downstream_error from root_cause

        rng = FixedRandom((0.75, 0.25, 0.5))
        self.assertEqual(self.sink.records, ())
        with patch(BRIDGE + 'run_assembly_chiral_with_clash', side_effect=fail_downstream):
            with self.assertRaises(SampledAssemblyError) as caught:
                run_sampled_assembly_chiral_with_clash(**self.options(rng=rng))
        error = caught.exception
        self.assert_wrapped(error, 'downstream', downstream_error)
        self.assertIs(downstream_error.__cause__, root_cause)
        self.assert_real_stop(error.proposal)
        self.assertEqual(rng.count, 3)  # draws are not rolled back
        self.assertEqual(self.sink.records, ((0.5, ((0, 1, 2, 3),), (1,), (True,)),))
        self.assertEqual(self.generation_args, {'sink': self.sink, 'model': self.model_marker})

    def test_projection_failure_happens_before_any_proposal_or_preparation(self):
        with patch(BRIDGE + 'propose_assembly') as proposal, \
             patch(BRIDGE + 'run_assembly_chiral_with_clash') as downstream:
            with self.assertRaises(SampledAssemblyError) as caught:
                run_sampled_assembly_chiral_with_clash(**self.options(target=object()))
        self.assert_wrapped(caught.exception, 'projection')
        self.assertIsNone(caught.exception.proposal)
        self.assertIsNone(caught.exception.projection)
        proposal.assert_not_called()  # mocked only to detect an unexpected call
        self.prepare.assert_not_called()
        downstream.assert_not_called()

    def test_fake_proposal_results_are_defensive_checks_not_sampled_stop(self):
        # These records are fabricated, and deliberately do not claim a genuine
        # STOP. They check that a forged success/unknown status cannot pass on.
        cases = (
            AssemblyProposalResult(AssemblyProposalStatus.SUCCESS, self.initial, (), (), None),
            AssemblyProposalResult('unrecognized', self.initial, (), (), None),
        )
        for fake in cases:
            with self.subTest(fake_status=fake.status):
                prepare = Mock(return_value=self.prepared)
                with patch(BRIDGE + 'propose_assembly', return_value=fake), \
                     patch(BRIDGE + 'run_assembly_chiral_with_clash') as downstream:
                    with self.assertRaises(SampledAssemblyError) as caught:
                        run_sampled_assembly_chiral_with_clash(**self.options(prepare=prepare))
                self.assert_wrapped(caught.exception, 'proposal_validation')
                self.assertIs(caught.exception.proposal, fake)
                prepare.assert_not_called()
                downstream.assert_not_called()

    def test_prepare_mutations_are_detected_without_claiming_rollback(self):
        # Bypass frozen records deliberately. This can detect a lasting mutation,
        # not a mutation that is hidden, undone, or made concurrently.
        for field in ('state', 'interface', 'interface_equal_but_wrong_type'):
            with self.subTest(field=field):
                initial = _initial()
                target = _target()
                rng = FixedRandom((0.75, 0.25, 0.5))
                seen = []

                def mutate(state, interface):
                    seen.append((state, interface))
                    if field == 'state':
                        object.__setattr__(state, 'n_to_c_unit_ids', ('c', 'b', 'a'))
                    elif field == 'interface':
                        object.__setattr__(interface, 'atom_ids', ('a01', 'm19'))
                    else:
                        # False == 0, but the declared boolean type changed.
                        object.__setattr__(interface, 'aromatic', (0, True))
                    return self.prepared

                with patch(BRIDGE + 'run_assembly_chiral_with_clash') as downstream:
                    with self.assertRaises(SampledAssemblyError) as caught:
                        run_sampled_assembly_chiral_with_clash(**self.options(
                            initial=initial, target=target, rng=rng, prepare=mutate))
                error = caught.exception
                self.assert_wrapped(error, 'snapshot_after_prepare')
                self.assertIs(error.proposal.state, seen[0][0])
                self.assertIs(error.projection.interface, seen[0][1])
                self.assertEqual(error.state_snapshot.n_to_c_unit_ids, ('a', 'b', 'c'))
                self.assertEqual(error.projection_snapshot.target_snapshot, self.target_witness)
                self.assertEqual(error.projection_snapshot.interface.atom_ids, ('m19', 'a01'))
                self.assertIs(error.projection_snapshot.interface.aromatic[0], False)
                if field == 'state':
                    self.assertEqual(error.proposal.state.n_to_c_unit_ids, ('c', 'b', 'a'))
                elif field == 'interface':
                    self.assertEqual(error.projection.interface.atom_ids, ('a01', 'm19'))
                else:
                    self.assertIs(type(error.projection.interface.aromatic[0]), int)
                self.assertEqual(rng.count, 3)
                downstream.assert_not_called()
                self.assertEqual(target, self.target_witness)

    def test_prepare_cannot_silently_change_a_sampled_intermediate_state(self):
        # The intermediate state is reached through sampler callback history;
        # it differs from the final state and is deliberately mutated by a
        # trusted-caller violation. This is a consistency probe, not security.
        events = []
        callbacks = _callbacks(events)
        intermediate = []

        def mutate_intermediate(state, interface):
            middle = next(event[1] for event in events
                          if event[0] == 'candidates' and len(event[1].roles) == 2)
            self.assertIsNot(middle, state)
            self.assertEqual(middle.n_to_c_unit_ids, ('a', 'b', 'c'))
            intermediate.append(middle)
            object.__setattr__(middle, 'n_to_c_unit_ids', ('c', 'b', 'a'))
            return self.prepared

        with patch(BRIDGE + 'run_assembly_chiral_with_clash') as downstream:
            with self.assertRaises(SampledAssemblyError) as caught:
                run_sampled_assembly_chiral_with_clash(**self.options(
                    callbacks=callbacks, prepare=mutate_intermediate))
        error = caught.exception
        self.assert_wrapped(error, 'snapshot_after_prepare')
        self.assertIs(error.proposal.steps[1].state, intermediate[0])
        self.assertEqual(error.proposal.steps[1].state.n_to_c_unit_ids, ('c', 'b', 'a'))
        self.assertEqual(error.proposal.state.n_to_c_unit_ids, ('a', 'b', 'c'))
        self.assertIsNot(error.proposal_snapshot, error.proposal)
        self.assertIsNot(error.proposal_snapshot.steps[1].state, intermediate[0])
        self.assertEqual(error.proposal_snapshot.steps[1].state.n_to_c_unit_ids,
                         ('a', 'b', 'c'))
        self.assertEqual(error.state_snapshot.n_to_c_unit_ids, ('a', 'b', 'c'))
        self.assertEqual(self.rng.count, 3)
        downstream.assert_not_called()

    def test_downstream_return_mutations_keep_result_and_independent_witnesses(self):
        # This downstream is a mock, not real admission, a model or a clash
        # computation. A returned object must not conceal persistent mutation.
        for field in ('nested_state_unit', 'full_target'):
            with self.subTest(field=field):
                marker = object()
                rng = FixedRandom((0.75, 0.25, 0.5))
                prepare = Mock(return_value=self.prepared)

                def mutate_and_return(**kwargs):
                    if field == 'nested_state_unit':
                        unit = kwargs['generation_args']['state'].graph.units[2]
                        object.__setattr__(unit, 'template', 'changed-template')
                    else:
                        full = kwargs['target']
                        object.__setattr__(full, 'atom_ids', ('changed',) + full.atom_ids[1:])
                    return marker

                with patch(BRIDGE + 'run_assembly_chiral_with_clash',
                           side_effect=mutate_and_return) as downstream:
                    with self.assertRaises(SampledAssemblyError) as caught:
                        run_sampled_assembly_chiral_with_clash(**self.options(
                            rng=rng, prepare=prepare))
                error = caught.exception
                self.assert_wrapped(error, 'downstream_postcheck')
                self.assertIs(error.downstream, marker)
                self.assertIs(error.prepared, self.prepared)
                self.assertIs(error.proposal.status, AssemblyProposalStatus.SUCCESS)
                self.assertIsNot(error.state_snapshot, error.proposal.state)
                self.assertEqual(error.state_snapshot.graph.units[2].template,
                                 'fictional-template')
                self.assertEqual(error.proposal_snapshot.state.graph.units[2].template,
                                 'fictional-template')
                self.assertEqual(error.projection_snapshot.target_snapshot, self.target_witness)
                if field == 'nested_state_unit':
                    self.assertEqual(error.proposal.state.graph.units[2].template,
                                     'changed-template')
                else:
                    self.assertEqual(error.projection.target_snapshot.atom_ids[0], 'changed')
                prepare.assert_called_once()
                downstream.assert_called_once()
                self.assertEqual(rng.count, 3)

    def test_keyboard_interrupt_propagates_unchanged_without_retry_or_rollback(self):
        # The mock simulates a downstream side effect, not a real model forward.
        interrupt = KeyboardInterrupt('caller interruption')

        def interrupted(**kwargs):
            self.assertIs(kwargs['generation_args']['sink'], self.sink)
            self.sink._record(0.5, ((0, 1, 2, 3),), (1,), (True,))
            raise interrupt

        with patch(BRIDGE + 'run_assembly_chiral_with_clash', side_effect=interrupted) as downstream:
            with self.assertRaises(KeyboardInterrupt) as caught:
                run_sampled_assembly_chiral_with_clash(**self.options())
        self.assertIs(caught.exception, interrupt)
        self.prepare.assert_called_once()
        downstream.assert_called_once()
        self.assertEqual(self.rng.count, 3)
        self.assertEqual(self.sink.records, ((0.5, ((0, 1, 2, 3),), (1,), (True,)),))

    def test_sampler_mutations_of_interface_and_full_snapshot_are_detected(self):
        # A spy delegates to the real projector; it only exposes the projection
        # to an adversarial callback so the full-snapshot check can be probed.
        for field in ('interface', 'full_target'):
            with self.subTest(field=field):
                captured = {}
                events = []
                callbacks = _callbacks(events, mode='no_legal')

                def observe_projection(target):
                    projection = project_target_interface(target)
                    captured['projection'] = projection
                    return projection

                def mutate(state, protein, region):
                    if field == 'interface':
                        object.__setattr__(protein, 'atom_ids', ('a01', 'm19'))
                    else:
                        full = captured['projection'].target_snapshot
                        object.__setattr__(full, 'atom_ids', ('changed',) + full.atom_ids[1:])
                    return (STOP,)

                object.__setattr__(callbacks, 'candidates', mutate)
                with patch(BRIDGE + 'project_target_interface', side_effect=observe_projection), \
                     patch(BRIDGE + 'run_assembly_chiral_with_clash') as downstream:
                    with self.assertRaises(SampledAssemblyError) as caught:
                        run_sampled_assembly_chiral_with_clash(**self.options(
                            callbacks=callbacks, rng=FixedRandom(())))
                error = caught.exception
                self.assert_wrapped(error, 'snapshot_after_proposal')
                self.assertIs(error.projection, captured['projection'])
                self.assertEqual(error.projection_snapshot.target_snapshot, self.target_witness)
                self.assertEqual(error.projection_snapshot.interface.atom_ids, ('m19', 'a01'))
                self.prepare.assert_not_called()
                downstream.assert_not_called()
                self.assertEqual(self.target, self.target_witness)

    def test_adapters_reject_changed_or_equal_but_wrong_typed_inputs(self):
        class StringSubclass(str):
            pass

        # The mock downstream invokes adapters only; it does not claim to run
        # the real terminal policy. Each mismatch must skip the original semantic
        # callback and propagate through the downstream error stage.
        for case in ('graph', 'roles', 'order', 'graph_bool_as_int',
                     'roles_string_subclass', 'order_string_subclass'):
            with self.subTest(case=case):
                events = []
                callbacks = _callbacks(events)
                count_before = []

                def mock_downstream(**kwargs):
                    args = kwargs['generation_args']
                    state = args['state']
                    graph, roles, order = state.graph, state.roles, state.n_to_c_unit_ids
                    if case == 'graph':
                        graph = object()
                    elif case == 'roles':
                        roles = tuple(reversed(roles))
                    elif case == 'order':
                        order = tuple(reversed(order))
                    elif case == 'graph_bool_as_int':
                        graph = copy.deepcopy(graph)
                        object.__setattr__(graph.units[0], 'is_residue', 1)
                        self.assertEqual(graph, state.graph)  # equality misses the type change
                    elif case == 'roles_string_subclass':
                        roles = copy.deepcopy(roles)
                        object.__setattr__(roles[0], 'role', StringSubclass(roles[0].role))
                        self.assertEqual(roles, state.roles)
                    else:
                        order = (StringSubclass(order[0]), *order[1:])
                        self.assertEqual(order, state.n_to_c_unit_ids)
                    count_before.append(len(events))
                    if case.startswith('order'):
                        return args['backbone_direction'](graph, order, roles)
                    return args['graph_semantics'](graph, roles)

                with patch(BRIDGE + 'run_assembly_chiral_with_clash', side_effect=mock_downstream):
                    with self.assertRaises(SampledAssemblyError) as caught:
                        run_sampled_assembly_chiral_with_clash(**self.options(
                            callbacks=callbacks, rng=FixedRandom((0.75, 0.25, 0.5))))
                self.assert_wrapped(caught.exception, 'downstream')
                self.assertIsInstance(caught.exception.__cause__, ValueError)
                self.assertEqual(len(events), count_before[0])
                self.assert_real_stop(caught.exception.proposal)


if __name__ == '__main__':
    unittest.main()
