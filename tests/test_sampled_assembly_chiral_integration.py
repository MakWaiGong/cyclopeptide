"""Synthetic same-call sampling-to-endpoint integration, not chemical proof.

The units, atoms, target, radii, coordinates and review declarations are all
fictional. Atom admission and the model forward are controlled test doubles;
this does not certify chemistry, a real target, binding, or model performance.
"""

import copy
import sys
import unittest
from math import dist
from pathlib import Path
from random import Random
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from cyclopeptide.chemistry.admission import AdmissionResult
    from cyclopeptide.chemistry.coordinates import AtomCoordinate, BoundCoordinates
    from cyclopeptide.chemistry.expansion import Atom, AtomGraph, Bond
    from cyclopeptide.chemistry.subgraph import Endpoint, Unit
    from cyclopeptide.flow.assembly_chiral_clash import CandidateRowBinding
    from cyclopeptide.flow.sampled_assembly_chiral import (
        PreparedSampledAssembly,
        run_sampled_assembly_chiral_with_clash,
    )
    from cyclopeptide.flow.stereo_condition import StereoCenterDeclaration, StereoCondition
    from cyclopeptide.flow.torch_chiral_adapter import ChiralDiagnosticSink, DIRECTION_SEMANTICS
    from cyclopeptide.flow.torch_chiral_velocity import TorchChiralAtomVelocity
    from cyclopeptide.flow.typed_target import TypedTarget
    from cyclopeptide.proposal.assembly_proposal import (
        STOP, AssemblyProposalCallbacks, AssemblyProposalStatus,
    )
    from cyclopeptide.proposal.backbone_assembly import (
        AppendResidue, CloseMacrocycle, apply_assembly_action, start_assembly,
    )
    from cyclopeptide.scoring.full_target_clash import RowRadius


@unittest.skipIf(torch is None, 'PyTorch is not importable')
class SyntheticSampledAssemblyIntegrationTests(unittest.TestCase):
    def test_sampled_closure_stop_reaches_independent_endpoint_and_all_supplied_rows(self):
        # The initial three-unit prefix and its sampled closure are fictional.
        def unit(name):
            return Unit(name, 'fictional', 'unverified', ('in', 'out', 'link'), True)

        initial = start_assembly(unit('a'))
        for left, right in (('a', 'b'), ('b', 'c')):
            initial = apply_assembly_action(initial, AppendResidue(
                unit(right), Endpoint(left, 'out'), Endpoint(right, 'in'),
                'fictional-backbone'))
        closure = CloseMacrocycle(Endpoint('c', 'link'), Endpoint('a', 'link'),
                                  'fictional-closure', 'head_to_tail')

        target = TypedTarget(
            coordinates=((10., 0., 0.), (.5, 0., 0.), (20., 0., 0.)),
            coordinate_unit='angstrom', coordinate_frame='synthetic-frame',
            elements=('C', 'N', 'N'), residue_types=('B', 'B', 'A'),
            interface_mask=(True, False, True), interface_source='user-declared',
            atom_ids=('visible0', 'masked-out', 'visible2'), residue_ids=None,
            main_side_chain=None, bonds=None, formal_charges=None, aromatic=None,
            hydrogen_bond_donor=None, hydrogen_bond_acceptor=None,
        )
        expected_interface = TypedTarget(
            coordinates=((10., 0., 0.), (20., 0., 0.)), coordinate_unit='angstrom',
            coordinate_frame='synthetic-frame', elements=('C', 'N'), residue_types=('B', 'A'),
            interface_mask=(True, True), interface_source='user-declared',
            atom_ids=('visible0', 'visible2'), residue_ids=None, main_side_chain=None,
            bonds=None, formal_charges=None, aromatic=None,
            hydrogen_bond_donor=None, hydrogen_bond_acceptor=None,
        )

        # This fixed atom graph is a synthetic stand-in, not an authenticated
        # chemical expansion of the sampled assembly. All records are complete.
        graph = AtomGraph(
            tuple(Atom(i, unit_id, f'atom-{i}', 'C', 0, '', 'unverified', 'fictional')
                  for i, unit_id in enumerate(('a', 'a', 'b', 'c'))),
            (Bond(0, 1, 1, 'synthetic', 'template'),
             Bond(0, 2, 1, 'synthetic', 'connection'),
             Bond(2, 3, 1, 'synthetic', 'connection'),
             Bond(3, 0, 1, 'synthetic', 'connection')),
        )
        start_points = ((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
        expected_endpoint = ((.5, 0., 0.), (1.5, 0., 0.),
                             (.5, 1., 0.), (.5, 0., -1.))
        stereo = StereoCondition(4, 'synthetic', 'declared atom row order', (
            StereoCenterDeclaration(0, (1, 2, 3), 1, DIRECTION_SEMANTICS,
                                    'synthetic caller', 'verified', 'caller assertion'),
        ))
        bindings = tuple(CandidateRowBinding(atom, f'candidate-{i}')
                         for i, atom in enumerate(graph.atoms))
        candidate_radii = tuple(RowRadius(f'candidate-{i}', 0.) for i in range(4))
        sink = ChiralDiagnosticSink()

        # Model construction is CPU-scoped and the CPU RNG state is restored,
        # including on failure. Neither a global device nor CUDA RNG is changed.
        with torch.random.fork_rng(devices=[]), torch.device('cpu'):
            torch.default_generator.manual_seed(12)
            model = TorchChiralAtomVelocity(
                num_atom_types=2, num_bond_types=2, num_target_elements=2,
                num_target_residues=2, hidden=8, length_eps=1e-8,
                area_eps=1e-8, volume_eps=1e-8, coordinate_unit='angstrom',
            ).double()
        vocab = dict(atoms={'C': 0}, bonds={'single': 0},
                     target_elements={'C': 0, 'N': 1},
                     target_residues={'A': 0, 'B': 1})
        model.bind_vocabularies(**vocab)
        model.bind_bond_categories({1: 'single'})

        observations = []
        action_inputs = []
        edge_inputs = []

        def observe(name, state, protein, region):
            self.assertEqual(protein, expected_interface)
            self.assertIsNone(region)
            observations.append((name, state, protein))

        def candidates(state, protein, region):
            observe('candidates', state, protein, region)
            return (closure,) if len(state.roles) == 2 else (STOP,)

        def equivalence_key(state, action, protein, region):
            observe('equivalence_key', state, protein, region)
            action_inputs.append(('equivalence_key', state, action))
            return action

        def legal(state, action, protein, region):
            observe('legal', state, protein, region)
            action_inputs.append(('legal', state, action))
            return True

        def logits(state, actions, protein, region):
            observe('logits', state, protein, region)
            action_inputs.append(('logits', state, actions))
            return (0.,) * len(actions)

        def edge_semantics(state, first_unit, first_port, second_unit, second_port,
                           rule, role, protein, region):
            observe('edge', state, protein, region)
            edge_inputs.append((first_unit, first_port, second_unit, second_port, rule, role))
            return True

        def graph_semantics(state, protein, region):
            observe('graph', state, protein, region)
            return True

        def backbone_direction(state, protein, region):
            observe('direction', state, protein, region)
            return True

        callbacks = AssemblyProposalCallbacks(
            candidates=candidates, equivalence_key=equivalence_key, legal=legal,
            logits=logits, edge_semantics=edge_semantics,
            graph_semantics=graph_semantics, backbone_direction=backbone_direction,
        )

        def prepare(state, interface):
            observe('prepare', state, interface, None)
            generation_args = dict(
                start=BoundCoordinates(graph, start_points),
                start_atom_records=tuple(AtomCoordinate(atom, point)
                                         for atom, point in zip(graph.atoms, start_points)),
                reviewed_graph=copy.deepcopy(graph), stereo=stereo,
                required_center_indices=(0,), coordinate_unit='angstrom',
                coordinate_frame='synthetic-frame', reviewed_coordinate_unit='angstrom',
                reviewed_coordinate_frame='synthetic-frame', model=model, **vocab,
                bond_categories={1: 'single'}, length_threshold=.1, area_threshold=.1,
                relative_volume_threshold=.1, templates={}, connection_orders={},
                compatibility=lambda first, first_port, second, second_port, rule: True,
                steps=1, method='euler', sink=sink,
            )
            return PreparedSampledAssembly(generation_args, bindings, candidate_radii)

        forwarded = []

        def synthetic_forward(coordinates, atom_types, bond_index, bond_types,
                              target_coordinates, target_elements, target_residues,
                              interface_mask, t, mode, retained_positions, retained_mask,
                              tetrahedra, target_sign):
            forwarded.append((coordinates.tolist(), atom_types.tolist(),
                              bond_index.tolist(), bond_types.tolist(),
                              target_coordinates.tolist(),
                              target_elements.tolist(), target_residues.tolist(),
                              interface_mask.tolist(), float(t.item()), mode,
                              retained_positions.tolist(), retained_mask.tolist(),
                              tetrahedra.tolist(), target_sign.tolist()))
            # One real Euler step translates all points by +.5 in x and moves
            # the final neighbor by -2 in z, flipping its declared orientation.
            velocity = coordinates.new_tensor(((.5, 0., 0.), (.5, 0., 0.),
                                               (.5, 0., 0.), (.5, 0., -2.)))
            valid = torch.tensor([True], dtype=torch.bool, device=coordinates.device)
            return velocity, valid

        admission = AdmissionResult(True, 'synthetic topology', graph,
                                    'synthetic admission', 'admitted')
        with patch('cyclopeptide.flow.assembly_chiral_pipeline.admit_unit_graph',
                   return_value=admission) as admit, \
             patch.object(model, 'forward', side_effect=synthetic_forward) as forward:
            result = run_sampled_assembly_chiral_with_clash(
                initial=initial, target=target, callbacks=callbacks, rng=Random(7),
                max_steps=2, prepare=prepare,
                target_row_ids=('visible0', 'masked-out', 'visible2'),
                target_radii=(RowRadius('visible0', .125), RowRadius('masked-out', .125),
                              RowRadius('visible2', .125)),
                tolerance=0., comparison='lt', cross_binding='noncovalent_declared',
            )

        self.assertEqual(result.stage, 'downstream_returned')
        proposal = result.proposal
        self.assertIs(proposal.status, AssemblyProposalStatus.SUCCESS)
        self.assertEqual(proposal.actions, (closure, STOP))
        self.assertEqual(len(proposal.steps), 2)
        self.assertIs(proposal.steps[0].state, initial)
        self.assertIs(proposal.steps[1].state, proposal.state)
        self.assertEqual(tuple(step.selected for step in proposal.steps), (closure, STOP))
        self.assertEqual(tuple(step.actions for step in proposal.steps), ((closure,), (STOP,)))
        self.assertEqual(tuple(step.probabilities for step in proposal.steps), ((1.,), (1.,)))
        self.assertIs(proposal.terminal_check.state, proposal.state)
        self.assertEqual(proposal.terminal_check.policy.status, 'accepted')
        self.assertEqual(proposal.state.n_to_c_unit_ids, ('a', 'b', 'c'))
        self.assertEqual(tuple(role.role for role in proposal.state.roles),
                         ('backbone', 'backbone', 'head_to_tail'))
        expected_action_inputs = (
            ('equivalence_key', initial, closure), ('legal', initial, closure),
            ('logits', initial, (closure,)),
            ('equivalence_key', proposal.state, STOP), ('legal', proposal.state, STOP),
            ('logits', proposal.state, (STOP,)),
        )
        self.assertEqual(len(action_inputs), len(expected_action_inputs))
        for actual, expected in zip(action_inputs, expected_action_inputs):
            self.assertEqual((actual[0], actual[2]), (expected[0], expected[2]))
            self.assertIs(actual[1], expected[1])
        unit_a, unit_b, unit_c = proposal.state.graph.units
        expected_edges = (
            (unit_a, 'out', unit_b, 'in', 'fictional-backbone', 'backbone'),
            (unit_b, 'out', unit_c, 'in', 'fictional-backbone', 'backbone'),
            (unit_c, 'link', unit_a, 'link', 'fictional-closure', 'head_to_tail'),
        )
        # STOP filtering, STOP recheck and generation recheck each inspect them.
        self.assertEqual(edge_inputs, list(expected_edges) * 3)

        self.assertEqual(result.projection.original_row_indices, (0, 2))
        self.assertEqual(result.projection.interface, expected_interface)
        self.assertEqual(result.projection.target_snapshot, target)
        self.assertTrue(all(protein is result.projection.interface
                            for _, _, protein in observations))
        names = [name for name, _, _ in observations]
        self.assertTrue({'candidates', 'equivalence_key', 'legal', 'logits',
                         'edge', 'graph', 'direction', 'prepare'} <= set(names))
        self.assertEqual(names.count('prepare'), 1)
        prepare_index = names.index('prepare')
        self.assertEqual(names[prepare_index + 1:], ['edge', 'edge', 'edge', 'graph', 'direction'])
        self.assertIs(observations[prepare_index][1], proposal.state)
        self.assertTrue(all(state is proposal.state for name, state, _ in observations
                            if name in {'edge', 'graph', 'direction'}))

        downstream = result.downstream
        generation = downstream.generation
        self.assertEqual(generation.status, 'integration_completed')
        self.assertIs(generation.terminal.state, proposal.state)
        self.assertIsNot(generation.terminal, proposal.terminal_check)
        self.assertEqual(generation.terminal.policy.status, 'accepted')
        self.assertIs(generation.admission, admission)
        admit.assert_called_once()
        self.assertIs(admit.call_args.args[0], proposal.state.graph)
        forward.assert_called_once()
        self.assertEqual(forwarded, [([list(point) for point in start_points],
                                     [0, 0, 0, 0],
                                     [[0, 0, 2, 3], [1, 2, 3, 0]], [0, 0, 0, 0],
                                     [[10., 0., 0.], [20., 0., 0.]], [0, 1], [1, 0],
                                     [True, True], 0., 'glob',
                                     [[0., 0., 0.], [0., 0., 0.],
                                      [0., 0., 0.], [0., 0., 0.]],
                                     [False, False, False, False],
                                     [[0, 1, 2, 3]], [1])])
        self.assertEqual(generation.endpoint.graph, graph)
        self.assertEqual(generation.endpoint.coordinates, expected_endpoint)
        self.assertEqual(generation.start_diagnostic.status, 'match')
        self.assertEqual(generation.start_diagnostic.centers[0].observed_sign, 1)
        self.assertEqual(generation.start_diagnostic.evaluated_coordinates, start_points)
        self.assertEqual(generation.endpoint_diagnostic.status, 'mismatch')
        self.assertEqual(generation.endpoint_diagnostic.centers[0].observed_sign, -1)
        self.assertEqual(generation.endpoint_diagnostic.evaluated_coordinates, expected_endpoint)
        self.assertEqual(generation.model_evaluations,
                         ((0., ((0, 1, 2, 3),), (1,), (True,)),))
        self.assertEqual(sink.records, generation.model_evaluations)

        # The excluded row has no start-point collision, but does collide with
        # the actual endpoint. The diagnostic uses all three supplied target rows.
        self.assertEqual(downstream.clash_status, 'evaluated')
        self.assertEqual(downstream.target_snapshot, target)
        self.assertEqual(downstream.candidate_bindings, bindings)
        self.assertEqual(downstream.clash.comparison_count, 12)
        self.assertEqual(downstream.clash.target_row_ids, ('visible0', 'masked-out', 'visible2'))
        self.assertEqual(downstream.clash.candidate_row_ids,
                         ('candidate-0', 'candidate-1', 'candidate-2', 'candidate-3'))
        self.assertEqual(downstream.clash.target_coordinates, target.coordinates)
        self.assertEqual(downstream.clash.candidate_coordinates, expected_endpoint)
        self.assertEqual(min(dist(target.coordinates[1], point) for point in start_points), .5)
        self.assertEqual(tuple((pair.target_row, pair.candidate_row, pair.distance, pair.threshold)
                               for pair in downstream.clash.clashes), ((1, 0, 0., .125),))


if __name__ == '__main__':
    unittest.main()
