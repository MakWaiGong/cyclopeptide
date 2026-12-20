"""Synthetic condition-boundary contracts; no source or chemistry is authenticated.

The target rows, identities, topology, interface and coordinates are fictional
caller declarations of unknown provenance. The positive pipeline case replaces
admission and model forward; wrappers observe but still call the real generator
and adapter. This is not evidence of a trained model, real peptide, sampled STOP,
binding, a complete target, or leakage-free data provenance.
"""

import copy
import sys
import unittest
from pathlib import Path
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
    import cyclopeptide.flow.assembly_chiral_clash as clash_bridge
    import cyclopeptide.flow.assembly_chiral_pipeline as pipeline
    from cyclopeptide.flow.assembly_chiral_clash import CandidateRowBinding
    from cyclopeptide.flow.assembly_chiral_pipeline import AssemblyChiralPipelineResult
    from cyclopeptide.flow.core import FlowCondition
    from cyclopeptide.flow.stereo_condition import StereoCenterDeclaration, StereoCondition
    from cyclopeptide.flow.target_interface import project_target_interface
    from cyclopeptide.flow.torch_chiral_adapter import (
        ChiralDiagnosticSink, DIRECTION_SEMANTICS, TorchChiralVelocityAdapter,
    )
    from cyclopeptide.flow.torch_chiral_velocity import TorchChiralAtomVelocity
    from cyclopeptide.flow.typed_target import TargetBond, TypedTarget
    from cyclopeptide.proposal.backbone_assembly import (
        AppendResidue, CloseMacrocycle, apply_assembly_action, start_assembly,
    )
    from cyclopeptide.scoring.full_target_clash import RowRadius


@unittest.skipIf(torch is None, 'PyTorch is not installed')
class ChiralInterfaceConditionContractTests(unittest.TestCase):
    def setUp(self):
        cpu = torch.device('cpu')
        cpu.__enter__()
        self.addCleanup(cpu.__exit__, None, None, None)

        unit = lambda name: Unit(name, 'fictional', 'unverified', ('in', 'out', 'link'), True)
        endpoint = lambda name, port: Endpoint(name, port)
        state = start_assembly(unit('a'))
        for left, right in (('a', 'b'), ('b', 'c')):
            state = apply_assembly_action(state, AppendResidue(
                unit(right), endpoint(left, 'out'), endpoint(right, 'in'), 'backbone'))
        self.state = apply_assembly_action(state, CloseMacrocycle(
            endpoint('c', 'link'), endpoint('a', 'link'), 'closure', 'head_to_tail'))

        self.graph = AtomGraph(
            tuple(Atom(i, 'u', str(i), 'C', 0, '', '', 'fictional') for i in range(4)),
            tuple(Bond(0, i, 1, 'test', 'test') for i in (1, 2, 3)),
        )
        self.points = ((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
        center = StereoCenterDeclaration(0, (1, 2, 3), 1, DIRECTION_SEMANTICS,
                                         'caller', 'verified', 'caller assertion')
        self.stereo = StereoCondition(4, 'fictional', 'caller order', (center,))
        self.target = self.make_target()
        self.vocab = dict(atoms={'C': 0}, bonds={'single': 0},
                          target_elements={'N': 0, 'O': 1, 'S': 2},
                          target_residues={'T1': 0, 'T3': 1, 'T5': 2})
        self.categories = {1: 'single'}
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(12)
            self.model = TorchChiralAtomVelocity(
                num_atom_types=1, num_bond_types=1, num_target_elements=3,
                num_target_residues=3, hidden=8, length_eps=1e-8,
                area_eps=1e-8, volume_eps=1e-8, coordinate_unit='angstrom',
            ).double()
        self.model.bind_vocabularies(**self.vocab)
        self.model.bind_bond_categories(self.categories)
        self.admission = AdmissionResult(True, 'synthetic topology', self.graph,
                                         'synthetic chemistry', 'admitted')

    @staticmethod
    def make_target():
        # Distinct rows and IDs avoid confusing excluded rows with selected
        # ones. The selected positions are noncontiguous: original 1, 3, 5.
        return TypedTarget(
            coordinates=((0, 0, 0), (11, 12, 13), (2, 2, 2),
                         (31, 32, 33), (4, 4, 4), (51, 52, 53)),
            coordinate_unit='angstrom', coordinate_frame='frame',
            elements=('C', 'N', 'P', 'O', 'F', 'S'),
            residue_types=('T0', 'T1', 'T2', 'T3', 'T4', 'T5'),
            interface_mask=(False, True, False, True, False, True),
            interface_source='user-declared',
            atom_ids=('out-0', 'in-1', 'out-2', 'in-3', 'out-4', 'in-5'),
            residue_ids=('r0', 'r1', 'r2', 'r3', 'r4', 'r5'),
            main_side_chain=('out0', None, 'out2', 'side', 'out4', 'main'),
            formal_charges=(99, None, 42, 0, -99, -2),
            aromatic=(False, None, True, False, True, True),
            hydrogen_bond_donor=(True, False, True, None, False, True),
            hydrogen_bond_acceptor=(None, True, False, False, True, None),
            bonds=(TargetBond(5, 1, None), TargetBond(0, 1, 1),
                   TargetBond(3, 5, 0), TargetBond(4, 0, 1.5),
                   TargetBond(1, 3, 2), TargetBond(2, 5, -3)),
        )

    def pipeline_options(self):
        return dict(
            state=self.state, start=BoundCoordinates(self.graph, self.points),
            start_atom_records=tuple(AtomCoordinate(atom, point)
                                     for atom, point in zip(self.graph.atoms, self.points)),
            reviewed_graph=copy.deepcopy(self.graph), target=self.target,
            stereo=self.stereo, required_center_indices=(0,),
            coordinate_unit='angstrom', coordinate_frame='frame',
            reviewed_coordinate_unit='angstrom', reviewed_coordinate_frame='frame',
            model=self.model, **self.vocab, bond_categories=self.categories,
            length_threshold=.1, area_threshold=.1, relative_volume_threshold=.1,
            edge_semantics=lambda *args: True, graph_semantics=lambda *args: True,
            backbone_direction=lambda *args: True, templates={}, connection_orders={},
            compatibility=lambda *args: True, steps=1, method='euler',
            sink=ChiralDiagnosticSink(),
        )

    def clash_options(self):
        bindings = tuple(CandidateRowBinding(atom, f'c{i}')
                         for i, atom in enumerate(self.graph.atoms))
        return dict(
            target=self.target, generation_args={'synthetic_argument': 'unchanged'},
            candidate_bindings=bindings, target_row_ids=self.target.atom_ids,
            target_radii=tuple(RowRadius(row_id, radius) for row_id, radius in zip(
                self.target.atom_ids, (.5, 1., 1.5, 2., 2.5, 3.))),
            candidate_radii=tuple(RowRadius(f'c{i}', .5) for i in range(4)),
            tolerance=0, comparison='lt', cross_binding='noncovalent_declared',
        )

    def assert_projected_target(self, target):
        # Independent explicit expectations, not a comparison only to another
        # invocation of the projection implementation.
        self.assertIs(type(target), TypedTarget)
        expected_fields = {
            'coordinates': ((11., 12., 13.), (31., 32., 33.), (51., 52., 53.)),
            'elements': ('N', 'O', 'S'),
            'residue_types': ('T1', 'T3', 'T5'),
            'interface_mask': (True, True, True),
            'atom_ids': ('in-1', 'in-3', 'in-5'),
            'residue_ids': ('r1', 'r3', 'r5'),
            'main_side_chain': (None, 'side', 'main'),
            'formal_charges': (None, 0, -2),
            'aromatic': (None, False, True),
            'hydrogen_bond_donor': (False, None, True),
            'hydrogen_bond_acceptor': (True, False, None),
        }
        for name, expected in expected_fields.items():
            with self.subTest(field=name):
                self.assertEqual(getattr(target, name), expected)
                self.assertEqual(len(getattr(target, name)), 3)
        self.assertTrue(all(value is True for value in target.interface_mask))
        self.assertIsNone(target.main_side_chain[0])
        self.assertIsNone(target.formal_charges[0])
        self.assertIs(type(target.formal_charges[1]), int)
        self.assertIs(type(target.formal_charges[2]), int)
        self.assertIsNone(target.aromatic[0])
        self.assertIs(target.aromatic[1], False)
        self.assertIs(target.aromatic[2], True)
        self.assertIs(target.hydrogen_bond_donor[0], False)
        self.assertIsNone(target.hydrogen_bond_donor[1])
        self.assertIs(target.hydrogen_bond_donor[2], True)
        self.assertIs(target.hydrogen_bond_acceptor[0], True)
        self.assertIs(target.hydrogen_bond_acceptor[1], False)
        self.assertIsNone(target.hydrogen_bond_acceptor[2])
        self.assertEqual((target.coordinate_unit, target.coordinate_frame,
                          target.interface_source), ('angstrom', 'frame', 'user-declared'))
        # Induced edges retain order and direction; cross-boundary edges disappear.
        self.assertEqual(target.bonds, (TargetBond(2, 0, None),
                                        TargetBond(1, 2, 0), TargetBond(0, 1, 2)))
        self.assertIsNone(target.bonds[0].order)
        self.assertIs(type(target.bonds[1].order), float)

    def test_direct_pipeline_projects_before_generation_and_actual_velocity_condition(self):
        # The caller supplies the FULL target directly, not a preprojected target.
        # Only admission and forward are substitutes; these wrappers call the real
        # fixed-graph generator, integrator, and adapter for this invocation.
        condition_data_targets = []
        evaluated_conditions = []
        forward_rows = []
        real_generate = pipeline.generate_fixed_graph
        real_call = TorchChiralVelocityAdapter.__call__

        def record_generate(**kwargs):
            condition_data_targets.append(kwargs['condition_data']['target'])
            return real_generate(**kwargs)

        def record_call(adapter, coordinates, time, condition):
            evaluated_conditions.append(condition)
            return real_call(adapter, coordinates, time, condition)

        def forward(*args):
            forward_rows.append(tuple(arg.detach().cpu().tolist() for arg in args[4:8]))
            return torch.zeros_like(args[0]), torch.tensor(
                [True], dtype=torch.bool, device=args[0].device)

        options = self.pipeline_options()
        self.assertIs(options['target'], self.target)
        with patch.object(pipeline, 'admit_unit_graph', return_value=self.admission), \
             patch.object(pipeline, 'generate_fixed_graph', side_effect=record_generate), \
             patch.object(TorchChiralVelocityAdapter, '__call__', new=record_call), \
             patch.object(self.model, 'forward', side_effect=forward):
            result = pipeline.run_assembly_chiral_pipeline(**options)

        self.assertEqual(result.status, 'integration_completed')
        self.assertEqual(result.endpoint.coordinates, self.points)
        self.assertEqual(len(condition_data_targets), 1)
        self.assertEqual(len(evaluated_conditions), 1)
        self.assertIs(type(evaluated_conditions[0]), FlowCondition)
        generation_target = condition_data_targets[0]
        velocity_target = evaluated_conditions[0].data['target']
        self.assertIsNot(generation_target, self.target)
        self.assertIsNot(velocity_target, self.target)
        self.assert_projected_target(generation_target)
        self.assert_projected_target(velocity_target)
        self.assertEqual(generation_target, velocity_target)
        self.assertEqual(forward_rows, [(
            [[11., 12., 13.], [31., 32., 33.], [51., 52., 53.]],
            [0, 1, 2], [0, 1, 2], [True, True, True],
        )])
        self.assertEqual(len(result.model_evaluations), 1)
        self.assertEqual(result.model_evaluations, options['sink'].records)
        # The validity mask was supplied by the forward substitute, not measured
        # by the real model's forward computation.
        self.assertEqual(result.model_evaluations[0][3], (True,))

    def test_clash_uses_one_projection_for_full_snapshot_and_generation_interface(self):
        projections = []
        real_project = project_target_interface

        def record_project(target):
            projection = real_project(target)
            projections.append(projection)
            return projection

        rejected = AssemblyChiralPipelineResult(
            'terminal_rejected', 'synthetic rejection', None, None, None, None, ())
        options = self.clash_options()
        full_witness = copy.deepcopy(self.target)
        with patch.object(clash_bridge, 'project_target_interface', side_effect=record_project) as project, \
             patch.object(clash_bridge, 'run_assembly_chiral_pipeline', return_value=rejected) as generate, \
             patch.object(clash_bridge, 'diagnose_full_target_clashes') as diagnose:
            result = clash_bridge.run_assembly_chiral_with_clash(**options)

        project.assert_called_once_with(self.target)
        self.assertEqual(len(projections), 1)
        self.assertIs(result.target_projection, projections[0])
        self.assertIs(result.target_snapshot, projections[0].target_snapshot)
        self.assertIsNot(result.target_snapshot, self.target)
        self.assertIsNot(self.target, full_witness)
        self.assertEqual(self.target, full_witness)
        self.assertIsNot(result.target_snapshot, full_witness)
        self.assertEqual(result.target_snapshot, full_witness)
        self.assertEqual(result.target_projection.original_row_indices, (1, 3, 5))
        self.assert_projected_target(result.target_projection.interface)
        generate.assert_called_once()
        self.assertIs(generate.call_args.kwargs['target'], result.target_projection.interface)
        self.assertEqual(generate.call_args.kwargs['synthetic_argument'], 'unchanged')
        self.assertIs(result.generation, rejected)
        self.assertEqual(result.clash_status, 'not_evaluated')
        self.assertIsNone(result.clash)
        diagnose.assert_not_called()
        self.assertEqual(result.clash_inputs.target_row_ids, self.target.atom_ids)
        self.assertEqual(result.clash_inputs.target_radii, options['target_radii'])
        self.assertEqual(len(result.target_snapshot.coordinates), 6)
        self.assertEqual(result.target_snapshot.bonds, self.target.bonds)

    def test_pipeline_rejections_do_not_validate_or_project_target(self):
        # Invalid target must be irrelevant to either early return. When reached,
        # admission is real; incompatibility rejects before templates or RDKit.
        for phase in ('terminal', 'admission'):
            with self.subTest(phase=phase):
                options = self.pipeline_options()
                options['target'] = object()
                if phase == 'terminal':
                    options['edge_semantics'] = lambda *args: False
                else:
                    options['compatibility'] = lambda *args: False
                with patch.object(pipeline, 'project_target_interface',
                                  wraps=project_target_interface) as project, \
                     patch.object(pipeline, 'generate_fixed_graph') as generate:
                    result = pipeline.run_assembly_chiral_pipeline(**options)
                project.assert_not_called()
                generate.assert_not_called()
                self.assertEqual(result.status, phase + '_rejected')
                if phase == 'admission':
                    self.assertEqual(result.admission.reason, 'edge_incompatible')
                self.assertEqual(options['sink'].records, ())

    def test_pipeline_validates_excluded_full_row_after_adapter_before_generation(self):
        # Forge just the excluded row after valid construction: projection must
        # snapshot/validate the entire input instead of silently dropping it.
        object.__setattr__(self.target, 'elements', ('',) + self.target.elements[1:])
        real_init = TorchChiralVelocityAdapter.__init__
        initialized = []

        def record_init(adapter, *args, **kwargs):
            real_init(adapter, *args, **kwargs)
            initialized.append(True)

        options = self.pipeline_options()
        with patch.object(pipeline, 'admit_unit_graph', return_value=self.admission), \
             patch.object(TorchChiralVelocityAdapter, '__init__', new=record_init), \
             patch.object(pipeline, 'project_target_interface', wraps=project_target_interface) as project, \
             patch.object(pipeline, 'generate_fixed_graph') as generate:
            with self.assertRaisesRegex(ValueError, 'elements must be a nonblank string'):
                pipeline.run_assembly_chiral_pipeline(**options)
        self.assertEqual(initialized, [True])
        project.assert_called_once_with(self.target)
        generate.assert_not_called()
        self.assertEqual(options['sink'].records, ())

    def test_snapshot_copy_failure_propagates_unchanged_at_both_entries(self):
        class CopyFailure(RuntimeError):
            pass

        for entry in ('pipeline', 'clash'):
            with self.subTest(entry=entry):
                failure = CopyFailure('synthetic copy failure')

                class FailsOnCopy:
                    def __deepcopy__(self, memo):
                        raise failure

                self.target = self.make_target()
                object.__setattr__(self.target, 'coordinate_frame', FailsOnCopy())
                if entry == 'pipeline':
                    options = self.pipeline_options()
                    with patch.object(pipeline, 'admit_unit_graph', return_value=self.admission), \
                         patch.object(pipeline, 'project_target_interface', wraps=project_target_interface) as project, \
                         patch.object(pipeline, 'generate_fixed_graph') as generate:
                        with self.assertRaises(CopyFailure) as caught:
                            pipeline.run_assembly_chiral_pipeline(**options)
                    self.assertEqual(options['sink'].records, ())
                else:
                    options = self.clash_options()
                    with patch.object(clash_bridge, 'project_target_interface', wraps=project_target_interface) as project, \
                         patch.object(clash_bridge, 'run_assembly_chiral_pipeline') as generate:
                        with self.assertRaises(CopyFailure) as caught:
                            clash_bridge.run_assembly_chiral_with_clash(**options)
                self.assertIs(caught.exception, failure)
                project.assert_called_once_with(self.target)
                generate.assert_not_called()

    def test_projection_selection_exception_propagates_unchanged(self):
        class SelectionFailure(RuntimeError):
            pass

        for entry in ('pipeline', 'clash'):
            with self.subTest(entry=entry):
                failure = SelectionFailure('synthetic selection failure')
                owner = pipeline if entry == 'pipeline' else clash_bridge
                options = self.pipeline_options() if entry == 'pipeline' else self.clash_options()
                generation_name = ('generate_fixed_graph' if entry == 'pipeline'
                                   else 'run_assembly_chiral_pipeline')
                invoke = (pipeline.run_assembly_chiral_pipeline if entry == 'pipeline'
                          else clash_bridge.run_assembly_chiral_with_clash)
                with patch.object(pipeline, 'admit_unit_graph', return_value=self.admission), \
                     patch.object(owner, 'project_target_interface', wraps=project_target_interface) as project, \
                     patch('cyclopeptide.flow.target_interface._select_rows', side_effect=failure) as select, \
                     patch.object(owner, generation_name) as generate:
                    with self.assertRaises(SelectionFailure) as caught:
                        invoke(**options)
                self.assertIs(caught.exception, failure)
                project.assert_called_once_with(self.target)
                select.assert_called_once()
                generate.assert_not_called()


if __name__ == '__main__':
    unittest.main()
