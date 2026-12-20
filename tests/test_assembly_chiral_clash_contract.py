"""Synthetic bridge contracts, not chemistry, provenance, or complete-target proof.

These tests were not executed for this static contract update. If run, most use
an explicitly fake generation result and run only the endpoint fixture
diagnostic and/or the all-supplied-row clash diagnostic, not admission, the model
or integration. One separately labelled test uses the real pipeline with
synthetic admission and a controlled model forward; it does not establish real
model behavior or chemistry. All coordinates, identities, cross-binding and
radii are caller declarations.
"""
import copy
import unittest
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from cyclopeptide.chemistry.admission import AdmissionResult
    from cyclopeptide.chemistry.coordinates import AtomCoordinate, BoundCoordinates
    from cyclopeptide.chemistry.expansion import Atom, AtomGraph, Bond
    from cyclopeptide.chemistry.subgraph import Endpoint, Unit
    from cyclopeptide.flow.assembly_chiral_clash import (
        AssemblyChiralClashError, AssemblyChiralClashResult, CandidateRowBinding,
        run_assembly_chiral_with_clash,
    )
    from cyclopeptide.flow.assembly_chiral_pipeline import (
        AssemblyChiralPipelineResult, run_assembly_chiral_pipeline,
    )
    from cyclopeptide.flow.stereo_condition import StereoCenterDeclaration, StereoCondition
    from cyclopeptide.flow.torch_chiral_adapter import ChiralDiagnosticSink, DIRECTION_SEMANTICS
    from cyclopeptide.flow.torch_chiral_velocity import TorchChiralAtomVelocity
    from cyclopeptide.flow.typed_target import TypedTarget
    from cyclopeptide.proposal.backbone_assembly import (
        AppendResidue, CloseMacrocycle, apply_assembly_action, start_assembly,
    )
    from cyclopeptide.scoring.full_target_clash import RowRadius, diagnose_full_target_clashes
    from cyclopeptide.scoring.stereo_endpoint import diagnose_stereo_endpoint


BRIDGE = 'cyclopeptide.flow.assembly_chiral_clash.'


@unittest.skipIf(torch is None, 'PyTorch is not installed')
class AssemblyChiralClashContractTests(unittest.TestCase):
    def setUp(self):
        cpu_device = torch.device('cpu')
        cpu_device.__enter__()
        self.addCleanup(cpu_device.__exit__, None, None, None)
        self.graph = AtomGraph(
            tuple(Atom(i, 'u', str(i), 'C', 0, '', '', 'fictional') for i in range(4)),
            tuple(Bond(0, i, 1, 'test', 'test') for i in (1, 2, 3)),
        )
        self.points = ((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
        center = StereoCenterDeclaration(0, (1, 2, 3), 1, DIRECTION_SEMANTICS,
                                         'caller', 'verified', 'caller assertion')
        self.stereo = StereoCondition(4, 'fictional', 'caller row order', (center,))
        self.target = TypedTarget(
            coordinates=((10., 0., 0.), (0., 0., 0.)),
            coordinate_unit='angstrom', coordinate_frame='frame',
            elements=('C', 'N'), residue_types=('A', 'B'),
            interface_mask=(True, False), interface_source='user-declared',
            atom_ids=('t0', 't1'), residue_ids=None, main_side_chain=None,
            bonds=None, formal_charges=None, aromatic=None,
            hydrogen_bond_donor=None, hydrogen_bond_acceptor=None,
        )
        self.bindings = tuple(CandidateRowBinding(atom, f'c{i}')
                              for i, atom in enumerate(self.graph.atoms))
        self.endpoint = BoundCoordinates(self.graph, self.points)
        # A real endpoint diagnostic is used solely to construct a consistent
        # fake pipeline result; no real generation, admission or model ran here.
        diagnostic = diagnose_stereo_endpoint(
            self.endpoint, graph=self.graph, reviewed_graph=copy.deepcopy(self.graph),
            stereo=self.stereo, required_center_indices=(0,),
            length_threshold=.1, area_threshold=.1, relative_volume_threshold=.1,
            coordinate_unit='angstrom', coordinate_frame='frame',
            reviewed_coordinate_unit='angstrom', reviewed_coordinate_frame='frame',
        )
        self.fake_generation = AssemblyChiralPipelineResult(
            'integration_completed', 'fake terminal',
            AdmissionResult(True, 'fake topology', self.graph, 'fake chemistry', 'admitted'),
            'fake start diagnostic', self.endpoint, diagnostic, (),
        )

    def options(self):
        return dict(
            target=self.target,
            generation_args={'coordinate_unit': 'angstrom', 'coordinate_frame': 'frame'},
            candidate_bindings=self.bindings,
            target_row_ids=('t0', 't1'),
            target_radii=(RowRadius('t0', 1), RowRadius('t1', 1)),
            candidate_radii=tuple(RowRadius(f'c{i}', 0) for i in range(4)),
            tolerance=0, comparison='lt', cross_binding='noncovalent_declared',
        )

    def assert_projection_evidence(self, evidence, generation):
        projection = evidence.target_projection
        self.assertIs(evidence.target_snapshot, projection.target_snapshot)
        self.assertEqual(projection.target_snapshot, self.target)
        self.assertEqual(projection.original_row_indices, (0,))
        self.assertEqual(projection.interface.coordinates, (self.target.coordinates[0],))
        self.assertEqual(projection.interface.atom_ids, ('t0',))
        self.assertIs(generation.call_args.kwargs['target'], projection.interface)

    def test_legacy_result_and_error_construction_default_projection_to_none(self):
        inputs = object()
        result = AssemblyChiralClashResult(
            self.fake_generation, self.target, self.bindings, 'unknown',
            'not_evaluated', None, inputs)
        error = AssemblyChiralClashError(
            'status_validation', self.fake_generation, self.target, self.bindings,
            'unknown', inputs)
        self.assertIsNone(result.target_projection)
        self.assertIsNone(error.target_projection)

    def test_fake_generation_all_supplied_rows_and_lt_le_boundary(self):
        # The sole inside clash is on the row excluded by the model mask;
        # three further pairs lie exactly at the declared threshold of 1.
        for comparison, expected in (('lt', ((1, 0),)),
                                     ('le', ((1, 0), (1, 1), (1, 2), (1, 3)))):
            with self.subTest(comparison=comparison):
                options = self.options()
                options['comparison'] = comparison
                with patch(BRIDGE + 'run_assembly_chiral_pipeline', return_value=self.fake_generation):
                    result = run_assembly_chiral_with_clash(**options)
                self.assertIs(result.generation, self.fake_generation)
                self.assertEqual(result.cross_binding, 'noncovalent_declared')
                self.assertEqual(result.clash_status, 'evaluated')
                clash = result.clash
                self.assertEqual(clash.comparison_count, 8)
                self.assertEqual(tuple((p.target_row, p.candidate_row) for p in clash.clashes), expected)
                self.assertEqual(clash.target_coordinates, self.target.coordinates)
                self.assertEqual(clash.candidate_coordinates, self.points)
                self.assertEqual(clash.target_row_ids, ('t0', 't1'))
                self.assertEqual(clash.candidate_row_ids, ('c0', 'c1', 'c2', 'c3'))
                self.assertEqual(clash.target_radii, (1., 1.))
                self.assertEqual(clash.candidate_radii, (0., 0., 0., 0.))
                self.assertEqual(clash.tolerance, 0.)
                self.assertEqual(clash.comparison, comparison)
                self.assertEqual([(p.distance, p.threshold) for p in clash.clashes],
                                 [(0., 1.)] + ([(1., 1.)] * 3 if comparison == 'le' else []))

    def test_fake_generation_unknown_and_covalent_are_skipped_not_zero_clashes(self):
        for declaration in ('unknown', 'covalent'):
            with self.subTest(declaration=declaration):
                options = self.options()
                options['cross_binding'] = declaration
                with patch(BRIDGE + 'run_assembly_chiral_pipeline', return_value=self.fake_generation) as generation, \
                     patch(BRIDGE + 'diagnose_full_target_clashes') as clash:
                    result = run_assembly_chiral_with_clash(**options)
                clash.assert_not_called()
                self.assertIs(result.generation, self.fake_generation)
                self.assertEqual(result.cross_binding, declaration)
                self.assertEqual(result.clash_status, 'not_evaluated')
                self.assertIsNone(result.clash)  # unknown, not zero collisions
                self.assertEqual(result.candidate_bindings, self.bindings)
                self.assertEqual(result.target_snapshot, self.target)
                self.assert_projection_evidence(result, generation)
                self.assertEqual(result.clash_inputs.target_row_ids, ('t0', 't1'))
                self.assertEqual(result.clash_inputs.target_radii,
                                 (RowRadius('t0', 1.), RowRadius('t1', 1.)))
                self.assertEqual(result.clash_inputs.candidate_radii,
                                 tuple(RowRadius(f'c{i}', 0.) for i in range(4)))
                self.assertEqual(result.clash_inputs.tolerance, 0.)
                self.assertEqual(result.clash_inputs.comparison, 'lt')

    def test_preflight_rejects_duplicate_target_and_bad_declarations_without_generation(self):
        bad_cases = [
            ('duplicate target', {'generation_args': {'target': self.target}}),
            ('target IDs reversed', {'target_row_ids': ('t1', 't0')}),
            ('target IDs duplicated', {'target_row_ids': ('t0', 't0')}),
            ('target IDs missing', {'target_row_ids': None}),
            ('target radii missing', {'target_radii': None}),
            ('candidate radii missing', {'candidate_radii': None}),
            ('target radius order', {'target_radii': (RowRadius('t1', 1), RowRadius('t0', 1))}),
            ('candidate radius order', {'candidate_radii': (RowRadius('c1', 0), RowRadius('c0', 0),
                                                          RowRadius('c2', 0), RowRadius('c3', 0))}),
            ('candidate row ID duplicated', {'candidate_bindings': (
                self.bindings[0], CandidateRowBinding(self.graph.atoms[1], 'c0'),
                *self.bindings[2:])}),
            ('candidate atom duplicated', {'candidate_bindings': (
                self.bindings[0], CandidateRowBinding(self.graph.atoms[0], 'c1'),
                *self.bindings[2:])}),
            ('invalid comparison', {'comparison': '<'}),
            ('missing relation', {'cross_binding': None}),
            ('invalid relation', {'cross_binding': 'noncovalent'}),
        ]
        for label, changes in bad_cases:
            options = self.options()
            options.update(changes)
            with self.subTest(label=label), \
                 patch(BRIDGE + 'run_assembly_chiral_pipeline') as generation, \
                 patch(BRIDGE + 'diagnose_full_target_clashes') as clash:
                with self.assertRaises(ValueError):
                    run_assembly_chiral_with_clash(**options)
                generation.assert_not_called()
                clash.assert_not_called()

        options = self.options()
        del options['cross_binding']
        with patch(BRIDGE + 'run_assembly_chiral_pipeline') as generation, \
             patch(BRIDGE + 'diagnose_full_target_clashes') as clash:
            with self.assertRaises(TypeError):
                run_assembly_chiral_with_clash(**options)
            generation.assert_not_called()
            clash.assert_not_called()

    def test_zero_is_preserved_but_missing_negative_nonfinite_or_lossy_numbers_reject(self):
        # Zero is also valid on the target side when every pair threshold
        # remains positive; None is not its synonym.
        valid = self.options()
        valid['target_radii'] = (RowRadius('t0', 0), RowRadius('t1', 0))
        valid['candidate_radii'] = tuple(RowRadius(f'c{i}', 1) for i in range(4))
        with patch(BRIDGE + 'run_assembly_chiral_pipeline', return_value=self.fake_generation):
            result = run_assembly_chiral_with_clash(**valid)
        self.assertEqual(result.clash.target_radii, (0., 0.))
        self.assertEqual(result.clash.candidate_radii, (1., 1., 1., 1.))
        self.assertEqual(result.clash.tolerance, 0.)

        exact = self.options()
        exact['candidate_radii'] = tuple(RowRadius(f'c{i}', Fraction(1, 2)) for i in range(4))
        exact['tolerance'] = Fraction(1, 2)
        with patch(BRIDGE + 'run_assembly_chiral_pipeline', return_value=self.fake_generation):
            result = run_assembly_chiral_with_clash(**exact)
        self.assertEqual(result.clash.candidate_radii, (.5, .5, .5, .5))
        self.assertEqual(result.clash.tolerance, .5)

        for field in ('target_radii', 'candidate_radii', 'tolerance'):
            for bad in (None, -1, float('nan'), float('inf'), float('-inf'),
                        True, 2 ** 53 + 1, Fraction(1, 10)):
                options = self.options()
                if field == 'target_radii':
                    options[field] = (RowRadius('t0', bad), RowRadius('t1', 1))
                elif field == 'candidate_radii':
                    options[field] = (RowRadius('c0', bad),) + options[field][1:]
                else:
                    options[field] = bad
                with self.subTest(field=field, bad=bad), \
                     patch(BRIDGE + 'run_assembly_chiral_pipeline') as generation, \
                     patch(BRIDGE + 'diagnose_full_target_clashes') as clash:
                    with self.assertRaises(ValueError):
                        run_assembly_chiral_with_clash(**options)
                    generation.assert_not_called()
                    clash.assert_not_called()

    def test_binding_requires_correct_atom_at_each_row_and_exact_field_types(self):
        class Text(str):
            pass

        atom = self.graph.atoms[0]
        cases = [
            ('equal bool index', replace(atom, index=False)),
            ('equal bool charge', replace(atom, formal_charge=False)),
        ]
        for field in ('unit', 'name', 'element', 'stereochemistry',
                      'unit_stereochemistry', 'unit_template'):
            cases.append(('equal subclass ' + field, replace(atom, **{field: Text(getattr(atom, field))})))
        for label, changed in cases:
            self.assertEqual(changed, atom)  # dataclass equality alone is insufficient
            options = self.options()
            options['candidate_bindings'] = (CandidateRowBinding(changed, 'c0'),) + self.bindings[1:]
            with self.subTest(label=label), \
                 patch(BRIDGE + 'run_assembly_chiral_pipeline') as generation, \
                 patch(BRIDGE + 'diagnose_full_target_clashes') as clash:
                with self.assertRaises(ValueError):
                    run_assembly_chiral_with_clash(**options)
                generation.assert_not_called()
                clash.assert_not_called()

        mismatches = [
            (field, (replace(atom, **{field: value}), *self.graph.atoms[1:]))
            for field, value in (
                ('index', 4), ('unit', 'other'), ('name', 'other'),
                ('element', 'N'), ('formal_charge', 1), ('stereochemistry', 'other'),
                ('unit_stereochemistry', 'other'), ('unit_template', 'other'))
        ]
        mismatches.append(('swapped rows',
                           (self.graph.atoms[1], self.graph.atoms[0], *self.graph.atoms[2:])))
        for label, atoms in mismatches:
            options = self.options()
            options['candidate_bindings'] = tuple(CandidateRowBinding(a, f'c{i}')
                                                   for i, a in enumerate(atoms))
            with self.subTest(label=label), \
                 patch(BRIDGE + 'run_assembly_chiral_pipeline', return_value=self.fake_generation), \
                 patch(BRIDGE + 'diagnose_full_target_clashes') as clash:
                with self.assertRaises(AssemblyChiralClashError) as caught:
                    run_assembly_chiral_with_clash(**options)
                clash.assert_not_called()
                self.assertEqual(caught.exception.stage, 'endpoint_validation')
                self.assertIs(caught.exception.generation, self.fake_generation)
                self.assertEqual(caught.exception.target_snapshot, self.target)
                self.assertIsInstance(caught.exception.__cause__, ValueError)

    def test_equal_atom_copies_bind_by_value_not_object_identity(self):
        options = self.options()
        options['candidate_bindings'] = tuple(
            CandidateRowBinding(replace(atom), f'c{i}')
            for i, atom in enumerate(self.graph.atoms))
        self.assertIsNot(options['candidate_bindings'][0].atom, self.graph.atoms[0])
        with patch(BRIDGE + 'run_assembly_chiral_pipeline', return_value=self.fake_generation):
            result = run_assembly_chiral_with_clash(**options)
        self.assertEqual(result.clash_status, 'evaluated')
        self.assertEqual(result.clash.candidate_row_ids, ('c0', 'c1', 'c2', 'c3'))

    def test_completed_requires_an_explicit_admitted_result(self):
        admitted = self.fake_generation.admission
        invalid = (
            replace(admitted, admitted=False),
            replace(admitted, admitted=1),
            SimpleNamespace(admitted=True, atoms=self.graph),
        )
        for admission in invalid:
            fake = replace(self.fake_generation, admission=admission)
            with self.subTest(admission=admission), \
                 patch(BRIDGE + 'run_assembly_chiral_pipeline', return_value=fake), \
                 patch(BRIDGE + 'diagnose_full_target_clashes') as clash:
                with self.assertRaises(AssemblyChiralClashError) as caught:
                    run_assembly_chiral_with_clash(**self.options())
                clash.assert_not_called()
                self.assertEqual(caught.exception.stage, 'endpoint_validation')
                self.assertIs(caught.exception.generation, fake)
                self.assertEqual(caught.exception.target_snapshot, self.target)
                self.assertIsInstance(caught.exception.__cause__, ValueError)

    def test_fake_rejection_does_not_run_clash(self):
        for status in ('terminal_rejected', 'admission_rejected'):
            fake = AssemblyChiralPipelineResult(status, 'fake terminal', None, None, None, None, ())
            with self.subTest(status=status), \
                 patch(BRIDGE + 'run_assembly_chiral_pipeline', return_value=fake), \
                 patch(BRIDGE + 'diagnose_full_target_clashes') as clash:
                result = run_assembly_chiral_with_clash(**self.options())
                clash.assert_not_called()
                self.assertIs(result.generation, fake)
                self.assertEqual(result.clash_status, 'not_evaluated')
                self.assertIsNone(result.clash)
                self.assertEqual(result.target_snapshot, self.target)

    def test_endpoint_frame_mismatch_keeps_fake_generation_and_original_cause(self):
        diagnostic = replace(self.fake_generation.endpoint_diagnostic, coordinate_frame='other')
        fake = replace(self.fake_generation, endpoint_diagnostic=diagnostic)
        with patch(BRIDGE + 'run_assembly_chiral_pipeline', return_value=fake) as generation, \
             patch(BRIDGE + 'diagnose_full_target_clashes') as clash:
            with self.assertRaises(AssemblyChiralClashError) as caught:
                run_assembly_chiral_with_clash(**self.options())
        clash.assert_not_called()
        self.assertEqual(caught.exception.stage, 'endpoint_validation')
        self.assertIs(caught.exception.generation, fake)
        self.assertEqual(caught.exception.target_snapshot, self.target)
        self.assert_projection_evidence(caught.exception, generation)
        self.assertIsInstance(caught.exception.__cause__, ValueError)

    def test_completed_endpoint_rows_and_diagnostic_evidence_must_match(self):
        for value in (False, 2 ** 53 + 1, float('nan'), float('inf')):
            rows = ((value, 0., 0.),) + self.points[1:]
            fake = replace(self.fake_generation, endpoint=replace(self.endpoint, coordinates=rows))
            with self.subTest(endpoint_value=value), \
                 patch(BRIDGE + 'run_assembly_chiral_pipeline', return_value=fake), \
                 patch(BRIDGE + 'diagnose_full_target_clashes') as clash:
                with self.assertRaises(AssemblyChiralClashError) as caught:
                    run_assembly_chiral_with_clash(**self.options())
                clash.assert_not_called()
                self.assertEqual(caught.exception.stage, 'endpoint_validation')
                self.assertIs(caught.exception.generation, fake)
                self.assertIsInstance(caught.exception.__cause__, ValueError)

        diagnostic = replace(self.fake_generation.endpoint_diagnostic,
                             evaluated_coordinates=tuple(reversed(self.points)))
        fake = replace(self.fake_generation, endpoint_diagnostic=diagnostic)
        with patch(BRIDGE + 'run_assembly_chiral_pipeline', return_value=fake), \
             patch(BRIDGE + 'diagnose_full_target_clashes') as clash:
            with self.assertRaises(AssemblyChiralClashError) as caught:
                run_assembly_chiral_with_clash(**self.options())
        clash.assert_not_called()
        self.assertEqual(caught.exception.stage, 'endpoint_validation')
        self.assertIs(caught.exception.generation, fake)
        self.assertIsInstance(caught.exception.__cause__, ValueError)

    def test_unknown_generation_status_retains_fake_evidence(self):
        fake = replace(self.fake_generation, status='invented_status')
        with patch(BRIDGE + 'run_assembly_chiral_pipeline', return_value=fake) as generation, \
             patch(BRIDGE + 'diagnose_full_target_clashes') as clash:
            with self.assertRaises(AssemblyChiralClashError) as caught:
                run_assembly_chiral_with_clash(**self.options())
        clash.assert_not_called()
        self.assertEqual(caught.exception.stage, 'status_validation')
        self.assertIs(caught.exception.generation, fake)
        self.assertEqual(caught.exception.target_snapshot, self.target)
        self.assert_projection_evidence(caught.exception, generation)
        self.assertIsInstance(caught.exception.__cause__, ValueError)

    def test_pipeline_failure_propagates_without_invented_generation(self):
        failure = RuntimeError('fake generation failure')
        with patch(BRIDGE + 'run_assembly_chiral_pipeline', side_effect=failure), \
             patch(BRIDGE + 'diagnose_full_target_clashes') as clash:
            with self.assertRaises(RuntimeError) as caught:
                run_assembly_chiral_with_clash(**self.options())
        clash.assert_not_called()
        self.assertIs(caught.exception, failure)

    def test_nonpositive_pair_threshold_is_diagnostic_failure(self):
        # Each scalar is valid; a zero pair threshold is not. The fake
        # generation still survives the real clash diagnostic's failure.
        options = self.options()
        options['tolerance'] = 1
        with patch(BRIDGE + 'run_assembly_chiral_pipeline', return_value=self.fake_generation):
            with self.assertRaises(AssemblyChiralClashError) as caught:
                run_assembly_chiral_with_clash(**options)
        self.assertEqual(caught.exception.stage, 'clash_diagnostic')
        self.assertIs(caught.exception.generation, self.fake_generation)
        self.assertEqual(caught.exception.target_snapshot, self.target)
        self.assertIsInstance(caught.exception.__cause__, ValueError)

    def test_binary64_intermediate_rounding_may_make_threshold_zero(self):
        # Fake generation, real diagnostic: float addition rounds 1 + 0.4 to
        # the same binary64 value as float 1.4, so the subsequent subtraction
        # produces a zero threshold. This is not a real physical clash claim.
        options = self.options()
        options['candidate_radii'] = tuple(RowRadius(f'c{i}', 0.4) for i in range(4))
        options['tolerance'] = 1.4
        with patch(BRIDGE + 'run_assembly_chiral_pipeline', return_value=self.fake_generation):
            with self.assertRaises(AssemblyChiralClashError) as caught:
                run_assembly_chiral_with_clash(**options)
        self.assertEqual(caught.exception.stage, 'clash_diagnostic')
        self.assertIs(caught.exception.generation, self.fake_generation)
        self.assertEqual(caught.exception.target_snapshot, self.target)
        self.assertIsInstance(caught.exception.__cause__, ValueError)

    def test_clash_failure_keeps_fake_generation_snapshot_and_exact_cause(self):
        failure = ValueError('fake diagnostic failure')
        with patch(BRIDGE + 'run_assembly_chiral_pipeline', return_value=self.fake_generation) as generation, \
             patch(BRIDGE + 'diagnose_full_target_clashes', side_effect=failure) as clash:
            with self.assertRaises(AssemblyChiralClashError) as caught:
                run_assembly_chiral_with_clash(**self.options())
        clash.assert_called_once()
        self.assertEqual(caught.exception.stage, 'clash_diagnostic')
        self.assertIs(caught.exception.generation, self.fake_generation)
        self.assertEqual(caught.exception.target_snapshot, self.target)
        self.assert_projection_evidence(caught.exception, generation)
        self.assertIs(clash.call_args.args[0], caught.exception.target_projection.target_snapshot)
        self.assertIs(caught.exception.__cause__, failure)

    def test_real_pipeline_with_controlled_admission_and_forward_uses_interface_and_full_from_one_snapshot(self):
        # If run, this exercises the real terminal/pipeline, binder, adapter,
        # integrator, endpoint and clash paths; it was not run for this update.
        # Synthetic admission and forward prove neither real model behavior nor
        # chemistry, a real target, model quality, or binding.
        unit = lambda name: Unit(name, 'fictional', 'unverified', ('in', 'out', 'link'), True)
        endpoint = lambda name, port: Endpoint(name, port)
        state = start_assembly(unit('a'))
        for left, right in (('a', 'b'), ('b', 'c')):
            state = apply_assembly_action(state, AppendResidue(
                unit(right), endpoint(left, 'out'), endpoint(right, 'in'), 'backbone'))
        state = apply_assembly_action(state, CloseMacrocycle(
            endpoint('c', 'link'), endpoint('a', 'link'), 'closure', 'head_to_tail'))
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(12)
            model = TorchChiralAtomVelocity(num_atom_types=2, num_bond_types=2,
                num_target_elements=2, num_target_residues=2, hidden=8,
                length_eps=1e-8, area_eps=1e-8, volume_eps=1e-8,
                coordinate_unit='angstrom').double()
        vocab = dict(atoms={'C': 0}, bonds={'single': 0},
                     target_elements={'C': 0, 'N': 1}, target_residues={'A': 0, 'B': 1})
        model.bind_vocabularies(**vocab)
        model.bind_bond_categories({1: 'single'})
        args = dict(state=state, start=self.endpoint,
            start_atom_records=tuple(AtomCoordinate(atom, point)
                                     for atom, point in zip(self.graph.atoms, self.points)),
            reviewed_graph=copy.deepcopy(self.graph), stereo=self.stereo,
            required_center_indices=(0,), coordinate_unit='angstrom', coordinate_frame='frame',
            reviewed_coordinate_unit='angstrom', reviewed_coordinate_frame='frame',
            model=model, **vocab, bond_categories={1: 'single'},
            length_threshold=.1, area_threshold=.1, relative_volume_threshold=.1,
            edge_semantics=lambda *a: True, graph_semantics=lambda *a: True,
            backbone_direction=lambda *a: True, templates={}, connection_orders={},
            compatibility=lambda *a: True, steps=1, method='euler', sink=ChiralDiagnosticSink())
        options = self.options()
        options['generation_args'] = args
        observed = []
        def controlled_forward(*a):
            observed.append(a[4].tolist())
            return torch.zeros_like(a[0]), torch.tensor([True], dtype=torch.bool, device=a[0].device)
        admission = AdmissionResult(True, 'synthetic topology', self.graph,
                                    'synthetic chemistry', 'admitted')
        with patch('cyclopeptide.flow.assembly_chiral_pipeline.admit_unit_graph', return_value=admission), \
             patch.object(model, 'forward', side_effect=controlled_forward), \
             patch(BRIDGE + 'run_assembly_chiral_pipeline', wraps=run_assembly_chiral_pipeline) as generate, \
             patch(BRIDGE + 'diagnose_full_target_clashes', wraps=diagnose_full_target_clashes) as clash:
            result = run_assembly_chiral_with_clash(**options)
        self.assertEqual(result.generation.status, 'integration_completed')
        self.assertEqual(result.clash_status, 'evaluated')
        self.assertEqual(observed, [[[10., 0., 0.]]])  # only projected row reaches model
        self.assertEqual(tuple((p.target_row, p.candidate_row) for p in result.clash.clashes), ((1, 0),))
        self.assertEqual(result.clash.comparison_count, 8)
        self.assertIsNot(result.target_snapshot, self.target)
        self.assertIs(generate.call_args.kwargs['target'], result.target_projection.interface)
        self.assertIs(clash.call_args.args[0], result.target_projection.target_snapshot)
        self.assertIs(result.target_snapshot, result.target_projection.target_snapshot)
        self.assertEqual(result.target_projection.original_row_indices, (0,))
        self.assertEqual(result.target_snapshot, self.target)

        # If run, terminal rejection with a fresh sink skips admission and clash;
        # the original terminal policy evidence remains in generation.
        rejected = dict(options, generation_args=dict(
            args, sink=ChiralDiagnosticSink(), edge_semantics=lambda *a: False))
        with patch('cyclopeptide.flow.assembly_chiral_pipeline.admit_unit_graph') as admit, \
             patch(BRIDGE + 'diagnose_full_target_clashes') as clash:
            result = run_assembly_chiral_with_clash(**rejected)
        admit.assert_not_called()
        clash.assert_not_called()
        self.assertEqual(result.generation.status, 'terminal_rejected')
        self.assertEqual(result.generation.terminal.policy.reason, 'edge_semantics_not_confirmed')
        self.assertEqual(result.clash_status, 'not_evaluated')
        self.assertIsNone(result.clash)


if __name__ == '__main__':
    unittest.main()
