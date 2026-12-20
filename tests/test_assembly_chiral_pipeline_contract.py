"""Synthetic orchestration contracts, not chemical or model-quality validation.

Later-stage tests stub admission only: the arbitrary atom star is not an
expansion of the fictional assembly. Terminal, binding, diagnostics, adapters,
integrator and sink run through their real paths unless explicitly noted.
"""
import copy
import unittest
from array import array
from dataclasses import replace
from fractions import Fraction
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None
try:
    from rdkit import Chem as rdkit_chem
except ImportError:
    rdkit_chem = None
try:
    import numpy as np
except ImportError:
    np = None

if torch is not None:
    from cyclopeptide.chemistry.admission import AdmissionResult
    from cyclopeptide.chemistry.coordinates import AtomCoordinate, BoundCoordinates
    from cyclopeptide.chemistry.expansion import (
        Atom, AtomGraph, AtomTemplate, Bond, TemplateBond, UnitTemplate, expand_units,
    )
    from cyclopeptide.chemistry.subgraph import Endpoint, Unit
    from cyclopeptide.flow.assembly_chiral_pipeline import run_assembly_chiral_pipeline
    from cyclopeptide.flow.core import FlowCondition
    from cyclopeptide.flow.stereo_condition import StereoCenterDeclaration, StereoCondition
    from cyclopeptide.flow.torch_chiral_adapter import ChiralDiagnosticSink, DIRECTION_SEMANTICS
    from cyclopeptide.flow.torch_chiral_velocity import TorchChiralAtomVelocity
    from cyclopeptide.flow.typed_target import TypedTarget
    from cyclopeptide.proposal.backbone_assembly import (
        AppendResidue, CloseMacrocycle, apply_assembly_action, start_assembly,
    )


@unittest.skipIf(torch is None, 'PyTorch is not installed')
class AssemblyChiralPipelineContractTests(unittest.TestCase):
    def setUp(self):
        # Isolate constructor and test-created tensors from an ambient CUDA
        # default device; unittest invokes cleanup even when setUp/test fails.
        cpu_device = torch.device('cpu')
        cpu_device.__enter__()
        self.addCleanup(cpu_device.__exit__, None, None, None)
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
            tuple(Bond(0, i, 1, 'test', 'test') for i in (1, 2, 3)))
        self.planar = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0))
        self.match = self.planar[:3] + ((0, 0, 1),)
        self.mismatch = self.planar[:3] + ((0, 0, -1),)
        center = StereoCenterDeclaration(0, (1, 2, 3), 1, DIRECTION_SEMANTICS,
                                          'caller', 'verified', 'caller assertion')
        self.stereo = StereoCondition(4, 'claim', 'order claim', (center,))
        self.target = TypedTarget(
            coordinates=((2, 1, 1), (9, 8, 7), (-1, 2, 1)),
            coordinate_unit='angstrom', coordinate_frame='frame',
            elements=('C', 'N', 'N'), residue_types=('A', 'A', 'B'),
            interface_mask=(True, False, True), interface_source='user-declared',
            atom_ids=None, residue_ids=None, main_side_chain=None, bonds=None,
            formal_charges=None, aromatic=None, hydrogen_bond_donor=None,
            hydrogen_bond_acceptor=None)
        self.vocab = dict(atoms={'C': 0}, bonds={'single': 0},
                          target_elements={'C': 0, 'N': 1}, target_residues={'A': 0, 'B': 1})
        self.categories = {1: 'single'}
        # Model initialization consumes only the CPU generator. fork_rng
        # restores it on normal or exceptional exit, without touching CUDA RNGs.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(12)
            self.model = TorchChiralAtomVelocity(num_atom_types=2, num_bond_types=2,
                num_target_elements=2, num_target_residues=2, hidden=8,
                length_eps=1e-8, area_eps=1e-8, volume_eps=1e-8,
                coordinate_unit='angstrom').double()
        self.model.bind_vocabularies(**self.vocab)
        self.model.bind_bond_categories(self.categories)
        self.sink = ChiralDiagnosticSink()
        self.admission = AdmissionResult(True, 'synthetic topology', self.graph,
                                         'synthetic chemistry', 'admitted')

    def records(self, points):
        return tuple(AtomCoordinate(atom, point) for atom, point in zip(self.graph.atoms, points))

    def options(self, points=None):
        points = self.planar if points is None else points
        return dict(state=self.state, start=BoundCoordinates(self.graph, points),
            start_atom_records=self.records(points), reviewed_graph=copy.deepcopy(self.graph),
            target=self.target, stereo=self.stereo, required_center_indices=(0,),
            coordinate_unit='angstrom', coordinate_frame='frame',
            reviewed_coordinate_unit='angstrom', reviewed_coordinate_frame='frame',
            model=self.model, **self.vocab, bond_categories=self.categories,
            length_threshold=.1, area_threshold=.1, relative_volume_threshold=.1,
            edge_semantics=lambda *args: True, graph_semantics=lambda *args: True,
            backbone_direction=lambda *args: True, templates={}, connection_orders={},
            compatibility=lambda *args: True, steps=1, method='euler', sink=self.sink)

    def invoke(self, options):
        # The synthetic atom graph is injected at the admission boundary only.
        with patch('cyclopeptide.flow.assembly_chiral_pipeline.admit_unit_graph',
                   return_value=self.admission):
            return run_assembly_chiral_pipeline(**options)

    def test_terminal_rejection_short_circuits_with_original_policy_evidence(self):
        options = self.options()
        options['edge_semantics'] = lambda *args: False
        with patch('cyclopeptide.flow.assembly_chiral_pipeline.admit_unit_graph') as admission, \
             patch('cyclopeptide.flow.assembly_chiral_pipeline.generate_fixed_graph') as generate:
            result = run_assembly_chiral_pipeline(**options)
        admission.assert_not_called()
        generate.assert_not_called()
        self.assertEqual((result.status, result.terminal.policy.status, result.terminal.policy.reason),
                         ('terminal_rejected', 'rejected', 'edge_semantics_not_confirmed'))
        self.assertIs(result.terminal.state, self.state)
        self.assertEqual((result.admission, result.start_diagnostic, result.endpoint,
                          result.endpoint_diagnostic), (None, None, None, None))
        self.assertEqual(result.model_evaluations, ())
        self.assertEqual(self.sink.records, ())

    def test_actual_admission_rejection_short_circuits_with_evidence(self):
        options = self.options()
        options['compatibility'] = lambda *args: False
        with patch('cyclopeptide.flow.assembly_chiral_pipeline.generate_fixed_graph') as generate:
            result = run_assembly_chiral_pipeline(**options)
        generate.assert_not_called()
        self.assertEqual((result.status, result.terminal.policy.status,
                          result.admission.admitted, result.admission.reason),
                         ('admission_rejected', 'accepted', False, 'edge_incompatible'))
        self.assertEqual((result.start_diagnostic, result.endpoint, result.endpoint_diagnostic),
                         (None, None, None))
        self.assertEqual(result.model_evaluations, ())
        self.assertEqual(self.sink.records, ())

    @unittest.skipIf(rdkit_chem is None, 'RDKit Chem is not available')
    def test_real_admission_expansion_flows_to_integration(self):
        # Entire real path, with fictional carbon-only templates and a stubbed
        # model output; this is not evidence of a real peptide or chemistry.
        template = UnitTemplate('fictional', tuple(AtomTemplate(str(i), 'C') for i in range(4)),
            tuple(TemplateBond('0', str(i), 1) for i in (1, 2, 3)),
            (('in', '1'), ('out', '2'), ('link', '3')), 'unverified')
        templates = {('fictional', 'unverified'): template}
        orders = {'backbone': 1, 'closure': 1}
        graph = expand_units(self.state.graph, templates, orders)
        points = tuple((float(4 * unit + x), float(y), float(z))
                       for unit in range(3)
                       for x, y, z in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)))
        center = replace(self.stereo.centers[0], center=0, neighbors=(1, 2, 3))
        stereo = StereoCondition(len(graph.atoms), 'claim', 'order claim', (center,))
        options = self.options()
        options.update(templates=templates, connection_orders=orders,
                       reviewed_graph=copy.deepcopy(graph), start=BoundCoordinates(graph, points),
                       start_atom_records=tuple(AtomCoordinate(atom, point)
                                                for atom, point in zip(graph.atoms, points)),
                       stereo=stereo)
        with patch.object(self.model, 'forward', side_effect=lambda *a: (
                torch.zeros_like(a[0]), torch.tensor([True], dtype=torch.bool))):
            result = run_assembly_chiral_pipeline(**options)
        self.assertEqual(result.status, 'integration_completed')
        self.assertTrue(result.admission.admitted)
        self.assertEqual(result.admission.atoms, graph)
        self.assertEqual(result.endpoint.graph, graph)
        self.assertEqual((result.start_diagnostic.status, result.endpoint_diagnostic.status),
                         ('match', 'match'))

    def test_unknown_start_is_not_a_gate_and_endpoint_statuses_are_independent(self):
        # A forced model mask isolates endpoint diagnosis; it is not evidence of
        # the real model's geometry mask, particularly for the planar start.
        for endpoint, expected in ((self.match, 'match'), (self.mismatch, 'mismatch'),
                                   (self.planar, 'unknown')):
            with self.subTest(expected=expected):
                self.sink = ChiralDiagnosticSink()
                options = self.options()
                def forward(*args):
                    x = args[0]
                    velocity = torch.tensor(endpoint, dtype=x.dtype, device=x.device) - x
                    return velocity, torch.tensor([True], dtype=torch.bool, device=x.device)
                with patch.object(self.model, 'forward', side_effect=forward):
                    result = self.invoke(options)
                self.assertEqual(result.status, 'integration_completed')
                self.assertEqual(result.start_diagnostic.status, 'unknown')
                self.assertEqual(result.endpoint_diagnostic.status, expected)
                self.assertEqual(result.endpoint.coordinates, endpoint)
                self.assertEqual(len(self.sink.records), 1)
                self.assertEqual(result.model_evaluations, self.sink.records)
                # Completion/status and forward masks are not claims of chemical success.
                self.assertEqual(self.sink.records[0][3], (True,))
                self.assertFalse(hasattr(result, 'chemical_success'))

    def test_real_zero_parameter_model_retains_geometry_mask_and_endpoint(self):
        # The admission boundary alone is synthetic. The actual model forward,
        # adapter and integrator execute without mocking.
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.zero_()
        for start, expected_status, expected_mask in (
                (self.match, 'match', True), (self.planar, 'unknown', False)):
            self.sink = ChiralDiagnosticSink()
            with self.subTest(expected=expected_status):
                result = self.invoke(self.options(start))
                self.assertEqual(result.status, 'integration_completed')
                self.assertEqual(result.endpoint.coordinates, start)
                self.assertEqual(result.start_diagnostic.status, expected_status)
                self.assertEqual(result.endpoint_diagnostic.status, expected_status)
                self.assertEqual(len(result.model_evaluations), 1)
                self.assertEqual(result.model_evaluations[0][3], (expected_mask,))

    def test_exact_graph_binding_and_labelled_coordinate_reconciliation(self):
        options = self.options(self.match)
        options['start_atom_records'] = tuple(reversed(options['start_atom_records']))
        with patch.object(self.model, 'forward', side_effect=lambda *a: (
                torch.zeros_like(a[0]), torch.tensor([True], dtype=torch.bool))):
            result = self.invoke(options)
        self.assertEqual(result.endpoint.coordinates, self.match)
        self.assertEqual((result.start_diagnostic.status, result.endpoint_diagnostic.status),
                         ('match', 'match'))
        changed = replace(self.graph, atoms=(replace(self.graph.atoms[0], element='N'),)
                          + self.graph.atoms[1:])
        for name in ('reviewed_graph', 'start'):
            with self.subTest(name=name):
                self.sink = ChiralDiagnosticSink()
                bad = self.options(self.match)
                bad[name] = changed if name == 'reviewed_graph' else BoundCoordinates(changed, self.match)
                with self.assertRaises(ValueError):
                    self.invoke(bad)
                self.assertEqual(self.sink.records, ())
        for field in ('reviewed_coordinate_unit', 'reviewed_coordinate_frame'):
            self.sink = ChiralDiagnosticSink()
            bad = self.options(self.match)
            bad[field] = 'different'
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'unit/frame'):
                self.invoke(bad)
        bad_records = list(self.records(self.match))
        bad_records[0] = replace(bad_records[0], atom=replace(self.graph.atoms[0], name='wrong'))
        for records in (tuple(bad_records), self.records((self.match[1], self.match[0]) + self.match[2:])):
            self.sink = ChiralDiagnosticSink()
            bad = self.options(self.match)
            bad['start_atom_records'] = records
            with self.subTest(records=records), self.assertRaises(ValueError):
                self.invoke(bad)
            self.assertEqual(self.sink.records, ())

    def test_lossless_coordinate_binding_and_array_rows(self):
        options = self.options(self.match)
        options['start'] = BoundCoordinates(self.graph,
            tuple(array('d', row) for row in self.match))
        options['start_atom_records'] = tuple(
            AtomCoordinate(atom, array('d', point))
            for atom, point in zip(self.graph.atoms, self.match))
        with patch.object(self.model, 'forward', side_effect=lambda *a: (
                torch.zeros_like(a[0]), torch.tensor([True], dtype=torch.bool))):
            result = self.invoke(options)
        self.assertEqual(result.start_diagnostic.status, 'match')
        self.assertEqual(result.endpoint.coordinates, self.match)

        # Distinct integers cannot collapse to the same binary64 coordinate.
        rounded = ((2 ** 53, 0, 0),) + self.match[1:]
        unrepresentable = ((2 ** 53 + 1, 0, 0),) + self.match[1:]
        for start_rows, record_rows in ((rounded, unrepresentable),
                                        (unrepresentable, rounded),
                                        (unrepresentable, unrepresentable)):
            self.sink = ChiralDiagnosticSink()
            options = self.options(self.match)
            options['start'] = BoundCoordinates(self.graph, start_rows)
            options['start_atom_records'] = self.records(record_rows)
            with self.subTest(start=start_rows[0], records=record_rows[0]):
                name = 'atom coordinate' if record_rows == unrepresentable else 'start'
                with self.assertRaisesRegex(ValueError, f'^{name} must be exactly representable as binary64$'):
                    self.invoke(options)
            self.assertEqual(self.sink.records, ())

    def test_equal_but_wrong_type_atom_labels_are_rejected(self):
        class Text(str):
            pass
        # Establish the valid label path independently before introducing faults.
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.zero_()
        valid = self.invoke(self.options(self.match))
        self.assertEqual(valid.endpoint_diagnostic.status, 'match')
        atom = self.graph.atoms[0]
        for field, bad_value in (('index', False), ('formal_charge', False),
                                 ('unit', Text(atom.unit)), ('name', Text(atom.name)),
                                 ('element', Text(atom.element)),
                                 ('stereochemistry', Text(atom.stereochemistry)),
                                 ('unit_stereochemistry', Text(atom.unit_stereochemistry)),
                                 ('unit_template', Text(atom.unit_template))):
            self.sink = ChiralDiagnosticSink()
            options = self.options(self.match)
            records = list(options['start_atom_records'])
            changed = replace(atom, **{field: bad_value})
            self.assertEqual(changed, atom)  # equality alone does not enforce types
            records[0] = AtomCoordinate(changed, self.match[0])
            options['start_atom_records'] = tuple(records)
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, '^atom-coordinate labels must use exact Atom field types$'):
                    self.invoke(options)
            self.assertEqual(self.sink.records, ())

    @unittest.skipIf(np is None, 'NumPy is not installed')
    def test_numpy_coordinates_are_bound_and_diagnosed(self):
        options = self.options(self.match)
        options['start'] = BoundCoordinates(self.graph, np.array(self.match, dtype=np.float64))
        options['start_atom_records'] = tuple(
            AtomCoordinate(atom, np.array(point, dtype=np.float64))
            for atom, point in zip(self.graph.atoms, self.match))
        with patch.object(self.model, 'forward', side_effect=lambda *a: (
                torch.zeros_like(a[0]), torch.tensor([True], dtype=torch.bool))):
            result = self.invoke(options)
        self.assertEqual(result.start_diagnostic.status, 'match')
        self.assertEqual(result.endpoint.coordinates, self.match)

    def test_fraction_coordinates_require_exact_binary64_conversion(self):
        points = ((Fraction(1, 2), 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.zero_()
        result = self.invoke(self.options(points))
        self.assertEqual(result.start_diagnostic.status, 'match')
        self.assertEqual(result.endpoint.coordinates, ((.5, 0., 0.),) + self.match[1:])
        for location in ('start', 'records'):
            self.sink = ChiralDiagnosticSink()
            options = self.options(self.match)
            invalid = ((Fraction(1, 10), 0, 0),) + self.match[1:]
            if location == 'start':
                options['start'] = BoundCoordinates(self.graph, invalid)
            else:
                options['start_atom_records'] = self.records(invalid)
            with self.subTest(location=location):
                name = 'start' if location == 'start' else 'atom coordinate'
                with self.assertRaisesRegex(ValueError, f'^{name} must be exactly representable as binary64$'):
                    self.invoke(options)
            self.assertEqual(self.sink.records, ())

    def test_nonfinite_and_one_shot_coordinate_inputs_are_rejected(self):
        for value in (float('nan'), float('inf'), float('-inf')):
            for location in ('start', 'records'):
                self.sink = ChiralDiagnosticSink()
                options = self.options(self.match)
                invalid = ((value, 0, 0),) + self.match[1:]
                if location == 'start':
                    options['start'] = BoundCoordinates(self.graph, invalid)
                else:
                    options['start_atom_records'] = self.records(invalid)
                with self.subTest(value=value, location=location):
                    name = 'start' if location == 'start' else 'atom coordinate'
                    with self.assertRaisesRegex(ValueError, f'^{name} must be a finite real number$'):
                        self.invoke(options)
                self.assertEqual(self.sink.records, ())
        for location in ('start outer', 'start row', 'record row'):
            self.sink = ChiralDiagnosticSink()
            options = self.options(self.match)
            if location == 'start outer':
                options['start'] = BoundCoordinates(self.graph, iter(self.match))
            elif location == 'start row':
                options['start'] = BoundCoordinates(self.graph,
                    (iter(self.match[0]),) + self.match[1:])
            else:
                records = list(options['start_atom_records'])
                records[0] = AtomCoordinate(self.graph.atoms[0], iter(self.match[0]))
                options['start_atom_records'] = tuple(records)
            with self.subTest(location=location):
                message = {'start outer': 'start must be reusable, not a one-shot iterator',
                           'start row': 'start rows must be reusable, not one-shot iterators',
                           'record row': 'atom coordinate rows must be reusable, not one-shot iterators'}[location]
                with self.assertRaisesRegex(ValueError, f'^{message}$'):
                    self.invoke(options)
            self.assertEqual(self.sink.records, ())

    def test_reiterable_rows_are_read_once_and_snapshots_drive_all_stages(self):
        # A controlled changing iterable exposes duplicate reads; it is not a
        # promise to support malicious objects or concurrent modification.
        class ChangingRow:
            def __init__(self, values):
                self.values = tuple(values)
                self.reads = 0

            def __iter__(self):
                self.reads += 1
                values = self.values if self.reads == 1 else tuple(x + 10 for x in self.values)
                return iter(values)

        start_rows = [ChangingRow(point) for point in self.match]
        record_rows = [ChangingRow(point) for point in self.match]
        options = self.options(self.match)
        options['start'] = BoundCoordinates(self.graph, start_rows)
        options['start_atom_records'] = tuple(
            AtomCoordinate(atom, row) for atom, row in zip(self.graph.atoms, record_rows))
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.zero_()
        # Real binder, diagnostics, model and integrator; only synthetic
        # admission is replaced as in the other late-stage tests.
        result = self.invoke(options)
        self.assertEqual([row.reads for row in start_rows], [1] * 4)
        self.assertEqual([row.reads for row in record_rows], [1] * 4)
        self.assertEqual(result.start_diagnostic.coordinates, self.match)
        self.assertEqual(result.start_diagnostic.status, 'match')
        self.assertEqual(result.endpoint.coordinates, self.match)
        self.assertEqual(result.endpoint_diagnostic.status, 'match')
        self.assertEqual(result.model_evaluations[0][3], (True,))

    def test_unordered_coordinate_collections_are_rejected(self):
        # These containers have the right apparent sizes; ordering is the fault.
        for container in (set(self.match), {row: None for row in self.match}):
            self.sink = ChiralDiagnosticSink()
            options = self.options(self.match)
            options['start'] = BoundCoordinates(self.graph, container)
            with self.subTest(location='start outer', kind=type(container).__name__):
                with self.assertRaisesRegex(ValueError, '^start must be an ordered nonempty N x 3 sequence$'):
                    self.invoke(options)
            self.assertEqual(self.sink.records, ())
        for unordered_row in ({0, 1, 2}, {0: None, 1: None, 2: None}):
            for location in ('start row', 'record row'):
                self.sink = ChiralDiagnosticSink()
                options = self.options(self.match)
                if location == 'start row':
                    options['start'] = BoundCoordinates(
                        self.graph, (unordered_row,) + self.match[1:])
                else:
                    records = list(options['start_atom_records'])
                    records[0] = AtomCoordinate(self.graph.atoms[0], unordered_row)
                    options['start_atom_records'] = tuple(records)
                with self.subTest(location=location, kind=type(unordered_row).__name__):
                    name = 'start' if location == 'start row' else 'atom coordinate'
                    with self.assertRaisesRegex(ValueError, f'^{name} rows must be ordered sequences$'):
                        self.invoke(options)
                self.assertEqual(self.sink.records, ())

    def test_callback_exception_propagates_unchanged(self):
        class CallbackError(RuntimeError):
            pass
        options = self.options(self.match)
        failure = CallbackError('callback failed')
        def callback(*args):
            raise failure
        options['edge_semantics'] = callback
        with self.assertRaises(CallbackError) as caught:
            self.invoke(options)
        self.assertIs(caught.exception, failure)
        self.assertEqual(self.sink.records, ())

    def test_graph_and_condition_callbacks_adapt_real_validation_contract(self):
        options = self.options(self.match)
        def inspect_generation(**kw):
            graph = kw['graph']
            admitted = kw['graph_admission']
            self.assertIs(admitted(copy.deepcopy(graph)), True)
            changed_atom = replace(graph.atoms[0], name='changed')
            changed = replace(graph, atoms=(changed_atom,) + graph.atoms[1:])
            self.assertIs(admitted(changed), False)
            reordered_bonds = replace(graph, bonds=tuple(reversed(graph.bonds)))
            self.assertIs(admitted(reordered_bonds), False)
            condition = FlowCondition(graph, kw['condition_data'])
            self.assertEqual(set(condition.data), {'mode', 'target', 'stereo', 'retained_positions'})
            self.assertEqual((condition.data['mode'], condition.data['retained_positions']), ('glob', {}))
            self.assertIs(kw['condition_validator'](kw['start'], condition), True)
            # Stubbed generation allows direct exercise of the real validator;
            # this inspection does not run the integrator.
            class DictSubclass(dict):
                pass
            class TextSubclass(str):
                pass
            malformed = (
                (DictSubclass(condition.data), '^condition must be a FlowCondition with a plain dict$'),
                (dict(condition.data, retained_positions=DictSubclass()),
                 '^retained_positions must be an explicit dict$'),
                (dict(condition.data, mode=TextSubclass('glob')), '^mode must be glob or repair$'),
            )
            for data, message in malformed:
                with self.subTest(message=message):
                    self.assertEqual(data, condition.data)
                    with self.assertRaisesRegex(ValueError, message):
                        kw['condition_validator'](kw['start'], FlowCondition(graph, data))
            bad = FlowCondition(graph, dict(condition.data, retained_positions={0: (0, 0, 0)}))
            with self.assertRaises(ValueError):
                kw['condition_validator'](kw['start'], bad)
            return BoundCoordinates(graph, kw['start'])
        with patch('cyclopeptide.flow.assembly_chiral_pipeline.generate_fixed_graph',
                   side_effect=inspect_generation):
            result = self.invoke(options)
        self.assertEqual(result.status, 'integration_completed')
        self.assertEqual(self.sink.records, ())

    def test_condition_callback_requires_none_from_adapter_and_propagates_errors(self):
        # Isolate the callback protocol, not the underlying adapter's validation.
        path = 'cyclopeptide.flow.torch_chiral_adapter.TorchChiralVelocityAdapter.validate_start'
        class ValidationError(RuntimeError):
            pass
        for returned in (True, False, 1):
            self.sink = ChiralDiagnosticSink()
            with self.subTest(returned=returned), patch(path, return_value=returned):
                with self.assertRaisesRegex(ValueError, 'return None'):
                    self.invoke(self.options(self.match))
            self.assertEqual(self.sink.records, ())
        self.sink = ChiralDiagnosticSink()
        with patch(path, side_effect=ValidationError('validation failed')):
            with self.assertRaisesRegex(ValidationError, 'validation failed'):
                self.invoke(self.options(self.match))
        self.assertEqual(self.sink.records, ())

    def test_mismatching_start_does_not_prevent_integration(self):
        with patch.object(self.model, 'forward', side_effect=lambda *a: (
                torch.zeros_like(a[0]), torch.tensor([True], dtype=torch.bool))):
            result = self.invoke(self.options(self.mismatch))
        self.assertEqual(result.status, 'integration_completed')
        self.assertEqual((result.start_diagnostic.status, result.endpoint_diagnostic.status),
                         ('mismatch', 'mismatch'))

    def test_typed_target_mask_reaches_model_and_sink_survives_failure(self):
        captured = []
        def forward(*args):
            captured.append((args[4].tolist(), args[5].tolist(), args[6].tolist(), args[7].tolist()))
            return torch.zeros_like(args[0]), torch.tensor([True], dtype=torch.bool)
        with patch.object(self.model, 'forward', side_effect=forward):
            result = self.invoke(self.options(self.match))
        self.assertEqual(result.status, 'integration_completed')
        self.assertEqual(captured, [([[2., 1., 1.], [-1., 2., 1.]], [0, 1], [0, 1], [True, True])])
        self.assertEqual(len(self.sink.records), 1)
        with self.assertRaisesRegex(ValueError, 'fresh'):
            self.invoke(self.options(self.match))
        self.assertEqual(len(self.sink.records), 1)

        self.sink = ChiralDiagnosticSink()
        options = self.options(self.match)
        options['method'] = 'rk4'
        class ForwardError(RuntimeError):
            pass
        calls = []
        def fail_second(*args):
            calls.append(1)
            if len(calls) == 2:
                raise ForwardError('second evaluation')
            return torch.zeros_like(args[0]), torch.tensor([True], dtype=torch.bool)
        with patch.object(self.model, 'forward', side_effect=fail_second):
            with self.assertRaisesRegex(ForwardError, 'second evaluation'):
                self.invoke(options)
        self.assertEqual(len(self.sink.records), 1)

    def test_target_must_be_typed_and_match_coordinate_frame(self):
        for bad_target in ({}, replace(self.target, coordinate_frame='different')):
            self.sink = ChiralDiagnosticSink()
            options = self.options(self.match)
            options['target'] = bad_target
            with self.subTest(target=bad_target), self.assertRaises(ValueError):
                self.invoke(options)
            self.assertEqual(self.sink.records, ())


if __name__ == '__main__':
    unittest.main()
