"""Synthetic adapter contracts, not chemistry or trained binding evidence."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace, MappingProxyType
import inspect
import json
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

try:
    import torch
except ImportError:
    torch = None

from cyclopeptide.data.chemical_bridge import (
    ReferenceAtom, ReferenceBond, ReferenceLibrary, ReferenceTemplate,
)
from cyclopeptide.data.joint_catalog import build_explicit_joint_catalog, InvalidJointEndpoint
from cyclopeptide.evolution.generation import CandidateFailure
from cyclopeptide.evolution.search import GenerationPlan
from cyclopeptide.scoring.contract import ScoreContext, ChemistryAssessment, ProxyAssessment

if torch is not None:
    from cyclopeptide.evolution.joint_search import (
        JointEndpointCandidate, JointGlobalAttempt, JointRepairAttempt,
        decode_joint_sample, identify_joint_candidate, run_joint_search,
    )
    from cyclopeptide.flow.joint_dynamics import JointSample, ModelCallBudgetExceeded
    from cyclopeptide.flow.torch_joint_flow import TorchJointFlow


def tiny_catalog():
    points = {'N': (0., 1., 0.), 'CA': (0., 0., 0.), 'C': (1., 0., 0.),
              'O': (2., 0., 0.), 'OXT': (1., -1., 0.)}
    atoms = tuple(ReferenceAtom(name, name[0], 0, 'N', name == 'OXT', xyz)
                  for name, xyz in points.items())
    bonds = tuple(ReferenceBond(a, b, order, 'DOUB' if order == 2. else 'SING', False)
                  for a, b, order in (('N', 'CA', 1.), ('CA', 'C', 1.),
                                       ('C', 'O', 2.), ('C', 'OXT', 1.)))
    template = ReferenceTemplate('GLY', 'a' * 64, 'PEPTIDE LINKING', atoms, bonds)
    library = ReferenceLibrary('synthetic', 'b' * 64, MappingProxyType({'GLY': template}))
    return build_explicit_joint_catalog(library, residue_codes=('GLY',),
                                        min_residues=2, max_residues=2)


class TinyJointModel(torch.nn.Module if torch is not None else object):
    """Deterministic synthetic predictions; real event sampler exercises the path."""
    def __init__(self, catalog):
        super().__init__()
        self.catalog = catalog
        self.layout = catalog.layout
        self.calls = []

    def forward(self, *, tokens, x, t, **context):
        self.calls.append((tuple(tokens.tolist()), float(t), context['mode']))
        residue = x.new_full((2, 2), -1000.)
        residue[:, 0] = 1000.
        closure = x.new_tensor([1000., -1000.])
        return SimpleNamespace(velocity=torch.ones_like(x), residue_logits=residue,
                               closure_logits=closure,
                               geometry_valid=torch.empty(0, dtype=torch.bool))


@unittest.skipIf(torch is None, 'requires optional PyTorch')
class JointSearchTests(unittest.TestCase):
    def setUp(self):
        self.catalog = tiny_catalog()
        self.layout = self.catalog.layout
        self.model = TinyJointModel(self.catalog)
        self.x = torch.zeros((self.layout.num_atom_slots, 3))
        self.tokens = torch.tensor([0, 0, 0])
        self.context = ScoreContext(b'target-a', 'score-v1', 'angstrom', 'chem-v1',
                                    'proxy-v1', {'target': ((1., 2., 3.),)})
        self.counts = {'chem': 0, 'proxy': 0}

    def condition(self, mode='glob'):
        result = dict(target_coordinates=torch.zeros(1, 3),
                      target_elements=torch.zeros(1, dtype=torch.long),
                      target_residues=torch.zeros(1, dtype=torch.long),
                      interface_mask=torch.ones(1, dtype=torch.bool), mode=mode)
        if mode == 'repair':
            result.update(retained_positions=self.x.clone(),
                          retained_mask=torch.ones(self.layout.num_atom_slots, dtype=torch.bool))
        return result

    def global_attempt(self):
        return JointGlobalAttempt(self.x.clone(), self.condition(), seed=7,
                                  max_step=.25, max_model_calls=30)

    def repair_attempt(self):
        return JointRepairAttempt(self.tokens.clone(),
            self.catalog.decode_endpoint(tuple(self.tokens.tolist())).graph,
            self.x.clone(), self.condition('repair'), seed=7, max_step=.25,
            max_model_calls=30)

    def chem(self, candidate, context):
        self.counts['chem'] += 1
        self.assertIs(type(candidate.payload), JointEndpointCandidate)
        return ChemistryAssessment(True)

    def proxy(self, candidate, context):
        self.counts['proxy'] += 1
        return ProxyAssessment(.7, .6)

    def run_search(self, **overrides):
        kwargs = dict(catalog=self.catalog, model=self.model, context=self.context,
                      coordinate_frame='declared-target-frame', score_affecting_extra=b'providers-v1',
                      make_attempt=lambda g, p, n: self.global_attempt(),
                      plan=lambda g, p: GenerationPlan((), ()), generations=1,
                      population_target=1, parent_target=0, max_attempts=1,
                      max_completed_scores=1, max_initial_evaluations=0,
                      chemistry=self.chem, proxy=self.proxy)
        kwargs.update(overrides)
        return run_joint_search(**kwargs)

    def sample(self, tokens=None, x=None, **changes):
        value = JointSample(self.tokens.clone() if tokens is None else tokens,
                            self.x.clone() + 1 if x is None else x, (), (), 1,
                            'euler', .25, 30, 7, torch.tensor([1], dtype=torch.uint8),
                            torch.tensor([2], dtype=torch.uint8), 1.)
        return replace(value, **changes)

    def decode(self, sample):
        return decode_joint_sample(self.catalog, sample, mode='glob',
            coordinate_unit='angstrom', coordinate_frame='declared-target-frame')

    def test_global_uses_real_joint_sampler_and_scored_artifact(self):
        result = self.run_search()
        self.assertEqual(len(result.search.population), 1)
        self.assertEqual(self.counts, {'chem': 1, 'proxy': 1})
        first = self.model.calls[0]
        self.assertEqual(first[0], (self.layout.residue_mask_token,) * 2
                         + (self.layout.closure_mask_token,))
        self.assertEqual(first[2], 'glob')
        sample = result.attempts[0].sample
        self.assertEqual(len(sample.events), self.layout.num_tokens)
        self.assertGreater(len(set(tokens for tokens, _, _ in self.model.calls)), 1)
        candidate = result.artifacts.lookup(result.search.population[0])
        self.assertEqual(candidate.tokens, (0, 0, 0))
        self.assertLess(len(candidate.coords), len(sample.x))
        self.assertTrue(torch.allclose(sample.x, torch.ones_like(sample.x)))
        self.assertEqual(result.search.score_calls, 1)

    def test_repair_real_sampler_fixed_tokens_all_retained_positions_move(self):
        spec = self.repair_attempt()
        result = self.run_search(make_attempt=lambda *args: spec)
        sample = result.attempts[0].sample
        self.assertEqual(sample.events, ())
        self.assertEqual(tuple(sample.tokens.tolist()), (0, 0, 0))
        self.assertTrue(all(tokens == (0, 0, 0) and mode == 'repair'
                            for tokens, _, mode in self.model.calls))
        self.assertTrue(torch.equal(sample.x, torch.ones_like(sample.x)))
        self.assertTrue(torch.equal(spec.initial_x, self.x))

    def test_real_torch_joint_model_connects_to_repair_search_without_training(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            model = TorchJointFlow(self.catalog, hidden=4, num_target_elements=1,
                                   num_target_residues=1, coordinate_scale=5.,
                                   length_eps=1e-6, area_eps=1e-6, volume_eps=1e-6)
        model.bind_target_encoding(target_elements={'C': 0}, target_residues={'GLY': 0},
                                   coordinate_unit='angstrom')
        before = tuple(p.detach().clone() for p in model.parameters())
        spec = replace(self.repair_attempt(), initial_x=torch.arange(self.x.numel()).reshape_as(self.x).float() / 10.)
        result = self.run_search(model=model, make_attempt=lambda *args: spec)
        self.assertEqual(result.attempts[0].sample.model_calls, 4)
        self.assertTrue(torch.isfinite(result.attempts[0].sample.x).all())
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, model.parameters())))
        self.assertEqual(len(result.search.population), 1)

    def test_invalid_endpoint_records_failure_and_never_scores(self):
        bad = self.sample(tokens=torch.tensor([1, 0, 0]))
        with patch('cyclopeptide.evolution.joint_search.sample_joint_flow', return_value=bad):
            result = self.run_search()
        self.assertEqual(result.search.generations[0].attempts[0].status, 'proposal_failed')
        self.assertIn('invalid joint endpoint', result.attempts[0].failure)
        self.assertIs(result.attempts[0].sample, bad)
        self.assertEqual(self.counts, {'chem': 0, 'proxy': 0})
        self.assertFalse(result.search.population)

    def test_chemistry_rejection_skips_proxy_and_artifact_population(self):
        result = self.run_search(chemistry=lambda *args: ChemistryAssessment(False, 'bad bond geometry'))
        self.assertFalse(result.search.population)
        self.assertEqual(self.counts['proxy'], 0)
        self.assertEqual(result.search.generations[0].attempts[0].status, 'score_failed')
        self.assertFalse(result.attempts[0].report.chemistry.admitted)
        self.assertEqual(result.artifacts._items, {})

    def test_exact_cache_reuses_score_across_generations(self):
        with patch('cyclopeptide.evolution.joint_search.sample_joint_flow',
                   side_effect=lambda *args, **kwargs: self.sample()) as sampler:
            result = self.run_search(generations=2, population_target=0)
        self.assertEqual(sampler.call_count, 2)  # cache is scoring, NOT sampling budget
        self.assertEqual(result.search.score_calls, 1)
        self.assertEqual(result.search.score_cache_hits, 1)
        self.assertEqual(self.counts, {'chem': 1, 'proxy': 1})
        self.assertEqual(result.search.generations[1].attempts[0].status, 'cached')

    def test_failed_chemistry_is_cached_and_never_runs_proxy(self):
        calls = []
        def reject(*args):
            calls.append(1)
            return ChemistryAssessment(False, 'synthetic rejection')
        with patch('cyclopeptide.evolution.joint_search.sample_joint_flow',
                   side_effect=lambda *args, **kwargs: self.sample()):
            result = self.run_search(generations=2, chemistry=reject)
        self.assertEqual(calls, [1])
        self.assertEqual(result.search.score_cache_hits, 1)
        self.assertEqual(result.search.generations[1].attempts[0].status, 'cached_failure')
        self.assertEqual(self.counts['proxy'], 0)

    def test_context_payload_versions_and_extra_change_identity(self):
        candidate = self.decode(self.sample())
        def identify(context, extra=b'providers-v1'):
            return identify_joint_candidate(candidate, context=context, score_affecting_extra=extra)
        base = identify(self.context)
        for changed in (replace(self.context, identity=b'target-b'),
                        replace(self.context, payload={'target': ((9., 2., 3.),)}),
                        replace(self.context, chemistry_version='chem-v2'),
                        replace(self.context, proxy_version='proxy-v2')):
            self.assertEqual(identify(changed).graph_key, base.graph_key)
            self.assertNotEqual(identify(changed).identity, base.identity)
        self.assertNotEqual(identify(self.context, b'providers-v2'), base)

    def test_joint_identity_v2_namespaces_and_exact_float_snapshot(self):
        candidate = self.decode(self.sample())
        def identify(value):
            return identify_joint_candidate(value, context=self.context, score_affecting_extra=b'x')
        original = identify(candidate)
        self.assertTrue(original.graph_key.startswith('joint-ordered-graph.v2:sha256:'))
        self.assertTrue(original.conformation_key.startswith('joint-endpoint.v2:sha256:'))
        self.assertEqual(json.loads(original.identity)['schema'], 'cyclopeptide.joint-endpoint-identity.v2')
        zero = replace(candidate, coords=((0., 1., 1.),) + candidate.coords[1:])
        negative_zero = replace(zero, coords=((-0., 1., 1.),) + zero.coords[1:])
        self.assertEqual(identify(zero).graph_key, identify(negative_zero).graph_key)
        self.assertNotEqual(identify(zero).identity, identify(negative_zero).identity)
        graph_changed = replace(candidate.graph, atoms=(replace(candidate.graph.atoms[0],
                                unit_template='GLY-declared-other'),) + candidate.graph.atoms[1:])
        self.assertNotEqual(identify(replace(candidate, graph=graph_changed)).graph_key, original.graph_key)

    def test_identity_v2_accepts_non_bmp_and_rejects_surrogate_strings(self):
        candidate = self.decode(self.sample())
        def identify(value=candidate, context=self.context):
            return identify_joint_candidate(value, context=context, score_affecting_extra=b'x')
        valid = identify(context=replace(self.context, payload={'label': '\U0001f9ec'}))
        self.assertIn('\U0001f9ec'.encode('utf8'), valid.identity)
        for text in ('\ud800', '\udfff', '\ud83e\uddec'):
            with self.subTest(text=repr(text)):
                for context in (replace(self.context, payload={'label': text}),
                                replace(self.context, payload={text: 'label'}),
                                replace(self.context, version=text)):
                    with self.assertRaises(UnicodeEncodeError):
                        identify(context=context)
                with self.assertRaises(UnicodeEncodeError):
                    identify(replace(candidate, coordinate_frame=text))

    def test_identity_revalidates_exact_score_context_contract(self):
        candidate = self.decode(self.sample())
        context = replace(self.context)
        object.__setattr__(context, 'identity', b'')
        with self.assertRaisesRegex(ValueError, 'context identity'):
            identify_joint_candidate(candidate, context=context, score_affecting_extra=b'x')
        class ExtendedContext(ScoreContext):
            pass
        extended = ExtendedContext(b'x', 'v', 'angstrom', 'chem', 'proxy', {})
        with self.assertRaisesRegex(TypeError, 'exact ScoreContext'):
            identify_joint_candidate(candidate, context=extended, score_affecting_extra=b'x')

    def test_isolated_import_does_not_require_legacy_identity_or_unicode_modules(self):
        code = '\n'.join([
            'import importlib.abc, sys',
            'blocked = {"cyclopeptide.evolution.candidate_identity", "cyclopeptide._unicode"}',
            'class RejectLegacy(importlib.abc.MetaPathFinder):',
            '    def find_spec(self, fullname, path=None, target=None):',
            '        if fullname in blocked:',
            '            raise ModuleNotFoundError("unexpected legacy dependency: " + fullname)',
            'sys.meta_path.insert(0, RejectLegacy())',
            'sys.path.insert(0, sys.argv[1])',
            'import cyclopeptide.evolution.joint_search',
            'assert not blocked.intersection(sys.modules)',
            'print("isolated joint import passed")',
        ])
        result = subprocess.run([sys.executable, '-c', code,
                                 str(Path(__file__).resolve().parents[1] / 'src')],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.strip(), 'isolated joint import passed')

    def test_ghost_coordinates_do_not_change_chemical_or_score_identity(self):
        a = self.sample()
        b = self.sample()
        active = set(self.catalog.decode_endpoint((0, 0, 0)).slot_indices)
        ghost = next(i for i in range(len(b.x)) if i not in active)
        b.x[ghost] = torch.tensor([99., 98., 97.])
        ca, cb = self.decode(a), self.decode(b)
        self.assertEqual(ca, cb)
        self.assertEqual(identify_joint_candidate(ca, context=self.context, score_affecting_extra=b'x'),
                         identify_joint_candidate(cb, context=self.context, score_affecting_extra=b'x'))

    def test_parent_builder_receives_scored_candidates_not_legacy_results(self):
        seen = []
        def plan(g, population):
            return GenerationPlan((), tuple(((item.candidate,), .5) for item in population))
        def build(g, parents, n):
            seen.append(parents)
            return self.global_attempt() if g == 0 else self.repair_attempt()
        result = self.run_search(generations=2, parent_target=1, plan=plan, make_attempt=build)
        self.assertEqual(seen[0], ())
        self.assertEqual(len(seen[1]), 1)
        self.assertIs(type(seen[1][0]), JointEndpointCandidate)
        parent = result.search.generations[1].parents[0]
        self.assertEqual(result.artifacts.lookup(parent), seen[1][0])

    def test_initial_candidates_are_scored_before_population_or_parent_access(self):
        initial = self.decode(self.sample())
        result = self.run_search(initial=(initial, initial), max_attempts=0,
                                 max_initial_evaluations=1)
        self.assertEqual(self.counts, {'chem': 1, 'proxy': 1})
        self.assertEqual(len(result.initial_reports), 1)
        self.assertEqual(result.initial_evaluations, 1)
        self.assertEqual(len(result.search.population), 1)
        self.assertEqual(result.search.score_calls, 0)  # documented initial accounting
        self.assertEqual(result.artifacts.lookup(result.search.population[0]), initial)

    def test_initial_budget_is_required_exact_nonnegative_int(self):
        parameter = inspect.signature(run_joint_search).parameters['max_initial_evaluations']
        self.assertIs(parameter.default, inspect.Parameter.empty)
        for bad in (True, False, -1, 1., None):
            with self.subTest(budget=bad):
                with self.assertRaisesRegex(ValueError, 'max_initial_evaluations'):
                    self.run_search(max_initial_evaluations=bad)
        self.assertEqual(self.counts, {'chem': 0, 'proxy': 0})
        self.assertEqual(self.model.calls, [])

    def test_initial_zero_budget_rejects_nonempty_before_any_callbacks(self):
        initial = self.decode(self.sample())
        invoked = []
        with self.assertRaisesRegex(ValueError, 'initial evaluation budget exceeded'):
            self.run_search(initial=(initial,), max_initial_evaluations=0,
                plan=lambda *args: invoked.append('plan'),
                make_attempt=lambda *args: invoked.append('builder'))
        self.assertEqual(invoked, [])
        self.assertEqual(self.counts, {'chem': 0, 'proxy': 0})
        self.assertEqual(self.model.calls, [])

    def test_initial_over_budget_rejects_entire_batch_before_provider_calls(self):
        first = self.decode(self.sample())
        second = replace(first, metadata=b'different-score-affecting-metadata')
        with self.assertRaisesRegex(ValueError, 'unique initial identities exceed limit'):
            self.run_search(initial=(first, first, second), max_initial_evaluations=1)
        self.assertEqual(self.counts, {'chem': 0, 'proxy': 0})
        self.assertEqual(self.model.calls, [])

    def test_initial_budget_exact_boundary_counts_admitted_and_rejected_unique_identities(self):
        first = self.decode(self.sample())
        rejected = replace(first, metadata=b'reject')
        def chemistry(candidate, context):
            self.counts['chem'] += 1
            return ChemistryAssessment(candidate.payload.metadata != b'reject',
                                        'synthetic rejection' if candidate.payload.metadata else '')
        result = self.run_search(initial=(first, rejected, first, rejected),
                                 max_initial_evaluations=2, max_attempts=0, chemistry=chemistry)
        self.assertEqual(self.counts, {'chem': 2, 'proxy': 1})
        self.assertEqual(result.initial_evaluations, 2)
        self.assertEqual(len(result.initial_reports), 2)
        self.assertFalse(result.initial_reports[1].chemistry.admitted)
        self.assertEqual(result.search.score_calls, 0)
        self.assertEqual(len(result.search.population), 1)

    def test_initial_empty_accepts_zero_budget_without_evaluation(self):
        result = self.run_search(max_initial_evaluations=0, max_attempts=0)
        self.assertEqual(result.initial_evaluations, 0)
        self.assertEqual(result.initial_reports, ())
        self.assertEqual(self.counts, {'chem': 0, 'proxy': 0})

    def test_initial_whole_batch_is_validated_before_any_evaluation(self):
        valid = self.decode(self.sample())
        invalid = replace(valid, coordinate_frame='different-frame')
        with self.assertRaisesRegex(ValueError, 'units/frame'):
            self.run_search(initial=(valid, invalid), max_initial_evaluations=2)
        self.assertEqual(self.counts, {'chem': 0, 'proxy': 0})

    def test_real_model_requires_bound_target_encoding_before_providers(self):
        model = TorchJointFlow(self.catalog, hidden=4, num_target_elements=1,
                               num_target_residues=1, coordinate_scale=5.,
                               length_eps=1e-6, area_eps=1e-6, volume_eps=1e-6)
        with self.assertRaisesRegex(ValueError, 'bound target encoding'):
            self.run_search(model=model, initial=(self.decode(self.sample()),),
                             max_initial_evaluations=1)
        self.assertEqual(self.counts, {'chem': 0, 'proxy': 0})

    def test_real_model_binding_units_must_match_context(self):
        model = TorchJointFlow(self.catalog, hidden=4, num_target_elements=1,
                               num_target_residues=1, coordinate_scale=5.,
                               length_eps=1e-6, area_eps=1e-6, volume_eps=1e-6)
        model.bind_target_encoding(target_elements={'C': 0}, target_residues={'GLY': 0})
        with self.assertRaisesRegex(ValueError, 'coordinate unit differs'):
            self.run_search(model=model, context=replace(self.context, units='nanometer'))
        self.assertEqual(self.counts, {'chem': 0, 'proxy': 0})

    def test_real_model_target_encoding_mutation_by_provider_is_detected(self):
        model = TorchJointFlow(self.catalog, hidden=4, num_target_elements=1,
                               num_target_residues=1, coordinate_scale=5.,
                               length_eps=1e-6, area_eps=1e-6, volume_eps=1e-6)
        model.bind_target_encoding(target_elements={'C': 0}, target_residues={'GLY': 0})
        def mutate(*args):
            model._target_encoding['target_elements'] = {'N': 0}
            return ChemistryAssessment(True)
        with self.assertRaisesRegex(ValueError, 'model target encoding/metadata changed'):
            self.run_search(model=model, initial=(self.decode(self.sample()),),
                             max_initial_evaluations=1, chemistry=mutate)
        self.assertEqual(self.counts['proxy'], 0)

    def test_repair_child_graph_mismatch_is_configuration_error(self):
        spec = self.repair_attempt()
        graph = replace(spec.child_graph, bonds=spec.child_graph.bonds[:-1])
        with self.assertRaisesRegex(ValueError, 'child graph'):
            self.run_search(make_attempt=lambda *args: replace(spec, child_graph=graph))
        self.assertEqual(self.model.calls, [])

    def test_invalid_declared_repair_tokens_propagate_not_candidate_failure(self):
        spec = replace(self.repair_attempt(), child_tokens=torch.tensor([1, 0, 0]))
        with self.assertRaises(InvalidJointEndpoint):
            self.run_search(make_attempt=lambda *args: spec)

    def test_sampler_cannot_change_declared_repair_tokens(self):
        spec = self.repair_attempt()
        with patch('cyclopeptide.evolution.joint_search.sample_joint_flow',
                   return_value=self.sample(tokens=torch.tensor([0, 0, 1]))):
            with self.assertRaisesRegex(ValueError, 'fixed child tokens'):
                self.run_search(make_attempt=lambda *args: spec)
        self.assertEqual(self.counts['chem'], 0)

    def test_provider_mutation_of_declared_repair_tokens_is_detected(self):
        spec = self.repair_attempt()
        def mutate(*args):
            spec.child_tokens[0] = 1
            return ChemistryAssessment(True)
        with self.assertRaisesRegex(ValueError, 'declared joint attempt changed'):
            self.run_search(make_attempt=lambda *args: spec, chemistry=mutate)
        self.assertEqual(self.counts['proxy'], 0)

    def test_completed_sample_cannot_be_rewritten_by_scoring_callback(self):
        sample = self.sample()
        def mutate(*args):
            sample.x[0, 0] = 10.
            return ChemistryAssessment(True)
        with patch('cyclopeptide.evolution.joint_search.sample_joint_flow', return_value=sample):
            with self.assertRaisesRegex(ValueError, 'completed joint sample changed'):
                self.run_search(chemistry=mutate)
        self.assertEqual(self.counts['proxy'], 0)

    def test_mutated_score_context_blocks_scoring_and_cache(self):
        def mutate(*args):
            self.context.payload['target'] = ((99., 2., 3.),)
            return ChemistryAssessment(True)
        with self.assertRaisesRegex(ValueError, 'score context changed'):
            self.run_search(chemistry=mutate)
        self.assertEqual(self.counts['proxy'], 0)

    def test_numerical_and_provider_errors_propagate(self):
        with patch('cyclopeptide.evolution.joint_search.sample_joint_flow',
                   side_effect=ValueError('nonfinite velocity')):
            with self.assertRaisesRegex(ValueError, 'nonfinite velocity'):
                self.run_search()
        def broken(*args):
            raise RuntimeError('provider unavailable')
        with self.assertRaisesRegex(RuntimeError, 'provider unavailable'):
            self.run_search(proxy=broken)

    def test_explicit_candidate_failure_is_recorded(self):
        def failed(*args):
            raise CandidateFailure('no compatible child edit')
        result = self.run_search(make_attempt=failed)
        self.assertEqual(result.attempts[0].failure, 'no compatible child edit')
        self.assertEqual(result.search.generations[0].attempts[0].status, 'proposal_failed')

    def test_real_sampler_budget_error_propagates(self):
        with self.assertRaises(ModelCallBudgetExceeded):
            self.run_search(make_attempt=lambda *args: replace(self.global_attempt(), max_model_calls=0))
        self.assertEqual(self.model.calls, [])

    def test_nonfinite_ghost_and_unfinished_samples_are_not_terminal_rejections(self):
        sample = self.sample()
        sample.x[-1, 0] = float('nan')
        with self.assertRaises(ValueError):
            self.decode(sample)
        with self.assertRaisesRegex(ValueError, 'time one'):
            self.decode(replace(self.sample(), final_time=.9))


if __name__ == '__main__':
    unittest.main()
