"""CPU synthetic data-flow test, not a blind test or a molecular benchmark.

The train/validation repair records are endpoint-derived reconstruction diagnostics.
The independently authored toy inference start and reference are not derived from
those records. The toy labels, geometry scores, hashes and review states are local
synthetic test declarations, not external provenance or evidence of binding.
The score ledger authorizes only score callbacks, not proposal generation, training,
or distance calculations; no unmeasured physical costs are asserted.
"""
import hashlib
import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'methods/ringweave/src'))

AVAILABLE = (importlib.util.find_spec('torch') is not None and
             importlib.util.find_spec('safetensors') is not None)

from ringweave.chemistry.expansion import Atom, AtomGraph, Bond
from evaluation.src.aggregation.ensemble_ledger import audit_ensemble, validate_manifests
from analysis.bridges.fixed_frame_records import fixed_frame_records
from ringweave.evolution.attempt_ledger import AttemptLedger, State
from ringweave.evolution.conformer_dedup import Conformer, LabelledGraph
from ringweave.evolution.generation import Proposal, ScoreAuthorizations
from ringweave.evolution.search import GenerationPlan, run_search
from ringweave.flow.split_scoped_loading import ManifestEntry
from ringweave.scoring.geometry import GeometryParameters, score_geometry
from test_torch_training import example

if AVAILABLE:
    import torch
    from ringweave.inference.fixed_graph import generate_fixed_graph
    from ringweave.flow.scoped_training import train_scoped_torch_velocity
    from ringweave.flow.torch_adapter import TorchVelocityAdapter
    from ringweave.training.model_artifact import export_trained_velocity, load_trained_velocity


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


@unittest.skipUnless(AVAILABLE, 'optional torch and safetensors required')
class SyntheticTrainingInferenceChain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_scoped_train_loaded_generation_budget_distance_and_ledger(self):
        # Only synthetic source IDs; no test body may be requested.
        manifest = (ManifestEntry('synth-train', 'parent-train', 'train'),
                    ManifestEntry('synth-val', 'parent-val', 'val'),
                    ManifestEntry('synth-test', 'parent-test', 'test'))
        train_val = {'synth-train': example('synth-train', 'parent-train', .1),
                     'synth-val': example('synth-val', 'parent-val', .3)}
        fetched = []
        def fetch(source):
            fetched.append(source)
            if source == 'synth-test':
                raise AssertionError('synthetic test body is forbidden')
            return train_val[source]

        result = train_scoped_torch_velocity(
            manifest, fetcher=fetch, pair_seed=17, replicas=1,
            element_types={'C': 2, 'N': 0, 'O': 1}, bond_types={1.: 0},
            alpha=.8, epochs=2, learning_rate=.02, seed=12, hidden=8)
        self.assertEqual(fetched, ['synth-train', 'synth-val'])
        self.assertEqual(len(result.val), 3)  # epoch zero plus two updates
        self.assertEqual(result.best_epoch, min(range(len(result.val)),
                                                key=lambda i: result.val[i].total))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'velocity.safetensors'
            artifact_manifest = {'source': 'synthetic-only', 'purpose': 'test-inference', 'version': 1}
            expected_manifest = json.loads(canonical(artifact_manifest))
            trusted_digest = export_trained_velocity(path, result=result, manifest=artifact_manifest)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), trusted_digest)
            loaded = load_trained_velocity(path, sha256=trusted_digest,
                                            expected_manifest=expected_manifest)
            self.assertEqual(loaded.best_epoch, result.best_epoch)
            self.assertEqual(loaded.manifest, expected_manifest)
            self.assertFalse(loaded.model.training)
            for original, restored in zip(result.best_model.parameters(), loaded.model.parameters(), strict=True):
                self.assertTrue(torch.equal(original, restored))
            adapter = TorchVelocityAdapter(loaded.model, element_types=dict(loaded.element_types),
                                           bond_types=dict(loaded.bond_types))
            original_adapter = TorchVelocityAdapter(result.best_model,
                element_types=dict(result.element_types), bond_types=dict(result.bond_types))

            # Explicit fixed C-N-C toy chain; start, target, and references are
            # independently defined here, not copied from any PairRecord/endpoint.
            graph = AtomGraph(tuple(Atom(i, 'toy', str(i), element, 0, '', '', 'T')
                                    for i, element in enumerate(('C', 'N', 'C'))),
                              (Bond(0, 1, 1., 'unit', 'unit'), Bond(1, 2, 1., 'unit', 'unit')))
            numbered = LabelledGraph(('C', 'N', 'C'), ((0, 1, 'single'), (1, 2, 'single')), True)
            starts = (((-.8, .2, .1), (.1, .4, .2), (1.2, -.1, .1)),
                      ((-.6, -.3, .2), (.2, .1, -.2), (1.4, .3, .1)))
            target = ((0., 3., 1.), (2., 4., 1.))
            condition_data = {'mode': 'glob', 'target_coordinates': target, 'interface_indices': (0, 1)}
            references = (((-1., 0., 0.), (0., 0., 0.), (1., 0., 0.)),
                          ((-1., 1., 0.), (0., 1., 0.), (1., 1., 0.)))
            params = GeometryParameters(2., 1., 1., 1., 1., 1., 1., 1., 1.)
            bonds = ((0, 1, 1.), (1, 2, 1.))
            def make_generated(start, velocity):
                def validate(coords, condition):
                    velocity.validate_start(coords, condition)
                    return True
                return generate_fixed_graph(graph=graph, start=start, condition_data=condition_data,
                    velocity=velocity, steps=2, method='euler',
                    graph_admission=lambda actual: actual == graph, condition_validator=validate)

            # This extra verification inference is not part of either search budget.
            before = make_generated(starts[0], original_adapter)
            after = make_generated(starts[0], adapter)
            self.assertEqual((before.graph, before.coordinates), (after.graph, after.coordinates))
            self.assertEqual(after.graph, graph)

            # Two prespecified slots per method, one scorer authorization each.
            # The baseline emits each input without flow; it is not a claimed model.
            methods = ('baseline', 'loaded')
            outputs, observations, searches = {}, [], {}
            graph_description = {'labels': numbered.labels, 'edges': numbered.edges}
            for method in methods:
                ledger = AttemptLedger(2)
                ids = tuple('score-' + method + '-' + str(i) for i in (1, 2))
                calls, attempts, by_identity, scored_by_key, by_attempt = [], [], {}, {}, {}
                def candidate_identity(coordinates):
                    return canonical({'graph': graph_description, 'coordinates': coordinates,
                                      'target': target, 'bonds': bonds,
                                      'params': list(params.__dict__.values())})
                def propose(generation, parents, attempt):
                    self.assertEqual(parents, ())
                    attempts.append(attempt)
                    start = starts[attempt - 1]
                    if method == 'loaded':
                        bound = make_generated(start, adapter)
                        self.assertEqual(bound.graph, graph)
                        coordinates = bound.coordinates
                    else:
                        coordinates = start
                    output_id = method + '-' + str(attempt)
                    # Include all fixed candidate and scoring inputs, not just IDs.
                    identity = candidate_identity(coordinates)
                    self.assertNotIn(identity, by_identity)
                    by_identity[identity] = (output_id, coordinates)
                    self.assertNotIn(attempt, by_attempt)
                    by_attempt[attempt] = (output_id, coordinates, identity)
                    return Proposal('toy-graph', output_id, identity)
                def score(proposal):
                    self.assertNotIn(proposal.key, scored_by_key)
                    output_id, coordinates = by_identity[proposal.identity]
                    self.assertEqual(proposal.key, ('toy-graph', output_id))
                    self.assertEqual(proposal.identity, candidate_identity(coordinates))
                    calls.append(proposal.key)
                    measured = score_geometry(coordinates, target, bonds, params)
                    scores = (measured.interface, measured.geometry)
                    scored_by_key[proposal.key] = (proposal.identity, scores)
                    return scores
                search = run_search([], generations=1, population_target=2, parent_target=0,
                    max_attempts=2, max_completed_scores=2,
                    plan=lambda generation, population: GenerationPlan((), ()),
                    propose=propose, score=score,
                    score_authorizations=ScoreAuthorizations(ledger, 'toy-geometry-only', ids))
                searches[method] = search
                self.assertEqual(attempts, [1, 2])
                self.assertEqual((search.score_calls, search.score_cache_hits, search.score_failures), (2, 0, 0))
                self.assertEqual(len(calls), 2)
                self.assertEqual([a.status for a in search.generations[0].attempts], ['scored', 'scored'])
                self.assertEqual((ledger.counts().consumed, ledger.counts().success), (2, 2))
                self.assertTrue(all(ledger.lookup(i).state is State.SUCCESS for i in ids))
                self.assertEqual(len(search.population), 2)
                # Match retained individuals by key, not population/call order.
                # This checks recorded data flow, not the scorer's mathematics.
                rows = []
                self.assertEqual(set(scored_by_key), {item.key for item in search.population})
                for individual in search.population:
                    recorded_identity, recorded_scores = scored_by_key[individual.key]
                    self.assertEqual(individual.identity, recorded_identity)
                    output_id, coordinates = by_identity[recorded_identity]
                    self.assertEqual(individual.key, ('toy-graph', output_id))
                    self.assertEqual(recorded_identity, candidate_identity(coordinates))
                    self.assertEqual((individual.candidate.interface, individual.candidate.geometry),
                                     recorded_scores)
                    rows.append((output_id, coordinates))
                outputs[method] = rows
                # Slot order follows actual proposal attempts, independently of
                # the retained population's order used for the column axis.
                slots = []
                self.assertEqual(set(by_attempt), {1, 2})
                for attempt in (1, 2):
                    output_id, coordinates, identity = by_attempt[attempt]
                    self.assertEqual(output_id, method + '-' + str(attempt))
                    self.assertEqual(search.generations[0].attempts[attempt - 1].number, attempt)
                    self.assertEqual(search.generations[0].attempts[attempt - 1].key,
                                     ('toy-graph', output_id))
                    self.assertEqual(scored_by_key[('toy-graph', output_id)][0], identity)
                    self.assertEqual((output_id, coordinates), by_identity[identity])
                    snapshot = digest({'graph': graph_description, 'coordinates': coordinates})
                    slots.append([{'id': 'run-' + output_id, 'status': 'ok', 'elapsed_ms': None,
                        'outputs': [{'id': output_id, 'raw_sha256': snapshot, 'final_sha256': snapshot,
                                     'reconstruction': 'not_required', 'filter': 'not_required',
                                     'selection': 'selected'}]}])
                    self.assertEqual(slots[attempt - 1][0]['id'], 'run-' + method + '-' + str(attempt))
                    self.assertEqual(slots[attempt - 1][0]['outputs'][0]['id'], output_id)
                observations.append({'case': 'toy-case', 'method': method, 'review': 'accepted',
                                     'slots': slots, 'columns': [key for key, _ in rows]})

            reference_ids = ['ref-1', 'ref-2']
            reference_records = [Conformer('toy-graph', key, numbered, coords)
                                 for key, coords in zip(reference_ids, references, strict=True)]
            inventory = [{'case': 'toy-case', 'review': 'accepted', 'items': [
                {'id': key, 'sha256': digest({'graph': graph_description, 'coordinates': coords})}
                for key, coords in zip(reference_ids, references, strict=True)]}]
            plan = {'schema': 'ensemble-ledger/v1', 'evidence': 'synthetic', 'benchmark': 'toy',
                    'split_sha256': digest([[m.source_id, m.parent_id, m.split] for m in manifest]),
                    'metric': 'fixed-distance', 'metric_version': 'v1', 'unit': 'toy-unit',
                    'threshold': 1., 'budget_basis': 'uniform', 'input_policy': 'independent-toy',
                    'methods': [{'name': m, 'version': 'v1', 'processing': 'none',
                                 'run_sha256': digest({'method': m, 'outputs': outputs[m]})} for m in methods],
                    'baseline': 'baseline', 'cases': [{'id': 'toy-case', 'slots': 2}]}
            validate_manifests(plan, inventory, observations)
            matrices, pair_rows, independent_metrics = [], [], {}
            for method in methods:
                obs = [Conformer('toy-graph', key, numbered, coords) for key, coords in outputs[method]]
                mat, pairs = fixed_frame_records('toy-case', method, reference_ids,
                    [x[0] for x in outputs[method]], reference_records, obs,
                    max_references=2, max_observations=2, max_cells=4, max_nodes=3,
                    max_attempts=100, max_pair_atom_permutations=100)
                self.assertEqual(mat['rows'], reference_ids)
                self.assertEqual(mat['columns'], observations[methods.index(method)]['columns'])
                # Separate matrix from coordinates and the complete toy symmetry group;
                # neither records nor reported distances enter this calculation.
                independent = []
                for reference in references:
                    row = []
                    for _, coords in outputs[method]:
                        distances = [math.sqrt(math.fsum((reference[k][d] - coords[perm[k]][d]) ** 2
                                      for k in range(3) for d in range(3)) / 3)
                                     for perm in ((0, 1, 2), (2, 1, 0))]
                        row.append(min(distances))
                    independent.append(row)
                reference_min = [min(row) for row in independent]
                observed_min = [min(independent[i][j] for i in range(len(independent)))
                                for j in range(len(outputs[method]))]
                threshold = plan['threshold']
                independent_metrics[method] = {
                    'cov_r': sum(x <= threshold for x in reference_min) / len(reference_min),
                    'mat_r': math.fsum(reference_min) / len(reference_min),
                    'cov_p': sum(x <= threshold for x in observed_min) / len(observed_min),
                    'mat_p': math.fsum(observed_min) / len(observed_min),
                }
                for i, reference in enumerate(references):
                    self.assertEqual(pairs[i]['reference'], reference_ids[i])
                    for j, (key, _) in enumerate(outputs[method]):
                        value = mat['distances'][i][j]
                        self.assertAlmostEqual(value, independent[i][j], places=12)
                        self.assertEqual(pairs[i]['cells'][j], [key, 'ok', value])
                matrices.append(mat)
                pair_rows.extend(pairs)
            measured_digest = digest({'matrices': matrices, 'pairs': pair_rows})
            def header(kind):
                return {'schema': 'ensemble-' + kind + '/v1', 'manifest_id': None,
                        'measurement_sha256': measured_digest, 'metric': plan['metric'],
                        'metric_version': plan['metric_version'], 'unit': plan['unit']}
            report = audit_ensemble(plan, inventory, observations,
                [header('matrices'), *matrices], [header('pairs'), *pair_rows], manifest_id=None)
            # model_runs describes only the offline summarizer, not upstream inference.
            self.assertTrue(report['diagnostic_only'])
            self.assertEqual(report['model_runs'], 0)
            self.assertFalse(report['project_model_evaluated'])
            self.assertEqual(report['measurement_sha256'], measured_digest)
            for method in methods:
                detail = report['cases'][0][method]
                self.assertEqual(detail['flags'], [])
                self.assertEqual((detail['counts']['slots'], detail['counts']['executions'],
                                  detail['counts']['selected'], detail['counts']['pair_ok']), (2, 2, 2, 4))
                self.assertIsNone(detail['counts']['elapsed_ms_total'])
                for metric, expected in independent_metrics[method].items():
                    self.assertAlmostEqual(detail['metrics'][metric], expected, places=12)
                    endpoint = report['endpoints'][metric]
                    self.assertEqual((endpoint['n_eligible'], endpoint['n_common']), (1, 1))
                    for scope in ('observed', 'common'):
                        summary = endpoint['methods'][method][scope]
                        self.assertEqual(summary['n'], 1)
                        self.assertAlmostEqual(summary['mean'], expected, places=12)
                        self.assertAlmostEqual(summary['median'], expected, places=12)
            # Independent hand-derived anchors for this exact no-flow toy case.
            for metric, expected in {'cov_r': 1., 'mat_r': .6166762372785568,
                                     'cov_p': 1., 'mat_p': .40414518843273806}.items():
                self.assertAlmostEqual(independent_metrics['baseline'][metric], expected, places=12)
            # These one-case diagnostics do not establish inferential performance.
            for metric in ('cov_r', 'mat_r', 'cov_p', 'mat_p'):
                paired = report['endpoints'][metric]['paired_vs_baseline']['loaded']
                expected_delta = independent_metrics['loaded'][metric] - independent_metrics['baseline'][metric]
                self.assertEqual((paired['planned'], paired['n'], paired['missing']), (1, 1, 0))
                self.assertAlmostEqual(paired['estimate'], expected_delta, places=12)
                self.assertAlmostEqual(paired['mean'], expected_delta, places=12)
                self.assertAlmostEqual(paired['median'], expected_delta, places=12)
                self.assertIsNone(paired['ci95'])


if __name__ == '__main__':
    unittest.main()