"""Pure synthetic tests; no provenance or chemical validity is inferred."""
import unittest
from unittest.mock import patch

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'methods/ringweave/src'))

from analysis.bridges import fixed_frame_records as bridge
from evaluation.src.aggregation.ensemble_ledger import audit_ensemble, validate_manifests
from ringweave.evolution.conformer_dedup import Conformer, LabelledGraph, EnumerationBudgetExceeded

LIMITS = dict(max_references=8, max_observations=8, max_cells=64, max_nodes=8,
              max_attempts=1000, max_pair_atom_permutations=10000)
H = 'a' * 64


def graph():
    return LabelledGraph(('a',), (), True)


def conformer(key, x, g=None, graph_key='g'):
    return Conformer(graph_key, key, g or graph(), ((x, 0, 0),))


def call(refids, obsids, refs, obs, **kwargs):
    return bridge.fixed_frame_records('case1', 'A', refids, obsids, refs, obs,
                                      **dict(LIMITS, **kwargs))


def plan():
    return dict(schema='ensemble-ledger/v1', evidence='synthetic', benchmark='bench',
                split_sha256=H, metric='fixed-distance', metric_version='v1', unit='unit',
                threshold=1, budget_basis='uniform', input_policy='synthetic',
                methods=[dict(name=m, version='v1', processing='none', run_sha256=H)
                         for m in ('A', 'B')], baseline='A', cases=[dict(id='case1', slots=1)])


def observation(method, ids):
    outputs = [dict(id=i, raw_sha256=H, final_sha256=H, reconstruction='not_required',
                    filter='not_required', selection='selected') for i in ids]
    return dict(case='case1', method=method, review='accepted',
                slots=[[dict(id='run1', status='ok', elapsed_ms=1, outputs=outputs)]], columns=list(ids))


def header(kind):
    return dict(schema='ensemble-' + kind + '/v1', manifest_id=None, measurement_sha256=H,
                metric='fixed-distance', metric_version='v1', unit='unit')


class FixedFrameRecordsTests(unittest.TestCase):
    def setUp(self):
        self.refs = [conformer('r1', 0), conformer('r2', 3)]
        self.obs = [conformer('o1', 1), conformer('o2', 4), conformer('o3', -2)]
        self.rids = ['r1', 'r2']
        self.oids = ['o1', 'o2', 'o3']

    def test_rectangular_ledger_and_metric(self):
        matrix, pairs = call(self.rids, self.oids, self.refs, self.obs)
        self.assertEqual(matrix['distances'], [[1, 4, 2], [2, 1, 5]])
        self.assertEqual((matrix['rows'], matrix['columns']), (self.rids, self.oids))
        for values, row, ref in zip(matrix['distances'], pairs, self.rids, strict=True):
            self.assertEqual(row['reference'], ref)
            for value, column, cell in zip(values, self.oids, row['cells'], strict=True):
                self.assertEqual(cell, [column, 'ok', value])
                self.assertIs(cell[2], value)
        inv = [dict(case='case1', review='accepted', items=[dict(id=x, sha256=H) for x in self.rids])]
        ob = [observation(m, self.oids) for m in ('A', 'B')]
        validate_manifests(plan(), inv, ob)
        mb, pb = bridge.fixed_frame_records('case1', 'B', self.rids, self.oids, self.refs, self.obs, **LIMITS)
        result = audit_ensemble(plan(), inv, ob, [header('matrices'), matrix, mb],
                                [header('pairs'), *pairs, *pb], manifest_id=None)
        for method in ('A', 'B'):
            self.assertEqual(result['cases'][0][method]['flags'], [])
            self.assertEqual(result['cases'][0][method]['metrics'],
                             dict(cov_r=1, mat_r=1, cov_p=2/3, mat_p=4/3))

    def test_preflight_errors_do_not_call_matrix(self):
        for rids, oids, refs, obs, extras in (
            ([], self.oids, [], self.obs, {}),
            (self.rids, [], self.refs, [], {}),
            (self.rids[::-1], self.oids, self.refs, self.obs, {}),
            (self.rids, self.oids[::-1], self.refs, self.obs, {}),
            (['r1', 'r1'], self.oids, self.refs, self.obs, {}),
            (self.rids, ['o1', 'o1', 'o3'], self.refs, self.obs, {}),
            (['r1'], self.oids, self.refs, self.obs, {}),
            (['bad id', 'r2'], self.oids, self.refs, self.obs, {}),
            (['x' * 81, 'r2'], self.oids, self.refs, self.obs, {}),
            (self.rids, self.oids, self.refs, self.obs, {'max_cells': 5}),
            (self.rids, self.oids, self.refs, self.obs, {'max_nodes': True}),
            (self.rids, self.oids, self.refs, [conformer('o1', 1, graph_key='other'), *self.obs[1:]], {}),
        ):
            with self.subTest(rids=rids, oids=oids, extras=extras), patch.object(bridge._fixed, 'fixed_frame_matrix') as compute:
                with self.assertRaises(ValueError):
                    call(rids, oids, refs, obs, **extras)
                compute.assert_not_called()
        for case, method in (('', 'A'), ('case1', 'bad method'), ('x' * 81, 'A')):
            with self.subTest(case=case, method=method), patch.object(bridge._fixed, 'fixed_frame_matrix') as compute:
                with self.assertRaises(ValueError):
                    bridge.fixed_frame_records(case, method, self.rids, self.oids, self.refs, self.obs, **LIMITS)
                compute.assert_not_called()

    def test_axis_shape_rejected_before_snapshot_or_compute(self):
        class HostileList(list):
            def __len__(self):
                raise AssertionError('subclass length must never be called')

        for refs, obs in ((self.refs[:1], self.obs),
                          (self.refs, self.obs[:1]),
                          (HostileList(self.refs), self.obs),
                          (self.refs, HostileList(self.obs)),
                          (None, self.obs), (self.refs, None)):
            with self.subTest(refs_type=type(refs), obs_type=type(obs)), \
                    patch.object(bridge._fixed, '_snapshot_axis') as snapshot, \
                    patch.object(bridge._fixed, 'fixed_frame_matrix') as compute:
                with self.assertRaises(ValueError):
                    call(self.rids, self.oids, refs, obs)
                snapshot.assert_not_called()
                compute.assert_not_called()

    def test_cross_axis_id_is_not_global_identity(self):
        matrix, pairs = call(['same'], ['same'], [conformer('same', 0)], [conformer('same', 2)])
        self.assertEqual(matrix['distances'], [[2]])
        self.assertEqual(pairs[0]['cells'], [['same', 'ok', 2]])

    def test_graph_and_stereo_assertion(self):
        with self.assertRaises(ValueError):
            LabelledGraph(('a',), (), False)
        other = LabelledGraph(('b',), (), True)
        with self.assertRaises(ValueError):
            call(self.rids, self.oids, self.refs, [conformer('o1', 1, other), *self.obs[1:]])
        # A True assertion is accepted, not independently verified by the bridge.
        self.assertEqual(call(['r1'], ['o1'], self.refs[:1], self.obs[:1])[0]['distances'], [[1]])

    def test_original_mutation_after_capture_does_not_change_calculation(self):
        original = bridge._fixed.fixed_frame_matrix
        def mutate_and_compute(refs, obs, **kwargs):
            object.__setattr__(self.refs[0], 'conformation_key', 'changed')
            object.__setattr__(self.refs[0], 'coordinates', ((99.0, 0.0, 0.0),))
            object.__setattr__(self.obs[0].graph, 'labels', ('changed',))
            self.rids[0] = 'changed'
            self.oids[0] = 'changed'
            return original(refs, obs, **kwargs)
        with patch.object(bridge._fixed, 'fixed_frame_matrix', side_effect=mutate_and_compute) as compute:
            matrix, pairs = call(self.rids, self.oids, self.refs, self.obs)
        self.assertEqual(compute.call_count, 1)
        self.assertEqual(matrix['rows'], ['r1', 'r2'])
        self.assertEqual(matrix['columns'], ['o1', 'o2', 'o3'])
        self.assertEqual(matrix['distances'], [[1, 4, 2], [2, 1, 5]])
        self.assertEqual(pairs[0]['cells'][0], ['o1', 'ok', 1])

    def test_late_failure_propagates_without_result(self):
        original = bridge._fixed._distance
        calls = []
        error = RuntimeError('late distance failure')
        def fail_second(*args):
            calls.append(1)
            if len(calls) == 2:
                raise error
            return original(*args)
        result = 'not returned'
        with patch.object(bridge._fixed, '_distance', side_effect=fail_second), self.assertRaises(RuntimeError) as caught:
            result = call(self.rids, self.oids, self.refs, self.obs)
        self.assertIs(caught.exception, error)
        self.assertEqual(result, 'not returned')
        self.assertEqual(len(calls), 2)

    def test_enumeration_and_pair_budget_fail_without_result(self):
        symmetric = LabelledGraph(('x', 'x'), (), True)
        a = Conformer('g', 'a', symmetric, ((0, 0, 0), (1, 0, 0)))
        b = Conformer('g', 'b', symmetric, ((1, 0, 0), (0, 0, 0)))
        for extra, error in (({'max_attempts': 1}, EnumerationBudgetExceeded),
                             ({'max_pair_atom_permutations': 1}, ValueError)):
            with self.subTest(extra=extra), self.assertRaises(error):
                call(['a'], ['b'], [a], [b], **extra)


if __name__ == '__main__':
    unittest.main()