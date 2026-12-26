import contextlib
import copy
import io
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.src import (coverage_matching, evaluate, plan_id,
                                    random_pass_at_k, rms_from_distances)
from evaluation.src.cli import main
from evaluation.src.validators.assets import LOCK, inventory, path_for, sync

PLAN = ROOT / 'evaluation/protocols/examples/example.plan.json'
RECORDS = ROOT / 'evaluation/tests/fixtures/example.records.json'


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads(PLAN.read_bytes())
        self.ledger = json.loads(RECORDS.read_bytes())

    def test_same_slot_denominators_and_costs(self):
        result = evaluate(self.plan, self.ledger)
        a, b = result['methods'].values()
        self.assertEqual(a['gate_counts'], {'a': 2, 'b': 2})
        self.assertEqual(a['joint_count'], 1)
        self.assertEqual(a['joint_all'], b['joint_all'])
        self.assertEqual((a['joint_all'], a['joint_completed'], b['joint_completed']), (.25, 1/3, 1))
        self.assertEqual(a['first_k'], {'1': 0, '2': .5})
        self.assertEqual(a['random_k'], {'1': .25, '2': .5})
        self.assertEqual(b['covered_cases'], 1)
        self.assertAlmostEqual(a['elapsed_s'], 2.4)
        self.ledger['rows'].reverse()
        self.assertEqual(evaluate(self.plan, self.ledger), result)

    def test_omitted_and_duplicate_records_fail(self):
        one = self.ledger['rows'].pop()
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            evaluate(self.plan, self.ledger)
        self.ledger['rows'].append(self.ledger['rows'][0])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            evaluate(self.plan, self.ledger)
        self.ledger['rows'][-1] = dict(one, case='other')
        with self.assertRaisesRegex(ValueError, 'unplanned'):
            evaluate(self.plan, self.ledger)

    def test_refuses_unknown_evidence_or_parameters(self):
        for changes in ({'evidence': 'guessed'}, {'k': [0]}, {'k': [2, 2]}, {'k': [3]},
                        {'attempts': True}, {'cases': []}, {'cases': ['x','x']},
                        {'gates': ['same','same']}, {'unknown': 1}, {'methods': {'A': ''}}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                plan_id(dict(self.plan, **changes))

    def test_digest_binds_method_and_split_and_gate_definitions(self):
        for changes in ({'methods': {'A':'v2','B':'v1'}}, {'split': 'test'}, {'gates': ['x','y']}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, 'frozen plan'):
                evaluate(dict(self.plan, **changes), self.ledger)
        self.assertEqual(plan_id(dict(reversed(list(self.plan.items())))), plan_id(self.plan))

    def test_rejects_coercions_and_failed_values(self):
        for changes in ({'elapsed_s': -1}, {'elapsed_s': float('inf')}, {'elapsed_s': False},
                        {'checks': {'a':1,'b':False}}, {'attempt':True}, {'status':'unknown'},
                        {'status':'invalid'}, {'checks':None}, {'unexpected_id':'sensitive'}):
            ledger = copy.deepcopy(self.ledger)
            ledger['rows'][0].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                evaluate(self.plan, ledger)

    def test_no_outputs_is_defined_failure_not_zero_error(self):
        for r in self.ledger['rows']:
            r.update(status='no_output', checks=None)
        a = evaluate(self.plan, self.ledger)['methods']['A']
        self.assertEqual((a['joint_all'], a['joint_completed'], a['covered_cases']), (0, None, 0))

    def test_all_small_pass_at_k_against_enumeration(self):
        for n in range(1, 9):
            for c in range(n+1):
                for k in range(1, n+1):
                    outcomes = [any(i < c for i in group) for group in itertools.combinations(range(n), k)]
                    self.assertAlmostEqual(random_pass_at_k(n,c,k), sum(outcomes)/len(outcomes))

    def _numeric(self, kind, payloads, **kwargs):
        plan = {k:v for k,v in self.plan.items() if k not in ('gates', 'attempts', 'k')}
        plan.update(kind=kind, metric='error', unit='angstrom', **kwargs)
        rows = []
        for (m,c), payload in zip(itertools.product(plan['methods'],plan['cases']), payloads, strict=True):
            row = dict(method=m, case=c, status='ok' if payload is not None else 'no_output', elapsed_s=1)
            row['value' if kind == 'errors' else 'distances'] = payload
            rows.append(row)
        return evaluate(plan, {'plan_id': plan_id(plan), 'rows': rows})

    def test_common_case_does_not_impute(self):
        out = self._numeric('errors', [1, 9, 2, None], baseline='A')
        self.assertEqual(out['errors']['n_common'], 1)
        a = out['errors']['methods']['A']
        self.assertEqual((a['observed']['mean'],a['common']['mean']), (5,1))
        self.assertEqual(out['paired_vs_baseline'][0]['mean'],1)
        out = self._numeric('errors', [1, None, None, 2], baseline='B')
        self.assertEqual(out['errors']['n_common'],0)
        self.assertIsNone(out['paired_vs_baseline'][0]['mean'])
        self.assertIsNone(out['errors']['methods']['B']['common']['median'])

    def test_ensemble_orientation_and_reference_mismatch(self):
        matrix = [[0, 2, 4], [1, 3, 5]]
        v = coverage_matching(matrix, 1)
        self.assertEqual((v['cov_r'],v['cov_p'],v['mat_r'],v['mat_p']), (1,1/3,.5,2))
        out = self._numeric('ensemble', [matrix, None, matrix, matrix], threshold=1)
        self.assertEqual(out['ensemble']['cov_p']['n_common'],1)
        with self.assertRaisesRegex(ValueError,'reference size'):
            self._numeric('ensemble', [matrix, None, [[1]], matrix], threshold=1)
        for bad in ([], [[]], [[1],[2,3]], [[-1]], [[float('nan')]]):
            with self.assertRaises(ValueError):
                coverage_matching(bad, 1)

    def test_rms_distance_not_components(self):
        self.assertAlmostEqual(rms_from_distances([0, 5]), (25/2)**.5)
        for row in ([], [None], [-1], [float('nan')]):
            with self.assertRaises(ValueError):
                rms_from_distances(row)

    def test_cli_never_overwrites_and_does_not_expose_row_ids(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            out = Path(tmp) / 'run'
            args = ['ledger','--plan',str(PLAN),'--records',str(RECORDS),'--out',str(out)]
            self.assertEqual(main(args),0)
            old = (out / 'result.json').read_bytes()
            self.assertNotIn(b'case1', old)
            self.assertEqual(json.loads(old)['model_runs'],0)
            self.assertIn('joint_all', (out / 'metrics.csv').read_text(encoding='utf-8-sig'))
            self.assertEqual(main(args),2)
            self.assertEqual(old, (out / 'result.json').read_bytes())
            bad = Path(tmp) / 'bad.json'
            bad.write_text('{"a":1,"a":2}', encoding='utf-8')
            self.assertEqual(main(['plan-id','--plan',str(bad)]),2)


class InventoryTests(unittest.TestCase):
    def test_cached_assets_constrained_to_root(self):
        for group in ('tables', 'references'):
            for item in inventory(ROOT)[group].values():
                self.assertEqual(path_for(ROOT, group, item), ROOT / item['path'])
                with self.assertRaises(ValueError):
                    path_for(ROOT, group, dict(item,path='../outside'))
                with self.assertRaises(ValueError):
                    path_for(ROOT, group, dict(item,source='http://example.invalid'))

    def test_reference_git_blobs_match_existing_locks(self):
        for item in inventory(ROOT)['references'].values():
            project = 'ringer' if 'Genentech/' in item['source'] else 'cp_composer'
            source = json.loads((ROOT / f'manifests/source_checkouts/{project}.json').read_bytes())
            self.assertEqual(item['commit'], source['commit'])
            name = item['source'].split(item['commit']+'/')[1]
            row = next(r for r in source['source_files'] if r['path'] == name)
            self.assertEqual((row['sha'],row['size']), (item['git_blob'],item['bytes']))

    def test_bad_cache_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as tmp, patch('evaluation.src.validators.assets.urlopen') as network:
            root = Path(tmp)
            (root / LOCK).parent.mkdir(parents=True)
            (root / LOCK).write_bytes((ROOT / LOCK).read_bytes())
            p = root / inventory(root)['tables']['cabs']['path']
            p.parent.mkdir(parents=True)
            p.write_bytes(b'untouched')
            with self.assertRaisesRegex(ValueError,'integrity'):
                sync(root,'tables',download=True)
            network.assert_not_called()
            self.assertEqual(p.read_bytes(),b'untouched')

    def test_fail_closed_on_wrong_download(self):
        with tempfile.TemporaryDirectory() as tmp, patch('evaluation.src.validators.assets.urlopen') as network:
            root = Path(tmp)
            (root / LOCK).parent.mkdir(parents=True)
            (root / LOCK).write_bytes((ROOT / LOCK).read_bytes())
            resp = network.return_value.__enter__.return_value
            resp.read.return_value = b'wrong'
            resp.geturl.return_value = inventory(root)['tables']['cabs']['source']
            with self.assertRaisesRegex(ValueError,'integrity'):
                sync(root,'tables',download=True)
            self.assertFalse((root / 'data/raw').exists())
