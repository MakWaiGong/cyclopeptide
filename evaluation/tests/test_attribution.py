import contextlib
import csv
from fractions import Fraction
from hashlib import sha256
import importlib.util
import io
import itertools
import json
from pathlib import Path
import random
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.src.aggregation.attribution import (analyze, decompose, factorial, frechet,
                                                 joint_counts, paired_factorial, risk_partition)
from evaluation.src.reporting.benchmark import PINS
from evaluation.src.validators.assets import inventory
from evaluation.src.cli import main
from evaluation.src.reporting.evidence_audit import TARGETS, evidence

FIXTURE = ROOT / 'evaluation/tests/fixtures/attribution.example.json'
TABLES = inventory(ROOT)['tables']
HAS_TABLES = all((ROOT / t['path']).is_file() for t in TABLES.values())
READERS = all(importlib.util.find_spec(m) for m in ('docx', 'openpyxl'))


class AttributionTests(unittest.TestCase):
    def test_dialogue_examples(self):
        result = analyze(json.loads(FIXTURE.read_bytes()))
        self.assertFalse(result['project_model_evaluated'])
        self.assertEqual(result['evidence'], 'synthetic')
        a = result['analyses']
        d = a['decompose']
        self.assertEqual([d[k] for k in ('mean_before', 'mean_after', 'delta', 'within_common',
                                         'mix_common', 'support_residual')], [.42, .68, .26, -.1, .36, 0])
        self.assertEqual(d['after_standardized_bounds'], [-.1, -.1])
        self.assertEqual(a['factorial']['interaction'], -.1)
        self.assertEqual(a['factorial']['main_a'], .15)
        self.assertEqual(a['factorial']['main_b'], .25)
        self.assertEqual(a['frechet'], [.2, .6])
        self.assertEqual(a['joint_counts']['latent_rate_bounds'], [.3, .7])
        self.assertEqual(a['risk_partition']['mse'], 1)

    def test_partial_support_keeps_original_mass(self):
        a = {'x': {'n': 5, 'mean': .4}, 'lost': {'n': 5, 'mean': .8}}
        b = {'x': {'n': 7, 'mean': .4}, 'new': {'n': 3, 'mean': .4}}
        d = decompose(a, b, [0, 1])
        self.assertEqual((d['within_common'], d['mix_common'], d['support_residual']), (0, .08, -.28))
        self.assertEqual(d['after_standardized_bounds'], [-.18, .12])
        self.assertIsNone(decompose(a, b, None)['after_standardized_bounds'])
        self.assertFalse(d['support_equal'])

    def test_disjoint_support_is_not_imputed(self):
        d = decompose({'a': dict(n=2, mean=-2)}, {'b': dict(n=4, mean=1)}, [-2, 2])
        self.assertEqual((d['common_strata'], d['within_common'], d['mix_common']), (0, 0, 0))
        self.assertEqual(d['delta'], d['support_residual'])
        self.assertEqual(d['after_standardized_bounds'], [-1, 3])

    def test_random_decomposition_against_expanded_observations(self):
        rng = random.Random(375)
        for _ in range(100):
            a, b = [{k: dict(n=rng.randint(1, 8), mean=rng.randint(-10, 10)/10) for k in keys}
                    for keys in ('abc', 'bcd')]
            d = decompose(a, b, [-1, 1])
            means = []
            for col in (a, b):
                vals = [v['mean'] for v in col.values() for _ in range(v['n'])]
                means.append(sum(vals)/len(vals))
            self.assertAlmostEqual(d['delta'], means[1]-means[0])
            back = decompose(b, a, [-1, 1])
            for k in ('within_common', 'mix_common', 'support_residual', 'delta'):
                self.assertEqual(back[k], -d[k])
            self.assertEqual(d['arithmetic_residual'], 0)

    def test_grouped_risk_is_per_observation(self):
        z = risk_partition({'one': dict(values=[0, 2], prediction=3),
                            'two': dict(values=[3], prediction=3)})
        self.assertEqual(z['n'], 3)
        self.assertAlmostEqual(z['within_variance'], 2/3)
        self.assertAlmostEqual(z['mean_deviation'], 8/3)
        self.assertAlmostEqual(z['mse'], 10/3)

    def test_complete_quartets_only_and_no_inferred_replicates(self):
        rows = {'anonymous1': {'00': 1, '10': 0, '01': 1, '11': 1},
                'anonymous2': {'00': 0, '10': 1, '01': 0, '11': 0},
                'anonymous3': {'00': None, '10': 30, '01': 30, '11': 30}}
        result = paired_factorial(rows)
        self.assertEqual((result['paired'], result['incomplete']), (2, 1))
        self.assertEqual(result['effects']['interaction'], 0)
        self.assertAlmostEqual(result['interaction_se'], 1)
        for key in ('main_a', 'main_b'):
            self.assertAlmostEqual(result['effects'][key], 0)
            self.assertAlmostEqual(result[key + '_se'], .5)
            self.assertAlmostEqual(result[key + '_ci95'][0], -1.959963984540054 / 2)
            self.assertAlmostEqual(result[key + '_ci95'][1], 1.959963984540054 / 2)
        self.assertEqual(result['inference']['ci95'], 'normal_approximation_wald')
        self.assertTrue(result['inference']['complete_cases_only'])
        self.assertNotIn('anonymous', json.dumps(result))
        for sample in ({'one': rows['anonymous1']}, {'one': rows['anonymous3']}):
            sparse = paired_factorial(sample)
            for key in ('interaction_se', 'main_a_se', 'main_b_se', 'main_a_ci95', 'main_b_ci95'):
                self.assertIsNone(sparse[key])
        self.assertIsNone(paired_factorial({'one': rows['anonymous3']})['effects'])
        self.assertNotIn('interaction_se', factorial(rows['anonymous1']))

    def test_factorial_zero_variance_and_paired_covariance(self):
        rows = {'a': {'00': 0, '10': 1, '01': 1, '11': 3},
                'b': {'00': 0, '10': 3, '01': 1, '11': 5}}
        result = paired_factorial(rows)
        # A contrasts are 1.5 and 3.5; B contrasts both equal 1.5.
        self.assertEqual(result['effects']['main_a'], 2.5)
        self.assertEqual(result['effects']['main_b'], 1.5)
        self.assertAlmostEqual(result['main_a_se'], 1)
        self.assertEqual(result['main_b_se'], 0)
        self.assertEqual(result['main_b_ci95'], [1.5, 1.5])

    def test_finite_frechet_bounds_by_exhaustive_enumeration(self):
        for n in range(1, 6):
            cases = range(n)
            for a, b in itertools.product(range(n+1), repeat=2):
                possible = [len(set(range(a)) & set(s)) for s in itertools.combinations(cases, b)]
                out = joint_counts(n, n, a, b, None)
                self.assertEqual(out['joint_count_bounds'], [min(possible), max(possible)])
                self.assertEqual(out['all_rate_bounds'], [float(Fraction(x, n)) for x in (min(possible), max(possible))])
                if max(possible) != min(possible):
                    self.assertIsNone(out['all_rate'])

    def test_no_completions_and_infeasible_counts(self):
        z = joint_counts(10, 0, 0, 0, 0)
        self.assertEqual(z['all_rate'], 0)
        self.assertIsNone(z['conditional_rate'])
        self.assertEqual(z['latent_rate_bounds'], [0, 1])
        for counts in [(12, 10, 9, 9, 7), (12, 10, 1, 1, 2), (10, 11, 0, 0, 0),
                       (2, 1, 2, 1, 0), (0, 0, 0, 0, None), (2, 2, 1, 1, False)]:
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                joint_counts(*counts)

    def test_invalid_values_and_unknown_fields_fail(self):
        for value in (True, -float('inf'), float('nan'), [], '3'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                paired_factorial({'x': {'00': None, '10': value, '01': 0, '11': 1}})
        for obj in ({}, {'a': dict(n=0, mean=0)}, {'a': dict(n=1, mean=2)},
                    {'a': dict(n=True, mean=1)}, {'a': dict(n=1, mean=1, extra=3)}):
            with self.assertRaises(ValueError):
                decompose(obj, obj, [0, 1])
        for a, b in [(1.1, 0), (-.1, .5), (None, .5)]:
            with self.assertRaises(ValueError):
                frechet(a, b)
        with self.assertRaises(ValueError):
            analyze(dict(schema='numeric-attribution/v1', evidence='synthetic', analyses={'ranking': {}}))


class OfflineEvidenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for key in [*PINS, TARGETS]:
            f = self.root/key
            f.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(ROOT/key, f)

    def invoke(self, args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
                patch('evaluation.src.validators.assets.urlopen', side_effect=AssertionError):
            return main(list(map(str, args)))

    def test_measured_file_needs_trusted_digest_and_rejects_duplicate_json(self):
        obj = json.loads(FIXTURE.read_bytes())
        file = self.root/'input.json'
        file.write_bytes(json.dumps(dict(obj, evidence='measured')).encode())
        pin = sha256(file.read_bytes()).hexdigest()
        args = ['attribution', '--input', file]
        self.assertEqual(self.invoke(args), 2)
        self.assertEqual(self.invoke(args+['--input-sha256', pin]), 0)
        file.write_bytes(file.read_bytes()+b' ')
        self.assertEqual(self.invoke(args+['--input-sha256', pin]), 2)
        file.write_bytes(FIXTURE.read_bytes().replace(b'"00":', b'"00":0,"00":'))
        self.assertEqual(self.invoke(args), 2)

    def test_output_replay_and_no_overwrite(self):
        out = self.root/'example'
        cmd = ['attribution', '--input', FIXTURE]
        self.assertEqual(self.invoke(cmd+['--out', out]), 0)
        self.assertEqual(self.invoke(cmd+['--out', out]), 2)
        pin = sha256((out/'result.json').read_bytes()).hexdigest()
        replay = [*cmd, '--verify-out', out, '--sha256', pin]
        self.assertEqual(self.invoke(replay), 0)
        (out/'metrics.csv').write_bytes(b'broken')
        self.assertEqual(self.invoke(replay), 2)
        self.assertEqual(self.invoke(cmd+['--out', 'data/forbidden']), 2)

    def test_unavailable_is_not_zero_or_success(self):
        broken = self.root/TABLES['hf25']['path']
        broken.parent.mkdir(parents=True)
        broken.write_bytes(b'corrupt')
        out = self.root/'run'
        self.assertEqual(self.invoke(['evidence', '--root', self.root, '--out', out]), 2)
        obj = json.loads((out/'result.json').read_bytes())
        self.assertEqual(obj['table_status']['hf25'], 'invalid')
        self.assertEqual(obj['state'], 'incomplete')
        self.assertTrue(all(obj['groups'][k]['detail'] is None for k in 'FGH'))
        self.assertTrue(all(obj['groups'][k]['level']=='summary_only' for k in 'ABCDE'))
        self.assertEqual(broken.read_bytes(), b'corrupt')

    def test_changed_benchmark_notes_are_rejected_before_use(self):
        f = self.root/TARGETS
        f.write_bytes(f.read_bytes().replace(b'19.3%', b'19.4%'))
        with self.assertRaisesRegex(ValueError, 'snapshot changed'):
            evidence(self.root)

    @unittest.skipUnless(HAS_TABLES and READERS, 'needs the four locked numerical supplements')
    def test_actual_table_counts_do_not_leak_ids_or_suggest_model_runs(self):
        out = self.root/'full'
        self.assertEqual(self.invoke(['evidence', '--root', ROOT, '--out', out]), 0)
        obj = json.loads((out/'result.json').read_bytes())
        self.assertFalse(obj['project_model_evaluated'])
        self.assertEqual((obj['state'], obj['model_runs']), ('completed', 0))
        g = obj['groups']
        self.assertEqual(list(g), list('ABCDEFGH'))
        self.assertTrue(all(g[k]['level']=='published_rows' for k in 'FGH'))
        self.assertEqual(g['F']['detail']['rank1_joint']['joint_observed'], 33)
        self.assertEqual(g['F']['detail']['shared_ids'], 63)
        contrast = g['F']['detail']['hf24_sensitivity']
        self.assertEqual((contrast['paired'], contrast['incomplete']), (63, 0))
        self.assertAlmostEqual(contrast['effects']['simple_a'], 1.4780952380952381-1.7376190476190476)
        self.assertAlmostEqual(contrast['effects']['interaction'],
                               (1.3763174603174604-1.6377619047619048)-(1.4780952380952381-1.7376190476190476))
        self.assertGreater(contrast['interaction_se'], 0)
        self.assertEqual(g['G']['detail']['flagged'], 18)
        d = g['G']['detail']['filtering']['APPTEST']
        self.assertEqual((d['n_before'], d['n_after'], d['within_common']), (28, 10, 0))
        self.assertAlmostEqual(d['delta'], 1.973-1.5746428571428572)
        h = g['H']['detail']['S3']
        self.assertEqual((h['only10'], h['only100'], h['neither']), (0, 34, 36))
        self.assertEqual(g['D']['detail']['necessary_inequalities'], 12)
        self.assertEqual(g['E']['detail']['rounded_percent_checks'], 8)
        self.assertEqual(g['A']['detail']['eligible_by_topology'], None)
        with (out/'coverage.csv').open(encoding='utf-8-sig', newline='') as stream:
            records = list(csv.DictReader(stream))
            self.assertEqual([r['group'] for r in records], list('ABCDEFGH'))
            self.assertTrue(all(r['project_model_evaluated']=='False' for r in records))
        for name, checksum in obj['outputs'].items():
            self.assertEqual(sha256((out/name).read_bytes()).hexdigest(), checksum)
        self.assertNotIn('case001', json.dumps(obj))
