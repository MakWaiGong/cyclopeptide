"""Synthetic diagnostic truth-binding regressions; not formal evaluation."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.src.cli import main
from evaluation.src.aggregation.diagnostic_comparison import canonical, compare, digest, task_id


class PredictionTruthBindingTests(unittest.TestCase):
    def setUp(self):
        task = json.loads((ROOT / 'evaluation/protocols/examples/comparison.example.json').read_bytes())
        self.truth = dict(schema='cycle-truth/v2', values={'case1': 3, 'case2': -1})
        self.task = {k: v for k, v in task.items() if k not in ('attempts', 'gates', 'k')}
        self.task.update(kind='prediction', primary='mean', metric='absolute_error', unit='u',
                         below={}, reference_sha256=digest(canonical(self.truth)))
        self.subs = []
        for i, method in enumerate('AB'):
            sub = json.loads((ROOT / f'evaluation/tests/fixtures/compare-{method}.json').read_bytes())
            sub.update(task_id=task_id(self.task), rows=[
                dict(case='case1', prediction=i, status='ok', elapsed_s=1),
                dict(case='case2', prediction=None, status='timeout', elapsed_s=1)])
            self.subs.append(sub)

    def test_direct_prediction_truth_and_submission_binding(self):
        result = compare(self.task, self.subs, 'A', truth=self.truth)
        self.assertEqual(result['paired'][0]['estimate'], -1)
        self.assertEqual(result['evaluation_scope'], 'diagnostic_only_not_formal_admission')
        with self.assertRaisesRegex(ValueError, 'numeric predictions require separate truth'):
            compare(self.task, self.subs, 'A')
        altered = dict(self.truth, values={'case1': 2, 'case2': -1})
        with self.assertRaisesRegex(ValueError, 'truth fingerprint mismatch'):
            compare(self.task, self.subs, 'A', truth=altered)
        wrong_case = dict(self.truth, values={'case1': 3, 'other': -1})
        case_task = dict(self.task, reference_sha256=digest(canonical(wrong_case)))
        case_subs = [dict(sub, task_id=task_id(case_task)) for sub in self.subs]
        with self.assertRaisesRegex(ValueError, 'truth case mismatch'):
            compare(case_task, case_subs, 'A', truth=wrong_case)
        wrong_subs = copy.deepcopy(self.subs)
        wrong_subs[1]['task_id'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'submission does not match task'):
            compare(self.task, wrong_subs, 'A', truth=self.truth)

    def test_cli_semantic_truth_binding_and_pre_read_rejection(self):
        task_path, a_path, b_path, truth_path = map(Path, ('task.json', 'a.json', 'b.json', 'truth.json'))
        raw_a = canonical(self.truth)
        raw_b = json.dumps(self.truth, indent=2, sort_keys=False).encode('utf-8')
        self.assertNotEqual(digest(raw_a), digest(raw_b))
        self.assertEqual(digest(canonical(json.loads(raw_a))), digest(canonical(json.loads(raw_b))))
        files = {task_path: canonical(self.task), a_path: canonical(self.subs[0]),
                 b_path: canonical(self.subs[1]), truth_path: raw_a}
        reads = []
        original = Path.read_bytes
        def read(path):
            if path in files:
                reads.append(path)
                return files[path]
            return original(path)
        args = ['--task', str(task_path), '--task-id', task_id(self.task), '--baseline', 'A',
                '--submission', str(a_path), '--submission', str(b_path)]
        def run(argv):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main(argv)
            return code, out.getvalue(), err.getvalue()
        with patch.object(Path, 'read_bytes', read):
            rc, batch, _ = run(['batch-id', *args])
            self.assertEqual(rc, 0)
            self.assertNotIn(truth_path, reads)
            pin = batch.strip()
            reads.clear()
            bad_args = list(args)
            bad_args[bad_args.index('--task-id') + 1] = '0' * 64
            rc, _, err = run(['compare', *bad_args, '--batch-id', pin, '--truth', str(truth_path)])
            self.assertEqual(rc, 2)
            self.assertIn('task differs from trusted --task-id', err)
            self.assertNotIn(truth_path, reads)
            reads.clear()
            files[b_path] = canonical(dict(self.subs[1], task_id='0' * 64))
            rc, output, err = run(['compare', *args, '--batch-id', pin, '--truth', str(truth_path)])
            self.assertEqual(rc, 2)
            self.assertIn('wrong task in submission', err)
            self.assertEqual(output, '')
            self.assertNotIn(truth_path, reads)
            files[b_path] = canonical(self.subs[1])
            reads.clear()
            rc, output, err = run(['compare', *args, '--batch-id', '0' * 64, '--truth', str(truth_path)])
            self.assertEqual(rc, 2)
            self.assertIn('missing or mismatched trusted --batch-id', err)
            self.assertNotIn(truth_path, reads)
            scores = []
            for raw in (raw_a, raw_b):
                files[truth_path] = raw
                rc, truth_stamp, _ = run(['truth-id', '--truth', str(truth_path)])
                self.assertEqual((rc, truth_stamp.strip()), (0, self.task['reference_sha256']))
                rc, output, err = run(['compare', *args, '--batch-id', pin, '--truth', str(truth_path)])
                self.assertEqual(rc, 0, err)
                result = json.loads(output)
                self.assertEqual(result['truth_bytes_sha256'], digest(raw))
                scores.append(result['paired'][0]['estimate'])
            self.assertEqual(scores, [-1, -1])
            files[truth_path] = canonical(dict(self.truth, values={'case1': 2, 'case2': -1}))
            rc, output, err = run(['compare', *args, '--batch-id', pin, '--truth', str(truth_path)])
            self.assertEqual(rc, 2)
            self.assertIn('truth fingerprint mismatch', err)
            self.assertEqual(output, '')
            files[truth_path] = raw_a
            files[b_path] = json.dumps(self.subs[1], indent=2).encode('utf-8')
            rc, output, err = run(['compare', *args, '--batch-id', pin, '--truth', str(truth_path)])
            self.assertEqual(rc, 2)
            self.assertIn('missing or mismatched trusted --batch-id', err)
            rc, new_batch, _ = run(['batch-id', *args])
            self.assertEqual(rc, 0)
            self.assertNotEqual(pin, new_batch.strip())
            rc, _, err = run(['compare', *args, '--batch-id', new_batch.strip(), '--truth', str(truth_path)])
            self.assertEqual(rc, 0, err)


if __name__ == '__main__':
    unittest.main()
