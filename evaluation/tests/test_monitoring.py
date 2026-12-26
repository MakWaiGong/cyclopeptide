import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.src.reporting.monitoring import RunMonitor, finite, progress_bar
from evaluation.src.reporting.numeric_demo import main, run


def installed(*modules):
    return all(importlib.util.find_spec(m) for m in modules)


def read_status(folder):
    return json.loads((folder / 'status.json').read_bytes())


class MonitorTests(unittest.TestCase):
    def test_nonfinite_and_auto_progress(self):
        for v in (float('nan'), float('inf'), float('-inf')):
            with self.assertRaises(FloatingPointError):
                finite(v, 'value')
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertIsNone(progress_bar('auto', total=2))
        with self.assertRaises(ValueError):
            RunMonitor('.', config={}, total=0)

    @unittest.skipUnless(installed('psutil'), 'requires psutil')
    def test_anomaly_and_interruption_do_not_mark_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i, exc in enumerate((FloatingPointError, KeyboardInterrupt, RuntimeError)):
                out = Path(tmp) / str(i)
                with self.assertRaises(exc):
                    with RunMonitor(out, config={}, total=2, progress='off', tensorboard=False) as monitor:
                        if i == 0:
                            monitor.update(epoch=1, loss=float('nan'), lr=1, grad_norm=0, samples=1)
                        elif i == 1:
                            raise KeyboardInterrupt
                        # No finish() for i == 2.
                status = read_status(out)
                self.assertEqual(status['state'], 'interrupted' if i == 1 else 'failed')
                self.assertEqual(status['error'], exc.__name__)
                self.assertEqual(status['step'], 0)
                self.assertEqual((out / 'metrics.jsonl').read_bytes(), b'')


@unittest.skipUnless(installed('torch', 'numpy', 'psutil', 'tqdm', 'safetensors'),
                     'requires optional monitoring dependencies')
class SyntheticRunTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.opts = dict(epochs=3, tensorboard=False, progress='off')

    def test_restart_matches_uninterrupted_steps_and_held_out_result(self):
        direct, left, right = [self.root / n for n in ('direct', 'left', 'right')]
        result = run(direct, **self.opts)
        paused = run(left, stop_after=1, **self.opts)
        self.assertEqual(paused['state'], 'paused')
        self.assertNotIn('test', paused['summary'])
        ckpt = paused['checkpoint']
        resumed = run(right, resume=left / ckpt['file'], digest=ckpt['sha256'], **self.opts)
        self.assertEqual(resumed['state'], 'completed')
        self.assertEqual(resumed['parent_sha256'], ckpt['sha256'])
        self.assertEqual(resumed['summary'], result['summary'])
        self.assertEqual(resumed['summary']['test']['n'], 32)
        self.assertEqual(set(resumed['summary']['test']['mse']), {'00', '01', '10', '11'})
        self.assertEqual(resumed['config']['data_sha256'], paused['config']['data_sha256'])
        self.assertEqual(resumed['step'], 18)
        self.assertEqual(resumed['initial_step'], 6)

        def trace(folder):
            rows = [json.loads(x) for x in (folder / 'metrics.jsonl').read_text().splitlines()]
            return [(r['kind'], r['step'], r['metrics']['loss']) for r in rows]

        self.assertEqual(trace(direct), trace(left) + trace(right))
        self.assertEqual(read_status(left), paused)
        with self.assertRaises(FileExistsError):
            run(direct, **self.opts)

    def test_bad_digest_changed_seed_and_corruption_fail_before_output(self):
        src = self.root / 'src'
        entry = run(src, stop_after=1, **self.opts)['checkpoint']
        path = src / entry['file']
        for seed, digest in ((17, None), (17, '0' * 64), (18, entry['sha256'])):
            with self.assertRaises(ValueError):
                run(self.root / 'bad', resume=path, digest=digest, seed=seed, **self.opts)
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            run(self.root / 'bad', resume=path, digest=entry['sha256'], **self.opts)
        self.assertFalse((self.root / 'bad').exists())

    @unittest.skipUnless(installed('tensorboardX'), 'requires tensorboardX')
    def test_cli_progress_stderr_json_stdout_and_events(self):
        out, stdout, stderr = self.root / 'demo', io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(['--out', str(out), '--epochs', '2', '--progress', 'on'])
        self.assertEqual(code, 0, stderr.getvalue())
        self.assertEqual(json.loads(stdout.getvalue())['state'], 'completed')
        self.assertIn('100%', stderr.getvalue())
        self.assertTrue(any(p.stat().st_size > 0 for p in (out / 'events').glob('events.out.*')))
        rows = [json.loads(x) for x in (out / 'metrics.jsonl').read_text().splitlines()]
        steps = [r for r in rows if r['kind'] == 'train']
        self.assertEqual([r['step'] for r in steps], list(range(1, 13)))
        self.assertGreater(steps[0]['metrics']['rss_mib'], 0)
        self.assertNotIn('gpu_allocated_mib', steps[0]['metrics'])
        self.assertEqual(sum(r['kind'] == 'validation' for r in rows), 2)
