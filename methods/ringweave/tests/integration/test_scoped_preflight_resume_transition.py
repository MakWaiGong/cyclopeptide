"""Synthetic CPU-only old/new scoped wrapper resume comparison."""
import dataclasses
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
OLD = 'd0850822f5c7e5a056731ed1296947705b31cd84ae8b31504061efa4b3303dd3'
NEW = '9979765d93aa650f4ccee28de0f05e3f440a842e005ec2705d2a4b767d06f85c'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def archive_bytes(data, *, fixture=False):
    # Compare against the original, independently pinned bytes after undoing
    # only the namespace and test-directory changes in this isolated fixture.
    if b'from cyclopeptide.' in data or b'import cyclopeptide.' in data:
        raise RuntimeError('legacy namespace in the migrated source')
    if fixture:
        if data.count(b"Path(__file__).resolve().parents[2] / 'src'") != 1:
            raise RuntimeError('unexpected fixture path')
        data = data.replace(b"Path(__file__).resolve().parents[2] / 'src'",
                            b"Path(__file__).resolve().parents[1] / 'src'")
    return data.replace(b'from ringweave.', b'from cyclopeptide.').replace(
        b'import ringweave.', b'import cyclopeptide.')


def previous(data):
    text = data.decode('utf-8')
    changes = [
        ('from .torch_adapter import TorchVelocityAdapter\n', ''),
        ("""    On this preflight path, the adapter's model-independent vocabulary rules
    are also checked before fetch, whereas the direct trainer checks records and
    model first. The derived upper bounds do not check actual model dimensions
    or existing model bindings. When errors coexist, precedence may differ.
""", """    On this preflight path, invalid vocabulary indices are rejected before
    fetch, whereas the direct trainer checks records and model first. When
    errors coexist, their reported error precedence may therefore differ.
"""),
        ("""    trainer's semantics. The trusted fetcher must not synchronously mutate the
    caller's vocabularies; this wrapper does not snapshot them, and preflight
    cannot guarantee a later binding succeeds. Fetch/validation failures never
    call the trainer; exceptions propagate without a partial success result.
""", """    trainer's semantics. Fetch/validation failures never call the trainer;
    trainer or fetcher failures propagate without a partial success result.
"""),
        ("""        # Prior checks guarantee exact dicts, builtin keys and nonnegative exact
        # int values. Reuse the adapter's rules without constructing a model;
        # derived limits deliberately do not validate any supplied model size.
        for vocab, name in ((element_types, 'element_types'), (bond_types, 'bond_types')):
            TorchVelocityAdapter._vocab(vocab, max(vocab.values()) + 1, name)
""", '')]
    for current, old in changes:
        if text.count(current) != 1:
            raise RuntimeError('cannot reconstruct previous wrapper')
        text = text.replace(current, old)
    data = text.encode('utf-8')
    if sha(archive_bytes(data)) != OLD:
        raise RuntimeError('previous wrapper hash mismatch')
    return data


def worker(snapshot, action, checkpoint, trusted_digest):
    sys.path.insert(0, str(snapshot))
    import torch
    import ringweave.flow.scoped_training as scoped
    import ringweave.flow.scoped_verified_training as verified
    import ringweave.flow.torch_training as trainer
    import ringweave.flow.torch_adapter as adapter
    import ringweave.flow.torch_velocity as velocity
    import ringweave.training.checkpoint as checkpoint_module
    from ringweave.flow.scoped_verified_bytes import ByteDeclaration
    from ringweave.flow.split_scoped_loading import ManifestEntry
    for module in (scoped, verified, trainer, adapter, velocity, checkpoint_module):
        if not Path(module.__file__).resolve().is_relative_to(snapshot.resolve()):
            raise RuntimeError('module did not load from snapshot: ' + module.__name__)
    expected = OLD if snapshot.name == 'old' else NEW
    wrapper_hash = sha(archive_bytes(Path(scoped.__file__).read_bytes()))
    if wrapper_hash != expected:
        raise RuntimeError('wrong loaded wrapper')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CUDA not masked')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    fixture_path = ROOT / 'tests/integration/test_verified_training_resume_synthetic.py'
    if sha(archive_bytes(fixture_path.read_bytes(), fixture=True)) != 'f816a5d49aacd3629461f069cf16160ea7235dd5cd2c5762805894f0a16802bc':
        raise RuntimeError('synthetic fixture changed')
    fixture = runpy.run_path(str(fixture_path))
    payload, structure = fixture['payload'], fixture['structure']
    from ringweave.chemistry.expansion import Atom, AtomGraph, Bond
    from ringweave.flow.training_data import LabeledStructure
    structure.__globals__.update(Atom=Atom, AtomGraph=AtomGraph, Bond=Bond, LabeledStructure=LabeledStructure)
    manifest = (ManifestEntry('tr', 'p1', 'train'), ManifestEntry('hidden', 'p3', 'test'),
                ManifestEntry('va', 'p2', 'val'))
    raw = {key: json.dumps(item, sort_keys=True, separators=(',', ':')).encode('utf-8')
           for key, item in {'tr': payload('tr', 'p1', 0.0), 'va': payload('va', 'p2', .5)}.items()}
    declarations = (ByteDeclaration('tr', len(raw['tr']), sha(raw['tr'])),
                    ByteDeclaration('hidden', 9, '0'*64),
                    ByteDeclaration('va', len(raw['va']), sha(raw['va'])))
    events = []
    def fetch(source):
        events.append(['fetch', source])
        if source == 'hidden': raise AssertionError('test source requested')
        return raw[source]
    def parse(data):
        events.append(['parse', sha(data)])
        return structure(data)
    options = dict(max_sources=3, max_one=4096, max_total=8192, fetch_bytes=fetch,
                   parse_bytes=parse, pair_seed=17, element_types={'C': 0, 'N': 1, 'O': 2},
                   bond_types={1.0: 0}, alpha=.5, epochs=2, learning_rate=.01,
                   seed=12, hidden=8, replicas=1)
    context = []
    original_context = trainer._resume_context
    def capture_context(*args, **kwargs):
        item = original_context(*args, **kwargs)
        context.append(item)
        return item
    trainer._resume_context = capture_context
    torch.manual_seed(123456)
    before = sha(torch.get_rng_state().numpy().tobytes())
    flags = [torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()]
    kwargs = {}
    if action == 'pause':
        kwargs = dict(pause_at=1, checkpoint_path=checkpoint, source_identity='synthetic-v1')
    if action == 'resume':
        kwargs = dict(checkpoint_path=checkpoint, source_identity='synthetic-v1', resume_sha256=trusted_digest)
    result = verified.train_verified_scoped_torch_velocity(manifest, declarations, **options, **kwargs)
    after = sha(torch.get_rng_state().numpy().tobytes())
    after_flags = [torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()]
    out = dict(action=action, wrapper_hash=wrapper_hash, events=events, before=before, after=after,
               flags=flags, after_flags=after_flags, context=context,
               declaration_hashes=[d.sha256 for d in declarations])
    if action == 'pause':
        if type(result) is not trainer.TorchTrainingPaused: raise RuntimeError('expected paused result')
        out.update(epoch=result.epoch, checkpoint_sha=result.sha256,
                   checkpoint_disk_sha=sha(Path(checkpoint).read_bytes()))
    else:
        if type(result) is not trainer.TorchTrainingResult: raise RuntimeError('expected result')
        state = {}
        for name, value in result.best_model.state_dict().items():
            if isinstance(value, torch.Tensor):
                state[name] = dict(dtype=str(value.dtype), shape=list(value.shape), device=value.device.type,
                                   sha256=sha(value.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()))
            else:
                state[name] = value
        out.update(train=[dataclasses.asdict(x) for x in result.train],
                   val=[dataclasses.asdict(x) for x in result.val], best_epoch=result.best_epoch,
                   element_types=result.element_types, bond_types=result.bond_types, state=state,
                   checkpoint_disk_sha=sha(Path(checkpoint).read_bytes()) if action == 'resume' else None)
    print(json.dumps(out, sort_keys=True, allow_nan=False))


@unittest.skipUnless(os.environ.get('CYCLOPEPTIDE_SYNTHETIC_RESUME_TRANSITION') == '1',
                     'opt in to synthetic multi-process training and temporary writes')
class ScopedPreflightResumeTransitionTests(unittest.TestCase):
    def test_fixed_synthetic_inputs_resume_across_wrapper_change(self):
        if os.name != 'posix' or not hasattr(os, 'getuid'):
            self.skipTest('POSIX synthetic temporary storage required')
        for name in ('torch', 'safetensors'):
            if importlib.util.find_spec(name) is None:
                self.skipTest('optional ' + name + ' is unavailable')
        source = ROOT / 'src/ringweave'
        wrapper = Path('flow/scoped_training.py')
        files = {}
        for path in source.rglob('*.py'):
            if path.is_symlink(): raise RuntimeError('symlink in source snapshot')
            files[path.relative_to(source)] = path.read_bytes()
        if sha(archive_bytes(files[wrapper])) != NEW: raise RuntimeError('new wrapper changed')
        old = previous(files[wrapper])
        env = os.environ.copy()
        env.pop('PYTHONPATH', None)
        env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
                   PYTHONNOUSERSITE='1')
        with tempfile.TemporaryDirectory(prefix='dsh-scoped-resume-', dir='/tmp') as tmp:
            base = Path(tmp)
            env['TMPDIR'] = str(base)
            st = base.stat()
            if st.st_uid != os.getuid() or st.st_mode & 0o077:
                raise RuntimeError('unsafe synthetic temporary directory mode')
            with tempfile.TemporaryFile(dir=base) as probe:
                probe.write(b'synthetic'); probe.flush(); probe.seek(0)
                if probe.read() != b'synthetic': raise RuntimeError('temporary I/O probe failed')
            for label in ('old', 'new'):
                for rel, data in files.items():
                    target = base / label / 'ringweave' / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(old if label == 'old' and rel == wrapper else data)
                    if sha(target.read_bytes()) != sha(old if label == 'old' and rel == wrapper else data):
                        raise RuntimeError('snapshot write mismatch')
            checkpoint = base / 'synthetic-checkpoint.safetensors'
            self.assertFalse(checkpoint.exists())
            def run(label, action, pin='-'):
                proc = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--worker',
                                       str(base / label), action, str(checkpoint), pin], env=env,
                                      text=True, encoding='utf-8', capture_output=True, timeout=120)
                if proc.returncode: self.fail(f'{label} {action}: {proc.returncode}\n{proc.stdout}\n{proc.stderr}')
                return json.loads(proc.stdout)
            full_old = run('old', 'full')
            paused = run('old', 'pause')
            self.assertEqual(paused['checkpoint_sha'], paused['checkpoint_disk_sha'])
            pin = paused['checkpoint_sha']
            old_resume = run('old', 'resume', pin)
            new_resume = run('new', 'resume', pin)
            full_new = run('new', 'full')
            for result in (full_old, paused, old_resume, new_resume, full_new):
                self.assertEqual(result['before'], result['after'])
                self.assertEqual(result['flags'], result['after_flags'])
                self.assertEqual(result['events'], full_old['events'])
                self.assertEqual(result['declaration_hashes'], full_old['declaration_hashes'])
            self.assertEqual(paused['epoch'], 1)
            self.assertEqual(paused['context'], old_resume['context'])
            self.assertEqual(paused['context'], new_resume['context'])
            for result in (old_resume, new_resume, full_new):
                for key in ('train', 'val', 'best_epoch', 'element_types', 'bond_types', 'state'):
                    self.assertEqual(result[key], full_old[key], key)
            self.assertEqual(old_resume['checkpoint_disk_sha'], pin)
            self.assertEqual(new_resume['checkpoint_disk_sha'], pin)
            self.assertEqual(sha(checkpoint.read_bytes()), pin)


if __name__ == '__main__':
    if len(sys.argv) == 6 and sys.argv[1] == '--worker':
        worker(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), sys.argv[5])
    else:
        unittest.main()
