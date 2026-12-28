import copy
from pathlib import Path
import concurrent.futures
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
try:
    import torch
    import safetensors
except ImportError:
    torch = None

if torch is not None:
    from ringweave.training.checkpoint import load_checkpoint, save_checkpoint


@unittest.skipIf(torch is None, 'optional torch and safetensors required')
class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'epoch.safetensors'
        self.rng = torch.get_rng_state().clone()
        self.addCleanup(torch.set_rng_state, self.rng)
        self.model = torch.nn.Linear(2, 1)
        self.opt = torch.optim.SGD(self.model.parameters(), lr=.2, momentum=.9)
        self.context = dict(manifest={'data': 'synthetic', 'version': 1}, config={'lr': .2})

    def save(self):
        return save_checkpoint(self.path, model=self.model, optimizer=self.opt,
                               training_state={'step': 1, 'epoch': 2}, **self.context)

    def load(self, digest, **changes):
        args = dict(model=self.model, optimizer=self.opt, **self.context)
        args.update(changes)
        return load_checkpoint(self.path, sha256=digest, **args)

    def step(self):
        self.opt.zero_grad()
        x = torch.randn(3, 2)
        self.model(x).square().mean().backward()
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return x

    def test_resume_matches_continuation_and_preserves_rng_on_read(self):
        torch.manual_seed(123)
        self.step()
        digest = self.save()
        expected_x = self.step()
        expected = copy.deepcopy(self.model.state_dict())
        state = self.load(digest)
        before = torch.get_rng_state().clone()
        self.load(digest)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.model.load_state_dict(state['model'], strict=True)
        self.opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['torch_cpu_rng'])
        self.assertTrue(torch.equal(expected_x, self.step()))
        for name, value in expected.items():
            self.assertTrue(torch.equal(value, self.model.state_dict()[name]))
        self.assertEqual(state['training'], {'step': 1, 'epoch': 2})

    def test_no_overwrite_and_mismatch_rejected(self):
        digest = self.save()
        before = self.path.read_bytes()
        with self.assertRaises(FileExistsError): self.save()
        self.assertEqual(before, self.path.read_bytes())
        for context in (dict(manifest={'data': 'other', 'version': 1}),
                        dict(manifest={'data': 'synthetic', 'version': True}),
                        dict(config={'lr': .3})):
            with self.assertRaises(ValueError): self.load(digest, **context)
        self.path.write_bytes(before + b'bad')
        with self.assertRaises(ValueError): self.load(digest)

    def test_parameter_order_and_shape_are_bound(self):
        digest = self.save()
        reverse = torch.optim.SGD(list(reversed(list(self.model.parameters()))), lr=.2, momentum=.9)
        with self.assertRaises(ValueError): self.load(digest, optimizer=reverse)
        model = torch.nn.Linear(3, 1)
        opt = torch.optim.SGD(model.parameters(), lr=.2, momentum=.9)
        with self.assertRaises(ValueError): self.load(digest, model=model, optimizer=opt)

    def test_aliases_rejected_on_save_and_load_without_mutation(self):
        class Model(torch.nn.Module):
            def __init__(self, kind='none'):
                super().__init__()
                self.p = torch.nn.Parameter(torch.ones(4))
                self.q = torch.nn.Parameter(torch.zeros(4))
                a = torch.arange(4.)
                self.register_buffer('a', a)
                self.register_buffer('b', a.clone())
                if kind == 'parameter_object': self.q = self.p
                elif kind == 'parameter_storage': self.q = torch.nn.Parameter(self.p.detach())
                elif kind == 'buffer_object': self.b = self.a
                elif kind == 'buffer_storage': self.b = self.a.view(-1)
                elif kind == 'cross': self.b = self.p.detach()
                elif kind == 'shared_module':
                    self.part = torch.nn.Identity()
                    self.other = self.part
        source = Model()
        opt = torch.optim.SGD(source.parameters(), lr=.1)
        digest = save_checkpoint(self.path, model=source, optimizer=opt, training_state={}, **self.context)
        for kind in ('parameter_object', 'parameter_storage', 'buffer_object',
                     'buffer_storage', 'cross', 'shared_module'):
            with self.subTest(kind=kind):
                target = Model(kind)
                target_opt = torch.optim.SGD(target.parameters(), lr=.1)
                before = {k: v.clone() for k, v in target.state_dict().items()}
                rng = torch.get_rng_state().clone()
                with self.assertRaisesRegex(ValueError, 'shared|overlapping'):
                    load_checkpoint(self.path, sha256=digest, model=target,
                                    optimizer=target_opt, **self.context)
                for key, value in target.state_dict().items():
                    self.assertTrue(torch.equal(value, before[key]))
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                with self.assertRaisesRegex(ValueError, 'shared|overlapping'):
                    save_checkpoint(Path(self.tmp.name) / kind, model=target,
                                    optimizer=target_opt, training_state={}, **self.context)

    def test_separate_storage_wrappers_over_same_memory_rejected(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p = torch.nn.Parameter(torch.ones(1))
                data = bytearray(24)
                self.register_buffer('a', torch.frombuffer(data, dtype=torch.float32, count=4))
                self.register_buffer('b', torch.frombuffer(data, dtype=torch.float32, count=4, offset=4))
        model = Model()
        opt = torch.optim.SGD(model.parameters(), lr=.1)
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            save_checkpoint(self.path, model=model, optimizer=opt, training_state={}, **self.context)

    def test_optimizer_state_and_training_tensor_aliases_rejected(self):
        parameter = self.model.weight
        shared = torch.ones_like(parameter)
        self.opt.state[parameter]['a'] = shared
        self.opt.state[parameter]['b'] = shared.view_as(shared)
        with self.assertRaisesRegex(ValueError, 'shared|overlapping'):
            self.save()
        self.opt.state[parameter].clear()
        self.opt.state[parameter]['a'] = parameter.detach()
        with self.assertRaisesRegex(ValueError, 'shared|overlapping'):
            self.save()
        self.opt.state[parameter].clear()
        with self.assertRaisesRegex(ValueError, 'shared|overlapping'):
            save_checkpoint(self.path, model=self.model, optimizer=self.opt,
                            training_state={'one': shared, 'two': shared}, **self.context)
        self.assertFalse(self.path.exists())

    def test_nonpersistent_buffer_rejected_for_save_and_load(self):
        class Model(torch.nn.Module):
            def __init__(self, n=None):
                super().__init__()
                self.p = torch.nn.Parameter(torch.ones(1))
                self.register_buffer('scratch', None if n is None else torch.tensor([n]), persistent=False)
            def forward(self, x):
                return self.p * x + (0 if self.scratch is None else self.scratch)
        source = Model()
        opt = torch.optim.SGD(source.parameters(), lr=.1)
        digest = save_checkpoint(self.path, model=source, optimizer=opt, training_state={}, **self.context)
        for value in (1, 9):
            model = Model(value)
            model_opt = torch.optim.SGD(model.parameters(), lr=.1)
            before = model.p.detach().clone()
            scratch = model.scratch.clone()
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'nonpersistent'):
                load_checkpoint(self.path, sha256=digest, model=model, optimizer=model_opt, **self.context)
            self.assertTrue(torch.equal(before, model.p))
            self.assertTrue(torch.equal(scratch, model.scratch))
            with self.assertRaisesRegex(ValueError, 'nonpersistent'):
                save_checkpoint(Path(self.tmp.name) / ('bad-buffer-' + str(value)),
                                model=model, optimizer=model_opt, training_state={}, **self.context)

    def test_container_aliases_and_cycles_rejected(self):
        shared_list = [1]
        shared_dict = {'x': 1}
        shared_tuple = (1, 2)
        cycle = []
        cycle.append(cycle)
        for idx, state in enumerate(({'a': shared_list, 'b': shared_list},
                                     {'a': shared_dict, 'b': shared_dict},
                                     {'a': shared_tuple, 'b': shared_tuple},
                                     {'cycle': cycle})):
            target = Path(self.tmp.name) / ('bad-tree-' + str(idx))
            with self.subTest(idx=idx), self.assertRaisesRegex(ValueError, 'container aliases'):
                save_checkpoint(target, model=self.model, optimizer=self.opt,
                                training_state=state, **self.context)
            self.assertFalse(target.exists())
        state = {'a': [1], 'b': [1]}
        digest = save_checkpoint(self.path, model=self.model, optimizer=self.opt,
                                 training_state=state, **self.context)
        result = self.load(digest)['training']
        self.assertEqual(result, state)
        self.assertIsNot(result['a'], result['b'])

    def test_tree_node_limit_and_dropout_context(self):
        import ringweave.training.checkpoint as checkpoint
        with patch.object(checkpoint, '_MAX_NODES', 3):
            checkpoint._require_tree([1, 2])
            with self.assertRaisesRegex(ValueError, 'too large'):
                checkpoint._require_tree([1, 2, 3])
        class Model(torch.nn.Module):
            def __init__(self, p):
                super().__init__()
                self.layer = torch.nn.Linear(2, 1)
                self.dropout = torch.nn.Dropout(p)
        source = Model(.1)
        opt = torch.optim.SGD(source.parameters(), lr=.2)
        ctx = {'manifest': {'data': 'synthetic'}, 'config': {'dropout_p': .1}}
        digest = save_checkpoint(self.path, model=source, optimizer=opt, training_state={}, **ctx)
        destination = Model(.9)
        opt2 = torch.optim.SGD(destination.parameters(), lr=.2)
        ctx['config'] = {'dropout_p': .9}
        with self.assertRaisesRegex(ValueError, 'binding mismatch'):
            load_checkpoint(self.path, sha256=digest, model=destination, optimizer=opt2, **ctx)

    def test_nonoverlapping_ranges_and_overlap_rejected(self):
        import ringweave.training.checkpoint as checkpoint
        data = bytearray(48)
        left = torch.frombuffer(data, dtype=torch.float32, count=4, offset=0)
        right = torch.frombuffer(data, dtype=torch.float32, count=4, offset=16)
        middle = torch.frombuffer(data, dtype=torch.float32, count=4, offset=8)
        checkpoint._check_no_alias([('left', left), ('right', right)])
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            checkpoint._check_no_alias([('right', right), ('left', left), ('middle', middle)])

    def test_optimizer_alias_on_load_rejected_before_mutation(self):
        digest = self.save()
        parameter = self.model.weight
        self.opt.state[parameter]['bad'] = parameter.detach()
        before = copy.deepcopy(self.model.state_dict())
        with self.assertRaisesRegex(ValueError, 'shared|overlapping'):
            self.load(digest)
        for name, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(before[name], value))
        self.assertIsNotNone(self.opt.state[parameter]['bad'])

    def test_nonpersistent_buffer_alias_rejected(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p = torch.nn.Parameter(torch.ones(4))
                self.register_buffer('scratch', self.p.detach(), persistent=False)
        model = Model()
        opt = torch.optim.SGD(model.parameters(), lr=.1)
        with self.assertRaisesRegex(ValueError, 'nonpersistent'):
            save_checkpoint(self.path, model=model, optimizer=opt,
                            training_state={}, **self.context)
        self.assertFalse(self.path.exists())

    def test_train_mode_requires_grad_and_pending_gradient(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.Linear(2, 1)
        source = Model()
        opt = torch.optim.SGD(source.parameters(), lr=.1)
        digest = save_checkpoint(self.path, model=source, optimizer=opt, training_state={}, **self.context)
        for variant in ('mode', 'requires_grad', 'gradient'):
            target = Model()
            target_opt = torch.optim.SGD(target.parameters(), lr=.1)
            if variant == 'mode': target.layer.eval()
            if variant == 'requires_grad': target.layer.weight.requires_grad_(False)
            if variant == 'gradient': target.layer.weight.grad = torch.ones_like(target.layer.weight)
            before = copy.deepcopy(target.state_dict())
            with self.subTest(variant=variant), self.assertRaises(ValueError):
                load_checkpoint(self.path, sha256=digest, model=target,
                                optimizer=target_opt, **self.context)
            for key, value in target.state_dict().items():
                self.assertTrue(torch.equal(value, before[key]))
        source.layer.weight.grad = torch.zeros_like(source.layer.weight)
        with self.assertRaisesRegex(ValueError, 'gradients'):
            save_checkpoint(Path(self.tmp.name) / 'bad-grad', model=source, optimizer=opt,
                            training_state={}, **self.context)

    def test_dictionary_keys_roundtrip_or_fail_before_publish(self):
        state = {'valid': {(1, 'x', (2.5, False)): 'ok'}}
        digest = save_checkpoint(self.path, model=self.model, optimizer=self.opt,
                                 training_state=state, **self.context)
        self.assertEqual(self.load(digest)['training'], state)
        for i, key in enumerate((None, torch.tensor(1), (None,), (torch.tensor(2),))):
            target = Path(self.tmp.name) / ('bad-key-' + str(i))
            with self.subTest(key=key), self.assertRaises(TypeError):
                save_checkpoint(target, model=self.model, optimizer=self.opt,
                                training_state={key: 1}, **self.context)
            self.assertFalse(target.exists())

    def test_file_limit_precedes_tensor_clone(self):
        import ringweave.training.checkpoint as checkpoint
        with patch.object(checkpoint, '_MAX_FILE', 1), patch.object(checkpoint, 'save_tensors') as save:
            with self.assertRaisesRegex(ValueError, 'too large'): self.save()
            save.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_cleanup_error_does_not_mask_publish_error(self):
        with patch('ringweave.training.checkpoint.os.link', side_effect=ValueError('publish')):
            with patch('ringweave.training.checkpoint.os.unlink', side_effect=OSError('cleanup')):
                with self.assertRaisesRegex(ValueError, 'publish'): self.save()

    def test_directory_sync_and_close_failures_preserve_first_error(self):
        import hashlib
        import os
        import stat

        for sync_fails, close_fails in ((True, False), (False, True), (True, True)):
            with self.subTest(sync_fails=sync_fails, close_fails=close_fails):
                path = Path(self.tmp.name) / ('sync-%s-close-%s' % (sync_fails, close_fails))
                sync_error = OSError('injected directory fsync')
                close_error = OSError('injected directory close')
                original_fsync, original_close, original_link = os.fsync, os.close, os.link
                counts = {'sync': 0, 'close': 0, 'link': 0}

                def fsync(fd):
                    if stat.S_ISDIR(os.fstat(fd).st_mode):
                        counts['sync'] += 1
                        if sync_fails:
                            raise sync_error
                    return original_fsync(fd)

                def close(fd):
                    is_dir = stat.S_ISDIR(os.fstat(fd).st_mode)
                    result = original_close(fd)
                    if is_dir:
                        counts['close'] += 1
                        if close_fails:
                            # Simulate an error after descriptor release, to avoid
                            # leaking an FD in this fault-injection test.
                            raise close_error
                    return result

                def link(src, dst):
                    counts['link'] += 1
                    return original_link(src, dst)

                with patch('ringweave.training.checkpoint.os.fsync', side_effect=fsync), \
                     patch('ringweave.training.checkpoint.os.close', side_effect=close), \
                     patch('ringweave.training.checkpoint.os.link', side_effect=link):
                    with self.assertRaises(OSError) as caught:
                        save_checkpoint(path, model=self.model, optimizer=self.opt,
                                        training_state={'step': 1}, **self.context)
                self.assertIs(caught.exception, sync_error if sync_fails else close_error)
                if sync_fails and close_fails:
                    self.assertIs(caught.exception.__cause__, close_error)
                self.assertEqual(counts, {'sync': 1, 'close': 1, 'link': 1})
                self.assertTrue(path.is_file())
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                state = load_checkpoint(path, sha256=digest, model=self.model,
                                        optimizer=self.opt, **self.context)
                self.assertEqual(state['training'], {'step': 1})
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
                self.assertEqual(list(Path(self.tmp.name).glob('.checkpoint-*')), [])

    def test_existing_velocity_vocabulary_and_metadata(self):
        from ringweave.flow.torch_velocity import TorchAtomVelocity
        first = TorchAtomVelocity(2, 2, hidden=4)
        first.bind_vocabulary({'C': 0, 'N': 1}, {1.0: 0, 2.0: 1})
        first_opt = torch.optim.SGD(first.parameters(), lr=.2, momentum=.9)
        digest = save_checkpoint(self.path, model=first, optimizer=first_opt,
                                 training_state={'step': 0}, **self.context)
        second = TorchAtomVelocity(2, 2, hidden=4)
        second.bind_vocabulary({'C': 0, 'N': 1}, {1.0: 0, 2.0: 1})
        second_opt = torch.optim.SGD(second.parameters(), lr=.2, momentum=.9)
        loaded = load_checkpoint(self.path, sha256=digest, model=second,
                                 optimizer=second_opt, **self.context)
        self.assertEqual(loaded['model']._metadata, first.state_dict()._metadata)
        second.load_state_dict(loaded['model'], strict=True)
        for key, value in first.state_dict().items():
            if isinstance(value, torch.Tensor):
                self.assertTrue(torch.equal(value, second.state_dict()[key]))
        wrong = TorchAtomVelocity(2, 2, hidden=4)
        wrong.bind_vocabulary({'C': 1, 'N': 0}, {1.0: 0, 2.0: 1})
        wrong_opt = torch.optim.SGD(wrong.parameters(), lr=.2)
        with self.assertRaises(ValueError):
            load_checkpoint(self.path, sha256=digest, model=wrong,
                            optimizer=wrong_opt, **self.context)

    def test_concurrent_writers_publish_only_one_complete_file(self):
        def attempt(_):
            try:
                return self.save()
            except FileExistsError:
                return None
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(attempt, range(2)))
        digests = [result for result in results if result is not None]
        self.assertEqual(len(digests), 1)
        self.assertEqual(self.load(digests[0])['training']['step'], 1)
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [self.path])

    def test_extra_state_semantics_are_bound(self):
        class VocabularyModel(torch.nn.Linear):
            def __init__(self, vocabulary):
                super().__init__(2, 1)
                self.vocabulary = vocabulary
            def get_extra_state(self):
                return {'vocabulary': self.vocabulary}
            def set_extra_state(self, state):
                self.vocabulary = state['vocabulary']
        first = VocabularyModel({'C': 0, 'N': 1})
        first_opt = torch.optim.SGD(first.parameters(), lr=.2)
        digest = save_checkpoint(self.path, model=first, optimizer=first_opt,
                                 training_state={}, **self.context)
        second = VocabularyModel({'C': 1, 'N': 0})
        second_opt = torch.optim.SGD(second.parameters(), lr=.2)
        with self.assertRaises(ValueError):
            load_checkpoint(self.path, sha256=digest, model=second,
                            optimizer=second_opt, **self.context)

    def test_publish_failure_leaves_no_target_or_partial(self):
        with patch('ringweave.training.checkpoint.os.link', side_effect=OSError('injected')):
            with self.assertRaises(OSError): self.save()
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [])

    def test_rejects_pickle_without_executing_it(self):
        import hashlib
        # Pickle bytes are never interpreted by the checkpoint loader.
        import pickle
        marker = Path(self.tmp.name) / 'executed'
        class Payload:
            def __reduce__(self):
                return (open, (str(marker), 'w'))
        data = pickle.dumps(Payload())
        self.path.write_bytes(data)
        with self.assertRaises(Exception): self.load(hashlib.sha256(data).hexdigest())
        self.assertFalse(marker.exists())

    def test_symlink_and_unsupported_state_rejected(self):
        digest = self.save()
        link = Path(self.tmp.name) / 'link'
        link.symlink_to(self.path)
        with self.assertRaises(OSError):
            load_checkpoint(link, sha256=digest, model=self.model, optimizer=self.opt, **self.context)
        other = Path(self.tmp.name) / 'bad'
        with self.assertRaises(TypeError):
            save_checkpoint(other, model=self.model, optimizer=self.opt,
                            training_state={'unsupported': object()}, **self.context)
        self.assertFalse(other.exists())


if __name__ == '__main__':
    unittest.main()
