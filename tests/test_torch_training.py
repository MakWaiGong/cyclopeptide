import copy
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

try:
    import torch
except ImportError:
    torch = None

from cyclopeptide.chemistry.expansion import Atom, AtomGraph, Bond
from cyclopeptide.flow.training_data import LabeledStructure, PairRecord, build_training_pairs
from cyclopeptide.flow.trainable import TrainingSample

if torch is not None:
    from cyclopeptide.flow.torch_training import train_torch_velocity
    from cyclopeptide.flow.torch_training import _prepare, _loss
    from cyclopeptide.flow.torch_velocity import TorchAtomVelocity
    from cyclopeptide.flow.torch_adapter import TorchVelocityAdapter


def example(source, parent, offset=0, count=3):
    elements = ('C', 'N', 'O', 'C')[:count]
    graph = AtomGraph(tuple(Atom(i, 'u', str(i), element, 0, '', '', 'T')
                            for i, element in enumerate(elements)),
                      tuple(Bond(i, i+1, 1.0, 'unit', 'unit') for i in range(count-1)))
    endpoint = [[offset+i, i % 2, .2*i] for i in range(count)]
    return LabeledStructure(source, parent, graph, [[6, 1, 0], [8, 3, 0]],
                            [0, 1], endpoint, [0])


def records():
    return build_training_pairs([example('s1', 'p1', count=3), example('s2', 'p2', .1, 4),
                                 example('s3', 'p3', .2)],
                                {'train': ['p1'], 'val': ['p2'], 'test': ['p3']},
                                seed=7, replicas=2)


class ForbiddenTestRecord(PairRecord):
    @property
    def sample(self):
        raise AssertionError('test sample accessed')


@unittest.skipIf(torch is None, 'optional PyTorch is not installed')
class TorchTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def options(self, **changes):
        options = dict(element_types={'C': 2, 'N': 0, 'O': 1}, bond_types={1.0: 0},
                       alpha=.8, epochs=10, learning_rate=.01, seed=12, hidden=8)
        options.update(changes)
        return options

    def test_replay_unequal_counts_loss_and_test_exclusion(self):
        data = tuple(ForbiddenTestRecord(**r.__dict__) if r.split == 'test' else r
                     for r in records() if not (r.split in ('train', 'val') and
                                                r.mode == 'repair' and r.replica == 1))
        rng = torch.random.get_rng_state().clone()
        first = train_torch_velocity(data, **self.options())
        second = train_torch_velocity(reversed(data), **self.options())
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual(first.train, second.train)
        self.assertEqual(first.val, second.val)
        for a, b in zip(first.best_model.parameters(), second.best_model.parameters()):
            self.assertTrue(torch.equal(a, b))
        for score in first.train + first.val:
            self.assertAlmostEqual(score.total, .2 * score.glob + .8 * score.repair, places=5)
        self.assertLess(first.train[-1].total, first.train[0].total)
        self.assertEqual(first.val[first.best_epoch].total, min(x.total for x in first.val))
        self.assertEqual(dict(first.element_types), {'C': 2, 'N': 0, 'O': 1})

    def test_record_iteration_and_deepcopy_rng_are_restored(self):
        data = tuple(ForbiddenTestRecord(**r.__dict__) if r.split == 'test' else r
                     for r in records())
        rng = torch.random.get_rng_state().clone()
        self.addCleanup(torch.random.set_rng_state, rng)
        expected_rng = torch.Generator().set_state(rng)
        expected = [torch.rand((), generator=expected_rng).item() for _ in range(2)]
        draws = []

        class RandomOnCopy(TrainingSample):
            def __deepcopy__(self, memo):
                draws.append(torch.rand(()).item())
                return TrainingSample(copy.deepcopy(self.start, memo), copy.deepcopy(self.endpoint, memo),
                                      self.time, copy.deepcopy(self.condition, memo))

        train = next(r for r in data if r.split == 'train')
        original = train.sample
        sample = RandomOnCopy(original.start, original.endpoint, original.time, original.condition)
        data = tuple(replace(r, _sample=sample) if r is train else r for r in data)

        def random_records():
            draws.append(torch.rand(()).item())
            yield from data

        first = train_torch_velocity(random_records(), **self.options(epochs=1))
        self.assertEqual(draws, expected)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        # Input RNG consumption does not shift seed-controlled initialization.
        baseline = train_torch_velocity(records(), **self.options(epochs=1))
        self.assertEqual(first.train, baseline.train)
        for left, right in zip(first.best_model.parameters(), baseline.best_model.parameters()):
            self.assertTrue(torch.equal(left, right))
        draws.clear()
        train_torch_velocity(random_records(), **self.options(epochs=1, seed=999))
        self.assertEqual(draws, expected)  # input RNG is not the training seed
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))

    def test_record_rng_restored_on_iteration_and_copy_failure(self):
        data = records()
        rng = torch.random.get_rng_state().clone()
        self.addCleanup(torch.random.set_rng_state, rng)
        old_determinism = torch.are_deterministic_algorithms_enabled()
        old_warn = torch.is_deterministic_algorithms_warn_only_enabled()

        def failing_records():
            torch.rand(())
            yield data[0]
            raise RuntimeError('iteration failed')

        class FailingCopy(TrainingSample):
            def __deepcopy__(self, memo):
                torch.rand(())
                raise RuntimeError('copy failed')

        train = next(r for r in data if r.split == 'train')
        original = train.sample
        sample = FailingCopy(original.start, original.endpoint, original.time, original.condition)
        failing_data = tuple(replace(r, _sample=sample) if r is train else r for r in data)
        for source, message in ((failing_records(), 'iteration failed'),
                                (failing_data, 'copy failed')):
            with self.subTest(message=message):
                with self.assertRaisesRegex(RuntimeError, message):
                    train_torch_velocity(source, **self.options(epochs=1))
                self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
                self.assertEqual(old_determinism, torch.are_deterministic_algorithms_enabled())
                self.assertEqual(old_warn, torch.is_deterministic_algorithms_warn_only_enabled())

    def test_best_snapshot_and_early_stop(self):
        data = records()
        result = train_torch_velocity(data, **self.options(epochs=100, learning_rate=1e-12, patience=2))
        self.assertEqual(result.best_epoch, 0)
        self.assertEqual(len(result.val), 3)
        replay = train_torch_velocity(data, **self.options(epochs=1, learning_rate=1e-12))
        for actual, expected in zip(result.best_model.parameters(), replay.best_model.parameters()):
            self.assertTrue(torch.equal(actual, expected))
        self.assertLess(result.best_epoch, len(result.val)-1)

    def test_best_noninitial_snapshot_is_not_last_update(self):
        data = records()
        result = train_torch_velocity(data, **self.options(epochs=30, learning_rate=.02))
        self.assertGreater(result.best_epoch, 0)
        self.assertLess(result.best_epoch, 30)
        self.assertLess(result.val[result.best_epoch].total, result.val[-1].total)
        replay = train_torch_velocity(data, **self.options(epochs=result.best_epoch, learning_rate=.02))
        self.assertEqual(result.best_epoch, replay.best_epoch)
        for actual, expected in zip(result.best_model.parameters(), replay.best_model.parameters()):
            self.assertTrue(torch.equal(actual, expected))

    def test_reject_bad_labels_graph_conditions_and_vocab(self):
        data = records()
        train = next(r for r in data if r.split == 'train' and r.mode == 'repair')
        sample = train.sample
        def variant(s):
            bad = replace(train, _sample=s)
            return tuple(bad if r is train else r for r in data)
        bad = copy.deepcopy(sample)
        bad.condition.data['retained_coordinates'] = ((999, 1, 2),)
        with self.assertRaises(ValueError):
            train_torch_velocity(variant(bad), **self.options(epochs=1))
        bad = copy.deepcopy(sample)
        bad.condition.data['interface_indices'] = (99,)
        with self.assertRaises(ValueError):
            train_torch_velocity(variant(bad), **self.options(epochs=1))
        bad = copy.deepcopy(sample)
        bad.condition.data['target_coordinates'] = tuple(bad.endpoint)
        with self.assertRaises(ValueError):
            train_torch_velocity(variant(bad), **self.options(epochs=1))
        bad = copy.deepcopy(sample)
        graph = bad.condition.graph
        bad = replace(bad, condition=replace(bad.condition,
                      graph=replace(graph, atoms=(replace(graph.atoms[0], index=99),) + graph.atoms[1:])))
        with self.assertRaises(ValueError):
            train_torch_velocity(variant(bad), **self.options(epochs=1))
        with self.assertRaises(ValueError):
            train_torch_velocity(data + (replace(train, split='val'),), **self.options(epochs=1))
        for vocab in ({'C': 0, 'N': 0, 'O': 1}, {'C': 0, 'N': 1}, {'C': -1}):
            with self.subTest(vocab=vocab), self.assertRaises(ValueError):
                train_torch_velocity(data, **self.options(epochs=1, element_types=vocab))

    def test_model_isolation_and_failure_rollback(self):
        data = records()
        model = TorchAtomVelocity(3, 1, hidden=8)
        before = copy.deepcopy(model.state_dict())
        vocab = {'C': 2, 'N': 0, 'O': 1}
        result = train_torch_velocity(data, **self.options(model=model, element_types=vocab, epochs=1))
        vocab['C'] = 0
        self.assertEqual(dict(result.element_types)['C'], 2)
        self.assertIsInstance(result.element_types, tuple)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]) if isinstance(value, torch.Tensor) else value == before[name])
        with self.assertRaises((ValueError, RuntimeError, OverflowError)):
            train_torch_velocity(data, **self.options(model=model, learning_rate=1e308, epochs=2))
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]) if isinstance(value, torch.Tensor) else value == before[name])

    def test_model_hooks_cannot_mutate_external_gradient_or_validation_state(self):
        data = records()
        for attack in ('external_gradient', 'validation_state'):
            with self.subTest(attack=attack):
                model = TorchAtomVelocity(3, 1, hidden=8)
                before = copy.deepcopy(model.state_dict())
                external = torch.nn.Parameter(torch.tensor(2.0))
                external.grad = torch.tensor(7.0)
                seen = []

                def gradient_hook(module, inputs, output):
                    seen.append('called')
                    return output * external

                def state_hook(module, inputs, output):
                    seen.append(module.training)
                    return output * (1 + len(seen))

                hook = gradient_hook if attack == 'external_gradient' else state_hook
                handle = model.register_forward_hook(hook)
                try:
                    with self.assertRaisesRegex(ValueError, 'without hooks or extensions'):
                        train_torch_velocity(data, **self.options(model=model, epochs=1))
                    self.assertEqual(seen, [])
                    self.assertEqual(external.item(), 2.0)
                    self.assertEqual(external.grad.item(), 7.0)
                    for name, value in model.state_dict().items():
                        self.assertTrue(torch.equal(value, before[name]) if isinstance(value, torch.Tensor)
                                        else value == before[name])
                finally:
                    handle.remove()

    def test_reject_nonstandard_models_and_nested_hooks(self):
        class CustomModel(TorchAtomVelocity):
            pass

        def altered_model(kind):
            model = CustomModel(3, 1, hidden=8) if kind == 'subclass' else TorchAtomVelocity(3, 1, hidden=8)
            if kind == 'nested_hook':
                model.node[0].register_forward_pre_hook(lambda module, args: None)
            elif kind == 'parameter_hook':
                model.atom_embedding.weight.register_hook(lambda grad: grad)
            elif kind == 'buffer':
                model.register_buffer('cache', torch.ones(1))
            elif kind == 'forward':
                model.node[0].forward = lambda x: x
            elif kind == 'train':
                model.train = lambda mode=True: model
            elif kind == 'submodule':
                model.node[1] = torch.nn.ReLU()
            elif kind == 'configuration':
                model.node[1].inplace = True
            elif kind == 'cache':
                model.cache = []
            elif kind == 'parameter_alias':
                model.retained_weight[0].weight = model.interface_weight[0].weight
            return model

        for kind in ('subclass', 'nested_hook', 'parameter_hook', 'buffer', 'forward', 'train',
                     'submodule', 'configuration', 'cache', 'parameter_alias'):
            with self.subTest(kind=kind):
                model = altered_model(kind)
                before = [p.detach().clone() for p in model.parameters()]
                with self.assertRaisesRegex(ValueError, 'without hooks or extensions'):
                    train_torch_velocity(records(), **self.options(model=model, epochs=1))
                for actual, expected in zip(model.parameters(), before):
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertIsNone(actual.grad)

    def test_reject_global_hooks_for_new_and_supplied_models(self):
        registrations = ('register_module_forward_hook', 'register_module_forward_pre_hook',
                         'register_module_full_backward_hook', 'register_module_full_backward_pre_hook',
                         'register_module_buffer_registration_hook',
                         'register_module_module_registration_hook',
                         'register_module_parameter_registration_hook')
        module = torch.nn.modules.module
        for name in registrations:
            with self.subTest(name=name):
                register = getattr(module, name, None)
                if register is None:
                    continue
                model = TorchAtomVelocity(3, 1, hidden=8)
                external = torch.nn.Parameter(torch.tensor(2.0))
                external.grad = torch.tensor(7.0)
                calls = []
                def hook(*args):
                    calls.append(True)
                    if name == 'register_module_forward_hook':
                        return args[-1] * external
                    return None
                handle = register(hook)
                try:
                    for supplied in (None, model):
                        with self.assertRaisesRegex(ValueError, 'global PyTorch module hooks'):
                            train_torch_velocity(records(), **self.options(model=supplied, epochs=1))
                    self.assertEqual(calls, [])
                    self.assertEqual(external.grad.item(), 7.0)
                finally:
                    handle.remove()

    def test_validation_runs_eval_and_without_grad(self):
        observed = []
        original = TorchAtomVelocity.forward
        def spy(model, *args, **kwargs):
            observed.append((model.training, torch.is_grad_enabled()))
            return original(model, *args, **kwargs)
        with patch.object(TorchAtomVelocity, 'forward', spy):
            train_torch_velocity(records(), **self.options(epochs=1))
        self.assertIn((False, False), observed)
        self.assertIn((True, True), observed)
        self.assertNotIn((False, True), observed)

    def test_inference_reuses_exact_fixed_vocabulary(self):
        result = train_torch_velocity(records(), **self.options(epochs=1))
        sample = next(r.sample for r in records() if r.split == 'val' and r.mode == 'glob')
        captured = []
        original = result.best_model.forward
        def spy(coordinates, atom_types, *args, **kwargs):
            captured.append(atom_types.tolist())
            return original(coordinates, atom_types, *args, **kwargs)
        adapter = TorchVelocityAdapter(result.best_model, element_types=dict(result.element_types),
                                       bond_types=dict(result.bond_types))
        with self.assertRaises(ValueError):
            TorchVelocityAdapter(result.best_model,
                                 element_types={'C': 0, 'N': 2, 'O': 1},
                                 bond_types=dict(result.bond_types))
        with patch.object(result.best_model, 'forward', spy):
            output = adapter(sample.start, sample.time, sample.condition)
        self.assertEqual(captured, [[2, 0, 1, 2]])
        condition = copy.deepcopy(sample.condition)
        condition.data['target_coordinates'] = tuple(condition.data['target_coordinates']) + ((1000., 999., 998.),)
        item = _prepare(replace(sample, condition=condition), 'glob', adapter)
        self.assertEqual(item[6].tolist(), [list(row) for row in sample.condition.data['target_coordinates']])
        self.assertEqual(output, adapter(sample.start, sample.time, condition))

    def test_existing_bound_model_rejects_conflicting_training_vocabulary(self):
        model = TorchAtomVelocity(3, 1, hidden=8)
        model.bind_vocabulary({'C': 0, 'N': 2, 'O': 1}, {1.: 0})
        before = copy.deepcopy(model.state_dict())
        with self.assertRaises(ValueError):
            train_torch_velocity(records(), **self.options(model=model, epochs=1))
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]) if isinstance(value, torch.Tensor) else value == before[name])

    def test_unequal_branch_gradient_and_validation_isolation(self):
        data = tuple(r for r in records() if not (r.mode == 'repair' and r.replica == 1))
        torch.manual_seed(83)
        model = TorchAtomVelocity(3, 1, hidden=8)
        expected = copy.deepcopy(model)
        adapter = TorchVelocityAdapter(expected, element_types={'C': 2, 'N': 0, 'O': 1},
                                       bond_types={1.: 0})
        means = []
        for mode in ('glob', 'repair'):
            losses = [_loss(expected, _prepare(r.sample, mode, adapter)) for r in data
                      if r.split == 'train' and r.mode == mode]
            means.append(torch.stack(losses).mean())
        (.2 * means[0] + .8 * means[1]).backward()
        expected_params = [p.detach() - .01 * p.grad if p.grad is not None else p.detach().clone()
                           for p in expected.parameters()]
        steps = []
        original_step = torch.optim.SGD.step
        def step(optimizer, *args, **kwargs):
            value = original_step(optimizer, *args, **kwargs)
            steps.append([p.detach().clone() for group in optimizer.param_groups for p in group['params']])
            return value
        with patch.object(torch.optim.SGD, 'step', step):
            train_torch_velocity(data, **self.options(model=model, epochs=1))
            changed = []
            for r in data:
                if r.split == 'val':
                    s = r.sample
                    s = replace(s, endpoint=tuple(tuple(v + .7 for v in row) for row in s.endpoint))
                    r = replace(r, _sample=s)
                changed.append(r)
            train_torch_velocity(changed, **self.options(model=model, epochs=1))
        for actual, independent, different_validation in zip(steps[0], expected_params, steps[1]):
            self.assertTrue(torch.allclose(actual, independent, atol=1e-7, rtol=1e-6))
            self.assertTrue(torch.equal(actual, different_validation))


if __name__ == '__main__':
    unittest.main()
