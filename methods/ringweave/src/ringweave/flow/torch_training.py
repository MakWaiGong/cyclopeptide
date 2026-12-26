"""Replayable CPU training for the optional single-graph torch velocity model.

The caller supplies split and parent identities and fixed vocabularies; this
module cannot establish their provenance or prevent encoded/partial label leaks.
Endpoint-derived repair starts and their reversible seeds are reconstruction
diagnostics, not blind-test inputs. Nothing here claims molecular or scientific
performance. Test record metadata is checked, but test samples are never read.
No checkpoints are serialized or deserialized.
"""
from copy import deepcopy
from collections import Counter
from dataclasses import dataclass
import math

import torch

from .core import _coordinates, _number, _time
from .repair_velocity import _condition
from .torch_adapter import TorchVelocityAdapter
from .torch_velocity import TorchAtomVelocity
from .training import _records
from .trainable import TrainingSample


@dataclass(frozen=True)
class Losses:
    glob: float
    repair: float
    total: float


@dataclass(frozen=True)
class TorchTrainingResult:
    """Epoch zero is initialization; best_model is an independent CPU snapshot.

    Best selection uses only validation total; ties retain the earlier epoch.
    Vocabularies are immutable tuples of (key, index) pairs: pass
    ``dict(result.element_types)`` and ``dict(result.bond_types)`` to the
    inference adapter. The returned model carries its vocabulary bindings;
    callers must preserve them alongside its weights. The model is mutable by
    its recipient; no input object is mutated.
    """
    train: tuple
    val: tuple
    best_epoch: int
    best_model: TorchAtomVelocity
    element_types: tuple
    bond_types: tuple


def _prepare(sample, mode, adapter):
    if not isinstance(sample, TrainingSample):
        raise ValueError('sample must be a TrainingSample')
    start = _coordinates(sample.start, 'start')
    endpoint = _coordinates(sample.endpoint, 'endpoint')
    if len(start) != len(endpoint):
        raise ValueError('start and endpoint atom counts differ')
    # Match training_data's narrow check over the complete target, not just the
    # selected interface. This cannot identify transformed or partial leakage.
    try:
        target = _coordinates(sample.condition.data['target_coordinates'], 'target_coordinates')
    except (AttributeError, KeyError, TypeError):
        raise ValueError('missing target coordinates') from None
    if not (Counter(endpoint) - Counter(target)):
        raise ValueError('target contains every endpoint coordinate')
    t = _time(sample.time)
    actual, retained, selected = _condition(start, sample.condition)
    if actual != mode:
        raise ValueError('record mode does not match condition')
    if any(start[i] != point for i, point in retained.items()):
        raise ValueError('retained coordinates must match start')
    graph = selected.graph
    try:
        atoms = [adapter.element_types[a.element] for a in graph.atoms]
        bonds = [adapter.bond_types[b.order] for b in graph.bonds]
    except KeyError as e:
        raise ValueError(f'missing vocabulary entry: {e.args[0]!r}') from None
    p = next(adapter.model.parameters())
    dtype, device = p.dtype, p.device
    x = torch.tensor(start, dtype=dtype, device=device)
    y = torch.tensor(endpoint, dtype=dtype, device=device)
    time = torch.tensor(t, dtype=dtype, device=device)
    interface = torch.tensor(selected.data['target_coordinates'], dtype=dtype, device=device)
    mask = torch.tensor([i in retained for i in range(len(start))], dtype=torch.bool, device=device)
    edges = torch.tensor([(b.first, b.second) for b in graph.bonds], dtype=torch.long,
                         device=device).reshape(-1, 2).T.contiguous()
    atom_ids = torch.tensor(atoms, dtype=torch.long, device=device)
    bond_ids = torch.tensor(bonds, dtype=torch.long, device=device)
    for tensor in (x, y, time, interface):
        if not torch.isfinite(tensor).all().item():
            raise ValueError('sample not finite in model dtype')
    return x, y, time, atom_ids, edges, bond_ids, interface, mask, mode


def _loss(model, item):
    start, end, t, atom_ids, edges, bond_ids, interface, mask, mode = item
    position = (1 - t) * start + t * end
    velocity = model(position, atom_ids, edges, bond_ids, interface, t, mode, start, mask)
    loss = ((velocity - (end - start)) ** 2).mean()
    if not torch.isfinite(loss).item():
        raise ValueError('non-finite loss')
    return loss


def _objective(model, groups, split, alpha):
    glob = torch.stack([_loss(model, sample) for sample in groups[split, 'glob']]).mean()
    repair = torch.stack([_loss(model, sample) for sample in groups[split, 'repair']]).mean()
    total = (1 - alpha) * glob + alpha * repair
    if not torch.isfinite(total).item():
        raise ValueError('non-finite objective')
    return total, Losses(float(glob.detach()), float(repair.detach()), float(total.detach()))


def _finite_model(model, gradients=False):
    for p in model.parameters():
        value = p.grad if gradients else p
        if value is not None and not torch.isfinite(value).all().item():
            raise ValueError('non-finite gradient' if gradients else 'non-finite parameter')


def _check_global_hooks():
    # PyTorch stores process-wide hooks separately from every module instance.
    registry = vars(torch.nn.modules.module)
    if any(value for name, value in registry.items()
           if name.startswith('_global_') and 'hooks' in name):
        raise ValueError('global PyTorch module hooks are not supported')


def _check_standard_model(model):
    """Reject ordinary extensions whose closures/caches cannot be isolated by deepcopy."""
    error = 'model must have the standard TorchAtomVelocity structure without hooks or extensions'
    if type(model) is not TorchAtomVelocity:
        raise ValueError(error)
    if (type(model.num_atom_types) is not int or type(model.num_bond_types) is not int or
            type(model.atom_embedding) is not torch.nn.Embedding or
            type(model.atom_embedding.embedding_dim) is not int):
        raise ValueError(error)
    # Constructing a shape reference must not perturb initialization/training RNG.
    with torch.random.fork_rng(devices=[]):
        reference = TorchAtomVelocity(model.num_atom_types, model.num_bond_types,
                                      hidden=model.atom_embedding.embedding_dim)
    seen, seen_parameters = set(), set()

    def check(actual, expected):
        if type(actual) is not type(expected) or id(actual) in seen:
            raise ValueError(error)
        seen.add(id(actual))
        a, b = vars(actual), vars(expected)
        if a.keys() != b.keys() or a['_buffers'] or a['_non_persistent_buffers_set']:
            raise ValueError(error)
        if any(value for key, value in a.items() if 'hooks' in key):
            raise ValueError(error)
        if a['_modules'].keys() != b['_modules'].keys() or a['_parameters'].keys() != b['_parameters'].keys():
            raise ValueError(error)
        for key, param in a['_parameters'].items():
            ref = b['_parameters'][key]
            if (type(param) is not torch.nn.Parameter or id(param) in seen_parameters or
                    tuple(param.shape) != tuple(ref.shape) or
                    vars(param) or param._backward_hooks or
                    getattr(param, '_post_accumulate_grad_hooks', None)):
                raise ValueError(error)
            seen_parameters.add(id(param))
        ignored = {'training', '_parameters', '_buffers', '_non_persistent_buffers_set',
                   '_modules', '_is_full_backward_hook', '_element_vocabulary', '_bond_vocabulary'}
        for key in a.keys() - ignored:
            if 'hooks' not in key and (type(a[key]) is not type(b[key]) or a[key] != b[key]):
                raise ValueError(error)
        for key in a['_modules']:
            check(a['_modules'][key], b['_modules'][key])

    check(model, reference)


def train_torch_velocity(records, *, element_types, bond_types, alpha, epochs,
                         learning_rate, seed, patience=None, hidden=32, model=None):
    """Train full-batch SGD and return the best-validation snapshot.

    Explicit vocabularies are frozen copies, never inferred from any split.
    Train/val each require both branches; means are over samples (each sample
    uses its own 3N mean), then combined with alpha, irrespective of counts.
    Runs on CPU only. Record iteration and train/val copying see the caller's
    current default torch CPU RNG state; afterward the seed controls the default
    CPU RNG for model initialization and training. Its prior state is restored
    on success or failure, but seed alone does not reproduce random input
    generation. Inputs and callbacks must be trusted: copying and
    iteration may execute caller code, so isolation is not a sandbox. The CPU
    RNG and deterministic-algorithms setting are process-global; concurrent
    users must synchronize externally. Other RNGs (including CUDA, Python,
    NumPy and independent torch generators) are not controlled or restored.
    An optional model must be an exact, standard TorchAtomVelocity with standard
    submodules, no hooks, buffers, instance overrides or added attributes;
    subclasses and customized models formerly accepted are now rejected. This
    also rejects installed PyTorch global module hooks. This check is not a
    sandbox against monkeypatches, concurrent mutation or untrusted code.
    Pass a model to start from a deep copy, or omit it for seed-controlled
    initialization. Exceptions and non-finite values never return success.
    """
    alpha, rate = _number(alpha, 'alpha'), _number(learning_rate, 'learning_rate')
    if not 0 <= alpha <= 1 or rate <= 0:
        raise ValueError('alpha must be in [0,1] and learning_rate positive')
    if type(epochs) is not int or epochs <= 0:
        raise ValueError('epochs must be a positive integer')
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError('seed must be an integer in [0, 2**63)')
    if patience is not None and (type(patience) is not int or patience <= 0):
        raise ValueError('patience must be a positive integer')
    if type(hidden) is not int or hidden <= 0:
        raise ValueError('hidden must be positive')
    if not isinstance(element_types, dict) or not element_types or any(type(k) is not str or not k for k in element_types):
        raise ValueError('element_types must map element strings to indices')
    if not isinstance(bond_types, dict) or not bond_types or any(type(k) not in (int, float) or not math.isfinite(k) or k not in (1, 1.5, 2, 3) for k in bond_types):
        raise ValueError('bond_types must map structural bond orders to indices')
    old_determinism = torch.are_deterministic_algorithms_enabled()
    old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        with torch.random.fork_rng(devices=[]):
            # Snapshot only train and val sample bodies; test metadata only.
            samples = _records(records)
            _check_global_hooks()
            if model is not None:
                _check_standard_model(model)
            if model is not None and any(p.device.type != 'cpu' for p in model.parameters()):
                raise ValueError('training supports CPU models only')
            if any(type(v) is not int or v < 0 for v in list(element_types.values()) + list(bond_types.values())):
                raise ValueError('vocabulary indices must be nonnegative integers')
            torch.random.default_generator.manual_seed(seed)
            torch.use_deterministic_algorithms(True)
            work = deepcopy(model) if model is not None else TorchAtomVelocity(
                max(element_types.values()) + 1, max(bond_types.values()) + 1, hidden=hidden)
            work.bind_vocabulary(deepcopy(element_types), deepcopy(bond_types))
            adapter = TorchVelocityAdapter(work, element_types=deepcopy(element_types),
                                           bond_types=deepcopy(bond_types))
            _finite_model(work)
            groups = {key: tuple(_prepare(s, key[1], adapter) for s in group)
                      for key, group in samples.items()}
            optimizer = torch.optim.SGD(work.parameters(), lr=rate)
            train_history, val_history = [], []
            best_loss, best_epoch, best = float('inf'), 0, None
            stale = 0
            for epoch in range(epochs + 1):
                work.eval()
                with torch.no_grad():
                    _, train_score = _objective(work, groups, 'train', alpha)
                    _, val_score = _objective(work, groups, 'val', alpha)
                train_history.append(train_score)
                val_history.append(val_score)
                if val_score.total < best_loss:
                    best_loss, best_epoch, best = val_score.total, epoch, deepcopy(work)
                    stale = 0
                else:
                    stale += 1
                    if patience is not None and stale >= patience:
                        break
                if epoch == epochs:
                    break
                work.train()
                optimizer.zero_grad(set_to_none=True)
                objective, _ = _objective(work, groups, 'train', alpha)
                objective.backward()
                _finite_model(work, gradients=True)
                optimizer.step()
                _finite_model(work)
            return TorchTrainingResult(tuple(train_history), tuple(val_history), best_epoch,
                                       best, tuple(sorted(adapter.element_types.items(), key=lambda x: x[1])),
                                       tuple(sorted(adapter.bond_types.items(), key=lambda x: x[1])))
    finally:
        torch.use_deterministic_algorithms(old_determinism, warn_only=old_warn)
