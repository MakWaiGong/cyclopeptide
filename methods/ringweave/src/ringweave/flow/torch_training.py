"""Replayable CPU training for the optional single-graph torch velocity model.

The caller supplies split and parent identities and fixed vocabularies; this
module cannot establish their provenance or prevent encoded/partial label leaks.
Endpoint-derived repair starts and their reversible seeds are reconstruction
diagnostics, not blind-test inputs. Nothing here claims molecular or scientific
performance. Test record metadata is checked, but test samples are never read.
Optional CPU pause/resume uses the separate restricted checkpoint format.
"""
from copy import deepcopy
from collections import Counter
from dataclasses import dataclass
import math
import hashlib
import json
import platform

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



@dataclass(frozen=True)
class TorchTrainingPaused:
    """A checkpoint was published; keep sha256 separately in trusted storage."""
    epoch: int
    sha256: str


def _resume_context(groups, records, *, source_identity, alpha, rate, epochs,
                    seed, patience, hidden, element_types, bond_types):
    # Hash the *actual* ordered tensors consumed by _objective, not repr(samples).
    digest = hashlib.sha256()
    def add(data):
        digest.update(len(data).to_bytes(8, 'big'))
        digest.update(data)
    for key, items in groups.items():
        add(json.dumps(key).encode('ascii'))
        for item in items:
            for value in item:
                if isinstance(value, torch.Tensor):
                    add(json.dumps([str(value.dtype), list(value.shape)]).encode('ascii'))
                    add(value.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
                else:
                    add(value.encode('ascii'))
    identities = sorted((r.split, r.mode, r.parent_id, r.source_id, r.seed, r.replica)
                        for r in records)
    # These source bytes are a change detector, not proof of code provenance;
    # monkeypatching, callbacks and dependencies remain the caller's trust duty.
    from pathlib import Path
    import ringweave.flow.core as core
    import ringweave.flow.repair_velocity as repair
    import ringweave.flow.torch_adapter as adapter
    import ringweave.flow.torch_velocity as velocity
    import ringweave.flow.training as training
    import ringweave.flow.trainable as trainable
    import ringweave.training.checkpoint as checkpoint
    modules = (core, repair, adapter, velocity, training, trainable, checkpoint)
    code = hashlib.sha256()
    for path in (Path(__file__), *(Path(m.__file__) for m in modules)):
        data = path.read_bytes()
        code.update(len(data).to_bytes(8, 'big'))
        code.update(data)
    manifest = {'source_identity': source_identity, 'ordered_tensors_sha256': digest.hexdigest(),
                'record_metadata': [list(row) for row in identities],
                'implementation_sha256': code.hexdigest(), 'protocol': 'torch-resume-v1'}
    config = {'alpha': alpha, 'learning_rate': rate, 'epochs': epochs, 'seed': seed,
              'patience': patience, 'hidden': hidden,
              'element_types': sorted([k, v] for k, v in element_types.items()),
              'bond_types': sorted([float(k), v] for k, v in bond_types.items()),
              'torch': str(torch.__version__), 'python': platform.python_version(),
              'platform': platform.platform(), 'threads': torch.get_num_threads(),
              'interop_threads': torch.get_num_interop_threads(),
              'default_dtype': str(torch.get_default_dtype()),
              'torch_build': torch.__config__.show()}
    return manifest, config


def _restore_training(state, work, optimizer, epochs, patience, groups, alpha):
    data = state['training']
    required = {'phase', 'epoch', 'train', 'val', 'best_epoch', 'stale', 'best'}
    if type(data) is not dict or set(data) != required or data['phase'] != 'after_validation_before_step':
        raise ValueError('invalid resume phase or training state')
    epoch, best_epoch, stale = data['epoch'], data['best_epoch'], data['stale']
    if (type(epoch) is not int or not 0 <= epoch < epochs or
            type(best_epoch) is not int or not 0 <= best_epoch <= epoch or
            type(stale) is not int or stale != epoch - best_epoch or
            (patience is not None and stale >= patience)):
        raise ValueError('invalid checkpoint epoch or early-stop state')
    def scores(rows):
        if type(rows) is not list or len(rows) != epoch + 1:
            raise ValueError('invalid checkpoint history')
        result = []
        for row in rows:
            if (type(row) is not list or len(row) != 3 or
                    any(type(v) is not float or not math.isfinite(v) for v in row)):
                raise ValueError('invalid checkpoint loss')
            dtype = next(work.parameters()).dtype
            glob = torch.tensor(row[0], dtype=dtype, device='cpu')
            repair = torch.tensor(row[1], dtype=dtype, device='cpu')
            total = torch.tensor(row[2], dtype=dtype, device='cpu')
            if (any(float(t) != v for t, v in zip((glob, repair, total), row)) or
                    row[0] < 0 or row[1] < 0 or row[2] < 0 or
                    float((1 - alpha) * glob + alpha * repair) != row[2]):
                raise ValueError('invalid checkpoint weighted loss')
            result.append(Losses(*row))
        return result
    train, val = scores(data['train']), scores(data['val'])
    if min(range(len(val)), key=lambda i: val[i].total) != best_epoch:
        raise ValueError('invalid best epoch')
    best_so_far, consecutive = float('inf'), 0
    for score in val:
        if score.total < best_so_far:
            best_so_far, consecutive = score.total, 0
        else:
            consecutive += 1
            if patience is not None and consecutive >= patience:
                raise ValueError('checkpoint history already reached early stop')
    if type(data['best']) is not dict:
        raise ValueError('invalid best model')
    expected = work.state_dict()
    stored_best = data['best']
    if set(stored_best) != set(expected):
        raise ValueError('invalid best model state')
    for name, value in expected.items():
        other = stored_best[name]
        if isinstance(value, torch.Tensor):
            if (not isinstance(other, torch.Tensor) or other.dtype != value.dtype or
                    other.device.type != 'cpu' or other.shape != value.shape):
                raise ValueError('invalid best model tensor')
        elif other != value:
            raise ValueError('invalid best model metadata')
    best = deepcopy(work)
    best.load_state_dict(stored_best, strict=True)
    _finite_model(best)
    if (state['optimizer']['state'] or len(state['optimizer']['param_groups']) != 1 or
            state['optimizer'] != optimizer.state_dict()):
        raise ValueError('invalid SGD state')
    work.load_state_dict(state['model'], strict=True)
    _finite_model(work)
    if best_epoch == epoch:
        for name, value in work.state_dict().items():
            other = best.state_dict()[name]
            if (isinstance(value, torch.Tensor) and not torch.equal(value, other)) or (
                    not isinstance(value, torch.Tensor) and value != other):
                raise ValueError('current and best snapshots disagree at best epoch')
    # Re-evaluate only for consistency, not history updates. This extra forward
    # is isolated from the saved and caller CPU RNG; callbacks must be trusted.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        for snapshot, index in ((work, epoch), (best, best_epoch)):
            if any(module.training for module in snapshot.modules()) or any(
                    param.grad is not None for param in snapshot.parameters()):
                raise ValueError('snapshot must be eval with no gradients')
            for split, history in (('train', train), ('val', val)):
                _, actual = _objective(snapshot, groups, split, alpha)
                if actual != history[index]:
                    raise ValueError('checkpoint snapshot and history mismatch')
    optimizer.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['torch_cpu_rng'])
    return epoch, train, val, best_epoch, stale, best

def _validate_resume_options(*, model, pause_at, checkpoint_path, resume_sha256, source_identity):
    opt_in = any(v is not None for v in (pause_at, checkpoint_path, resume_sha256, source_identity))
    if opt_in:
        if model is not None:
            raise ValueError('resume supports only the trainer-created standard CPU model')
        if type(source_identity) is not str or not source_identity.strip() or checkpoint_path is None:
            raise ValueError('resume requires a stable trusted source_identity and checkpoint_path')
        if (pause_at is None) == (resume_sha256 is None):
            raise ValueError('choose exactly one of pause_at or resume_sha256')
    return opt_in


def _validate_scalar_options(*, alpha, learning_rate, epochs, pause_at, seed, patience, hidden, element_types, bond_types):
    alpha, rate = _number(alpha, 'alpha'), _number(learning_rate, 'learning_rate')
    if not 0 <= alpha <= 1 or rate <= 0:
        raise ValueError('alpha must be in [0,1] and learning_rate positive')
    if type(epochs) is not int or epochs <= 0:
        raise ValueError('epochs must be a positive integer')
    if pause_at is not None and (type(pause_at) is not int or not 0 <= pause_at < epochs):
        raise ValueError('pause_at must be an epoch before the total epochs')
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
    return alpha, rate


def _validate_vocabulary_indices(element_types, bond_types):
    if any(type(v) is not int or v < 0 for v in list(element_types.values()) + list(bond_types.values())):
        raise ValueError('vocabulary indices must be nonnegative integers')


def train_torch_velocity(records, *, element_types, bond_types, alpha, epochs,
                         learning_rate, seed, patience=None, hidden=32, model=None,
                         pause_at=None, checkpoint_path=None, resume_sha256=None,
                         source_identity=None):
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

    Strictly opt-in pause: provide pause_at (0 <= pause_at < epochs), a new
    checkpoint_path, and a stable caller-supplied source_identity string. Returns
    TorchTrainingPaused after that epoch's validation and best/stale update,
    before the next optimizer step; if early stopping occurs first, returns the
    normal final result. Resume with the same total epochs and options, path,
    source_identity and the separately retained trusted resume_sha256, omitting
    pause_at. Resume performs extra read-only eval/no-grad train/val forwards
    for current and best snapshot consistency without recording new history or
    taking an optimizer step; the next training step is not repeated. This mode
    supports only the
    trainer-created standard CPU model and imports safetensors lazily.

    The caller must supply trusted code, callbacks, checkpoint/digest, source
    identity, parent directories and a stable, single-process CPU environment;
    no sandbox, provenance or cross-version/hardware reproducibility is claimed.
    Source-byte hashes and source_identity are change detectors, not proof of
    provenance. Consistency checks do not authenticate the producer or prove
    the prior training trajectory; a trusted checkpoint and separate digest are
    required. Tensor hashes cover actual ordered prepared train/val inputs;
    test record metadata is checked but its body is never accessed. The caller
    must synchronize process-global settings and avoid monkeypatches, RNG-using
    checkpoint callbacks and concurrent file or model mutation. Input copying
    can execute trusted caller code and must produce the same tensors. Checkpoint
    publication never overwrites; its digest must be retained separately. If
    post-publication sync or cleanup fails, an exception may leave a published
    file without a returned digest. Do not blindly retry or trust a digest
    recomputed from that uncertain file; reconcile it with a trusted authority.
    """
    opt_in = _validate_resume_options(model=model, pause_at=pause_at,
        checkpoint_path=checkpoint_path, resume_sha256=resume_sha256,
        source_identity=source_identity)
    if opt_in:
        from ringweave.training.checkpoint import load_checkpoint, save_checkpoint
    alpha, rate = _validate_scalar_options(alpha=alpha, learning_rate=learning_rate,
        epochs=epochs, pause_at=pause_at, seed=seed, patience=patience, hidden=hidden,
        element_types=element_types, bond_types=bond_types)
    old_determinism = torch.are_deterministic_algorithms_enabled()
    old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        with torch.random.fork_rng(devices=[]):
            # Snapshot only train and val sample bodies; test metadata only.
            if opt_in:
                records = tuple(records)
            samples = _records(records)
            _check_global_hooks()
            if model is not None:
                _check_standard_model(model)
            if model is not None and any(p.device.type != 'cpu' for p in model.parameters()):
                raise ValueError('training supports CPU models only')
            _validate_vocabulary_indices(element_types, bond_types)
            torch.random.default_generator.manual_seed(seed)
            torch.use_deterministic_algorithms(True)
            work = deepcopy(model) if model is not None else TorchAtomVelocity(
                max(element_types.values()) + 1, max(bond_types.values()) + 1, hidden=hidden)
            if opt_in and any(p.device.type != 'cpu' for p in work.parameters()):
                raise ValueError('resume supports CPU models only')
            work.bind_vocabulary(deepcopy(element_types), deepcopy(bond_types))
            adapter = TorchVelocityAdapter(work, element_types=deepcopy(element_types),
                                           bond_types=deepcopy(bond_types))
            _finite_model(work)
            groups = {key: tuple(_prepare(s, key[1], adapter) for s in group)
                      for key, group in samples.items()}
            optimizer = torch.optim.SGD(work.parameters(), lr=rate)
            train_history, val_history = [], []
            best_loss, best_epoch, best = float('inf'), 0, None
            stale, start_epoch = 0, 0
            if opt_in:
                manifest, config = _resume_context(groups, records, source_identity=source_identity,
                    alpha=alpha, rate=rate, epochs=epochs, seed=seed, patience=patience,
                    hidden=hidden, element_types=element_types, bond_types=bond_types)
                if resume_sha256 is not None:
                    work.eval()
                    optimizer.zero_grad(set_to_none=True)
                    loaded = load_checkpoint(checkpoint_path, sha256=resume_sha256, model=work,
                                             optimizer=optimizer, manifest=manifest, config=config)
                    start_epoch, train_history, val_history, best_epoch, stale, best = _restore_training(
                        loaded, work, optimizer, epochs, patience, groups, alpha)
                    best_loss = val_history[best_epoch].total
            for epoch in range(start_epoch, epochs + 1):
                if not (opt_in and resume_sha256 is not None and epoch == start_epoch):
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
                    if opt_in and pause_at == epoch:
                        optimizer.zero_grad(set_to_none=True)
                        training_state = {'phase': 'after_validation_before_step', 'epoch': epoch,
                            'train': [[x.glob, x.repair, x.total] for x in train_history],
                            'val': [[x.glob, x.repair, x.total] for x in val_history],
                            'best_epoch': best_epoch, 'stale': stale, 'best': deepcopy(best.state_dict())}
                        digest = save_checkpoint(checkpoint_path, model=work, optimizer=optimizer,
                                                 manifest=manifest, config=config, training_state=training_state)
                        return TorchTrainingPaused(epoch, digest)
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
