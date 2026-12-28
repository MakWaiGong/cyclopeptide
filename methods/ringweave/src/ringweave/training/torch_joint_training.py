"""Explicit, non-resumable training and zero-update preflight for joint flow.

All scientific settings are caller choices, not recommended/optimal defaults.
Complete source/parent/split metadata is audited before fetching train/val; test
bodies are never requested. Record source_split must match the manifest, and
the complete target vocabulary/unit declaration must match a bound model. The
shared loader rebinds each canonical endpoint to the catalog's stereo directions.
These checks do not authenticate provenance, physical geometry, actual frame
alignment, split independence, or prediction quality.
The fetcher and Python hooks remain trusted code with irreversible side effects.

CPU staging budgets cover retained records and their CPU tensor payloads, not
the fetcher's allocations, Python allocator overhead, model copies, expanded
ghost/prior states, autograd, CUDA memory, or peak process memory. One graph's
autograd graph is held at a time. No real-data run is authorized by this module.
There is no checkpoint adaptation, optimizer resume, AMP, or CUDA fallback.
"""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
import math
import random
import sys

import torch

from ..data.joint_loading import JointTrainingRecord, validate_joint_training_record
from ringweave.flow.joint_dynamics import joint_flow_loss, make_joint_path
from ringweave.flow.split_scoped_loading import fetch_authorized
from ringweave.models.torch_joint_flow import TorchJointFlow


@dataclass(frozen=True)
class JointTrainingOptions:
    """Required caller choices; no scientifically best defaults are asserted.

    ``alpha`` is the repair weight: (1-alpha)*global + alpha*repair.
    Both task weights and all noise scales must be strictly positive. Repair
    selects floor(actual_atom_count*retained_fraction) canonical prefix atoms;
    their references receive fresh Gaussian noise and are NOT fixed positions.
    ``batch_size`` counts graphs; the final partial batch uses its actual size.
    The seed controls private CPU randomness, not caller model initialization.
    Fixed train/val path probes measure losses, never generated-endpoint quality.
    CUDA reproducibility across hardware/kernels is not promised.
    """

    epochs: int
    lr: float
    batch_size: int
    seed: int
    device: str
    coordinate_weight: float
    discrete_weight: float
    alpha: float
    noise_scale: float
    ghost_scale: float
    repair_noise_scale: float
    retained_fraction: float
    max_grad_norm: float
    max_staging_records: int
    max_staging_bytes: int

    def __post_init__(self):
        for name in ('epochs', 'batch_size', 'max_staging_records', 'max_staging_bytes'):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f'{name} must be a positive integer')
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError('seed must be an integer in [0, 2**63)')
        for name in ('lr', 'coordinate_weight', 'discrete_weight', 'noise_scale',
                     'ghost_scale', 'repair_noise_scale', 'max_grad_norm'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be positive and finite')
        for name in ('alpha', 'retained_fraction'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'{name} must be finite and in [0, 1]')
        if type(self.device) is not str:
            raise ValueError('device must be cpu, cuda, or cuda:<index>')
        indexed = (self.device.startswith('cuda:') and self.device[5:].isascii()
                   and self.device[5:].isdecimal())
        if self.device not in ('cpu', 'cuda') and not indexed:
            raise ValueError('device must be cpu, cuda, or cuda:<index>')


@dataclass(frozen=True)
class JointSplitScore:
    """Graph-mean fixed stochastic path probes, NOT endpoint quality metrics."""

    glob: float
    repair: float
    total: float
    coordinate: float
    discrete: float
    graphs: int


@dataclass(frozen=True)
class RepairCorruption:
    """Compact simulation declaration, without storing per-update masks."""

    source_id: str
    parent_id: str
    actual_atom_count: int
    retained_atom_count: int
    retained_fraction: float
    repair_noise_scale: float
    selection: str = 'canonical-atom-prefix-floor'
    all_slots_movable: bool = True


@dataclass(frozen=True)
class JointPreflightResult:
    train: JointSplitScore
    val: JointSplitScore
    options: JointTrainingOptions
    layout_fingerprint: str
    probe_seeds: dict
    staged_records: int
    staging_bytes: int
    corruption: tuple
    gradient_norms: dict
    optimizer_steps: int = 0
    finite_gradients: bool = True
    parameters_unchanged: bool = True
    global_rng_preserved: bool = True
    threads_preserved: bool = True
    modes_preserved: bool = True
    probe_description: str = 'fixed independent path-loss probes; not endpoint quality'


@dataclass(frozen=True, eq=False)
class JointTrainingResult:
    train: tuple
    val: tuple
    best_epoch: int
    best_model: TorchJointFlow
    epochs: int
    optimizer_steps: int
    final_parameter_delta_linf: float
    options: JointTrainingOptions
    layout_fingerprint: str
    probe_seeds: dict
    staged_records: int
    staging_bytes: int
    corruption: tuple
    probe_description: str = 'fixed independent path-loss probes; not endpoint quality'


@dataclass(frozen=True, eq=False)
class _StagedRecord:
    record: JointTrainingRecord
    tokens: torch.Tensor
    slot_indices: torch.Tensor
    coordinates: torch.Tensor
    target_coordinates: torch.Tensor
    target_elements: torch.Tensor
    target_residues: torch.Tensor
    interface_mask: torch.Tensor


def _device(options):
    if options.device == 'cpu':
        return torch.device('cpu')
    if not torch.cuda.is_available():
        raise ValueError('CUDA was requested but is not available; no CPU fallback')
    index = torch.cuda.current_device() if options.device == 'cuda' else int(options.device[5:])
    if not 0 <= index < torch.cuda.device_count():
        raise ValueError('requested CUDA device index is unavailable; no CPU fallback')
    return torch.device('cuda', index)


def _finite_model(model, *, gradients=False):
    found = False
    for parameter in model.parameters():
        value = parameter.grad if gradients else parameter
        if value is not None:
            found = True
            if not torch.isfinite(value).all().item():
                raise ValueError('non-finite gradient' if gradients else 'non-finite parameter')
    if not found:
        raise ValueError('no gradients' if gradients else 'no parameters')


def _record_bytes(record):
    """Conservative retained Python-object accounting, not an RSS guarantee."""
    seen = set()

    def size(value):
        if id(value) in seen:
            return 0
        seen.add(id(value))
        total = sys.getsizeof(value)
        if isinstance(value, dict):
            total += sum(size(key) + size(item) for key, item in value.items())
        elif isinstance(value, (tuple, list)):
            total += sum(size(item) for item in value)
        return total

    return sys.getsizeof(record) + size(vars(record))


def _snapshot(record, entry, work):
    if type(record) is not JointTrainingRecord:
        raise TypeError('fetcher must return exact JointTrainingRecord values')
    record = deepcopy(record)
    validate_joint_training_record(record, catalog=work.catalog)
    if record.source_id != entry.source_id or record.parent_id != entry.parent_id:
        raise ValueError('record source/parent identity does not match manifest')
    declared_split = record.provenance.get('source_split')
    if type(declared_split) is not str or declared_split not in ('train', 'val'):
        raise ValueError('record provenance.source_split must explicitly declare train or val')
    if declared_split != entry.split:
        raise ValueError('record provenance.source_split does not match manifest split')
    if record.provenance.get('target_encoding') != work.get_extra_state()['target_encoding']:
        raise ValueError('record target_encoding does not match the model binding')
    if record.layout_fingerprint != work.layout.fingerprint():
        raise ValueError('record layout fingerprint does not match model')
    # Do not let a missing actual atom be relabelled a ghost, even if a future
    # record validator weakens its contract. Order is canonical, not set equality.
    actual = tuple(work.catalog.decode_endpoint(record.tokens).slot_indices)
    if (not actual or record.slot_indices != actual or len(set(actual)) != len(actual)
            or len(record.coordinates) != len(actual)):
        raise ValueError('slot_indices must exactly cover all actual endpoint atoms in order')
    for values, upper, name in (
            (record.target_elements, work.num_target_elements, 'target_elements'),
            (record.target_residues, work.num_target_residues, 'target_residues')):
        if any(type(value) is not int or not 0 <= value < upper for value in values):
            raise ValueError(f'{name} contains unknown indices, including non-interface rows')
    return record


def _prepare(manifest, fetcher, model, options):
    if type(options) is not JointTrainingOptions:
        raise TypeError('options must be JointTrainingOptions')
    options = replace(options)
    if type(model) is not TorchJointFlow:
        raise TypeError('model must be an exact TorchJointFlow, not an old coordinate model')
    if not callable(fetcher):
        raise TypeError('fetcher must be callable')
    if torch.is_inference_mode_enabled():
        raise RuntimeError('joint flow training/preflight cannot run in inference_mode')
    # The shared selector performs the FULL audit before these harmless local
    # metadata callbacks. No user fetch is invoked until counts/budgets pass.
    metadata = fetch_authorized(manifest, authorized_splits=('train', 'val'),
                                fetcher=lambda _source: None)
    if {item.metadata.split for item in metadata} != {'train', 'val'}:
        raise ValueError('manifest must contain both train and val records')
    if len(metadata) > options.max_staging_records:
        raise ValueError('CPU staging record budget exceeded before fetch')
    device = _device(options)
    parameters = tuple(model.parameters())
    if not parameters:
        raise ValueError('model has no parameters')
    dtype = parameters[0].dtype
    if dtype not in (torch.float32, torch.float64) or any(p.dtype != dtype for p in parameters):
        raise ValueError('model parameters must share float32 or float64 dtype')
    model_metadata = model.get_extra_state()  # Validates fixed catalog/layout and target encoding.
    if model_metadata.get('target_encoding') is None:
        raise ValueError('model target_encoding must be explicitly bound before fetching records')
    _finite_model(model)
    work = deepcopy(model).to(device=device)
    work.zero_grad(set_to_none=True)
    entries = {item.metadata.source_id: item.metadata for item in metadata}
    used_bytes = 0
    float_bytes = torch.empty((), dtype=dtype).element_size()

    def fetch_snapshot(source):
        nonlocal used_bytes
        record = _snapshot(fetcher(source), entries[source], work)
        n, m = len(record.coordinates), len(record.target_coordinates)
        payload = ((n + m) * 3 * float_bytes + len(record.tokens) * 8
                   + n * 8 + m * (8 + 8 + 1))
        cost = _record_bytes(record) + payload
        if used_bytes + cost > options.max_staging_bytes:
            raise ValueError('CPU staging bytes budget exceeded')
        staged = _StagedRecord(
            record, torch.tensor(record.tokens, dtype=torch.long, device='cpu'),
            torch.tensor(record.slot_indices, dtype=torch.long, device='cpu'),
            torch.tensor(record.coordinates, dtype=dtype, device='cpu'),
            torch.tensor(record.target_coordinates, dtype=dtype, device='cpu'),
            torch.tensor(record.target_elements, dtype=torch.long, device='cpu'),
            torch.tensor(record.target_residues, dtype=torch.long, device='cpu'),
            torch.tensor(record.interface_mask, dtype=torch.bool, device='cpu'))
        if not all(torch.isfinite(value).all().item() for value in
                   (staged.coordinates, staged.target_coordinates)):
            raise ValueError('coordinates overflow the model dtype during CPU staging')
        used_bytes += cost
        return staged

    loaded = fetch_authorized(manifest, authorized_splits=('train', 'val'), fetcher=fetch_snapshot)
    groups = {split: tuple(item.value for item in loaded if item.metadata.split == split)
              for split in ('train', 'val')}
    corruption = tuple(RepairCorruption(
        item.value.record.source_id, item.value.record.parent_id,
        len(item.value.record.coordinates),
        math.floor(len(item.value.record.coordinates) * options.retained_fraction),
        float(options.retained_fraction), float(options.repair_noise_scale)) for item in loaded)
    return work, groups, options, used_bytes, corruption


def _seeds(seed):
    return {name: (seed + offset) % 2**63 for name, offset in (
        ('train_probe', 17), ('val_probe', 29), ('gradient_probe', 43),
        ('optimization', 59), ('order', 71))}


def _generator(seed):
    return torch.Generator(device='cpu').manual_seed(seed)


def _open_uniform(shape, dtype, generator):
    """Reject representable endpoints, never replace them by an epsilon."""
    values = torch.rand(shape, dtype=dtype, device='cpu', generator=generator)
    for _ in range(32):
        bad = (values <= 0) | (values >= 1)
        if not bad.any().item():
            return values
        values[bad] = torch.rand((int(bad.sum().item()),), dtype=dtype,
                                 device='cpu', generator=generator)
    raise ValueError('private uniform generator repeatedly returned interval endpoints')


def _draw_path(sample, work, options, generator, *, mode, diagnostic=False):
    """Generate all random states afresh; endpoint data stay on label side."""
    dtype = sample.coordinates.dtype
    device = next(work.parameters()).device
    k = work.layout.num_atom_slots
    center = sample.target_coordinates[sample.interface_mask].mean(dim=0)
    if not torch.isfinite(center).all().item():
        raise ValueError('non-finite selected interface center')

    def gaussian(scale):
        return center + scale * torch.randn((k, 3), dtype=dtype, device='cpu',
                                             generator=generator)

    start = gaussian(options.noise_scale)
    endpoint = gaussian(options.ghost_scale)
    endpoint[sample.slot_indices] = sample.coordinates
    context = {name: getattr(sample, name).to(device=device) for name in
               ('target_coordinates', 'target_elements', 'target_residues', 'interface_mask')}
    context['mode'] = mode
    if mode == 'repair':
        count = math.floor(len(sample.record.coordinates) * options.retained_fraction)
        retained_slots = sample.slot_indices[:count]
        reference = torch.zeros_like(start)
        mask = torch.zeros(k, dtype=torch.bool, device='cpu')
        noisy = sample.coordinates[:count] + options.repair_noise_scale * torch.randn(
            (count, 3), dtype=dtype, device='cpu', generator=generator)
        reference[retained_slots] = noisy
        mask[retained_slots] = True
        start[retained_slots] = noisy
        context.update(retained_positions=reference.to(device=device),
                       retained_mask=mask.to(device=device))
    if diagnostic:
        # An explicit all-MASK probe makes the discrete-gradient test informative
        # even when a random finite-size probe happens to reveal every token.
        time = torch.tensor(.5, dtype=dtype, device='cpu')
        uniforms = torch.full((work.layout.num_tokens,), .75, dtype=dtype, device='cpu')
    else:
        time = _open_uniform((), dtype, generator)
        uniforms = _open_uniform((work.layout.num_tokens,), dtype, generator)
    path = make_joint_path(
        sample.tokens.to(device=device), endpoint.to(device=device), start.to(device=device),
        t=time.to(device=device), reveal_uniforms=uniforms.to(device=device),
        layout=work.layout, mode=mode)
    return path, context


def _loss(work, path, context, options):
    losses = joint_flow_loss(work, path, context, coordinate_weight=options.coordinate_weight,
                             discrete_weight=options.discrete_weight)
    if not all(torch.isfinite(value).item() for value in
               (losses.total, losses.coordinate, losses.discrete)):
        raise ValueError('non-finite joint flow loss')
    return losses


def _pair(work, sample, options, generator):
    glob = _loss(work, *_draw_path(sample, work, options, generator, mode='glob'), options)
    repair = _loss(work, *_draw_path(sample, work, options, generator, mode='repair'), options)
    return glob, repair


def _score(work, samples, options, seed):
    rng = _generator(seed)  # Recreated for identical probes at every epoch.
    columns = [[] for _ in range(5)]
    alpha = options.alpha
    with torch.no_grad():
        for sample in samples:
            glob, repair = _pair(work, sample, options, rng)
            values = (glob.total, repair.total,
                      (1 - alpha) * glob.total + alpha * repair.total,
                      (1 - alpha) * glob.coordinate + alpha * repair.coordinate,
                      (1 - alpha) * glob.discrete + alpha * repair.discrete)
            for column, value in zip(columns, values):
                column.append(float(value.item()))
    means = [math.fsum(value / len(samples) for value in column) for column in columns]
    if not all(math.isfinite(value) for value in means):
        raise ValueError('non-finite graph-mean score')
    return JointSplitScore(*means, len(samples))


@contextmanager
def _isolated_rng():
    """Restore standard global RNGs; all algorithm randomness is private anyway.

    Existing CUDA RNG states are restored without initializing CUDA on CPU runs.
    Initialization of a previously unused requested CUDA device is an unavoidable
    device side effect. This is not a sandbox for arbitrary hooks/concurrency.
    """
    cpu = torch.random.get_rng_state().clone()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    python = random.getstate()
    numpy = sys.modules.get('numpy')
    numpy_state = deepcopy(numpy.random.get_state()) if numpy is not None else None
    try:
        yield
    finally:
        torch.random.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
        random.setstate(python)
        if numpy_state is not None:
            numpy.random.set_state(numpy_state)


def _model_snapshot(model):
    return (tuple((name, value.detach().clone()) for name, value in
                  tuple(model.named_parameters()) + tuple(model.named_buffers())),
            tuple((name, None if value.grad is None else value.grad.detach().clone())
                  for name, value in model.named_parameters()),
            tuple(module.training for module in model.modules()))


def _assert_snapshot(model, snapshot, *, check_gradients=True):
    tensors, gradients, modes = snapshot
    now = dict(tuple(model.named_parameters()) + tuple(model.named_buffers()))
    if set(now) != {name for name, _ in tensors} or any(
            not torch.equal(now[name], value) for name, value in tensors):
        raise RuntimeError('preflight changed parameters or buffers')
    if check_gradients:
        current = dict(model.named_parameters())
        for name, old in gradients:
            new = current[name].grad
            if (old is None) != (new is None) or (old is not None and not torch.equal(old, new)):
                raise RuntimeError('preflight changed caller gradients')
    if tuple(module.training for module in model.modules()) != modes:
        raise RuntimeError('preflight changed caller module modes')


def _gradient_norms(loss, work):
    named = tuple((name, parameter) for name, parameter in work.named_parameters()
                  if parameter.requires_grad)
    gradients = torch.autograd.grad(loss, tuple(parameter for _, parameter in named),
                                    retain_graph=True, allow_unused=True)
    norms, shared = [], []
    for (name, _parameter), grad in zip(named, gradients):
        if grad is not None:
            if not torch.isfinite(grad).all().item():
                raise ValueError('non-finite independent objective gradient')
            norm = float(torch.linalg.vector_norm(grad.detach().double()).item())
            norms.append(norm)
            if name.startswith('shared_trunk.'):
                shared.append(norm)
    total, shared_total = math.hypot(*norms), math.hypot(*shared)
    if not math.isfinite(total) or total <= 0 or not math.isfinite(shared_total) or shared_total <= 0:
        raise ValueError('objective must give finite nonzero gradients including shared trunk')
    return total, shared_total


def preflight_joint_flow(manifest, fetcher, model, options):
    """Audit, score fixed probes and backpropagate on a copy; NEVER create SGD.

    All train and val records are validated before any model forward. Validation
    has no backward pass. An extra all-MASK train probe independently tests both
    objective gradients and their shared trunk, then a mixed global/repair loss
    performs backward. Parameters, caller gradients, modes, thread counts and
    standard global RNG state are preserved. Failing checks raise, not a fake
    successful zero-step result. No scientific or real-data quality is implied.
    """
    if type(model) is not TorchJointFlow:
        raise TypeError('model must be an exact TorchJointFlow')
    original = _model_snapshot(model)
    threads = (torch.get_num_threads(), torch.get_num_interop_threads())
    with _isolated_rng():
        work, groups, options, byte_count, corruption = _prepare(manifest, fetcher, model, options)
        work.eval()
        before = _model_snapshot(work)
        seeds = _seeds(options.seed)
        train = _score(work, groups['train'], options, seeds['train_probe'])
        val = _score(work, groups['val'], options, seeds['val_probe'])
        rng = _generator(seeds['gradient_probe'])
        evidence = dict(coordinate=0., discrete=0., shared_coordinate=0., shared_discrete=0.)
        with torch.enable_grad():
            for sample in groups['train']:
                work.zero_grad(set_to_none=True)
                glob = _loss(work, *_draw_path(sample, work, options, rng,
                                               mode='glob', diagnostic=True), options)
                for name in ('coordinate', 'discrete'):
                    total, shared = _gradient_norms(getattr(glob, name), work)
                    evidence[name] = max(evidence[name], total)
                    evidence['shared_' + name] = max(evidence['shared_' + name], shared)
                repair = _loss(work, *_draw_path(sample, work, options, rng, mode='repair'), options)
                ((1 - options.alpha) * glob.total + options.alpha * repair.total).backward()
                _finite_model(work, gradients=True)
        work.zero_grad(set_to_none=True)
        _assert_snapshot(work, before)
        result = JointPreflightResult(train, val, options, work.layout.fingerprint(), seeds,
                                      sum(map(len, groups.values())), byte_count, corruption, evidence)
    _assert_snapshot(model, original)
    if threads != (torch.get_num_threads(), torch.get_num_interop_threads()):
        raise RuntimeError('preflight changed process thread settings')
    return result


def train_joint_flow(manifest, fetcher, model, options):
    """Explicit SGD opt-in on a deep copy; default callers should use preflight.

    Every sample visit resamples independent global/repair times, token reveals,
    prior starts and extended ghost labels. Graph-mean SGD and gradient clipping
    precede each update. Epoch-zero validation participates in best-model choice;
    ties keep the earliest epoch. Best weights can thus equal the input even if
    final parameters changed. ``final_parameter_delta_linf`` disambiguates this.
    Histories contain five scalar means per split/epoch, never epoch-sized masks.
    Exceptions propagate, so a failed partial run is not misreported as step zero.
    """
    with _isolated_rng():
        work, groups, options, byte_count, corruption = _prepare(manifest, fetcher, model, options)
        seeds = _seeds(options.seed)
        path_rng, order_rng = _generator(seeds['optimization']), _generator(seeds['order'])
        optimizer = torch.optim.SGD(work.parameters(), lr=options.lr)
        train, val = [], []
        best_loss, best_epoch, best_model, steps = math.inf, 0, None, 0
        for epoch in range(options.epochs + 1):
            work.eval()
            train.append(_score(work, groups['train'], options, seeds['train_probe']))
            val.append(_score(work, groups['val'], options, seeds['val_probe']))
            if val[-1].total < best_loss:
                best_loss, best_epoch, best_model = val[-1].total, epoch, deepcopy(work)
            if epoch == options.epochs:
                break
            work.train()
            order = torch.randperm(len(groups['train']), device='cpu', generator=order_rng).tolist()
            for offset in range(0, len(order), options.batch_size):
                batch = order[offset:offset + options.batch_size]
                optimizer.zero_grad(set_to_none=True)
                with torch.enable_grad():
                    for index in batch:
                        glob, repair = _pair(work, groups['train'][index], options, path_rng)
                        loss = (1 - options.alpha) * glob.total + options.alpha * repair.total
                        (loss / len(batch)).backward()
                        del glob, repair, loss
                _finite_model(work, gradients=True)
                torch.nn.utils.clip_grad_norm_(work.parameters(), options.max_grad_norm,
                                               error_if_nonfinite=True)
                _finite_model(work, gradients=True)
                optimizer.step()
                steps += 1
                _finite_model(work)
                optimizer.zero_grad(set_to_none=True)
        delta = max(float((after.detach().cpu().double() - before.detach().cpu().double()).abs().max())
                    for before, after in zip(model.parameters(), work.parameters()))
        return JointTrainingResult(tuple(train), tuple(val), best_epoch, best_model,
                                   options.epochs, steps, delta, options, work.layout.fingerprint(),
                                   seeds, sum(map(len, groups.values())), byte_count, corruption)
