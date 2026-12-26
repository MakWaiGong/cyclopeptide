"""Chiral flow training with legacy full-batch and opt-in minibatch paths.

A caller-declared complete manifest is checked before fetching train/val only.
Neither initial weights nor data origin, actual identities, split truth, chemical
completeness, atom correspondence, or absence of leakage are authenticated.
The fetcher is trusted: it can independently read test or change external state;
exceptions cannot roll back callback, hook, device, RNG, or other side effects.
The opt-in path stages samples on CPU and transfers one graph at a time.
It resamples interpolation times, not starts or endpoints. No files or optimizer
checkpoints are saved; this is not a benchmark or a resumable formal trainer.
"""

from copy import deepcopy
from dataclasses import dataclass, fields, replace
import math

import torch

from .chiral_encoding_binding import ChiralEncodingBinding, _snapshot_encoding_binding
from .split_scoped_loading import ManifestEntry, fetch_authorized
from .torch_chiral_loss import ChiralCondition, chiral_cfm_loss
from .torch_chiral_velocity import TorchChiralAtomVelocity


@dataclass(frozen=True, eq=False)
class PairedChiralSample:
    """One declared graph with two starts and one shared endpoint.

    Tensor values, including all condition fields, must be leaves with
    requires_grad=False. The record itself does not freeze tensor contents.
    ``encoding_binding`` is a caller declaration, not proof of actual tensor
    encodings or units. The optional default preserves old construction calls,
    but training now rejects a missing or mismatched binding: migrating old
    training records is a breaking change. The appended dataclass field also
    changes field introspection and serialized representations.
    """

    source_id: str
    parent_id: str
    condition: ChiralCondition
    start_global: torch.Tensor
    start_repair: torch.Tensor
    endpoint: torch.Tensor
    t_global: torch.Tensor
    t_repair: torch.Tensor
    retained_mask: torch.Tensor
    encoding_binding: ChiralEncodingBinding | None = None


@dataclass(frozen=True)
class CenterMasks:
    """Intermediate geometry validity, not a stereochemical success measure.

    Each mask entry corresponds to the same-index caller-declared tetrahedra
    row (center, three ordered neighbors) and target_sign; these snapshots do
    not authenticate the declarations or describe the endpoint result.
    False includes degenerate centers; an empty mask means no centers were
    declared. True is not a claim of correct endpoint chirality.
    """

    source_id: str
    parent_id: str
    glob_valid: tuple
    repair_valid: tuple
    tetrahedra: tuple
    target_sign: tuple


@dataclass(frozen=True)
class SplitScore:
    """Per-graph branch means, alpha-weighted total, and ordered masks."""

    glob: float
    repair: float
    total: float
    masks: tuple


@dataclass(frozen=True)
class ChiralTrainingOptions:
    """Explicit opt-in to graph minibatches and stochastic flow times.

    ``batch_size`` counts graphs, not atoms. Every graph contributes its own
    3N-normalized global/repair loss, and the actual final batch length is used
    for gradient normalization. ``device`` is 'cpu', 'cuda', or 'cuda:<index>';
    unavailable CUDA is an error, never a request for CPU fallback. Model dtype
    is preserved (float32/float64 only); AMP and distributed training are not
    enabled. ``seed`` seeds private CPU generators for order and times, not model
    initialization, callbacks or global RNGs. CUDA determinism is not promised.

    Validation and reported train scores use the original, fixed sample times.
    Only optimization resamples the two independent U[0,1) times, when enabled.
    Starts, conditions and endpoints remain fixed. Disabling both shuffle and
    resample_times with one full-size batch and max_grad_norm=None gives the same
    mathematical update as the legacy path, not necessarily bitwise-identical
    floating-point sums. Returned center masks describe these fixed-time probes,
    not every stochastic optimization step.
    """

    device: str
    batch_size: int
    seed: int
    shuffle: bool = True
    resample_times: bool = True
    max_grad_norm: float | None = None

    def __post_init__(self):
        if type(self.device) is not str:
            raise ValueError('device must be cpu, cuda, or cuda:<index>')
        indexed_cuda = (self.device.startswith('cuda:') and
                        self.device[5:].isascii() and self.device[5:].isdecimal())
        if self.device not in ('cpu', 'cuda') and not indexed_cuda:
            raise ValueError('device must be cpu, cuda, or cuda:<index>')
        if type(self.batch_size) is not int or self.batch_size <= 0:
            raise ValueError('batch_size must be a positive graph count')
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError('seed must be an integer in [0, 2**63)')
        if type(self.shuffle) is not bool or type(self.resample_times) is not bool:
            raise ValueError('shuffle and resample_times must be bools')
        if self.max_grad_norm is not None and (
                type(self.max_grad_norm) not in (int, float) or
                not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0):
            raise ValueError('max_grad_norm must be None or positive and finite')


@dataclass(frozen=True, eq=False)
class ChiralTrainingResult:
    """Scores indexed by epoch, starting at zero, and an independent best model.

    The returned model remains mutable. Source/parent IDs are declarations,
    and the input model's initialization and training data are not certified.
    """

    train: tuple
    val: tuple
    best_epoch: int
    best_model: TorchChiralAtomVelocity
    epochs: int
    learning_rate: float
    alpha: float
    vocabularies: dict
    bond_categories: dict
    training_options: ChiralTrainingOptions | None = None
    optimizer_steps: int = 0


def _validate_manifest(manifest):
    # This check is intentionally complete and precedes every callback, including
    # the nonempty split check. fetch_authorized repeats its own validation.
    if type(manifest) is not tuple:
        raise ValueError('manifest must be a tuple of ManifestEntry values')
    sources, parents = set(), {}
    counts = {'train': 0, 'val': 0}
    for entry in manifest:
        if type(entry) is not ManifestEntry:
            raise ValueError('manifest entries must be ManifestEntry values')
        source, parent, split = entry.source_id, entry.parent_id, entry.split
        if any(type(value) is not str or not value.strip() for value in (source, parent)):
            raise ValueError('source_id and parent_id must be nonempty strings')
        if type(split) is not str or split not in ('train', 'val', 'test'):
            raise ValueError('split must be train, val, or test')
        if source in sources:
            raise ValueError('source IDs must be unique')
        if parent in parents and parents[parent] != split:
            raise ValueError('parent identity overlaps splits')
        sources.add(source)
        parents[parent] = split
        if split in counts:
            counts[split] += 1
    if not counts['train'] or not counts['val']:
        raise ValueError('manifest must contain at least one train and one val source')


def _tensor_snapshot(value, name, *, device=None):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f'{name} must be a Tensor')
    if value.requires_grad or not value.is_leaf:
        raise ValueError(f'{name} must be a no-grad leaf Tensor')
    if device is not None:
        return value.detach().to(device=device, copy=True)
    return value.detach().clone()


def _sample_snapshot(value, entry, expected_binding, *, device=None):
    if type(value) is not PairedChiralSample:
        raise TypeError('fetcher must return PairedChiralSample values')
    if value.source_id != entry.source_id or value.parent_id != entry.parent_id:
        raise ValueError('sample source/parent does not match manifest')
    if type(value.source_id) is not str or type(value.parent_id) is not str:
        raise TypeError('sample source/parent must be strings')
    if type(value.condition) is not ChiralCondition:
        raise TypeError('sample condition must be ChiralCondition')
    condition = ChiralCondition(**{
        field.name: _tensor_snapshot(getattr(value.condition, field.name), field.name,
                                     device=device)
        for field in fields(ChiralCondition)
    })
    names = ('start_global', 'start_repair', 'endpoint', 't_global', 't_repair',
             'retained_mask')
    data = {name: _tensor_snapshot(getattr(value, name), name, device=device) for name in names}
    binding = _snapshot_encoding_binding(getattr(value, 'encoding_binding', None))
    if binding != expected_binding:
        raise ValueError('sample encoding binding does not match the training model')
    return PairedChiralSample(entry.source_id, entry.parent_id, condition,
                              **data, encoding_binding=binding)


def _finite_parameters(model, *, gradients=False):
    found = False
    for parameter in model.parameters():
        value = parameter.grad if gradients else parameter
        if value is not None:
            found = True
            if not torch.isfinite(value).all().item():
                raise ValueError('non-finite gradient' if gradients else 'non-finite parameter')
    if not found:
        raise ValueError('no gradients' if gradients else 'no parameters')


def _sample_loss(model, sample, vocabularies, bond_categories, alpha):
    return chiral_cfm_loss(
        model, condition=sample.condition, vocabularies=vocabularies,
        bond_categories=bond_categories, start_global=sample.start_global,
        endpoint_global=sample.endpoint, t_global=sample.t_global,
        start_repair=sample.start_repair, endpoint_repair=sample.endpoint,
        t_repair=sample.t_repair, retained_mask=sample.retained_mask, alpha=alpha)


def _center_masks(sample, losses):
    return CenterMasks(sample.source_id, sample.parent_id,
                       tuple(losses.glob_valid.detach().cpu().tolist()),
                       tuple(losses.repair_valid.detach().cpu().tolist()),
                       tuple(tuple(row) for row in
                             sample.condition.tetrahedra.detach().cpu().tolist()),
                       tuple(sample.condition.target_sign.detach().cpu().tolist()))


def _objective(model, samples, vocabularies, bond_categories, alpha):
    glob, repair, masks = [], [], []
    for sample in samples:
        losses = _sample_loss(model, sample, vocabularies, bond_categories, alpha)
        glob.append(losses.glob)
        repair.append(losses.repair)
        masks.append(_center_masks(sample, losses))
    g, r = torch.stack(glob).mean(), torch.stack(repair).mean()
    total = (1 - alpha) * g + alpha * r
    if not all(torch.isfinite(x).item() for x in (g, r, total)):
        raise ValueError('non-finite mean loss')
    score = SplitScore(float(g.detach().item()), float(r.detach().item()),
                       float(total.detach().item()), tuple(masks))
    return total, score


def _training_device(options):
    if options.device == 'cpu':
        return torch.device('cpu')
    if not torch.cuda.is_available():
        raise ValueError('CUDA was requested but is not available')
    index = (torch.cuda.current_device() if options.device == 'cuda'
             else int(options.device[5:]))
    if not 0 <= index < torch.cuda.device_count():
        raise ValueError('requested CUDA device index is unavailable')
    device = torch.device('cuda', index)
    if device.index != index:
        raise ValueError('requested CUDA device index is not representable')
    return device


def _sample_on_device(sample, device):
    """Move every tensor without casting categorical, mask or floating dtypes."""
    condition = ChiralCondition(**{
        field.name: getattr(sample.condition, field.name).to(device=device)
        for field in fields(ChiralCondition)
    })
    names = ('start_global', 'start_repair', 'endpoint', 't_global', 't_repair',
             'retained_mask')
    return replace(sample, condition=condition, **{
        name: getattr(sample, name).to(device=device) for name in names
    })


def _minibatch_score(model, samples, vocabularies, bond_categories, alpha):
    """Fixed-time per-graph means, with no full-split device tensor retention."""
    glob, repair, masks = [], [], []
    device = model.atom_embedding.weight.device
    with torch.no_grad():
        for stored in samples:
            sample = _sample_on_device(stored, device)
            losses = _sample_loss(model, sample, vocabularies, bond_categories, alpha)
            glob.append(float(losses.glob.item()))
            repair.append(float(losses.repair.item()))
            masks.append(_center_masks(sample, losses))
            del sample, losses
    # Scale before summing so a finite mean does not overflow its unscaled sum.
    count = len(samples)
    g = math.fsum(value / count for value in glob)
    r = math.fsum(value / count for value in repair)
    total = (1 - alpha) * g + alpha * r
    if not all(math.isfinite(value) for value in (g, r, total)):
        raise ValueError('non-finite mean loss')
    return SplitScore(g, r, total, tuple(masks))


def _train_minibatches(work, groups, vocabularies, bond_categories, *, epochs,
                       learning_rate, alpha, options):
    """One graph's autograd graph at a time, one SGD step per graph minibatch."""
    order_rng = torch.Generator(device='cpu').manual_seed(options.seed)
    time_rng = torch.Generator(device='cpu').manual_seed((options.seed + 1) % 2**63)
    optimizer = torch.optim.SGD(work.parameters(), lr=float(learning_rate))
    train_history, val_history = [], []
    best_loss, best_epoch, best_model = float('inf'), 0, None
    steps = 0
    device = work.atom_embedding.weight.device
    samples = groups['train']
    for epoch in range(epochs + 1):
        work.eval()
        train_score = _minibatch_score(work, samples, vocabularies, bond_categories, alpha)
        val_score = _minibatch_score(work, groups['val'], vocabularies, bond_categories, alpha)
        train_history.append(train_score)
        val_history.append(val_score)
        if val_score.total < best_loss:
            best_loss, best_epoch, best_model = val_score.total, epoch, deepcopy(work)
        if epoch == epochs:
            break
        work.train()
        order = (torch.randperm(len(samples), generator=order_rng, device='cpu').tolist()
                 if options.shuffle else list(range(len(samples))))
        for offset in range(0, len(order), options.batch_size):
            batch = order[offset:offset + options.batch_size]
            optimizer.zero_grad(set_to_none=True)
            with torch.enable_grad():
                for index in batch:
                    sample = _sample_on_device(samples[index], device)
                    if options.resample_times:
                        times = torch.rand(2, generator=time_rng, device='cpu',
                                           dtype=sample.endpoint.dtype).to(device=device)
                        sample = replace(sample, t_global=times[0], t_repair=times[1])
                    losses = _sample_loss(work, sample, vocabularies, bond_categories, alpha)
                    (losses.total / len(batch)).backward()
                    del sample, losses
            _finite_parameters(work, gradients=True)
            if options.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(work.parameters(), options.max_grad_norm,
                                               error_if_nonfinite=True)
                _finite_parameters(work, gradients=True)
            optimizer.step()
            _finite_parameters(work)
            optimizer.zero_grad(set_to_none=True)
            steps += 1
    return ChiralTrainingResult(
        tuple(train_history), tuple(val_history), best_epoch, best_model, epochs,
        float(learning_rate), float(alpha), deepcopy(vocabularies), deepcopy(bond_categories),
        training_options=options, optimizer_steps=steps)


def train_torch_chiral_velocity(manifest, *, fetcher, model, vocabularies,
                                bond_categories, epochs, learning_rate, alpha,
                                training_options=None):
    """Train a copied, already-bound exact model on fixed caller-supplied pairs.

    Validate the entire manifest, including test metadata, before fetch; fetch
    only train/val via fetch_authorized and compare each returned record's IDs.
    Both splits require at least one sample. No test body is requested. The
    fetcher remains trusted and can read test independently. The split and IDs
    are declarations and are not authenticated. Each sample must explicitly
    declare an encoding binding matching the copied model's unit, vocabularies
    and bond categories; it is never inferred for old records. Declaration
    equality cannot establish the actual tensor encodings, coordinate units or
    provenance. Independently snapshot each returned binding and record
    immediately; all its tensors must be no-grad leaves. A condition created
    from a grad-requiring tensor can contain non-leaves and will be rejected.
    This trainer does not compare frames between samples. Direct calls to the
    lower-level loss do not check the sample's encoding binding.

    With training_options=None the existing full-batch path is retained.
    Explicit ChiralTrainingOptions enables CPU-staged graph minibatches and
    CPU/CUDA training while preserving float32/float64 model dtype. Every
    source is still fetched once; all encoded train/val data stays in host
    memory. One graph is transferred and differentiated at a time, with
    gradients normalized by the actual batch length, including the remainder.
    Reported train/val scores use the original sample times; only optimization
    optionally resamples independent branch times. Starts and endpoints stay
    fixed. Private CPU order/time generators do not seed model initialization
    or isolate arbitrary callbacks; cross-device determinism is not promised.
    The selected model remains on the training device. No model architecture,
    sample fields, empty-center admission rules or checkpoint format changes.
    Result metadata appends training_options and optimizer_steps.

    One chiral_cfm_loss call per graph and objective pass uses the same endpoint
    for both branches. Average each 3N branch loss across graphs, then use
    (1-alpha)*glob + alpha*repair. Legacy SGD takes one full-batch step per epoch;
    epoch zero is the supplied initial model, and each epoch is validated.
    Lowest validation total wins, ties retaining the earliest. The legacy
    path generates no random data; complete reproducibility is not promised.
    An enclosing no_grad context is supported for the training step, which
    enables gradients locally; inference_mode is rejected before fetching.
    Tensors created in inference mode may still be incompatible with autograd.

    Model deepcopy can fail on non-leaf tensor attributes or custom extensions;
    successful copying isolates ordinary caller-owned inputs, not hooks, custom
    code, monkeypatching or concurrent mutation. Callbacks and hooks can have
    irreversible effects even on failure. Geometry masks are diagnostics only,
    and degenerate centers do not count as successful predictions. This API
    does not establish chemistry, data provenance or scientific performance.
    """
    if type(model) is not TorchChiralAtomVelocity:
        raise TypeError('model must be an exact TorchChiralAtomVelocity')
    if type(epochs) is not int or epochs <= 0:
        raise ValueError('epochs must be a positive integer')
    for value, name in ((learning_rate, 'learning_rate'), (alpha, 'alpha')):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f'{name} must be a finite number')
    if learning_rate <= 0 or not 0 <= alpha <= 1:
        raise ValueError('learning_rate must be positive and alpha in [0,1]')
    if not callable(fetcher):
        raise TypeError('fetcher must be callable')
    if torch.is_inference_mode_enabled():
        raise RuntimeError('training is not supported inside torch inference_mode')
    _validate_manifest(manifest)
    if training_options is not None:
        if type(training_options) is not ChiralTrainingOptions:
            raise TypeError('training_options must be ChiralTrainingOptions or None')
        # Snapshot and revalidate options before fetching any source.
        training_options = replace(training_options)
        device = _training_device(training_options)
        parameters = tuple(model.parameters())
        dtype = model.atom_embedding.weight.dtype
        if dtype not in (torch.float32, torch.float64) or any(
                parameter.dtype != dtype for parameter in parameters):
            raise ValueError('minibatch model parameters must share float32 or float64 dtype')
    work = deepcopy(model)
    if training_options is not None:
        work.to(device=device)
        work.zero_grad(set_to_none=True)
    if type(vocabularies) is not dict or set(vocabularies) != {
            'atoms', 'bonds', 'target_elements', 'target_residues'}:
        raise ValueError('vocabularies must contain the four explicit mappings')
    if any(type(value) is not dict for value in vocabularies.values()):
        raise ValueError('each vocabulary must be a dict')
    vocabularies = deepcopy(vocabularies)
    if type(bond_categories) is not dict:
        raise ValueError('bond_categories must be an explicit dict')
    bond_categories = deepcopy(bond_categories)
    state = work.get_extra_state()
    if state['vocabularies'] is None or state['bond_categories'] is None:
        raise ValueError('model vocabulary and bond categories must already be bound')
    work.check_vocabularies(**vocabularies)
    work.check_bond_categories(bond_categories)
    if state['vocabularies'] != vocabularies or state['bond_categories'] != bond_categories:
        raise ValueError('explicit mappings must match model bindings')
    expected_binding = ChiralEncodingBinding(
        coordinate_unit=state['coordinate_unit'], vocabularies=state['vocabularies'],
        bond_categories=state['bond_categories'])
    _finite_parameters(work)
    entries = {entry.source_id: entry for entry in manifest if entry.split != 'test'}

    def fetch_snapshot(source_id):
        return _sample_snapshot(fetcher(source_id), entries[source_id], expected_binding,
                                device='cpu' if training_options is not None else None)

    loaded = fetch_authorized(manifest, authorized_splits=('train', 'val'),
                              fetcher=fetch_snapshot)
    groups = {split: tuple(item.value for item in loaded if item.metadata.split == split)
              for split in ('train', 'val')}
    if training_options is not None:
        return _train_minibatches(
            work, groups, vocabularies, bond_categories, epochs=epochs,
            learning_rate=learning_rate, alpha=alpha, options=training_options)
    optimizer = torch.optim.SGD(work.parameters(), lr=float(learning_rate))
    train_history, val_history = [], []
    best_loss, best_epoch, best_model = float('inf'), 0, None
    for epoch in range(epochs + 1):
        work.eval()
        with torch.no_grad():
            _, train_score = _objective(work, groups['train'], vocabularies, bond_categories, alpha)
            _, val_score = _objective(work, groups['val'], vocabularies, bond_categories, alpha)
        train_history.append(train_score)
        val_history.append(val_score)
        if val_score.total < best_loss:
            best_loss, best_epoch, best_model = val_score.total, epoch, deepcopy(work)
        if epoch == epochs:
            break
        work.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.enable_grad():
            objective, _ = _objective(work, groups['train'], vocabularies, bond_categories, alpha)
            objective.backward()
        _finite_parameters(work, gradients=True)
        optimizer.step()
        _finite_parameters(work)
    return ChiralTrainingResult(tuple(train_history), tuple(val_history), best_epoch,
                                best_model, epochs, float(learning_rate), float(alpha),
                                deepcopy(vocabularies), deepcopy(bond_categories),
                                optimizer_steps=epochs)
