"""Experimental in-memory full-batch training, not a formal trainer or evaluation.

A caller-declared complete manifest is checked before fetching train/val only.
Neither initial weights nor data origin, actual identities, split truth, chemical
completeness, atom correspondence, or absence of leakage are authenticated.
The fetcher is trusted: it can independently read test or change external state;
exceptions cannot roll back callback, hook, device, RNG, or other side effects.
No files are saved. This prototype is not integrated with the formal trainer.
"""

from copy import deepcopy
from dataclasses import dataclass, fields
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


def _tensor_snapshot(value, name):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f'{name} must be a Tensor')
    if value.requires_grad or not value.is_leaf:
        raise ValueError(f'{name} must be a no-grad leaf Tensor')
    return value.detach().clone()


def _sample_snapshot(value, entry, expected_binding):
    if type(value) is not PairedChiralSample:
        raise TypeError('fetcher must return PairedChiralSample values')
    if value.source_id != entry.source_id or value.parent_id != entry.parent_id:
        raise ValueError('sample source/parent does not match manifest')
    if type(value.source_id) is not str or type(value.parent_id) is not str:
        raise TypeError('sample source/parent must be strings')
    if type(value.condition) is not ChiralCondition:
        raise TypeError('sample condition must be ChiralCondition')
    condition = ChiralCondition(**{
        field.name: _tensor_snapshot(getattr(value.condition, field.name), field.name)
        for field in fields(ChiralCondition)
    })
    names = ('start_global', 'start_repair', 'endpoint', 't_global', 't_repair',
             'retained_mask')
    data = {name: _tensor_snapshot(getattr(value, name), name) for name in names}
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


def _objective(model, samples, vocabularies, bond_categories, alpha):
    glob, repair, masks = [], [], []
    for sample in samples:
        losses = chiral_cfm_loss(
            model, condition=sample.condition, vocabularies=vocabularies,
            bond_categories=bond_categories, start_global=sample.start_global,
            endpoint_global=sample.endpoint, t_global=sample.t_global,
            start_repair=sample.start_repair, endpoint_repair=sample.endpoint,
            t_repair=sample.t_repair, retained_mask=sample.retained_mask, alpha=alpha)
        glob.append(losses.glob)
        repair.append(losses.repair)
        masks.append(CenterMasks(sample.source_id, sample.parent_id,
                                 tuple(losses.glob_valid.detach().cpu().tolist()),
                                 tuple(losses.repair_valid.detach().cpu().tolist()),
                                 tuple(tuple(row) for row in
                                       sample.condition.tetrahedra.detach().cpu().tolist()),
                                 tuple(sample.condition.target_sign.detach().cpu().tolist())))
    g, r = torch.stack(glob).mean(), torch.stack(repair).mean()
    total = (1 - alpha) * g + alpha * r
    if not all(torch.isfinite(x).item() for x in (g, r, total)):
        raise ValueError('non-finite mean loss')
    score = SplitScore(float(g.detach().item()), float(r.detach().item()),
                       float(total.detach().item()), tuple(masks))
    return total, score


def train_torch_chiral_velocity(manifest, *, fetcher, model, vocabularies,
                                bond_categories, epochs, learning_rate, alpha):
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

    One chiral_cfm_loss call per graph and objective pass uses the same endpoint
    for both branches. Average each 3N branch loss across graphs, then use
    (1-alpha)*glob + alpha*repair. SGD takes one full-batch step per epoch;
    epoch zero is the supplied initial model, and each epoch is validated.
    Lowest validation total wins, ties retaining the earliest. No random data
    is generated here, nor is reproducibility or RNG isolation promised.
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
    work = deepcopy(model)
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
        return _sample_snapshot(fetcher(source_id), entries[source_id], expected_binding)

    loaded = fetch_authorized(manifest, authorized_splits=('train', 'val'),
                              fetcher=fetch_snapshot)
    groups = {split: tuple(item.value for item in loaded if item.metadata.split == split)
              for split in ('train', 'val')}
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
                                deepcopy(vocabularies), deepcopy(bond_categories))
