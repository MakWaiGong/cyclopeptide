"""Deterministic full-batch orchestration for a small velocity prototype.

Splits, parent/source identities and mode labels are supplied by the caller;
their correctness, independence and provenance cannot be established here.
Repair pairs are reconstruction diagnostics derived from their clean endpoints,
and the inputs or construction metadata may themselves leak labels. This is
not a blind benchmark, a molecular model, or evidence of real-model training.
Test samples are never accessed: only their declared identity and labels are
read for consistency checks. Both train and validation require both branches.
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from math import fsum

from .core import _number
from .repair_velocity import RepairConditionalVelocity
from .training_data import PairRecord


@dataclass(frozen=True)
class TrainingResult:
    """Immutable snapshots; index zero of each history is initialization.

    Later indices are post-update epochs. Ties retain the earliest snapshot.
    No model or sample objects are returned or modified.
    """
    train_loss: tuple
    val_loss: tuple
    best_epoch: int
    best_parameters: tuple


def _records(records):
    if isinstance(records, (str, bytes, Mapping)):
        raise ValueError("records must be a nonempty iterable of PairRecord")
    try:
        records = tuple(records)
    except TypeError:
        raise ValueError("records must be a nonempty iterable of PairRecord") from None
    if not records:
        raise ValueError("records must be a nonempty iterable of PairRecord")
    groups = {(split, mode): [] for split in ("train", "val")
              for mode in ("glob", "repair")}
    parents, sources, identities = {}, {}, set()
    for record in records:
        if not isinstance(record, PairRecord):
            raise ValueError("records must contain PairRecord instances")
        split, mode = record.split, record.mode
        parent, source = record.parent_id, record.source_id
        if type(split) is not str or split not in ("train", "val", "test"):
            raise ValueError("invalid split label")
        if type(mode) is not str or mode not in ("glob", "repair"):
            raise ValueError("invalid mode label")
        if any(type(x) is not str or not x.strip() for x in (parent, source)):
            raise ValueError("parent_id and source_id must be nonempty strings")
        if type(record.seed) is not int or type(record.replica) is not int or record.replica < 0:
            raise ValueError("invalid record seed or replica")
        if parent in parents and parents[parent] != split:
            raise ValueError("parent identity overlaps splits")
        if source in sources and sources[source] != (parent, split):
            raise ValueError("source identity overlaps parents or splits")
        parents[parent], sources[source] = split, (parent, split)
        identity = (source, record.seed, record.replica, mode)
        if identity in identities:
            raise ValueError("duplicate pair identity")
        identities.add(identity)
        if split != "test":
            groups[split, mode].append(record)
    if any(not group for group in groups.values()):
        raise ValueError("train and val must each contain glob and repair records")
    # Sorting provides replay independent of record input order. Never inspect a
    # test sample or its contents, even when validating other records.
    samples = {}
    for key, group in groups.items():
        ordered = sorted(group, key=lambda r: (r.parent_id, r.source_id, r.seed, r.replica))
        snapshots = []
        for record in ordered:
            sample = deepcopy(record.sample)
            try:
                if sample.condition.data["mode"] != record.mode:
                    raise ValueError("record mode does not match sample mode")
            except (AttributeError, KeyError, TypeError):
                raise ValueError("invalid sample condition or mode") from None
            snapshots.append(sample)
        samples[key] = tuple(snapshots)
    return samples


def _objective(model, samples, split, alpha):
    losses, gradients = [], []
    for mode in ("glob", "repair"):
        loss, gradient = model.loss_and_gradient(samples[split, mode])
        losses.append(_number(loss, "loss"))
        gradients.append(tuple(_number(g, "gradient") for g in gradient))
    try:
        weights = (1.0 - alpha, alpha)
        loss = _number(fsum(w * x for w, x in zip(weights, losses)), "loss")
        gradient = tuple(_number(fsum(w * gradients[i][j] for i, w in enumerate(weights)),
                                 "gradient") for j in range(14))
    except OverflowError:
        raise ValueError("non-finite numerical result") from None
    return loss, gradient


def train_repair_velocity(records, *, alpha, epochs, learning_rate, parameters=None,
                          seed=None, patience=None):
    """Fit shared scalar weights using train and choose a snapshot only by val.

    Each objective is (1-alpha)*mean(glob) + alpha*mean(repair), irrespective of
    branch sizes. Parameters or a seed may initialize the model; absent both,
    initialization is zero. `epochs` counts full-batch updates. Optional
    `patience` stops after that many consecutive non-improving val epochs.
    All scores include the initial model (epoch 0). Any numerical failure aborts
    rather than returning or saving a potentially damaged snapshot.
    """
    alpha = _number(alpha, "alpha")
    rate = _number(learning_rate, "learning_rate")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    if rate <= 0:
        raise ValueError("learning_rate must be positive")
    if type(epochs) is not int or epochs <= 0:
        raise ValueError("epochs must be a positive integer")
    if patience is not None and (type(patience) is not int or patience <= 0):
        raise ValueError("patience must be a positive integer")
    samples = _records(records)
    model = RepairConditionalVelocity(parameters=parameters, seed=seed)
    train_loss, gradient = _objective(model, samples, "train", alpha)
    val_loss, _ = _objective(model, samples, "val", alpha)
    train_history, val_history = [train_loss], [val_loss]
    best_epoch, best_loss, best_parameters = 0, val_loss, tuple(model.parameters)
    stale = 0
    for epoch in range(1, epochs + 1):
        try:
            updated = tuple(_number(w - rate * g, "updated parameter")
                            for w, g in zip(model.parameters, gradient))
        except OverflowError:
            raise ValueError("non-finite numerical result") from None
        model.parameters = updated
        train_loss, gradient = _objective(model, samples, "train", alpha)
        val_loss, _ = _objective(model, samples, "val", alpha)
        train_history.append(train_loss)
        val_history.append(val_loss)
        if val_loss < best_loss:
            best_epoch, best_loss = epoch, val_loss
            best_parameters = tuple(model.parameters)
            stale = 0
        else:
            stale += 1
            if patience is not None and stale >= patience:
                break
    return TrainingResult(tuple(train_history), tuple(val_history), best_epoch, best_parameters)
