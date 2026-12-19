"""CPU full-batch trajectory training with caller-defined split identities.

Only train and validation records are accepted; no test set is requested or read.
IDs and data authenticity are caller assertions, not provenance verification.
As in trajectory_loss, callbacks see only the current graph and context, never
future targets as arguments. The caller must ensure callbacks, feature inputs,
closures and transition results do not leak labels, mutate inputs or models, use
randomness, or have side effects; stateful callbacks are unsupported. These
requirements cannot be enforced by this module.
Feature callbacks must return (type_ids, node_features, condition) as expected
by the scorer. Any returned tensor with requires_grad or a grad_fn is rejected,
not detached; caller-owned differentiable feature encoders are not supported.

Scoring uses trajectory_loss's *training mode* with autograd enabled, including
validation; validation is run on a separate model copy, not eval/no_grad.
Only the three built-in CPU architectures with their standard deterministic
submodules and no user hooks are supported. Training is not concurrency-safe:
the CPU torch RNG is process-global and is temporarily seeded and restored.
No concurrent torch RNG use, model mutation or callback activity is supported.
This is a training primitive, not evidence of real-data or chemical validity.
Registered PyTorch global module forward, backward and registration hooks are
rejected, not cleared. This check uses PyTorch private hook registries and fails
closed if they are unavailable. The caller must prevent concurrent registration
or removal of hooks; the check is not atomic with model execution. The model,
records and callbacks must be trusted ordinary objects; this is not a sandbox
for monkey-patched instances, hostile deepcopy, or callbacks registering hooks.
"""
from copy import deepcopy
from dataclasses import dataclass
from collections.abc import Mapping
import math

import torch
from torch import nn

from .torch_proposal import TorchGraphProposal
from .torch_edge_proposal import TorchEdgeGraphProposal
from .torch_bound_proposal import TorchBoundGraphProposal
from .torch_trajectory import Trajectory, trajectory_loss


@dataclass(frozen=True)
class TrajectoryRecord:
    parent_id: str
    source_id: str
    trajectory: Trajectory


@dataclass(frozen=True)
class TrajectoryTrainingResult:
    train_losses: tuple
    val_losses: tuple
    best_epoch: int
    best_model: TorchGraphProposal


def _records(records, label):
    if type(records) not in (tuple, list) or not records:
        raise ValueError(f"{label} must be a nonempty list or tuple")
    for r in records:
        if (type(r) is not TrajectoryRecord or type(r.parent_id) is not str or
                not r.parent_id or type(r.source_id) is not str or not r.source_id or
                type(r.trajectory) is not Trajectory):
            raise ValueError(f"invalid {label} record")
    return tuple(records)


def _check_model(model):
    classes = (TorchGraphProposal, TorchEdgeGraphProposal, TorchBoundGraphProposal)
    if type(model) not in classes:
        raise ValueError("model must be an exact built-in proposal class")
    expected = {"type_embedding": nn.Embedding, "action_embedding": nn.Embedding,
                "node_encoder": nn.Linear, "message": nn.Linear, "update": nn.Linear,
                "score": nn.Sequential, "score.0": nn.Linear,
                "score.1": nn.Tanh, "score.2": nn.Linear}
    if type(model) in classes[1:]:
        expected.update({"edge_encoder": nn.Sequential, "edge_encoder.0": nn.Linear,
                         "edge_encoder.1": nn.Tanh, "edge_encoder.2": nn.Linear})
    actual = dict(model.named_modules())
    if set(actual) != {"", *expected} or any(type(actual[k]) is not t for k, t in expected.items()):
        raise ValueError("model must have standard deterministic submodules")
    for module in actual.values():
        if (any(k in module.__dict__ for k in ("forward", "train", "_edge_messages")) or
                module._forward_hooks or module._forward_pre_hooks or
                module._backward_hooks or module._backward_pre_hooks or
                module._buffers):
            raise ValueError("model hooks, overrides or buffers are unsupported")
    params = tuple(model.parameters())
    if not params or any(p.device.type != "cpu" for p in params):
        raise ValueError("only CPU models are supported")
    if not any(p.requires_grad for p in params):
        raise ValueError("model must have trainable parameters")
    _finite(params, "parameter")


def _finite(values, label):
    for value in values:
        if value is not None and not bool(torch.isfinite(value).all()):
            raise ValueError(f"non-finite {label}")


def _check_global_module_hooks():
    # Private registries are the only available way to observe all registered
    # global module hooks without removing them. Refuse unknown torch layouts.
    module = torch.nn.modules.module
    names = ("_global_forward_pre_hooks", "_global_forward_hooks",
             "_global_backward_pre_hooks", "_global_backward_hooks",
             "_global_module_registration_hooks", "_global_parameter_registration_hooks",
             "_global_buffer_registration_hooks")
    discovered = {name for name in vars(module) if name.startswith("_global_")
                  and name.endswith("_hooks")}
    if discovered != set(names):
        raise RuntimeError("cannot inspect PyTorch global module hooks")
    for name in names:
        registry = getattr(module, name, None)
        if not isinstance(registry, Mapping):
            raise RuntimeError("cannot inspect PyTorch global module hooks")
        if registry:
            raise ValueError("global module hooks are unsupported")


def _score(model, trajectories, callbacks, features):
    # trajectory_loss itself requires enabled autograd and sets training=True.
    # Isolate both scoring passes from the update model and each other.
    snapshot = deepcopy(model)
    with torch.enable_grad():
        loss = trajectory_loss(snapshot, trajectories, callbacks, features)
    _finite((loss,), "loss")
    return float(loss.detach())


def train_trajectory(model, train_records, val_records, callbacks, features, *,
                     learning_rate, epochs, seed, patience=None):
    """Train a deep copy with full-batch SGD; select earliest minimum val loss.

    Explicit positive finite ``learning_rate`` specifies SGD without momentum or
    weight decay. ``epochs`` updates follow an epoch-zero measurement. Both
    histories include epoch zero and every executed update. Optional positive
    patience stops after that many successive non-improving validations; exact
    ties never replace an earlier best. The returned best model is an
    independent copy; input model parameters, gradients and flags remain intact.
    CPU torch RNG is restored on success or failure, assuming exclusive use and
    the callback obligations documented above. Other random sources are not used
    or managed by this module. Data bodies are deep-copied prior to callbacks.
    """
    if type(epochs) is not int or epochs < 0:
        raise ValueError("epochs must be a nonnegative integer")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if patience is not None and (type(patience) is not int or patience <= 0):
        raise ValueError("patience must be a positive integer or None")
    if (type(learning_rate) not in (int, float) or
            not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("learning_rate must be positive and finite")
    train = _records(train_records, "train")
    val = _records(val_records, "val")
    for field in ("parent_id", "source_id"):
        if {getattr(r, field) for r in train} & {getattr(r, field) for r in val}:
            raise ValueError(f"{field} overlaps between train and val")
    _check_model(model)
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise ValueError("autograd must be enabled")
    if not callable(features):
        raise ValueError("features must be callable")

    def checked_features(graph, protein, region):
        type_ids, node_features, condition = features(graph, protein, region)
        for tensor in (type_ids, node_features, condition):
            if isinstance(tensor, torch.Tensor) and (tensor.requires_grad or tensor.grad_fn is not None):
                raise ValueError("features must not carry an autograd graph")
        return type_ids, node_features, condition

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        # Registration hooks can themselves be triggered during copying; reject
        # before copying and again after all caller-owned data have been copied.
        _check_global_module_hooks()
        work = deepcopy(model)
        train_items = deepcopy(tuple(r.trajectory for r in train))
        val_items = deepcopy(tuple(r.trajectory for r in val))
        _check_global_module_hooks()
        optimizer = torch.optim.SGD((p for p in work.parameters() if p.requires_grad),
                                    lr=learning_rate)
        train_losses, val_losses = [], []
        best_loss, best_epoch, best, stale = math.inf, 0, None, 0
        for epoch in range(epochs + 1):
            _finite(work.parameters(), "parameter")
            train_loss = _score(work, train_items, callbacks, checked_features)
            val_loss = _score(work, val_items, callbacks, checked_features)
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            if val_loss < best_loss:
                best_loss, best_epoch, best = val_loss, epoch, deepcopy(work)
                stale = 0
            else:
                stale += 1
            if epoch == epochs or (patience is not None and stale >= patience):
                break
            optimizer.zero_grad(set_to_none=True)
            loss = trajectory_loss(work, train_items, callbacks, checked_features)
            _finite((loss,), "loss")
            loss.backward()
            grads = tuple(p.grad for p in work.parameters() if p.requires_grad)
            if not any(g is not None for g in grads):
                raise ValueError("no trainable parameter gradient")
            _finite(grads, "gradient")
            optimizer.step()
            _finite(work.parameters(), "parameter")
        return TrajectoryTrainingResult(tuple(train_losses), tuple(val_losses), best_epoch, best)
