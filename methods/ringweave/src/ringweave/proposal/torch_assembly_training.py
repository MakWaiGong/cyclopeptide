"""Experimental CPU full-batch training for assembly trajectories.

Only caller-declared train and validation identities are compared; no test data
is accepted or inspected. Identity, provenance, and absence of leakage are not
verified. Records, metadata, features and callbacks must be trusted ordinary
objects. Callbacks and features must be deterministic and pure, including their
closures and transition results; they are called repeatedly, not cached. They
may otherwise reference external data or cause side effects. Deep copying is
not a sandbox and side effects cannot be rolled back. Concurrent use, mutation,
and hook registration are unsupported. Trajectories and their contents,
including protein and region, must support safe deep copying; non-leaf tensors
may fail to copy and are not silently detached.

The input scorer and its externally shared encoder are not updated under the
storage assumptions below. The entire scorer is copied for training and
separately for each scoring pass. Parameter storage checks compare virtual
address ranges only; they cannot detect distinct mappings of the same underlying
file pages or authenticate physical storage independence. Such mapped sharing is
unsupported: callers must supply ordinary independent memory. Encoder validation
reuses the existing transformer audit, which requires at least one trainable
encoder parameter even if a trainable sidecar would otherwise suffice. All
parameters must be contiguous CPU floating tensors with a common supported dtype;
noncontiguous parameters are rejected even when they do not overlap.
The CPU torch RNG is temporarily seeded and restored via fork_rng, assuming
exclusive use. Global module hooks are rejected, never removed; their private
registries must be inspectable. No claim is made about real data, chemistry,
nonzero gradients, or learned performance.
"""
from copy import deepcopy
from dataclasses import dataclass
import math

import torch
from torch import nn

from .torch_assembly_scorer import TorchAssemblyActionScorer, _CLOSURE_ROLES, _ROLES
from .torch_assembly_trajectory import AssemblyTrajectory, assembly_trajectory_loss
from .torch_trajectory_training import _check_global_module_hooks, _check_transformer, _finite


@dataclass(frozen=True)
class AssemblyTrajectoryRecord:
    parent_id: str
    source_id: str
    trajectory: AssemblyTrajectory


@dataclass(frozen=True)
class AssemblyTrajectoryTrainingResult:
    train_losses: tuple
    val_losses: tuple
    best_epoch: int
    best_model: TorchAssemblyActionScorer


def _records(records, label):
    if type(records) not in (list, tuple) or not records:
        raise ValueError(f"{label} must be a nonempty list or tuple")
    for record in records:
        if (type(record) is not AssemblyTrajectoryRecord or
                type(record.parent_id) is not str or not record.parent_id or
                type(record.source_id) is not str or not record.source_id or
                type(record.trajectory) is not AssemblyTrajectory):
            raise ValueError(f"invalid {label} record")
    return tuple(records)


def _check_scorer(model):
    """Audit registration trees and detectable virtual-address overlap."""
    def invalid():
        raise ValueError("scorer must have standard unaliased deterministic CPU modules and metadata")

    if type(model) is not TorchAssemblyActionScorer:
        invalid()
    children = {"encoder": None, "variant_embedding": nn.Embedding,
                "terminal_embedding": nn.Embedding, "edge_role_embedding": nn.Embedding,
                "edge_role_slot_embedding": nn.Embedding, "node_context": nn.Linear,
                "head": nn.Sequential}
    if not isinstance(model._modules, dict) or tuple(model._modules) != tuple(children):
        invalid()
    _check_transformer(model._modules["encoder"])
    encoder = model._modules["encoder"]
    h = encoder.type_embedding.embedding_dim
    width = model.head_hidden_dim
    expected_input = 4 * h + 2 * encoder.max_ports + len(encoder._rules) + 6 + encoder.condition_dim
    if (type(width) is not int or width < 1 or type(model.hidden_dim) is not int or
            model.hidden_dim != h or type(model.input_dim) is not int or
            model.input_dim != expected_input or type(model.role_slot_stride) is not int or
            model.role_slot_stride != max(1, encoder.max_ports)):
        invalid()
    variants, policies = model._variants, model._policies
    if type(variants) is not tuple or not variants or type(policies) is not tuple or not policies:
        invalid()
    templates = dict(encoder._ports_state)
    for index, item in enumerate(variants):
        if (type(item) is not tuple or len(item) != 2 or type(item[0]) is not tuple or
                len(item[0]) != 2 or any(type(part) is not str for part in item[0]) or
                not item[0][0] or item[0][0] not in templates or
                type(item[1]) is not int or item[1] != index):
            invalid()
    if len({item[0] for item in variants}) != len(variants):
        invalid()
    policy_map = {}
    for item in policies:
        if (type(item) is not tuple or len(item) != 2 or type(item[0]) is not tuple or
                len(item[0]) != 2 or any(type(part) is not str for part in item[0]) or
                item[0][0] not in encoder._rules or item[0][1] not in _CLOSURE_ROLES or
                type(item[1]) is not str or item[1] not in ("ordered", "undirected") or
                item[0] in policy_map):
            invalid()
        policy_map[item[0]] = item[1]
    canonical = tuple(((rule, role), policy_map[(rule, role)])
                      for rule in encoder._rules for role in _CLOSURE_ROLES
                      if (rule, role) in policy_map)
    if policies != canonical:
        invalid()

    # Walk _modules rather than deduplicating named_modules. This covers encoder
    # and sidecar together and rejects aliases, None children, and overrides.
    modules, module_ids = [], set()
    pending = [model]
    while pending:
        module = pending.pop()
        if not isinstance(module, nn.Module) or id(module) in module_ids:
            invalid()
        module_ids.add(id(module))
        modules.append(module)
        if (not isinstance(module._modules, dict) or not isinstance(module._parameters, dict) or
                module._buffers or type(module.training) is not bool or
                getattr(module, "_compiled_call_impl", None) is not None or
                any(name in module.__dict__ for name in (
                    "forward", "train", "__deepcopy__", "_call_impl", "_wrapped_call_impl",
                    "parameters", "named_parameters", "modules", "named_modules", "children",
                    "named_children", "get_extra_state", "_validate_metadata")) or
                any(value for name, value in module.__dict__.items() if name.endswith("_hooks")) or
                any(name in module.__dict__ for name in module._modules)):
            invalid()
        pending.extend(module._modules.values())
    for name, cls in children.items():
        if cls is not None and type(model._modules[name]) is not cls:
            invalid()
    head = model._modules["head"]
    if tuple(head._modules) != ("0", "1", "2") or tuple(type(head._modules[k]) for k in head._modules) != (nn.Linear, nn.Tanh, nn.Linear):
        invalid()
    sidecar = {name: model._modules[name] for name in children if name not in ("encoder", "head")}
    sidecar.update({"head": head, **{"head." + k: v for k, v in head._modules.items()}})
    shapes = {"variant_embedding": {"weight": (len(variants), h)},
              "terminal_embedding": {"weight": (2, h)},
              "edge_role_embedding": {"weight": (len(_ROLES), h)},
              "edge_role_slot_embedding": {"weight": (len(_ROLES) * model.role_slot_stride, h)},
              "node_context": {"weight": (h, h), "bias": (h,)},
              "head": {}, "head.0": {"weight": (width, expected_input), "bias": (width,)},
              "head.1": {}, "head.2": {"weight": (1, width), "bias": (1,)}}
    if model._parameters:
        invalid()
    for path, module in sidecar.items():
        if path != "head" and module._modules:
            invalid()
        if set(module._parameters) != set(shapes[path]):
            invalid()
        if type(module) is nn.Embedding:
            count, dim = shapes[path]["weight"]
            if (type(module.num_embeddings) is not int or module.num_embeddings != count or
                    type(module.embedding_dim) is not int or module.embedding_dim != dim or
                    module.padding_idx is not None or module.max_norm is not None or
                    module.norm_type != 2.0 or module.scale_grad_by_freq is not False or
                    module.sparse is not False):
                invalid()
        if type(module) is nn.Linear:
            out_features, in_features = shapes[path]["weight"]
            if (type(module.in_features) is not int or module.in_features != in_features or
                    type(module.out_features) is not int or module.out_features != out_features):
                invalid()
        for name, shape in shapes[path].items():
            parameter = module._parameters[name]
            if name in module.__dict__ or type(parameter) is not nn.Parameter or tuple(parameter.shape) != shape:
                invalid()

    identities, storages, params = set(), [], []
    dtype = encoder.type_embedding.weight.dtype
    for module in modules:
        for name, parameter in module._parameters.items():
            if (name in module.__dict__ or type(parameter) is not nn.Parameter or
                    parameter.device.type != "cpu" or parameter.dtype != dtype or
                    parameter.layout != torch.strided or not parameter.is_contiguous() or
                    not parameter.is_leaf or
                    id(parameter) in identities or getattr(parameter, "_backward_hooks", None) or
                    getattr(parameter, "_post_accumulate_grad_hooks", None)):
                invalid()
            try:
                storage = parameter.untyped_storage()
                pointer, size = storage.data_ptr(), storage.nbytes()
            except (AttributeError, RuntimeError, NotImplementedError) as exc:
                raise ValueError("cannot inspect parameter storage") from exc
            if (type(pointer) is not int or type(size) is not int or size < 0 or
                    (size and pointer <= 0)):
                invalid()
            if size:
                interval = (pointer, pointer + size)
                if any(interval[0] < end and start < interval[1]
                       for start, end in storages):
                    invalid()
                storages.append(interval)
            identities.add(id(parameter))
            params.append(parameter)
    _finite(params, "parameter")
    # The scorer's own metadata check detects an encoder binding change.
    model._validate_metadata(model.get_extra_state())
    return module_ids, identities, storages


def _copy_model(model, *protected):
    # Check hooks before every copy: registration hooks can fire during copying.
    _check_global_module_hooks()
    source_modules, source_params, source_storage = _check_scorer(model)
    snapshot = deepcopy(model)
    _check_global_module_hooks()
    copy_modules, copy_params, copy_storage = _check_scorer(snapshot)
    for other_modules, other_params, other_storage in (
            (source_modules, source_params, source_storage),
            *(_check_scorer(other) for other in protected)):
        if (other_modules & copy_modules or other_params & copy_params or
                any(a < d and c < b for a, b in other_storage
                    for c, d in copy_storage)):
            raise ValueError("deep copy must not share modules, parameters or storage")
    return snapshot


def _score(model, trajectories, callbacks, features, *protected):
    snapshot = _copy_model(model, *protected)
    with torch.enable_grad():
        loss = assembly_trajectory_loss(snapshot, trajectories, callbacks, features)
    _finite((loss,), "loss")
    return float(loss.detach())


def train_assembly_trajectory(model, train_records, val_records, callbacks, features, *,
                              learning_rate, epochs, seed, patience=None):
    """Train a copy using full-batch SGD and choose the earliest minimum val loss.

    Histories contain epoch zero and every completed update. Patience counts
    consecutive non-improving validations; ties retain the earlier model. Epoch
    zero performs no backward and does not establish gradient connectivity.
    """
    if type(epochs) is not int or epochs < 0:
        raise ValueError("epochs must be a nonnegative integer")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if patience is not None and (type(patience) is not int or patience <= 0):
        raise ValueError("patience must be a positive integer or None")
    try:
        valid_rate = (type(learning_rate) in (int, float) and
                      math.isfinite(learning_rate) and learning_rate > 0)
    except OverflowError:
        valid_rate = False
    if not valid_rate:
        raise ValueError("learning_rate must be positive and finite")
    train = _records(train_records, "train")
    val = _records(val_records, "val")
    for field in ("parent_id", "source_id"):
        if {getattr(record, field) for record in train} & {getattr(record, field) for record in val}:
            raise ValueError(f"{field} overlaps between train and val")
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise ValueError("autograd must be enabled")
    if not callable(features):
        raise ValueError("features must be callable")

    def checked_features(state, protein, region):
        type_ids, node_features, condition = features(state, protein, region)
        for tensor in (type_ids, node_features, condition):
            if isinstance(tensor, torch.Tensor) and (tensor.requires_grad or tensor.grad_fn is not None):
                raise ValueError("features must not carry an autograd graph")
        return type_ids, node_features, condition

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        _check_global_module_hooks()
        work = _copy_model(model)
        train_items = deepcopy(tuple(record.trajectory for record in train))
        _check_global_module_hooks()
        val_items = deepcopy(tuple(record.trajectory for record in val))
        _check_global_module_hooks()
        optimizer = torch.optim.SGD((p for p in work.parameters() if p.requires_grad), lr=learning_rate)
        train_losses, val_losses = [], []
        best_loss, best_epoch, best, stale = math.inf, 0, None, 0
        for epoch in range(epochs + 1):
            _finite(work.parameters(), "parameter")
            protected = (model,) if best is None else (model, best)
            train_loss = _score(work, train_items, callbacks, checked_features, *protected)
            val_loss = _score(work, val_items, callbacks, checked_features, *protected)
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            if val_loss < best_loss:
                best_loss, best_epoch, best = val_loss, epoch, _copy_model(work, *protected)
                stale = 0
            else:
                stale += 1
            if epoch == epochs or (patience is not None and stale >= patience):
                break
            optimizer.zero_grad(set_to_none=True)
            loss = assembly_trajectory_loss(work, train_items, callbacks, checked_features)
            _finite((loss,), "loss")
            loss.backward()
            grads = tuple(p.grad for p in work.parameters() if p.requires_grad)
            if not any(grad is not None for grad in grads):
                raise ValueError("no trainable parameter gradient")
            _finite(grads, "gradient")
            optimizer.step()
            _finite(work.parameters(), "parameter")
        return AssemblyTrajectoryTrainingResult(tuple(train_losses), tuple(val_losses), best_epoch, best)
