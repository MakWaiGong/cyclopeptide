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
Only the four built-in CPU architectures with their standard deterministic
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
Transformer checks inspect current structure, not object history or weight
provenance; equivalent standard replacements cannot be distinguished. Validation
and execution are not atomic, and caller side effects are not transactional.
Rule-tuple and edge-order string subclasses are accepted for constructor
compatibility only as trusted ordinary objects, not as a sandbox for overrides.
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
from .torch_graph_transformer import TorchGraphTransformerProposal, _GraphAttentionLayer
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
    if type(model) is TorchGraphTransformerProposal:
        _check_transformer(model)
        return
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


def _check_transformer(model):
    """Inspect the current exact tree without constructing or seeding a model."""
    def invalid():
        raise ValueError("Transformer must have standard deterministic submodules and consistent metadata")

    dims = tuple(getattr(model, name, None) for name in
                 ("num_unit_types", "num_action_categories", "node_feature_dim",
                  "condition_dim", "max_ports", "num_layers", "num_heads"))
    if any(type(value) is not int for value in dims):
        invalid()
    units, actions, features, condition, ports, layers, heads = dims
    if units < 1 or actions < 1 or min(features, condition, ports) < 0 or layers < 1 or heads < 1:
        invalid()
    rules = getattr(model, "_rules", None)
    if (not isinstance(rules, tuple) or not rules or
            any(type(rule) is not str or not rule for rule in rules) or
            len(set(rules)) != len(rules) or
            not isinstance(getattr(model, "_edge_order_semantics", None), str) or
            model._edge_order_semantics not in ("ordered", "undirected")):
        invalid()
    port_state = getattr(model, "_ports_state", None)
    type_state = getattr(model, "_type_ids_state", None)
    if (type(port_state) is not tuple or not port_state or type(type_state) is not tuple or
            any(type(item) is not tuple or len(item) != 2 or
                type(item[0]) is not str or not item[0] or type(item[1]) is not tuple or
                len(item[1]) > ports or
                any(type(port) is not str or not port for port in item[1]) or
                len(set(item[1])) != len(item[1]) for item in port_state) or
            any(type(item) is not tuple or len(item) != 2 or
                type(item[0]) is not str or not item[0] or type(item[1]) is not int or
                not 0 <= item[1] < units for item in type_state)):
        invalid()
    port_names = tuple(item[0] for item in port_state)
    type_names = tuple(item[0] for item in type_state)
    if (port_names != tuple(sorted(set(port_names))) or port_names != type_names or
            len({item[1] for item in type_state}) != len(type_state)):
        invalid()
    registered_layers = model._modules.get("layers")
    if (type(registered_layers) is not nn.ModuleList or
            len(registered_layers._modules) != layers):
        invalid()

    # Follow _modules directly: named_modules() deduplicates aliases, and skips
    # None entries. Exact ordered child keys also preserve Sequential execution.
    root_children = {"type_embedding": nn.Embedding, "action_embedding": nn.Embedding,
                     "node_encoder": nn.Linear, "score": nn.Sequential,
                     "layers": nn.ModuleList}
    specs = {"": (TorchGraphTransformerProposal, root_children),
             "score": (nn.Sequential, {"0": nn.Linear, "1": nn.Tanh, "2": nn.Linear}),
             "layers": (nn.ModuleList, {str(i): _GraphAttentionLayer for i in range(layers)})}
    for name, cls in root_children.items():
        if name not in specs:
            specs[name] = (cls, {})
    for name, cls in specs["score"][1].items():
        specs["score." + name] = (cls, {})
    attention_children = {"query": nn.Linear, "key": nn.Linear, "value": nn.Linear,
                          "output": nn.Linear, "norm_attention": nn.LayerNorm,
                          "feed_forward": nn.Sequential, "norm_ff": nn.LayerNorm}
    for i in range(layers):
        prefix = f"layers.{i}"
        specs[prefix] = (_GraphAttentionLayer, attention_children)
        for name, cls in attention_children.items():
            specs[prefix + "." + name] = (cls, {})
        ff = prefix + ".feed_forward"
        ff_children = {"0": nn.Linear, "1": nn.GELU, "2": nn.Linear}
        specs[ff] = (nn.Sequential, ff_children)
        for name, cls in ff_children.items():
            specs[ff + "." + name] = (cls, {})

    actual = {"": model}
    seen_modules = set()
    pending = [""]
    while pending:
        path = pending.pop()
        module = actual[path]
        cls, children = specs[path]
        if type(module) is not cls or id(module) in seen_modules:
            invalid()
        seen_modules.add(id(module))
        if (not isinstance(module._modules, dict) or
                tuple(module._modules) != tuple(children) or
                any(name in module.__dict__ for name in children) or
                type(module.training) is not bool or module._buffers or
                getattr(module, "_compiled_call_impl", None) is not None or
                any(name in module.__dict__ for name in
                    ("forward", "train", "_edge_messages", "_call_impl", "_wrapped_call_impl",
                     "parameters", "named_parameters", "modules", "named_modules", "children",
                     "named_children", "get_extra_state", "_validate_edge_state", "encode_graph",
                     "_validate_graph_inputs", "__deepcopy__")) or
                any(value for name, value in module.__dict__.items() if name.endswith("_hooks"))):
            invalid()
        for name in children:
            child_path = name if not path else path + "." + name
            actual[child_path] = module._modules[name]
            pending.append(child_path)

    hidden = getattr(actual["type_embedding"], "embedding_dim", None)
    if type(hidden) is not int or hidden < 2 or hidden % heads:
        invalid()
    edge_dim = 2 * ports + len(rules) + 4
    parameter_shapes = {}

    def embedding(path, count):
        module = actual[path]
        if (type(module.num_embeddings) is not int or module.num_embeddings != count or
                type(module.embedding_dim) is not int or module.embedding_dim != hidden or
                module.padding_idx is not None or module.max_norm is not None or
                module.norm_type != 2.0 or module.scale_grad_by_freq is not False or
                module.sparse is not False):
            invalid()
        parameter_shapes[path] = {"weight": (count, hidden)}

    def linear(path, inputs, outputs):
        module = actual[path]
        if (type(module.in_features) is not int or module.in_features != inputs or
                type(module.out_features) is not int or module.out_features != outputs):
            invalid()
        parameter_shapes[path] = {"weight": (outputs, inputs), "bias": (outputs,)}

    def norm(path):
        module = actual[path]
        if (module.normalized_shape != (hidden,) or module.eps != 1e-5 or
                module.elementwise_affine is not True):
            invalid()
        parameter_shapes[path] = {"weight": (hidden,), "bias": (hidden,)}

    embedding("type_embedding", units)
    embedding("action_embedding", actions)
    linear("node_encoder", hidden + ports + features, hidden)
    linear("score.0", 3 * hidden + condition, hidden)
    linear("score.2", hidden, 1)
    for i in range(layers):
        prefix = f"layers.{i}"
        layer = actual[prefix]
        if (type(layer.hidden_dim) is not int or layer.hidden_dim != hidden or
                type(layer.num_heads) is not int or layer.num_heads != heads or
                type(layer.head_dim) is not int or layer.head_dim != hidden // heads):
            invalid()
        for name in ("query", "key", "value"):
            linear(prefix + "." + name, 2 * hidden + edge_dim, hidden)
        linear(prefix + ".output", hidden, hidden)
        norm(prefix + ".norm_attention")
        linear(prefix + ".feed_forward.0", hidden, 4 * hidden)
        if actual[prefix + ".feed_forward.1"].approximate != "none":
            invalid()
        linear(prefix + ".feed_forward.2", 4 * hidden, hidden)
        norm(prefix + ".norm_ff")

    params, identities, storages = [], set(), set()
    dtype = None
    for path, module in actual.items():
        shapes = parameter_shapes.get(path, {})
        if not isinstance(module._parameters, dict) or set(module._parameters) != set(shapes):
            invalid()
        for name, shape in shapes.items():
            param = module._parameters[name]
            if (name in module.__dict__ or type(param) is not nn.Parameter or
                    tuple(param.shape) != shape or param.layout != torch.strided or
                    param.device.type != "cpu" or not param.is_floating_point() or
                    not param.is_leaf or id(param) in identities or
                    getattr(param, "_backward_hooks", None) or
                    getattr(param, "_post_accumulate_grad_hooks", None)):
                invalid()
            if dtype is None:
                dtype = param.dtype
            if param.dtype != dtype or dtype not in (torch.float16, torch.bfloat16,
                                                     torch.float32, torch.float64):
                invalid()
            storage = param.untyped_storage().data_ptr()
            if storage in storages:
                invalid()
            identities.add(id(param))
            storages.add(storage)
            params.append(param)
    if not params or not any(param.requires_grad for param in params):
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
