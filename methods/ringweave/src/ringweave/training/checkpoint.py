"""Opt-in, local CPU checkpoints; never unpickle input.

The returned SHA-256 must be stored in a separate trusted location. It detects
changes, not malicious input or provenance. Only a trusted model/optimizer may
consume returned state dictionaries. Caller binds all data, code, scheduler,
sampler and training semantics in manifest/config and restores their state.
CPU torch global RNG only is captured; Python, NumPy, CUDA, custom generators,
workers and distributed state are not captured. Save at a quiescent boundary;
concurrent model/optimizer mutations are unsupported. Not wired to training.
Shared modules, registered parameters/buffers, overlapping tensor storage and
optimizer state tensor aliases are unsupported and rejected. Detection uses
live object identities and storage address ranges; external or subsequently
created aliases and uninspectable allocation provenance cannot be ruled out.
Non-None nonpersistent registered buffers are unsupported and rejected.
training_state must be a tree: repeated container objects, cycles and tensor
aliases are rejected; equal but independent container values are allowed.
Module implementation and attributes not in state_dict (for example Dropout
p) are not inferred; the caller must bind them, code and data in manifest/config. Gradients are not saved: use an optimizer-step
boundary where every parameter grad is None. Model mode and requires_grad
must already match before loading. Trusted model/optimizer callbacks, hooks and
state_dict methods must be side-effect-free, including with respect to RNG.
The checkpoint parent directory and its ancestors must be trusted and stable;
O_NOFOLLOW protects only the final path component. File/metadata limits are
not a memory bound: temporary copies and parsing may consume much more.
"""
from collections import OrderedDict
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import tempfile

import torch
from safetensors.torch import load as load_tensors, save as save_tensors

_MAX_FILE = 256 * 1024 * 1024
_MAX_META = 4 * 1024 * 1024
_MAX_NODES = 100000
_SCHEMA = 'cyclopeptide-checkpoint/v2'


def _class(obj):
    cls = type(obj)
    return cls.__module__ + '.' + cls.__qualname__


def _model_description(state):
    layout, extra = {}, {}
    for key, value in state.items():
        if type(key) is not str:
            raise ValueError('model state keys must be strings')
        if isinstance(value, torch.Tensor):
            layout[key] = {'shape': list(value.shape), 'dtype': str(value.dtype)}
        else:
            if any(_tree_tensors(value, 'extra')):
                raise ValueError('tensors nested in extra state are unsupported')
            extra[key] = _pack(value, {})
    return {'layout': layout, 'extra': extra}


def _check_no_alias(named_tensors):
    """Reject shared objects and overlapping full storage ranges, even views."""
    seen_objects, seen_storage, ranges = set(), set(), []
    for name, tensor in named_tensors:
        if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.is_quantized:
            raise ValueError('unsupported tensor in alias check: ' + name)
        if tensor.device.type == 'meta':
            raise ValueError('meta tensors are unsupported')
        if id(tensor) in seen_objects:
            raise ValueError('shared tensor objects are unsupported: ' + name)
        seen_objects.add(id(tensor))
        storage = tensor.untyped_storage()
        storage_key = (str(tensor.device), storage._cdata)
        if storage_key in seen_storage:
            raise ValueError('shared tensor storage is unsupported: ' + name)
        seen_storage.add(storage_key)
        start, size = storage.data_ptr(), storage.nbytes()
        if size:
            ranges.append((str(tensor.device), start, start + size, name))
    ranges.sort()
    previous_device, previous_end = None, 0
    for device, start, end, name in ranges:
        if device == previous_device and start < previous_end:
            raise ValueError('overlapping tensor storage is unsupported: ' + name)
        previous_device, previous_end = device, end


def _require_tree(root):
    """Reject repeated or cyclic container identities, including tuple keys."""
    seen = set()
    stack = [(root, 0)]
    nodes = 0
    while stack:
        value, depth = stack.pop()
        nodes += 1
        if nodes > _MAX_NODES or depth > 64:
            raise ValueError('training state tree too large or deep')
        if type(value) in (dict, OrderedDict, list, tuple):
            if id(value) in seen:
                raise ValueError('training state container aliases are unsupported')
            seen.add(id(value))
            if type(value) in (dict, OrderedDict):
                children = [item for pair in value.items() for item in pair]
            else:
                children = value
            stack.extend((item, depth + 1) for item in children)


def _tree_tensors(value, path='optimizer', depth=0, counter=None):
    if counter is None:
        counter = [0]
    counter[0] += 1
    if depth > 64 or counter[0] > _MAX_NODES:
        raise ValueError('optimizer state tree too large or deep')
    if isinstance(value, torch.Tensor):
        yield path, value
    elif type(value) in (dict, OrderedDict, list, tuple):
        values = value.values() if isinstance(value, dict) else value
        for i, item in enumerate(values):
            yield from _tree_tensors(item, path + '.' + str(i), depth + 1, counter)


def _binding(model, optimizer):
    modules = list(model.named_modules(remove_duplicate=False))
    if len({id(module) for _, module in modules}) != len(modules):
        raise ValueError('shared modules are unsupported')
    for module_name, module in modules:
        for buffer_name in module._non_persistent_buffers_set:
            if module._buffers.get(buffer_name) is not None:
                raise ValueError('nonpersistent buffers are unsupported: ' + module_name + '.' + buffer_name)
    params = list(model.named_parameters(remove_duplicate=False))
    buffers = list(model.named_buffers(remove_duplicate=False))
    if any(param.grad is not None for _, param in params):
        raise ValueError('all parameter gradients must be None at checkpoint boundary')
    if any(type(module.training) is not bool for _, module in modules):
        raise ValueError('module training mode must be boolean')
    optimizer_state = optimizer.state_dict()
    _check_no_alias([(name, value) for name, value in params + buffers] +
                    list(_tree_tensors(optimizer_state)))
    names = {id(p): name for name, p in params}
    groups = []
    seen = set()
    for group in optimizer.param_groups:
        group_names = []
        for parameter in group['params']:
            name = names.get(id(parameter))
            if name is None or name in seen:
                raise ValueError('optimizer parameters must be unique named model parameters')
            seen.add(name)
            group_names.append(name)
        groups.append(group_names)
    if not groups:
        raise ValueError('optimizer has no parameter groups')
    if any(names.get(id(parameter)) not in seen for parameter in optimizer.state):
        raise ValueError('optimizer has state for an unregistered parameter')
    state = model.state_dict()
    _check_no_alias([(name, value) for name, value in state.items()
                     if isinstance(value, torch.Tensor)] + list(_tree_tensors(optimizer_state)))
    version_metadata = getattr(state, '_metadata', {})
    if any(_tree_tensors(version_metadata, 'metadata')):
        raise ValueError('tensors in model version metadata are unsupported')
    metadata = _pack(version_metadata, {})
    return {'model_class': _class(model), 'optimizer_class': _class(optimizer),
            'model_description': _model_description(state), 'model_metadata': metadata,
            'optimizer_parameters': groups,
            'requires_grad': {name: p.requires_grad for name, p in params},
            'module_modes': {name: {'class': _class(module), 'training': module.training}
                             for name, module in modules}}


def _valid_key(key, depth=0):
    if depth > 64:
        return False
    if type(key) in (str, int, bool):
        return True
    if type(key) is float:
        return math.isfinite(key)
    return type(key) is tuple and all(_valid_key(k, depth + 1) for k in key)


def _pack(value, tensors, depth=0, counter=None):
    if counter is None:
        counter = [0]
    counter[0] += 1
    if counter[0] > _MAX_NODES or depth > 64:
        raise ValueError('state tree too large or deep')
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided or value.is_quantized:
            raise ValueError('only dense non-quantized tensors are supported')
        name = 'tensor_%08d' % len(tensors)
        tensors[name] = value.detach().cpu().contiguous().clone()
        return ['tensor', name]
    if value is None or type(value) in (bool, int, str):
        return [type(value).__name__, value]
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError('non-finite scalar state')
        return ['float', value]
    if type(value) in (list, tuple):
        return [type(value).__name__, [_pack(v, tensors, depth + 1, counter) for v in value]]
    if type(value) in (dict, OrderedDict):
        if any(not _valid_key(key) for key in value):
            raise TypeError('unsupported state dictionary key')
        return ['dict', [[_pack(k, tensors, depth + 1, counter),
                          _pack(v, tensors, depth + 1, counter)] for k, v in value.items()]]
    raise TypeError('unsupported state type: ' + _class(value))


def _unpack(node, tensors, used, depth=0, counter=None):
    if counter is None:
        counter = [0]
    counter[0] += 1
    if counter[0] > _MAX_NODES or depth > 64 or type(node) is not list or len(node) != 2:
        raise ValueError('invalid state tree')
    tag, value = node
    if tag == 'tensor':
        if type(value) is not str or value not in tensors or value in used:
            raise ValueError('invalid tensor reference')
        used.add(value)
        return tensors[value]
    if tag == 'NoneType' and value is None:
        return None
    if tag in ('bool', 'int', 'str', 'float') and type(value).__name__ == tag:
        if tag == 'float' and not math.isfinite(value):
            raise ValueError('non-finite scalar state')
        return value
    if tag in ('list', 'tuple') and type(value) is list:
        items = [_unpack(v, tensors, used, depth + 1, counter) for v in value]
        return items if tag == 'list' else tuple(items)
    if tag == 'dict' and type(value) is list:
        out = {}
        for pair in value:
            if type(pair) is not list or len(pair) != 2:
                raise ValueError('invalid dictionary entry')
            key = _unpack(pair[0], tensors, used, depth + 1, counter)
            try:
                if not _valid_key(key) or key in out:
                    raise ValueError('invalid or duplicate dictionary key')
                out[key] = _unpack(pair[1], tensors, used, depth + 1, counter)
            except TypeError as error:
                raise ValueError('invalid dictionary key') from error
        return out
    raise ValueError('invalid state value')


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                      separators=(',', ':')).encode('ascii')


def _context(manifest, config):
    # Restrict semantic identities to stable, JSON objects with string keys.
    def validate(v, depth=0):
        if depth > 32:
            raise ValueError('context too deep')
        if type(v) is dict:
            if any(type(k) is not str for k in v):
                raise ValueError('context keys must be strings')
            for item in v.values(): validate(item, depth + 1)
        elif type(v) is list:
            for item in v: validate(item, depth + 1)
        elif v is not None and type(v) not in (str, bool, int, float):
            raise TypeError('context must be JSON values')
        elif type(v) is float and not math.isfinite(v):
            raise ValueError('context must be finite')
    if type(manifest) is not dict or not manifest or type(config) is not dict or not config:
        raise ValueError('manifest and config must be nonempty dictionaries')
    validate(manifest); validate(config)
    return {'manifest': manifest, 'config': config}


def save_checkpoint(path, *, model, optimizer, manifest, config, training_state):
    """Publish a new checkpoint atomically without overwriting; return its digest.

    training_state is a restricted tree of primitive values, containers and
    tensors. Its meaning (step, scheduler, sampler etc.) belongs to the caller.
    A post-publication fsync or cleanup failure can raise even though the target
    exists and no digest is returned; do not blindly retry. Temporary-name
    unlink is not followed by a second directory fsync;
    a crash can leave that name behind. Parent directories must be trusted.
    """
    context = _context(manifest, config)
    _require_tree(training_state)
    binding = _binding(model, optimizer)
    model_state = model.state_dict()
    payload = {'schema': _SCHEMA, 'context': context, 'binding': binding,
               'model': model_state, 'model_metadata': getattr(model_state, '_metadata', {}),
               'optimizer': optimizer.state_dict(),
               'training': training_state, 'torch_cpu_rng': torch.get_rng_state()}
    raw_tensors = list(_tree_tensors(payload, 'checkpoint'))
    _check_no_alias(raw_tensors)
    if sum(t.numel() * t.element_size() for _, t in raw_tensors) > _MAX_FILE:
        raise ValueError('checkpoint tensor payload too large')
    tensors = {}
    tree = _pack(payload, tensors)
    metadata = _json(tree)
    if len(metadata) > _MAX_META:
        raise ValueError('metadata too large')
    tensors['__metadata_json__'] = torch.frombuffer(bytearray(metadata), dtype=torch.uint8)
    data = save_tensors(tensors)
    if len(data) > _MAX_FILE:
        raise ValueError('checkpoint too large')
    path = Path(path)
    fd, temp = tempfile.mkstemp(prefix='.checkpoint-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        # Hard link is the atomic no-replace publication; no fallback to rename.
        os.link(temp, path)
        directory = os.open(path.parent, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            os.fsync(directory)
        except BaseException as sync_error:
            try:
                os.close(directory)
            except BaseException as close_error:
                # Publication has already happened. Report the first failure,
                # preserving the close failure as its explicit cause.
                raise sync_error from close_error
            raise
        else:
            os.close(directory)
    except BaseException:
        try:
            os.unlink(temp)
        except OSError:
            pass  # Preserve the original error; temporary cleanup is best effort.
        raise
    else:
        os.unlink(temp)
    return hashlib.sha256(data).hexdigest()


def load_checkpoint(path, *, sha256, model, optimizer, manifest, config):
    """Validate and return state without directly mutating objects or RNG.

    Model/optimizer state_dict methods and hooks execute during validation and
    must be trusted, side-effect-free and RNG-neutral; this is not enforced.

    Apply only after caller validates job-specific training state, e.g.
    model.load_state_dict(result['model'], strict=True), optimizer.load_state_dict
    and torch.set_rng_state(result['torch_cpu_rng']). This sequence is not
    transactional; a failed application may leave caller objects changed.
    Loading arbitrary checkpoints can still exhaust resources or exploit parser
    defects; accept files and expected digest from trusted sources only.
    """
    if type(sha256) is not str or len(sha256) != 64 or any(c not in '0123456789abcdef' for c in sha256):
        raise ValueError('expected trusted lowercase SHA-256')
    expected_context = _context(manifest, config)
    expected_binding = _binding(model, optimizer)
    if not hasattr(os, 'O_NOFOLLOW'):
        raise RuntimeError('O_NOFOLLOW required')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, 'O_NONBLOCK', 0))
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_FILE:
            raise ValueError('checkpoint must be a bounded regular file')
        data = stream.read(_MAX_FILE + 1)
    if len(data) > _MAX_FILE or hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError('checkpoint digest mismatch or file too large')
    tensors = load_tensors(data)
    meta = tensors.pop('__metadata_json__', None)
    if meta is None or meta.dtype != torch.uint8 or meta.ndim != 1 or meta.numel() > _MAX_META:
        raise ValueError('invalid metadata')
    tree = json.loads(meta.numpy().tobytes(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError('nonfinite JSON')))
    used = set()
    state = _unpack(tree, tensors, used)
    if used != set(tensors) or type(state) is not dict or set(state) != {'schema', 'context', 'binding', 'model', 'model_metadata', 'optimizer', 'training', 'torch_cpu_rng'}:
        raise ValueError('unexpected checkpoint contents')
    # JSON bytes distinguish bool from int and int from float.
    if state['schema'] != _SCHEMA or _json(state['context']) != _json(expected_context) or _json(state['binding']) != _json(expected_binding):
        raise ValueError('checkpoint schema, context or model binding mismatch')
    rng = state['torch_cpu_rng']
    if not isinstance(rng, torch.Tensor) or rng.dtype != torch.uint8 or rng.ndim != 1:
        raise ValueError('invalid CPU RNG state')
    generator = torch.Generator(device='cpu')
    generator.set_state(rng)
    if type(state['model']) is not dict or type(state['optimizer']) is not dict:
        raise ValueError('invalid model or optimizer state')
    metadata_tensors = {}
    metadata = _pack(state['model_metadata'], metadata_tensors)
    if (metadata_tensors or type(state['model_metadata']) is not dict or
            _json(metadata) != _json(expected_binding['model_metadata']) or
            _json(_model_description(state['model'])) != _json(expected_binding['model_description'])):
        raise ValueError('stored model state does not match model binding')
    model_state = OrderedDict(state['model'])
    model_state._metadata = state['model_metadata']
    state['model'] = model_state
    return state
