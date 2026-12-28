"""Trusted, inference-only exports of completed CPU velocity snapshots.

The digest and expected manifest must be retained independently in trusted
storage. Neither proves provenance, authorization, or the training trajectory;
a mutable TorchTrainingResult may have been altered after training. No dataset,
optimizer, gradient, RNG state, or resumable training state is exported. The
caller must provide trusted code and a stable, trusted parent directory and must
exclude concurrent model or filesystem mutation. This is not a sandbox.

Publication uses a same-directory hard link and never replaces a target. A
failure after linking can leave the target published without a returned digest:
reconcile with an independent trusted authority; never blindly retry or simply
trust a digest recomputed from the uncertain target. Directory sync after temp
unlink is not promised. O_NOFOLLOW protects only the final path component.
"""
from collections import OrderedDict
from dataclasses import dataclass
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import tempfile

import torch
from safetensors.torch import load as load_tensors, save as save_tensors

from ringweave.flow.torch_adapter import TorchVelocityAdapter
from ringweave.flow.torch_training import (Losses, TorchTrainingResult,
    _check_global_hooks, _check_standard_model)
from ringweave.flow.torch_velocity import TorchAtomVelocity
from ringweave.training import checkpoint as _checkpoint

_SCHEMA = 'cyclopeptide-velocity-inference/v1'
_MAX_FILE = 64 * 1024 * 1024
_MAX_META = 1024 * 1024
_MAX_TYPES = 4096
_MAX_HIDDEN = 256
_DTYPES = {'float32': torch.float32, 'float64': torch.float64}


@dataclass(frozen=True)
class LoadedVelocity:
    model: TorchAtomVelocity
    element_types: tuple
    bond_types: tuple
    best_epoch: int
    manifest: dict


def _manifest(value):
    # Reuse the checkpoint's exact JSON-type restrictions. Only independent,
    # caller-supplied values are trusted; equality is not authentication.
    _checkpoint._context(value, {'artifact': 'velocity'})
    encoded = _checkpoint._json(value)
    if len(encoded) > _MAX_META:
        raise ValueError('manifest too large')
    return encoded


def _dimensions(atom, bond, hidden):
    if (type(atom) is not int or type(bond) is not int or type(hidden) is not int or
            not 1 <= atom <= _MAX_TYPES or not 1 <= bond <= _MAX_TYPES or
            not 1 <= hidden <= _MAX_HIDDEN):
        raise ValueError('invalid model dimensions')


def _vocabs(elements, bonds, atom, bond):
    def pairs(value, name):
        if type(value) not in (list, tuple) or not value:
            raise ValueError('invalid ' + name + ' vocabulary')
        result = {}
        indices = set()
        for pair in value:
            if type(pair) not in (list, tuple) or len(pair) != 2:
                raise ValueError('invalid vocabulary pair')
            key, index = pair
            if name == 'element':
                if type(key) is not str or not key.strip():
                    raise ValueError('invalid element key')
            elif type(key) not in (int, float) or not math.isfinite(key) or key not in (1, 1.5, 2, 3):
                raise ValueError('invalid bond key')
            limit = atom if name == 'element' else bond
            if type(index) is not int or not 0 <= index < limit or key in result or index in indices:
                raise ValueError('duplicate or invalid vocabulary index or key')
            result[key] = index
            indices.add(index)
        return result
    return pairs(elements, 'element'), pairs(bonds, 'bond')


def _fresh(atom, bond, hidden, dtype):
    # Initialization consumes CPU random numbers, even though weights are then
    # replaced. Protect the caller's RNG on success and failure.
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        model = TorchAtomVelocity(atom, bond, hidden=hidden).to(device='cpu', dtype=dtype)
    return model


def _validate_state(state, reference, elements, bonds):
    if type(state) not in (dict, OrderedDict):
        raise ValueError('invalid model state')
    expected = reference.state_dict()
    if set(state) != set(expected):
        raise ValueError('invalid model state keys')
    tensors = []
    for key, expected_value in expected.items():
        value = state[key]
        if isinstance(expected_value, torch.Tensor):
            if (type(value) not in (torch.Tensor, torch.nn.Parameter) or
                    value.device.type != 'cpu' or value.layout != torch.strided or
                    value.is_quantized or value.dtype != expected_value.dtype or
                    value.shape != expected_value.shape or not torch.isfinite(value).all().item()):
                raise ValueError('invalid model tensor: ' + key)
            tensors.append((key, value))
    _checkpoint._check_no_alias(tensors)
    extra = state['_extra_state']
    if (type(extra) is not dict or set(extra) != {'version', 'elements', 'bonds'} or
            type(extra['version']) is not int or extra['version'] != 1 or
            type(extra['elements']) is not dict or type(extra['bonds']) is not dict):
        raise ValueError('invalid vocabulary state')
    # The packing representation preserves numeric key types. Comparison of
    # canonical bytes also prevents bool/int or int/float confusion in values.
    actual_elements, actual_bonds = _vocabs(list(extra['elements'].items()), list(extra['bonds'].items()),
                                             reference.num_atom_types, reference.num_bond_types)
    canonical = lambda vocab: [[k, v] for k, v in sorted(vocab.items(), key=lambda item: item[1])]
    packed_a = _checkpoint._pack([canonical(actual_elements), canonical(actual_bonds)], {})
    packed_b = _checkpoint._pack([canonical(elements), canonical(bonds)], {})
    if _checkpoint._json(packed_a) != _checkpoint._json(packed_b):
        raise ValueError('model and declared vocabulary mismatch')


def _encode(payload):
    _checkpoint._require_tree(payload)
    raw = list(_checkpoint._tree_tensors(payload, 'artifact'))
    _checkpoint._check_no_alias(raw)
    if sum(t.numel() * t.element_size() for _, t in raw) > _MAX_FILE:
        raise ValueError('artifact tensors too large')
    tensors = {}
    tree = _checkpoint._pack(payload, tensors)
    metadata = _checkpoint._json(tree)
    if len(metadata) > _MAX_META:
        raise ValueError('artifact metadata too large')
    tensors['__metadata_json__'] = torch.frombuffer(bytearray(metadata), dtype=torch.uint8)
    data = save_tensors(tensors)
    if len(data) > _MAX_FILE:
        raise ValueError('artifact too large')
    return data


def _observe_secondary(primary, name, secondary):
    # Do not replace the first exception or its cause/context if observation
    # itself fails (including for unusual BaseException subclasses).
    try:
        setattr(primary, name, secondary)
    except BaseException:
        pass


def _fdopen_owned(fd, mode):
    # Until fdopen succeeds the raw descriptor remains our responsibility.
    try:
        return os.fdopen(fd, mode)
    except BaseException as primary:
        try:
            os.close(fd)
        except BaseException as secondary:
            _observe_secondary(primary, '_artifact_close_error', secondary)
        raise


def _close_after_error(stream, primary):
    try:
        stream.close()
    except BaseException as secondary:
        _observe_secondary(primary, '_artifact_close_error', secondary)


def _publish(path, data):
    path = Path(path)
    fd, temp = tempfile.mkstemp(prefix='.model-artifact-', dir=path.parent)
    try:
        stream = _fdopen_owned(fd, 'wb')
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException as primary:
            _close_after_error(stream, primary)
            raise
        else:
            # A close failure is fatal and must occur before publication.
            stream.close()
        os.link(temp, path)
        directory = os.open(path.parent, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            os.fsync(directory)
        except BaseException as sync_error:
            try:
                os.close(directory)
            except BaseException as close_error:
                _observe_secondary(sync_error, '_artifact_close_error', close_error)
            raise
        else:
            os.close(directory)
    except BaseException as primary:
        try:
            os.unlink(temp)
        except BaseException as secondary:
            _observe_secondary(primary, '_artifact_cleanup_error', secondary)
        raise
    else:
        os.unlink(temp)
    return hashlib.sha256(data).hexdigest()


def export_trained_velocity(path, *, result, manifest):
    """Publish result.best_model and exact vocabularies; return a trusted digest.

    Only standard eval-mode CPU float32/float64 models are supported. Gradients
    are ignored, not modified or stored. The caller must freeze result and
    manifest and retain the digest and expected manifest independently. A
    result's validity or best-epoch declaration does not prove training occurred.
    """
    manifest_bytes = _manifest(manifest)
    if type(result) is not TorchTrainingResult:
        raise ValueError('expected completed TorchTrainingResult')
    if (type(result.train) is not tuple or type(result.val) is not tuple or
            not result.val or len(result.train) != len(result.val) or
            type(result.best_epoch) is not int or not 0 <= result.best_epoch < len(result.val)):
        raise ValueError('invalid training history')
    for row in result.train + result.val:
        if (type(row) is not Losses or any(type(v) is not float or not math.isfinite(v) or v < 0
                                          for v in (row.glob, row.repair, row.total))):
            raise ValueError('invalid training loss')
    if min(range(len(result.val)), key=lambda i: result.val[i].total) != result.best_epoch:
        raise ValueError('best epoch is inconsistent with history')
    model = result.best_model
    if type(model) is not TorchAtomVelocity or type(getattr(model, 'atom_embedding', None)) is not torch.nn.Embedding:
        raise ValueError('invalid model structure')
    atom, bond, hidden = model.num_atom_types, model.num_bond_types, model.atom_embedding.embedding_dim
    _dimensions(atom, bond, hidden)
    _check_global_hooks()
    with torch.device('cpu'):
        _check_standard_model(model)
    if any(module.training for module in model.modules()):
        raise ValueError('model must be in eval mode')
    parameters = list(model.parameters())
    dtype = parameters[0].dtype
    dtype_name = next((name for name, value in _DTYPES.items() if value == dtype), None)
    if dtype_name is None or any(p.device.type != 'cpu' or p.dtype != dtype for p in parameters):
        raise ValueError('model must use one supported CPU dtype')
    elements, bonds = _vocabs(result.element_types, result.bond_types, atom, bond)
    reference = _fresh(atom, bond, hidden, dtype)
    reference.bind_vocabulary(elements, bonds)
    state = model.state_dict()
    _validate_state(state, reference, elements, bonds)
    metadata = getattr(state, '_metadata', {})
    expected_metadata = getattr(reference.state_dict(), '_metadata', {})
    if _checkpoint._json(_checkpoint._pack(metadata, {})) != _checkpoint._json(_checkpoint._pack(expected_metadata, {})):
        raise ValueError('invalid model version metadata')
    # Materialize a private, alias-free tree. Never copy or mutate gradients.
    payload = {'schema': _SCHEMA, 'manifest': json.loads(manifest_bytes),
               'atom_types': atom, 'bond_types': bond, 'hidden': hidden,
               'dtype': dtype_name, 'best_epoch': result.best_epoch,
               'elements': [[k, v] for k, v in elements.items()],
               'bonds': [[k, v] for k, v in bonds.items()],
               'state': state, 'metadata': metadata}
    return _publish(path, _encode(payload))


def _read(path, sha256):
    if type(sha256) is not str or len(sha256) != 64 or any(c not in '0123456789abcdef' for c in sha256):
        raise ValueError('expected trusted lowercase SHA-256')
    if not hasattr(os, 'O_NOFOLLOW'):
        raise RuntimeError('O_NOFOLLOW required')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, 'O_NONBLOCK', 0))
    stream = _fdopen_owned(fd, 'rb')
    try:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_FILE:
            raise ValueError('artifact must be a bounded regular file')
        data = stream.read(_MAX_FILE + 1)
    except BaseException as primary:
        _close_after_error(stream, primary)
        raise
    else:
        stream.close()
    if len(data) > _MAX_FILE or hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError('artifact digest mismatch or file too large')
    return data


def load_trained_velocity(path, *, sha256, expected_manifest):
    """Load into a fresh CPU model only after trusted digest and manifest match.

    The returned snapshot is an inference model, not a training checkpoint.
    Trusted files and parser/code dependencies are still required: a digest and
    strict schema validation do not establish provenance or guarantee safety.
    Dimensions are bounded before constructing the reference model; tensor
    shapes and dtypes are checked against it after construction. File-size
    limits do not bound all parser or temporary memory allocations.
    """
    expected = _manifest(expected_manifest)
    data = _read(path, sha256)
    tensors = load_tensors(data)
    meta = tensors.pop('__metadata_json__', None)
    if meta is None or meta.dtype != torch.uint8 or meta.ndim != 1 or meta.numel() > _MAX_META:
        raise ValueError('invalid artifact metadata')
    tree = json.loads(meta.numpy().tobytes(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError('nonfinite JSON')))
    used = set()
    payload = _checkpoint._unpack(tree, tensors, used)
    fields = {'schema', 'manifest', 'atom_types', 'bond_types', 'hidden', 'dtype',
              'best_epoch', 'elements', 'bonds', 'state', 'metadata'}
    if used != set(tensors) or type(payload) is not dict or set(payload) != fields or payload['schema'] != _SCHEMA:
        raise ValueError('unexpected artifact contents')
    if _manifest(payload['manifest']) != expected:
        raise ValueError('artifact manifest mismatch')
    atom, bond, hidden = payload['atom_types'], payload['bond_types'], payload['hidden']
    _dimensions(atom, bond, hidden)
    dtype_name = payload['dtype']
    if type(dtype_name) is not str or dtype_name not in _DTYPES:
        raise ValueError('invalid model dtype')
    epoch = payload['best_epoch']
    if type(epoch) is not int or epoch < 0:
        raise ValueError('invalid best epoch')
    elements, bonds = _vocabs(payload['elements'], payload['bonds'], atom, bond)
    _check_global_hooks()
    model = _fresh(atom, bond, hidden, _DTYPES[dtype_name])
    model.bind_vocabulary(elements, bonds)
    _validate_state(payload['state'], model, elements, bonds)
    metadata = payload['metadata']
    ref_metadata = getattr(model.state_dict(), '_metadata', {})
    if (type(metadata) is not dict or
            _checkpoint._json(_checkpoint._pack(metadata, {})) != _checkpoint._json(_checkpoint._pack(ref_metadata, {}))):
        raise ValueError('invalid model version metadata')
    state = OrderedDict(payload['state'])
    state._metadata = metadata
    model.load_state_dict(state, strict=True)
    model.eval()
    TorchVelocityAdapter(model, element_types=elements, bond_types=bonds)
    return LoadedVelocity(model, tuple(elements.items()), tuple(bonds.items()), epoch,
                          deepcopy(payload['manifest']))