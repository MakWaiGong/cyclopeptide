"""Independent joint-flow V1 CLI; no mode means preflight, never optimization.

Only ``train`` or ``--train`` authorizes optimizer steps. ``sample`` accepts a
target-only JSON and a trusted local state-only checkpoint, never a real peptide.
Inputs must live in a trusted, non-concurrently-mutated local tree: symlinks,
reparse points, network paths and manifest path traversal are refused. Hashes
prove byte consistency, not provenance, chemical admission or split independence.
The old train_chiral entry remains a separate fixed-graph comparison.
"""
from __future__ import annotations

import argparse
from dataclasses import fields, is_dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys


SCHEMA = 'joint-flow-cli-v1'
MANIFEST_SCHEMA = 'joint-training-manifest-v1'
TARGET_SCHEMA = 'joint-target-v1'
WEIGHTS_SCHEMA = 'joint-flow-weights-v1'
TARGET_FIELDS = {'target_coordinates', 'target_elements', 'target_residues', 'interface_mask'}
TARGET_DECLARATIONS = {'target_encoding', 'coordinate_unit', 'coordinate_frame'}
MODEL_FIELDS = {'hidden', 'num_target_elements', 'num_target_residues',
                'coordinate_scale', 'length_eps', 'area_eps', 'volume_eps'}
OPTION_FIELDS = ('epochs', 'lr', 'batch_size', 'seed', 'device', 'coordinate_weight',
                 'discrete_weight', 'alpha', 'noise_scale', 'ghost_scale',
                 'repair_noise_scale', 'retained_fraction', 'max_grad_norm',
                 'max_staging_records', 'max_staging_bytes')
FILE_POLICY = ('trusted local immutable input tree; no symlinks/reparse points/network paths; '
               'manifest paths are relative POSIX paths without dot segments; test files never opened')
LIMITATION = ('Not independent chemical, geometric closure, chirality, full-target collision, '
              'binding or benchmark acceptance. Engineering defaults are not optimized.')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', nargs='?', choices=('preflight', 'train', 'sample'))
    p.add_argument('--train', action='store_true', help='Authorize optimization, only when mode is omitted or train.')
    p.add_argument('--manifest', type=Path, help='Frozen joint-training-manifest-v1 JSON, not pickle.')
    p.add_argument('--target', type=Path, help='sample only: joint-target-v1 JSON with integer fixed-vocabulary IDs.')
    p.add_argument('--checkpoint', type=Path, help='sample only: trusted local joint-flow state-only .pt artifact.')
    p.add_argument('--trust-local-inputs', action='store_true', help='Affirm ownership/trust and no concurrent mutation of input trees.')
    p.add_argument('--trust-local-checkpoint', action='store_true', help='Affirm checkpoint trust; weights_only=True is still mandatory.')
    p.add_argument('--ccd-library', type=Path, required=True)
    p.add_argument('--min-residues', type=int, required=True, help='Required scientific length bound; no default.')
    p.add_argument('--max-residues', type=int, required=True, help='Required scientific length bound; no default.')
    p.add_argument('--output-dir', type=Path, required=True, help='Must not exist; never overwrite artifacts.')
    p.add_argument('--hidden', type=int, default=16, help='Engineering default, not optimized; sample uses checkpoint architecture.')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--lr', type=float, default=1e-6)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--coordinate-weight', type=float, default=1.)
    p.add_argument('--discrete-weight', type=float, default=1.)
    p.add_argument('--alpha', type=float, default=.5)
    p.add_argument('--noise-scale', type=float, help='Gaussian prior sigma, angstrom; required explicitly in every mode.')
    p.add_argument('--ghost-scale', type=float, default=5.)
    p.add_argument('--repair-noise-scale', type=float, default=1.)
    p.add_argument('--retained-fraction', type=float, default=.5)
    p.add_argument('--max-grad-norm', type=float, default=1.)
    p.add_argument('--coordinate-scale', type=float, default=10.)
    p.add_argument('--length-eps', type=float, default=1e-6)
    p.add_argument('--area-eps', type=float, default=1e-6)
    p.add_argument('--volume-eps', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=20261224)
    p.add_argument('--device', default='cpu', help='cpu, cuda or cuda:<index>; unavailable CUDA is an error.')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--max-staging-records', type=int, default=10000)
    p.add_argument('--max-staging-bytes', type=int, default=256 * 1024 * 1024)
    p.add_argument('--max-manifest-bytes', type=int, default=16 * 1024 * 1024)
    p.add_argument('--max-record-bytes', type=int, default=8 * 1024 * 1024)
    p.add_argument('--max-checkpoint-bytes', type=int, default=256 * 1024 * 1024)
    p.add_argument('--max-target-atoms', type=int, default=50000)
    p.add_argument('--max-step', type=float, default=.05, help='sample Euler step upper bound, truncated at every event.')
    p.add_argument('--max-model-calls', type=int, default=10000)
    return p


def validate_options(args):
    if args.train and args.mode not in (None, 'train'):
        raise ValueError('--train cannot be mixed with preflight or sample mode')
    args.mode = args.mode or ('train' if args.train else 'preflight')
    if not args.trust_local_inputs:
        raise ValueError('--trust-local-inputs is required: ' + FILE_POLICY)
    if args.mode == 'sample':
        if args.manifest is not None or args.target is None or args.checkpoint is None:
            raise ValueError('sample requires --target and --checkpoint and forbids --manifest')
        if not args.trust_local_checkpoint:
            raise ValueError('sample requires --trust-local-checkpoint; untrusted checkpoints are unsupported')
    elif (args.manifest is None or args.target is not None or args.checkpoint is not None
          or args.trust_local_checkpoint):
        raise ValueError('preflight/train require --manifest and forbid target/checkpoint options')
    if not 1 <= args.min_residues <= args.max_residues <= 256:
        raise ValueError('explicit length bounds must satisfy 1 <= min <= max <= 256 (engineering cap)')
    bounds = dict(hidden=256, epochs=1000, batch_size=100000, threads=64,
                  max_staging_records=1000000, max_staging_bytes=2**40,
                  max_manifest_bytes=2**30, max_record_bytes=2**30,
                  max_checkpoint_bytes=2**32, max_target_atoms=50000, max_model_calls=1000000)
    for name, upper in bounds.items():
        if not 1 <= getattr(args, name) <= upper:
            raise ValueError(f'{name} must be in [1,{upper}]')
    for name in ('lr', 'coordinate_weight', 'discrete_weight', 'noise_scale', 'ghost_scale',
                 'repair_noise_scale', 'max_grad_norm', 'coordinate_scale', 'length_eps',
                 'area_eps', 'volume_eps', 'max_step'):
        value = getattr(args, name)
        if value is None or not math.isfinite(value) or not 0 < value <= 1e6:
            raise ValueError(f'{name} must be explicitly configured or defaulted finite in (0,1e6]')
    if args.lr > 1 or args.volume_eps >= 1 or args.max_step > 1:
        raise ValueError('lr and max_step must be <=1; volume_eps must be <1')
    for name in ('alpha', 'retained_fraction'):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'{name} must be finite in [0,1]')
    if not 0 < args.retained_fraction < 1:
        raise ValueError('retained_fraction must be in (0,1)')
    if not 0 <= args.seed < 2**63:
        raise ValueError('seed must be in [0,2**63)')
    if re.fullmatch(r'cpu|cuda(?::[0-9]{1,6})?', args.device) is None:
        raise ValueError('device must be cpu, cuda or cuda:<index>')
    out = _safe_path(args.output_dir, require_exists=False)
    if out.exists():
        raise FileExistsError(f'output directory already exists: {out}')
    # Inputs must not be descendants of the newly created output tree.
    for path in (args.manifest, args.target, args.checkpoint, args.ccd_library):
        if path is not None and Path(os.path.abspath(path)).is_relative_to(out):
            raise ValueError('input paths must be outside the new output directory')


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf8')


def _digest(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _unique_object(rows):
    result = {}
    for key, value in rows:
        if key in result:
            raise ValueError(f'duplicate JSON key: {key}')
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f'nonfinite JSON constant: {value}')


def _check_json(value):
    remaining = 1000000

    def walk(item, depth):
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > 32:
            raise ValueError('JSON exceeds depth/node limit')
        if type(item) is dict:
            for child in item.values():
                walk(child, depth + 1)
        elif type(item) is list:
            for child in item:
                walk(child, depth + 1)
        elif type(item) is float and not math.isfinite(item):
            raise ValueError('nonfinite JSON number')
        elif type(item) not in (str, int, float, bool, type(None)):
            raise ValueError('only plain JSON values are allowed')

    walk(value, 0)
    return value


def _decode_json(raw):
    try:
        return _check_json(json.loads(raw, object_pairs_hook=_unique_object,
                                      parse_constant=_reject_constant))
    except RecursionError as error:
        raise ValueError('JSON exceeds parser depth limit') from error


def _safe_path(path, *, require_exists=True):
    """Trusted-local policy, not a hostile concurrent filesystem sandbox."""
    raw = str(path)
    if raw.startswith(('//', '\\\\')):
        raise ValueError('network paths are forbidden')
    absolute = Path(os.path.abspath(path))
    for part in reversed((absolute, *absolute.parents)):
        try:
            info = part.lstat()
        except FileNotFoundError:
            if require_exists:
                raise
            continue
        if (stat.S_ISLNK(info.st_mode) or
                getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 1024)):
            raise ValueError(f'symlink/reparse paths are forbidden: {part}')
    if require_exists and not absolute.exists():
        raise FileNotFoundError(absolute)
    return absolute


def _read_bytes(path, limit, *, allow_empty=False):
    path = _safe_path(path)
    admitted = path.stat()
    if not stat.S_ISREG(admitted.st_mode) or not (0 if allow_empty else 1) <= admitted.st_size <= limit:
        raise ValueError(f'file must be regular, nonempty and <= {limit} bytes: {path}')
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
    descriptor = os.open(path, flags)
    with os.fdopen(descriptor, 'rb') as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or not (0 if allow_empty else 1) <= before.st_size <= limit:
            raise ValueError(f'file must be regular, nonempty and <= {limit} bytes: {path}')
        raw = stream.read(limit + 1)
        after = os.fstat(stream.fileno())
    identity = lambda item: (item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns)
    if (len(raw) != before.st_size or len(raw) > limit or identity(admitted) != identity(before)
            or identity(before) != identity(after)):
        raise ValueError('input changed during bounded read')
    if identity(_safe_path(path).stat()) != identity(after):
        raise ValueError('input path changed during bounded read')
    return raw


def _relative_path(value):
    if (type(value) is not str or not value or '\\' in value or ':' in value
            or '\x00' in value or any(part in ('', '.', '..') for part in value.split('/'))
            or PurePosixPath(value).is_absolute()):
        raise ValueError('manifest path must be a relative POSIX path without empty/dot segments')
    if PurePosixPath(value).suffix.lower() != '.json':
        raise ValueError('manifest records must be JSON files, not pickle')
    return value


def _require_keys(value, keys, name):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError(f'{name} has missing or unknown fields')


def load_manifest(path, *, max_bytes, max_records):
    """Audit the complete metadata before any record path is touched, including test."""
    from cyclopeptide.flow.split_scoped_loading import ManifestEntry, fetch_authorized
    raw = _read_bytes(path, max_bytes)
    data = _decode_json(raw)
    _require_keys(data, {'schema', 'records'}, 'manifest')
    if data['schema'] != MANIFEST_SCHEMA or type(data['records']) is not list:
        raise ValueError('unsupported training manifest schema')
    if not data['records'] or len(data['records']) > max_records:
        raise ValueError('manifest record count is outside configured metadata budget')
    entries, paths = [], set()
    for row in data['records']:
        _require_keys(row, {'source_id', 'parent_id', 'split', 'path', 'sha256'}, 'manifest record')
        relative = _relative_path(row['path'])
        if relative in paths:
            raise ValueError('manifest paths must be unique')
        paths.add(relative)
        if type(row['sha256']) is not str or re.fullmatch('[0-9a-f]{64}', row['sha256']) is None:
            raise ValueError('record SHA-256 must be 64 lowercase hexadecimal characters')
        entries.append(ManifestEntry(row['source_id'], row['parent_id'], row['split']))
    entries = tuple(entries)
    # This callback returns identity only; it cannot read sample files.
    fetch_authorized(entries, authorized_splits=('train', 'val'), fetcher=lambda source: source)
    counts = {split: sum(entry.split == split for entry in entries) for split in ('train', 'val', 'test')}
    if not counts['train'] or not counts['val']:
        raise ValueError('both train and val metadata must be nonempty')
    report = dict(schema=MANIFEST_SCHEMA, records=data['records'], counts=counts,
                  manifest_bytes_sha256=hashlib.sha256(raw).hexdigest(),
                  dataset_sha256=_digest(data['records']),
                  authorized_splits=['train', 'val'], test_records_opened=0,
                  source_parent_overlap=False, file_policy=FILE_POLICY,
                  split_warning='Declared parents only; not homology decontamination or authentication.')
    return entries, report


def make_fetcher(manifest_path, report, *, max_bytes, state, max_target_atoms=50000, catalog=None):
    from cyclopeptide.data.joint_loading import record_from_dict, validate_joint_training_record
    base = _safe_path(manifest_path).parent
    rows = {row['source_id']: row for row in report['records'] if row['split'] in ('train', 'val')}

    def fetch(source):
        if source not in rows:
            raise ValueError('source is outside authorized train/val scope')
        row = rows[source]
        state.update(source_id=source, parent_id=row['parent_id'], split=row['split'])
        path = _safe_path(base.joinpath(*PurePosixPath(row['path']).parts))
        if not path.is_relative_to(base):
            raise ValueError('record path escapes manifest directory')
        raw = _read_bytes(path, max_bytes)
        if hashlib.sha256(raw).hexdigest() != row['sha256']:
            raise ValueError('record byte SHA-256 mismatch')
        record = record_from_dict(_decode_json(raw))
        if record.source_id != source or record.parent_id != row['parent_id']:
            raise ValueError('record source/parent does not exactly match frozen manifest')
        if record.provenance['source_split'] != row['split']:
            raise ValueError('record source_split does not match frozen manifest split')
        if len(record.target_coordinates) > max_target_atoms:
            raise ValueError('record target atom count exceeds configured budget; no cropping performed')
        validate_joint_training_record(record, catalog=catalog)
        return record

    return fetch


def load_target(path, *, max_bytes, max_atoms, vocabularies):
    from cyclopeptide.data.joint_loading import validate_target_encoding
    raw = _read_bytes(path, max_bytes)
    value = _decode_json(raw)
    required = TARGET_FIELDS | TARGET_DECLARATIONS | {'schema'}
    if type(value) is not dict or set(value) not in (required, required | {'source'}):
        raise ValueError('target has missing or unknown fields; endpoint, graph, tokens and peptide inputs are forbidden')
    if value['schema'] != TARGET_SCHEMA:
        raise ValueError('unsupported target schema')
    validate_target_encoding(value['target_encoding'])
    if (_json_bytes(value['target_encoding']) != _json_bytes(vocabularies)
            or value['coordinate_unit'] != 'angstrom'
            or type(value['coordinate_frame']) is not str or not value['coordinate_frame'].strip()):
        raise ValueError('target requires exact fixed encoding, angstrom and a nonblank common coordinate frame')
    if 'source' in value and (type(value['source']) is not str or not value['source'].strip()):
        raise ValueError('optional target source must be a nonblank declaration')
    coordinates = value['target_coordinates']
    if type(coordinates) is not list or not 1 <= len(coordinates) <= max_atoms:
        raise ValueError('target atom count is outside configured budget')
    n = len(coordinates)
    if any(type(row) is not list or len(row) != 3 or
           any(type(x) not in (int, float) or not math.isfinite(x) for x in row) for row in coordinates):
        raise ValueError('target coordinates must be finite numeric xyz rows')
    for name in ('target_elements', 'target_residues'):
        values = value[name]
        if (type(values) is not list or len(values) != n or
                any(type(x) is not int or not 0 <= x < len(vocabularies[name]) for x in values)):
            raise ValueError(f'{name} must contain fixed-vocabulary integer IDs for every target row')
    mask = value['interface_mask']
    if type(mask) is not list or len(mask) != n or any(type(x) is not bool for x in mask) or not any(mask):
        raise ValueError('interface_mask must select at least one target row with explicit booleans')
    return value, hashlib.sha256(raw).hexdigest()


def _write_json(path, value):
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def _plain(value):
    if is_dataclass(value):
        return {field.name: _plain(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, 'detach'):
        return value.detach().cpu().tolist()
    return value


def _source_hashes():
    root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__).resolve(), root / 'scripts/train_joint.sh']
    paths += sorted((root / 'src/cyclopeptide').rglob('*.py'))
    return {path.relative_to(root).as_posix(): hashlib.sha256(
            _read_bytes(path, 8 * 1024 * 1024, allow_empty=True)).hexdigest() for path in paths}


def _load_catalog(args):
    from cyclopeptide.data.chemical_bridge import load_reference_library, REFERENCE_CODES
    from cyclopeptide.data.joint_catalog import build_joint_catalog
    directory = _safe_path(args.ccd_library)
    # The shared loader remains authoritative for CCD semantics and byte receipts.
    _decode_json(_read_bytes(directory / 'verification-manifest.json', args.max_manifest_bytes))
    for code in REFERENCE_CODES:
        candidate = directory / f'{code}.cif'
        if candidate.exists() or candidate.is_symlink():
            _read_bytes(candidate, args.max_record_bytes)
    return build_joint_catalog(load_reference_library(directory),
                               min_residues=args.min_residues, max_residues=args.max_residues)


def _target_encoding():
    from cyclopeptide.data.chiral_loading import fixed_vocabularies
    vocab = fixed_vocabularies()
    return dict(target_elements=vocab['target_elements'], target_residues=vocab['target_residues'],
                coordinate_unit='angstrom')


def _model_args(args, encoding):
    values = {name: getattr(args, name) for name in MODEL_FIELDS if not name.startswith('num_target_')}
    values.update(num_target_elements=len(encoding['target_elements']),
                  num_target_residues=len(encoding['target_residues']))
    return values


def _new_model(torch, catalog, model_args, seed, encoding):
    from cyclopeptide.flow.torch_joint_flow import TorchJointFlow
    # Seed only the CPU generator; torch.manual_seed would also touch CUDA RNGs.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = TorchJointFlow(catalog, **model_args).float()
        model.bind_target_encoding(**encoding)
        return model


def _validate_device(torch, device):
    if device.startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError('explicit CUDA device is unavailable; CPU fallback is forbidden')
        index = int(device.split(':')[1]) if ':' in device else torch.cuda.current_device()
        if index >= torch.cuda.device_count():
            raise RuntimeError('requested CUDA device index is unavailable')


def _metadata(catalog, model_args, encoding, source_hashes, training):
    return dict(architecture='TorchJointFlow', architecture_version=1,
                layout=catalog.layout.to_dict(), layout_fingerprint=catalog.layout.fingerprint(),
                catalog_sha256=catalog.layout.catalog_sha256, model_args=model_args,
                target_encoding=encoding, source_sha256=source_hashes, training=training,
                dtype='float32', optimizer_state_present=False, resume_supported=False)


def _validate_metadata(metadata, catalog, encoding):
    from cyclopeptide.data.joint_loading import validate_target_encoding
    from cyclopeptide.flow.joint_schema import JointLayout
    required = {'architecture', 'architecture_version', 'layout', 'layout_fingerprint',
                'catalog_sha256', 'model_args', 'target_encoding', 'source_sha256',
                'training', 'dtype', 'optimizer_state_present', 'resume_supported'}
    _require_keys(metadata, required, 'checkpoint metadata')
    _check_json(metadata)
    validate_target_encoding(metadata['target_encoding'])
    if (metadata['architecture'] != 'TorchJointFlow' or type(metadata['architecture_version']) is not int
            or metadata['architecture_version'] != 1 or metadata['dtype'] != 'float32'
            or metadata['optimizer_state_present'] is not False or metadata['resume_supported'] is not False):
        raise ValueError('unsupported architecture or checkpoint kind; old fixed-graph/resume artifacts are forbidden')
    if (JointLayout.from_dict(metadata['layout']) != catalog.layout
            or metadata['layout_fingerprint'] != catalog.layout.fingerprint()
            or metadata['catalog_sha256'] != catalog.layout.catalog_sha256
            or _json_bytes(metadata['target_encoding']) != _json_bytes(encoding)):
        raise ValueError('checkpoint layout/catalog/fixed target encoding does not match explicit inputs')
    model_args = metadata['model_args']
    _require_keys(model_args, MODEL_FIELDS, 'checkpoint model arguments')
    if type(model_args['hidden']) is not int or not 1 <= model_args['hidden'] <= 256:
        raise ValueError('checkpoint hidden width exceeds supported engineering bounds')
    for key in ('target_elements', 'target_residues'):
        if type(model_args['num_' + key]) is not int or model_args['num_' + key] != len(encoding[key]):
            raise ValueError('checkpoint target dimensions mismatch fixed vocabulary')
    for key in ('coordinate_scale', 'length_eps', 'area_eps', 'volume_eps'):
        value = model_args[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1e6:
            raise ValueError('invalid checkpoint numeric model argument')
    if model_args['volume_eps'] >= 1:
        raise ValueError('invalid checkpoint volume epsilon')
    return model_args


def load_checkpoint(path, *, torch, catalog, encoding, max_bytes, seed):
    if path.suffix.lower() != '.pt':
        raise ValueError('checkpoint must be a trusted local .pt state-only artifact')
    raw = _read_bytes(path, max_bytes)
    payload = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    _require_keys(payload, {'schema', 'artifact_kind', 'metadata', 'state_dict'}, 'checkpoint')
    if payload['schema'] != WEIGHTS_SCHEMA or payload['artifact_kind'] != 'state-only-inference':
        raise ValueError('unsupported checkpoint schema; no arbitrary pickle or legacy fallback')
    model_args = _validate_metadata(payload['metadata'], catalog, encoding)
    weights = payload['state_dict']
    if not isinstance(weights, dict) or any(type(key) is not str for key in weights):
        raise ValueError('checkpoint state_dict must be a string-keyed mapping')
    for key, value in weights.items():
        if key != '_extra_state' and (not isinstance(value, torch.Tensor) or value.dtype != torch.float32):
            raise ValueError('checkpoint weights must match declared float32 dtype; silent casts are forbidden')
    model = _new_model(torch, catalog, model_args, seed, encoding)
    model.load_state_dict(payload['state_dict'], strict=True)
    return model, payload['metadata'], hashlib.sha256(raw).hexdigest()


def export_checkpoint(path, *, torch, model, metadata):
    payload = dict(schema=WEIGHTS_SCHEMA, artifact_kind='state-only-inference',
                   metadata=metadata, state_dict=model.cpu().state_dict())
    with path.open('xb') as stream:
        torch.save(payload, stream)
    return hashlib.sha256(_read_bytes(path, 2**32)).hexdigest()


def _config(args, catalog, model_args, encoding, source_hashes):
    return dict(schema=SCHEMA, mode=args.mode, options=_plain(vars(args)), model_args=model_args,
                target_encoding=encoding, layout=catalog.layout.to_dict(),
                layout_fingerprint=catalog.layout.fingerprint(), catalog_sha256=catalog.layout.catalog_sha256,
                source_sha256=source_hashes, initialization='private-CPU-fork-rng',
                file_policy=FILE_POLICY, defaults_optimized=False, limitation=LIMITATION)


def run_training(args, state, torch):
    from cyclopeptide.flow.torch_joint_training import JointTrainingOptions, preflight_joint_flow, train_joint_flow
    state['stage'] = 'manifest-audit'
    manifest, report = load_manifest(args.manifest, max_bytes=args.max_manifest_bytes,
                                     max_records=args.max_staging_records)
    state['stage'] = 'catalog'
    catalog = _load_catalog(args)
    fetcher = make_fetcher(args.manifest, report, max_bytes=args.max_record_bytes, state=state,
                           max_target_atoms=args.max_target_atoms, catalog=catalog)
    encoding = _target_encoding()
    model_args = _model_args(args, encoding)
    source_hashes = _source_hashes()
    state['stage'] = 'model-initialization'
    model = _new_model(torch, catalog, model_args, args.seed, encoding)
    options = JointTrainingOptions(**{name: getattr(args, name) for name in OPTION_FIELDS})
    config = _config(args, catalog, model_args, encoding, source_hashes)
    config['dataset_sha256'] = report['dataset_sha256']
    config['manifest_bytes_sha256'] = report['manifest_bytes_sha256']
    config['metadata_counts'] = report['counts']
    report.update(catalog_sha256=catalog.layout.catalog_sha256,
                  layout_fingerprint=catalog.layout.fingerprint(), source_sha256=source_hashes)
    state['stage'] = 'preflight'
    probe = preflight_joint_flow(manifest, fetcher=fetcher, model=model, options=options)
    if probe.optimizer_steps != 0 or not probe.parameters_unchanged or not probe.finite_gradients:
        raise RuntimeError('preflight did not establish unchanged parameters, zero updates and finite gradients')
    state.update(source_id=None, parent_id=None, split=None, stage='preflight-export')
    _write_json(args.output_dir / 'config.json', config)
    _write_json(args.output_dir / 'manifest.json', report)
    _write_json(args.output_dir / 'preflight.json', dict(schema=SCHEMA, status='passed',
                training_started=False, **_plain(probe), limitation=LIMITATION))
    if args.mode == 'preflight':
        return dict(status='preflight-passed', optimizer_steps=0, training_started=False)
    state.update(stage='training', training_started=True, optimizer_steps=None)
    result = train_joint_flow(manifest, fetcher=fetcher, model=model, options=options)
    state.update(stage='training-export', optimizer_steps=result.optimizer_steps,
                 source_id=None, parent_id=None, split=None)
    training = dict(best_epoch=result.best_epoch, optimizer_steps=result.optimizer_steps,
                    dataset_sha256=report['dataset_sha256'], initialization='random-not-resumed')
    metadata = _metadata(catalog, model_args, encoding, source_hashes, training)
    digest = export_checkpoint(args.output_dir / 'best.pt', torch=torch,
                               model=result.best_model, metadata=metadata)
    # Require a controlled reload before reporting a usable inference artifact.
    restored, restored_metadata, restored_digest = load_checkpoint(args.output_dir / 'best.pt', torch=torch,
        catalog=catalog, encoding=encoding, max_bytes=args.max_checkpoint_bytes, seed=args.seed)
    if restored_metadata != metadata or restored_digest != digest:
        raise RuntimeError('checkpoint controlled roundtrip mismatch')
    del restored
    _write_json(args.output_dir / 'best.metadata.json', dict(schema=WEIGHTS_SCHEMA,
                file='best.pt', sha256=digest, controlled_reload_passed=True, metadata=metadata))
    history = {field.name: _plain(getattr(result, field.name)) for field in fields(result)
               if field.name != 'best_model'}
    _write_json(args.output_dir / 'history.json', dict(schema=SCHEMA, status='completed',
                training_started=True, **history, limitation=LIMITATION))
    return dict(status='training-completed', training_started=True,
                optimizer_steps=result.optimizer_steps, best_epoch=result.best_epoch)


def run_sample(args, state, torch):
    from cyclopeptide.flow.joint_dynamics import sample_joint_flow
    state['stage'] = 'target-admission'
    encoding = _target_encoding()
    target, target_hash = load_target(args.target, max_bytes=args.max_record_bytes,
                                      max_atoms=args.max_target_atoms, vocabularies=encoding)
    state['source_id'] = target.get('source')
    state['stage'] = 'catalog'
    catalog = _load_catalog(args)
    state['stage'] = 'checkpoint'
    model, metadata, checkpoint_hash = load_checkpoint(args.checkpoint, torch=torch, catalog=catalog,
        encoding=encoding, max_bytes=args.max_checkpoint_bytes, seed=args.seed)
    model = model.to(args.device).eval()
    context = {key: torch.tensor(target[key], dtype=(torch.float32 if key == 'target_coordinates'
               else torch.bool if key == 'interface_mask' else torch.long), device=args.device)
               for key in TARGET_FIELDS}
    context['mode'] = 'glob'
    prior_seed = int(hashlib.sha256(f'joint-prior-v1:{args.seed}'.encode()).hexdigest()[:15], 16)
    rng = torch.Generator(device='cpu').manual_seed(prior_seed)
    center = context['target_coordinates'][context['interface_mask']].mean(dim=0)
    initial = torch.randn((catalog.layout.num_atom_slots, 3), generator=rng, dtype=torch.float32)
    initial = center + args.noise_scale * initial.to(args.device)
    state['stage'] = 'sampling'
    sample = sample_joint_flow(model, context, initial_x=initial, seed=args.seed,
                               max_step=args.max_step, max_model_calls=args.max_model_calls)
    state.update(stage='endpoint-decode', model_calls=sample.model_calls)
    result = _sample_report(sample, catalog, target_hash=target_hash, checkpoint_hash=checkpoint_hash,
                            prior_seed=prior_seed, event_seed=args.seed, noise_scale=args.noise_scale)
    result.update(coordinate_unit=target['coordinate_unit'], coordinate_frame=target['coordinate_frame'])
    state['stage'] = 'sample-export'
    config = _config(args, catalog, metadata['model_args'], encoding, _source_hashes())
    config.update(checkpoint_sha256=checkpoint_hash, target_sha256=target_hash,
                  prior_seed=prior_seed, event_seed=args.seed, initial_state='all-MASK; no endpoint input',
                  initialization='trusted-local-checkpoint-not-random',
                  coordinate_unit=target['coordinate_unit'], coordinate_frame=target['coordinate_frame'],
                  sample_model_config='checkpoint model_args override training-only CLI model defaults')
    _write_json(args.output_dir / 'config.json', config)
    _write_json(args.output_dir / 'sample.json', result)
    return dict(status=result['status'], model_calls=sample.model_calls,
                training_started=False, optimizer_steps=0, independent_acceptance='not-performed')


def _sample_report(sample, catalog, *, target_hash, checkpoint_hash, prior_seed, event_seed, noise_scale):
    """Preserve the raw joint outcome even when endpoint graph decoding rejects it."""
    from cyclopeptide.data.joint_catalog import InvalidJointEndpoint
    result = dict(schema='joint-sample-v1', raw=_plain(sample), target_sha256=target_hash,
                  checkpoint_sha256=checkpoint_hash, prior_seed=prior_seed, event_seed=event_seed,
                  noise_scale=noise_scale, prior='all slots; specified interface center only',
                  independent_acceptance='not-performed', limitation=LIMITATION)
    try:
        decoded = catalog.decode_endpoint(tuple(sample.tokens.detach().cpu().tolist()))
    except InvalidJointEndpoint as error:
        result.update(status='invalid-endpoint', decode_error=str(error), repaired=False)
    else:
        result.update(status='decoded-unvalidated', graph=_plain(decoded.graph),
                      slot_indices=list(decoded.slot_indices), residue_codes=list(decoded.residue_codes),
                      closure=list(decoded.closure),
                      atom_coordinates=sample.x.detach().cpu()[list(decoded.slot_indices)].tolist())
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    validate_options(args)
    args.output_dir = _safe_path(args.output_dir, require_exists=False)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    state = dict(stage='imports', source_id=None, parent_id=None, split=None,
                 training_started=False, optimizer_steps=0,
                 identity_scope='most recent attempted record fetch, not necessarily the failing model row')
    torch, old_threads = None, None
    try:
        import torch
        old_threads = torch.get_num_threads()
        torch.set_num_threads(args.threads)
        state['stage'] = 'device'
        _validate_device(torch, args.device)
        summary = (run_sample if args.mode == 'sample' else run_training)(args, state, torch)
        print(json.dumps(dict(schema=SCHEMA, output_dir=str(args.output_dir), **summary), allow_nan=False))
        return 0
    except Exception as error:
        if state['stage'] == 'training':
            state['optimizer_steps'] = None  # Updates may have occurred; no fabricated zero.
        if hasattr(error, 'model_calls'):
            state['model_calls'] = error.model_calls
        _write_json(args.output_dir / 'failure.json', dict(schema=SCHEMA, status='failed',
                    error_type=type(error).__name__, error=str(error), **state))
        raise
    finally:
        if torch is not None and old_threads is not None:
            torch.set_num_threads(old_threads)


def entrypoint(argv=None):
    try:
        return main(argv)
    except (ValueError, TypeError, OSError, RuntimeError, KeyError, ImportError, OverflowError) as error:
        print(json.dumps(dict(status='failed', error_type=type(error).__name__, error=str(error))), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    raise SystemExit(entrypoint())
