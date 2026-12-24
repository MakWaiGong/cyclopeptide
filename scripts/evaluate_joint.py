"""Bounded target-only de novo evaluation; omitted mode means zero-sampling preflight.

Existing train_joint.py owns checkpoint/target/catalog loading and actual sample
execution. Inputs must be trusted local files without concurrent mutation.
Each attempt runs that unchanged entry in a CPU subprocess, with no training.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
# Fixed repository code, never a user-specified plugin or executable.
_SPEC = importlib.util.spec_from_file_location('_joint_existing_entry', ROOT / 'scripts/train_joint.py')
ENTRY = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ENTRY)

from cyclopeptide.evaluation.joint_denovo import (
    bound_training_manifest, plan_attempts, summarize_attempts, training_reference_keys,
    validate_manifest, validate_seeds, validate_target_context,
)
from cyclopeptide.scoring.joint_endpoint import diagnose_joint_endpoint, validate_policy


SCHEMA = 'joint-denovo-run-v1'


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', nargs='?', choices=('preflight', 'run'), default='preflight')
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--policy', type=Path, required=True, help='Explicit, externally chosen scientific policy; no calibrated defaults.')
    p.add_argument('--ccd-library', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, help='Optional only in preflight; real inference requires trusted trained state-only weights.')
    p.add_argument('--training-reference', type=Path)
    p.add_argument('--trust-local-inputs', action='store_true')
    p.add_argument('--trust-local-checkpoint', action='store_true')
    p.add_argument('--min-residues', type=int, required=True)
    p.add_argument('--max-residues', type=int, required=True)
    p.add_argument('--seeds', nargs='+', type=int, required=True)
    p.add_argument('--noise-scale', type=float, required=True, help='Explicit prior sigma in angstrom.')
    p.add_argument('--max-step', type=float, required=True)
    p.add_argument('--max-model-calls', type=int, required=True)
    p.add_argument('--output-dir', type=Path, required=True, help='New directory only, never overwrite.')
    p.add_argument('--attempt-timeout', type=float, default=120., help='Engineering per-subprocess wall budget, at most 120 seconds.')
    p.add_argument('--max-attempts', type=int, default=10000)
    p.add_argument('--max-total-model-calls', type=int, default=1000000)
    p.add_argument('--max-diagnostic-pairs', type=int, default=20000000)
    p.add_argument('--max-target-atoms', type=int, default=50000)
    p.add_argument('--max-manifest-bytes', type=int, default=16*1024*1024)
    p.add_argument('--max-record-bytes', type=int, default=8*1024*1024)
    p.add_argument('--max-checkpoint-bytes', type=int, default=256*1024*1024)
    p.add_argument('--max-sample-bytes', type=int, default=256*1024*1024)
    return p


def validate_options(args):
    if not args.trust_local_inputs:
        raise ValueError('--trust-local-inputs required; immutable trusted local inputs only')
    if args.checkpoint is not None and not args.trust_local_checkpoint:
        raise ValueError('--trust-local-checkpoint required when checkpoint supplied')
    if args.mode == 'run' and args.checkpoint is None:
        raise ValueError('run requires a trained checkpoint; no random fallback')
    if not 1 <= args.min_residues <= args.max_residues <= 256:
        raise ValueError('explicit length bounds require 1 <= min <= max <=256')
    validate_seeds(args.seeds)
    for key in ('noise_scale', 'max_step', 'attempt_timeout'):
        value = getattr(args, key)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'{key} must be finite and positive')
    if args.max_step > 1 or args.noise_scale > 1e6 or args.attempt_timeout > 120:
        raise ValueError('step<=1, noise<=1e6, attempt timeout<=120 required')
    limits = dict(max_model_calls=1000000, max_attempts=100000, max_total_model_calls=10**10,
                  max_diagnostic_pairs=10**8, max_target_atoms=50000,
                  max_manifest_bytes=2**30, max_record_bytes=2**30,
                  max_checkpoint_bytes=2**32, max_sample_bytes=2**32)
    for key, maximum in limits.items():
        if not 1 <= getattr(args, key) <= maximum:
            raise ValueError(f'{key} outside engineering limit')
    out = ENTRY._safe_path(args.output_dir, require_exists=False)
    if out.exists():
        raise FileExistsError('output directory already exists')
    for path in (args.manifest, args.policy, args.ccd_library, args.checkpoint, args.training_reference):
        if path is not None and Path(os.path.abspath(path)).is_relative_to(out):
            raise ValueError('inputs must be outside output directory')
    args.output_dir = out


def _json(path, limit):
    raw = ENTRY._read_bytes(path, limit)
    return ENTRY._decode_json(raw), hashlib.sha256(raw).hexdigest()


def _reference(base, reference, limit):
    path = ENTRY._safe_path(base.joinpath(*reference['path'].split('/')))
    if not path.is_relative_to(base):
        raise ValueError('manifest reference escapes input directory')
    value, digest = _json(path, limit)
    if digest != reference['sha256']:
        raise ValueError('manifest reference SHA256 mismatch')
    return path, value, digest


def _write(path, value):
    ENTRY._write_json(path, value)


def verify_training_reference_records(args, reference, catalog, metadata_keys):
    """Read only train rows after complete manifest metadata binding; never val/test."""
    from cyclopeptide.data.joint_loading import record_from_dict
    from cyclopeptide.evaluation.joint_denovo import recipe_identity
    base = ENTRY._safe_path(args.training_reference).parent
    indexed = {row['source_id']: row for row in reference['records']}
    verified = set()
    for row in reference['manifest_records']:
        if row['split'] != 'train':
            continue
        path = base.joinpath(*row['path'].split('/'))
        try:
            _, value, _ = _reference(base, {'path': row['path'], 'sha256': row['sha256']}, args.max_record_bytes)
        except FileNotFoundError:
            return None, dict(status='unavailable', reason='training_record_bytes_missing', source_id=row['source_id'])
        record = record_from_dict(value)
        if (record.source_id != row['source_id'] or record.parent_id != row['parent_id']
                or record.provenance['source_split'] != 'train'
                or record.layout_fingerprint != catalog.layout.fingerprint()):
            return None, dict(status='unavailable', reason='training_record_identity_binding_mismatch')
        decoded = catalog.decode_endpoint(record.tokens)
        declared = indexed[row['source_id']]
        if (declared['residue_codes'] != list(decoded.residue_codes)
                or declared['closure'] != list(decoded.closure)):
            return None, dict(status='unavailable', reason='training_recipe_does_not_match_record_tokens')
        verified.add(recipe_identity(decoded.residue_codes, decoded.closure,
                                     catalog_sha256=catalog.layout.catalog_sha256)['key'])
    if verified != metadata_keys:
        return None, dict(status='unavailable', reason='training_recipe_index_mismatch')
    return verified, dict(status='available', records=len(indexed), unique_recipes=len(verified),
        scope='byte-bound train records under frozen checkpoint dataset manifest; not all known peptides',
        val_test_records_opened=0)


def prepare_inputs(args):
    """Admit bounded inputs and policy before freezing a zero-attempt plan.

    This phase does not import/load a checkpoint. Input rejection is not an
    executed attempt. Source/catalog/target/policy validation must succeed first.
    """
    manifest_path = ENTRY._safe_path(args.manifest)
    manifest, manifest_hash = _json(manifest_path, args.max_manifest_bytes)
    validate_manifest(manifest, max_targets=args.max_attempts)
    attempts = plan_attempts(manifest['targets'], args.seeds, max_attempts=args.max_attempts)
    worst_calls = len(attempts)*args.max_model_calls
    if worst_calls > args.max_total_model_calls:
        raise ValueError('fixed plan worst-case model calls exceed total budget')
    policy, policy_hash = _json(args.policy, args.max_record_bytes)
    encoding = ENTRY._target_encoding()
    targets = {}
    elements = set()
    for row in manifest['targets']:
        path, _, expected_hash = _reference(manifest_path.parent, row['target'], args.max_record_bytes)
        target, actual_hash = ENTRY.load_target(path, max_bytes=args.max_record_bytes,
                                                max_atoms=args.max_target_atoms, vocabularies=encoding)
        if actual_hash != expected_hash:
            raise ValueError('target changed between admitted reads')
        context_path, context, context_hash = _reference(manifest_path.parent, row['diagnostics'], args.max_record_bytes)
        validate_target_context(context, target, actual_hash)
        elements.update(atom['element'] for atom in context['atoms'])
        targets[row['target_id']] = dict(path=path, target=target, sha256=actual_hash,
            context=context, context_path=context_path, context_sha256=context_hash)
    catalog = ENTRY._load_catalog(args)
    validate_policy(policy, catalog_sha256=catalog.layout.catalog_sha256, target_elements=elements)
    # Upper bound uses the largest full template, not only sampled endpoints.
    max_candidate_atoms = args.max_residues * max(len(t.atoms) for t in catalog.templates)
    if any(len(row['context']['atoms'])*max_candidate_atoms > args.max_diagnostic_pairs for row in targets.values()):
        raise ValueError('worst-case full-target diagnostic pairs exceed configured budget')
    checkpoint_hash = None
    if args.checkpoint is not None:
        # Bound bytes before the environment-dependent loader; no second deserializer.
        checkpoint_hash = hashlib.sha256(ENTRY._read_bytes(args.checkpoint, args.max_checkpoint_bytes)).hexdigest()
    reference, reference_hash = (None, None) if args.training_reference is None else _json(args.training_reference, args.max_manifest_bytes)
    reference_status = dict(status='unavailable', reason='checkpoint_reference_readiness_not_audited')
    source_hashes = ENTRY._source_hashes()
    source_hashes['scripts/evaluate_joint.py'] = hashlib.sha256(ENTRY._read_bytes(Path(__file__), 2**20)).hexdigest()
    config = dict(schema=SCHEMA, mode=args.mode, source_sha256=source_hashes,
        options=ENTRY._plain(vars(args)), manifest_sha256=manifest_hash, manifest=manifest,
        policy_sha256=policy_hash, policy=policy, catalog_sha256=catalog.layout.catalog_sha256,
        layout=catalog.layout.to_dict(), layout_fingerprint=catalog.layout.fingerprint(),
        checkpoint_sha256=checkpoint_hash, checkpoint_metadata=None,
        training_reference_sha256=reference_hash, training_reference=reference_status,
        plan=[{key: row[key] for key in ('attempt_id', 'ordinal', 'target_id', 'parent_id', 'seed', 'prior_seed')} for row in attempts],
        sampling_ready=False, sampling_readiness_reason='checkpoint_environment_not_loaded',
        independence_status='not_audited', independence_reason='no_byte_bound_training_manifest',
        heldout_evaluation_ready=False,
        interface_policy='all-receptor-heavy-atoms', prior_center='all-receptor-heavy-atom centroid',
        workers=1, device='cpu', threads=1, max_reserved_model_calls=worst_calls,
        max_reserved_subprocess_seconds=len(attempts)*args.attempt_timeout,
        scope='selected full receptor heavy atoms, not cofactors or full biological environment',
        uncalibrated=True, repaired=False)
    return dict(config=config, catalog=catalog, targets=targets, policy=policy,
                attempts=attempts, reference=reference, reference_keys=None, reference_status=reference_status)


def initialize_checkpoint(args, prepared):
    """Environment/readiness phase, after the CLI has durably frozen its plan."""
    metadata = None
    catalog = prepared['catalog']
    config = prepared['config']
    if args.checkpoint is not None:
        import torch
        old_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            model, metadata, actual_hash = ENTRY.load_checkpoint(args.checkpoint, torch=torch,
                catalog=catalog, encoding=ENTRY._target_encoding(), max_bytes=args.max_checkpoint_bytes,
                seed=args.seeds[0])
            del model
        finally:
            torch.set_num_threads(old_threads)
        if actual_hash != config['checkpoint_sha256']:
            raise ValueError('checkpoint bytes changed after admission')
        if type(metadata['training']) is not dict:
            raise ValueError('checkpoint training metadata must be an explicit object')
    reference = prepared['reference']
    dataset_hash = None if metadata is None else metadata['training'].get('dataset_sha256')
    bound_manifest, status = bound_training_manifest(reference,
        catalog_sha256=catalog.layout.catalog_sha256, checkpoint_sha256=config['checkpoint_sha256'],
        dataset_sha256=dataset_hash)
    keys = None
    if bound_manifest is not None:
        # The full manifest metadata digest is bound to loaded checkpoint bytes.
        # Check train AND validation parents, before optional train record reads.
        exposed = {row['parent_id'] for row in bound_manifest.values()
                   if row['split'] in ('train', 'val')}
        target_parents = {row['parent_id'] for row in config['manifest']['targets']}
        overlap = sorted(exposed & target_parents)
        if overlap:
            config.update(independence_status='failed', independence_reason='train_val_parent_overlap',
                          independence_overlap=overlap)
            raise ValueError('held-out target parent overlaps train/val parents: ' + ', '.join(overlap))
        config.update(independence_status='passed',
                      independence_reason='byte_bound_manifest_declared_parent_disjoint; not homology authentication')
        keys, status = training_reference_keys(reference,
            catalog_sha256=catalog.layout.catalog_sha256, checkpoint_sha256=config['checkpoint_sha256'],
            dataset_sha256=dataset_hash)
        if keys is not None:
            keys, status = verify_training_reference_records(args, reference, catalog, keys)
    else:
        config.update(independence_status='not_audited',
                      independence_reason='no_complete_checkpoint_bound_training_manifest')
    prepared.update(reference_keys=keys, reference_status=status)
    config.update(checkpoint_metadata=metadata, training_reference=status,
        sampling_ready=metadata is not None,
        sampling_readiness_reason=('controlled_checkpoint_loaded; engineering readiness only; independence=' + config['independence_status']
                                   if metadata is not None else 'no_checkpoint; preflight_only'),
        heldout_evaluation_ready=metadata is not None and config['independence_status'] == 'passed')
    return prepared


def prepare(args):
    """Convenience API, no IO writes; CLI freezes between these two phases."""
    return initialize_checkpoint(args, prepare_inputs(args))


def freeze_plan(args, prepared):
    """No sampling has occurred. admission.json is the immutable pre-load snapshot."""
    _write(args.output_dir/'admission.json', prepared['config'])
    _write(args.output_dir/'plan.json', dict(schema='joint-denovo-plan-v1', attempts=prepared['attempts']))


def _discover_raw(sample_directory, attempt, max_bytes):
    """Keep raw presence/hash even on nonzero exit, timeout or malformed JSON."""
    path = sample_directory/'sample.json'
    if not path.exists() and not path.is_symlink():
        return
    attempt['raw_present'] = True
    attempt['artifact_present'] = True
    artifact = dict(path='sampling/sample.json', sha256=None, hash_status='unavailable')
    attempt['raw_artifact'] = artifact
    try:
        raw = ENTRY._read_bytes(path, max_bytes)
        artifact.update(sha256=hashlib.sha256(raw).hexdigest(), hash_status='verified', bytes=len(raw))
    except (ValueError, OSError) as error:
        artifact.update(error_type=type(error).__name__, reason=str(error))


def _run_subprocess(command, directory, timeout):
    """No shell; subprocess.run terminates and waits for its child on timeout."""
    environment = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    with (directory/'stdout.log').open('xb') as stdout, (directory/'stderr.log').open('xb') as stderr:
        return subprocess.run(command, stdout=stdout, stderr=stderr, timeout=timeout,
                              cwd=ROOT, env=environment, check=False).returncode


def _command(args, target, sample_directory, seed):
    return [sys.executable, '-B', str(ROOT/'scripts/train_joint.py'), 'sample',
        '--target', str(target['path']), '--checkpoint', str(ENTRY._safe_path(args.checkpoint)),
        '--ccd-library', str(ENTRY._safe_path(args.ccd_library)), '--trust-local-inputs', '--trust-local-checkpoint',
        '--min-residues', str(args.min_residues), '--max-residues', str(args.max_residues),
        '--output-dir', str(sample_directory), '--seed', str(seed), '--noise-scale', str(args.noise_scale),
        '--max-step', str(args.max_step), '--max-model-calls', str(args.max_model_calls),
        '--device', 'cpu', '--threads', '1', '--max-target-atoms', str(args.max_target_atoms),
        '--max-record-bytes', str(args.max_record_bytes), '--max-manifest-bytes', str(args.max_manifest_bytes),
        '--max-checkpoint-bytes', str(args.max_checkpoint_bytes)]


def _verify_sample(sample, attempt, context, checkpoint_hash, args, catalog):
    if sample.get('schema') != 'joint-sample-v1' or sample.get('status') not in ('decoded-unvalidated', 'invalid-endpoint'):
        raise ValueError('unsupported sample artifact')
    if (sample.get('checkpoint_sha256') != checkpoint_hash or sample.get('target_sha256') != context['sha256']
            or sample.get('event_seed') != attempt['seed'] or sample.get('prior_seed') != attempt['prior_seed']
            or sample.get('noise_scale') != args.noise_scale):
        raise ValueError('sample inputs/seeds differ from fixed plan')
    raw = sample['raw']
    if (raw['seed'] != attempt['seed'] or raw['final_time'] != 1 or raw['integrator'] != 'euler'
            or raw['max_step'] != args.max_step or raw['max_model_calls'] != args.max_model_calls
            or type(raw['model_calls']) is not int or not 0 <= raw['model_calls'] <= args.max_model_calls):
        raise ValueError('sample execution/budget evidence differs from fixed plan')
    layout = catalog.layout
    tokens, coordinates = raw.get('tokens'), raw.get('x')
    if type(tokens) is not list:
        raise ValueError('raw tokens must be a JSON array')
    layout.validate_tokens(tuple(tokens), allow_mask=True)
    if (any(token == layout.residue_mask_token for token in tokens[:-1])
            or tokens[-1] == layout.closure_mask_token):
        raise ValueError('completed raw sample cannot retain MASK tokens')
    if type(coordinates) is not list or len(coordinates) != layout.num_atom_slots:
        raise ValueError('raw coordinates must cover all layout slots')
    for point in coordinates:
        if (type(point) is not list or len(point) != 3 or
                any(type(v) not in (int, float) or not math.isfinite(v) for v in point)):
            raise ValueError('raw coordinates must be finite numeric xyz rows')
    from cyclopeptide.data.joint_catalog import InvalidJointEndpoint
    try:
        decoded = catalog.decode_endpoint(tuple(tokens))
    except InvalidJointEndpoint:
        if sample['status'] != 'invalid-endpoint':
            raise ValueError('claimed decoded sample has an invalid endpoint') from None
    else:
        if sample['status'] != 'decoded-unvalidated':
            raise ValueError('claimed invalid endpoint actually decodes')
        expected_graph = json.loads(json.dumps(asdict(decoded.graph)))
        if (sample.get('graph') != expected_graph or sample.get('slot_indices') != list(decoded.slot_indices)
                or sample.get('residue_codes') != list(decoded.residue_codes)
                or sample.get('closure') != list(decoded.closure)
                or sample.get('atom_coordinates') != [coordinates[i] for i in decoded.slot_indices]
                or sample.get('coordinate_unit') != context['target']['coordinate_unit']
                or sample.get('coordinate_frame') != context['target']['coordinate_frame']):
            raise ValueError('claimed decoded payload differs from raw/catalog/target binding')


def execute(args, prepared, *, launcher=None, plan_persisted=False):
    """Run exactly the fixed plan; any operational error aborts remaining rows."""
    from cyclopeptide.evaluation.joint_denovo import recipe_identity
    launcher = _run_subprocess if launcher is None else launcher
    attempts = prepared['attempts']
    out = args.output_dir
    if not plan_persisted:
        freeze_plan(args, prepared)
    _write(out/'config.json', prepared['config'])
    if args.mode == 'preflight':
        summary = summarize_attempts(attempts, run_status='preflight_only', reference_status=prepared['reference_status'],
                                     independence_status=prepared['config']['independence_status'])
        _write(out/'attempts.json', dict(schema='joint-denovo-attempt-ledger-v1', attempts=attempts))
        _write(out/'summary.json', summary)
        return summary
    run_status = 'completed'
    for attempt in attempts:
        directory = out/'attempts'/attempt['attempt_id']
        directory.mkdir(parents=True, exist_ok=False)
        target = prepared['targets'][attempt['target_id']]
        attempt['started'] = True
        attempt['status'] = 'started'
        attempt['started_at_unix'] = time.time()
        _write(directory/'started.json', dict(schema='joint-denovo-attempt-v1', **attempt))
        stage = 'input-recheck'
        try:
            if hashlib.sha256(ENTRY._read_bytes(target['path'], args.max_record_bytes)).hexdigest() != target['sha256']:
                raise ValueError('target bytes changed after preflight')
            if hashlib.sha256(ENTRY._read_bytes(args.checkpoint, args.max_checkpoint_bytes)).hexdigest() != prepared['config']['checkpoint_sha256']:
                raise ValueError('checkpoint bytes changed after preflight')
            if ENTRY._load_catalog(args) != prepared['catalog']:
                raise ValueError('catalog changed after preflight')
            stage = 'sampling'
            sample_dir = directory/'sampling'
            try:
                code = launcher(_command(args, target, sample_dir, attempt['seed']), directory, args.attempt_timeout)
            finally:
                _discover_raw(sample_dir, attempt, args.max_sample_bytes)
            if code != 0:
                failure_path = sample_dir/'failure.json'
                if failure_path.exists():
                    failure, failure_hash = _json(failure_path, args.max_record_bytes)
                    attempt['subprocess_failure'] = dict(path='sampling/failure.json', sha256=failure_hash, report=failure)
                    calls = failure.get('model_calls')
                    if type(calls) is int and 0 <= calls <= args.max_model_calls:
                        attempt['model_calls'] = calls
                raise RuntimeError(f'sample subprocess failed with exit code {code}')
            stage = 'sample-contract'
            # This raw artifact ALREADY exists before any diagnostic starts.
            sample, sample_hash = _json(sample_dir/'sample.json', args.max_sample_bytes)
            if sample_hash != attempt['raw_artifact']['sha256']:
                raise ValueError('raw sample bytes changed between reads')
            _verify_sample(sample, attempt, target, prepared['config']['checkpoint_sha256'], args, prepared['catalog'])
            attempt['sample_contract_verified'] = True
            attempt['sampling_completed'] = True
            attempt['model_calls'] = sample['raw']['model_calls']
            if sample['status'] == 'invalid-endpoint':
                attempt['status'] = 'invalid_endpoint'
                attempt['qualification_pass'] = False
                attempt['failure'] = dict(stage='decode', code='invalid_endpoint', error_type='InvalidJointEndpoint',
                                          message=sample.get('decode_error', 'endpoint rejected'))
                attempt['axes'] = {name: dict(status='not_evaluated', reason='endpoint_decode_failed') for name in attempt['axes']}
            else:
                attempt['decoded'] = True
                stage = 'diagnostics'
                diagnostic = diagnose_joint_endpoint(sample, prepared['catalog'], target['context'], prepared['policy'])
                _write(directory/'diagnostics.json', diagnostic)
                attempt['diagnosed'] = True
                attempt['axes'] = diagnostic['axes']
                attempt['qualification_pass'] = diagnostic['qualification_pass']
                attempt['recipe'] = recipe_identity(sample['residue_codes'], sample['closure'],
                    catalog_sha256=prepared['catalog'].layout.catalog_sha256)
                if prepared['reference_keys'] is not None:
                    attempt['novelty'] = dict(status='assessed', is_novel=attempt['recipe']['key'] not in prepared['reference_keys'],
                                              scope='frozen training recipe index')
                else:
                    attempt['novelty'] = dict(prepared['reference_status'])
                attempt['status'] = 'diagnosed'
        except (Exception, KeyboardInterrupt) as error:
            attempt['status'] = 'operational_failure'
            attempt['failure'] = dict(stage=stage, code='timeout' if isinstance(error, subprocess.TimeoutExpired) else 'operational_error',
                error_type=type(error).__name__, message=str(error))
            # raw references survive diagnostic errors; unmeasured axes stay unknown.
            attempt['axes'] = {name: dict(status='unknown', reason='operational_failure_before_axis_result') for name in attempt['axes']}
            run_status = 'aborted'
        attempt['finished_at_unix'] = time.time()
        _write(directory/'result.json', dict(schema='joint-denovo-attempt-v1', **attempt))
        if run_status == 'aborted':
            break
    _write(out/'attempts.json', dict(schema='joint-denovo-attempt-ledger-v1', attempts=attempts))
    summary = summarize_attempts(attempts, run_status=run_status, reference_status=prepared['reference_status'],
                                     independence_status=prepared['config']['independence_status'])
    _write(out/'summary.json', summary)
    return summary


def main(argv=None):
    args = parser().parse_args(argv)
    validate_options(args)
    # Invalid pre-admission input is not a planned/executed attempt.
    prepared = prepare_inputs(args)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    freeze_plan(args, prepared)
    try:
        initialize_checkpoint(args, prepared)
    except (Exception, KeyboardInterrupt) as error:
        failure = dict(schema=SCHEMA, status='preflight_failed', stage='checkpoint_reference_readiness',
                       error_type=type(error).__name__, error=str(error), started=0,
                       planned=len(prepared['attempts']), sampling_executed=False)
        _write(args.output_dir/'preflight_failure.json', failure)
        _write(args.output_dir/'config.json', prepared['config'])
        _write(args.output_dir/'attempts.json', dict(schema='joint-denovo-attempt-ledger-v1', attempts=prepared['attempts']))
        summary = summarize_attempts(prepared['attempts'], run_status='preflight_failed',
                                     reference_status=prepared['reference_status'],
                                     independence_status=prepared['config']['independence_status'])
        _write(args.output_dir/'summary.json', summary)
        print(json.dumps(failure, allow_nan=False), file=sys.stderr)
        return 2
    summary = execute(args, prepared, plan_persisted=True)
    print(json.dumps(dict(schema=SCHEMA, status=summary['status'], counts=summary['counts'],
                          output_dir=str(args.output_dir)), allow_nan=False))
    return 0 if summary['status'] != 'aborted' else 2


def entrypoint(argv=None):
    try:
        return main(argv)
    except (ValueError, TypeError, OSError, RuntimeError, KeyError, ImportError, OverflowError) as error:
        print(json.dumps(dict(status='admission_failed', error_type=type(error).__name__, error=str(error))), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(entrypoint())
