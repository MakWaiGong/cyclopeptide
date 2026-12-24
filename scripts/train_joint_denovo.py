#!/usr/bin/env python3
"""Receipt-gated, whole-receptor wrapper around the existing joint trainer.

Default is zero-update preflight. This wrapper does not independently certify
source provenance or sequence homology; it binds the data preparation receipt,
checks whole-receptor records, and refuses optimization while readiness is false.
It never prepares data, fetches test records, or changes the source manifest.
"""
from __future__ import annotations
from copy import copy
import hashlib
import json
from pathlib import Path
import sys

import train_joint as base

RECEIPT_SCHEMA = 'joint-denovo-build-receipt-v1'
POLICY = 'all-receptor-heavy-atoms'
RECEIPT_FIELDS = {'schema', 'mode', 'source_manifest_sha256', 'ccd_manifest_sha256',
                  'min_residues', 'max_residues', 'interface_policy', 'training_ready',
                  'readiness_reasons', 'homology_status', 'artifacts', 'counts',
                  'training_started', 'optimizer_steps'}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _hash(value, name):
    import re
    if type(value) is not str or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise ValueError(name + ' must be a lowercase SHA-256')


def _artifact(root, item, name, limit, *, decode=True):
    if type(item) is not dict or set(item) != {'path', 'sha256'}:
        raise ValueError(name + ' must be a bound path/hash artifact')
    relative = base._relative_path(item['path'])
    path = base._safe_path(root / relative)
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(name + ' escapes receipt directory') from exc
    _hash(item['sha256'], name + '.sha256')
    raw = base._read_bytes(path, limit)
    if _sha(raw) != item['sha256']:
        raise ValueError(name + ' SHA-256 mismatch')
    return path, base._decode_json(raw) if decode else raw


def _cross_check_audit(receipt, audit, target_manifest, report):
    """Reject contradictory prepared evidence, not just byte mismatches."""
    required = {'schema', 'mode', 'source_manifest_sha256', 'ccd_manifest_sha256',
                'interface_policy', 'candidates', 'candidate_split_counts', 'records',
                'accepted_length_distribution', 'declared_length_bounds', 'budget',
                'split_conflicts', 'heldout_registry', 'homology_evidence',
                'independent_homology_verification', 'training_ready',
                'readiness_reasons', 'training_started', 'optimizer_steps', 'scope'}
    if type(audit) is not dict or set(audit) != required or audit['schema'] != 'joint-denovo-data-audit-v1':
        raise ValueError('unexpected data audit schema/fields')
    for field in ('mode', 'source_manifest_sha256', 'ccd_manifest_sha256',
                  'interface_policy', 'training_ready', 'readiness_reasons'):
        if audit[field] != receipt[field] or type(audit[field]) is not type(receipt[field]):
            raise ValueError('audit and build receipt differ: ' + field)
    if (audit['training_started'] is not False or type(audit['optimizer_steps']) is not int
            or audit['optimizer_steps'] != 0 or audit['independent_homology_verification'] is not False):
        raise ValueError('data audit contains unsupported training/verification claims')
    bounds = audit['declared_length_bounds']
    if (type(bounds) is not dict or set(bounds) != {'min_residues','max_residues'}
            or any(type(bounds[n]) is not int or bounds[n] != receipt[n] for n in bounds)):
        raise ValueError('audit and build length bounds differ')
    if type(audit['records']) is not list or not audit['records']:
        raise ValueError('data audit must contain candidate records')
    if (type(audit['candidates']) is not int or audit['candidates'] != len(audit['records'])
            or audit['candidates'] != receipt['counts']['candidates']):
        raise ValueError('candidate audit denominator differs')
    by_id = {}
    splits = {'train':0, 'val':0, 'test':0}
    endpoint_passed = 0
    expected_targets = {}
    expected_training = {}
    for row in audit['records']:
        fields = {'source_id','parent_id','split','source','status','endpoint_status',
                  'reasons','target_status','receptor_sequences','source_bytes','homology_group'}
        if type(row) is not dict or not fields <= set(row):
            raise ValueError('data audit row is missing required fields')
        sid = row['source_id']
        if (type(sid) is not str or not sid or sid in by_id or type(row['parent_id']) is not str
                or not row['parent_id'] or row['split'] not in splits):
            raise ValueError('duplicate/invalid audit identity or split')
        if any(row[f] not in ('passed','rejected') for f in ('status','endpoint_status','target_status')):
            raise ValueError('unknown audit result status')
        if row['status'] == 'passed' and (row['endpoint_status'] != 'passed' or row['target_status'] != 'passed'):
            raise ValueError('passed audit row has a rejected component')
        if (type(row['source']) is not dict
                or set(row['source']) != {'path','sha256','format','dataset','license','origin'}
                or any(type(row['source'][k]) is not str or not row['source'][k].strip() for k in row['source'])
                or row['source']['format'] not in ('pdb','mmcif')
                or type(row['source_bytes']) is not int or row['source_bytes'] <= 0):
            raise ValueError('invalid source audit binding')
        _hash(row['source'].get('sha256'), 'audit source hash')
        if (row['homology_group'] is not None
                and (type(row['homology_group']) is not str or not row['homology_group'].strip())):
            raise ValueError('invalid audit homology group')
        if (type(row['reasons']) is not list or any(type(v) is not str or not v.strip() for v in row['reasons'])
                or type(row['receptor_sequences']) is not list):
            raise ValueError('invalid audit reasons or receptor sequences')
        for sequence in row['receptor_sequences']:
            if (type(sequence) is not dict
                    or set(sequence) != {'chain','residue_codes','exact_sequence_sha256','standard_residues_only','residue_identities',
                                         'observed_residue_codes','observed_sequence_sha256','sequence_scope'}
                    or type(sequence['chain']) is not str or not sequence['chain'].strip()
                    or type(sequence['residue_codes']) is not list or not sequence['residue_codes']
                    or any(type(v) is not str or not v.strip() for v in sequence['residue_codes'])
                    or type(sequence['standard_residues_only']) is not bool
                    or type(sequence['residue_identities']) is not list
                    or type(sequence['observed_residue_codes']) is not list or not sequence['observed_residue_codes']
                    or any(type(v) is not str or not v.strip() for v in sequence['observed_residue_codes'])
                    or type(sequence['sequence_scope']) is not str or not sequence['sequence_scope'].strip()):
                raise ValueError('invalid receptor sequence declaration')
            _hash(sequence.get('exact_sequence_sha256'), 'receptor exact sequence hash')
            if _sha('-'.join(sequence['residue_codes']).encode()) != sequence['exact_sequence_sha256']:
                raise ValueError('audited sequence digest differs from declared residues')
            _hash(sequence['observed_sequence_sha256'], 'receptor observed sequence hash')
            if _sha('-'.join(sequence['observed_residue_codes']).encode()) != sequence['observed_sequence_sha256']:
                raise ValueError('audited sequence digest differs from observed residues')
        if row['target_status'] == 'passed' and not row['receptor_sequences']:
            raise ValueError('passed target lacks receptor sequence audit')
        by_id[sid] = row
        splits[row['split']] += 1
        endpoint_passed += int(row['endpoint_status'] == 'passed')
        if row['split'] == 'test' and row['target_status'] == 'passed':
            expected_targets[sid] = row['parent_id']
        if row['split'] in ('train','val') and row['status'] == 'passed':
            expected_training[sid] = (row['parent_id'],row['split'])
    counts = receipt['counts']
    if (type(audit['candidate_split_counts']) is not dict
            or audit['candidate_split_counts'] != splits
            or any(type(v) is not int for v in audit['candidate_split_counts'].values())
            or counts['endpoint_passed'] != endpoint_passed
            or counts['endpoint_rejected'] != len(by_id)-endpoint_passed
            or counts['test'] != splits['test'] or counts['targets'] != len(expected_targets)):
        raise ValueError('receipt counts differ from audited candidates')
    if type(audit['split_conflicts']) is not list:
        raise ValueError('split_conflicts must be a list')
    if audit['split_conflicts']:
        raise ValueError('prepared data still contain cross-split conflicts')
    _cross_check_separation(receipt, audit)
    actual_training = {row['source_id']:(row['parent_id'],row['split']) for row in report['records']}
    if actual_training != expected_training:
        raise ValueError('training manifest membership differs from source audit')
    if (type(target_manifest) is not dict or set(target_manifest) != {'schema','interface_policy','targets'}
            or target_manifest['schema'] != 'joint-denovo-target-manifest-v1'
            or target_manifest['interface_policy'] != POLICY or type(target_manifest['targets']) is not list):
        raise ValueError('unexpected target inventory schema')
    actual_targets = {}
    for row in target_manifest['targets']:
        if type(row) is not dict or set(row) != {'target_id','parent_id','split','target','diagnostics'}:
            raise ValueError('unexpected target inventory row')
        sid = row['target_id']
        if type(sid) is not str or sid in actual_targets or row['split'] != 'test':
            raise ValueError('invalid/duplicate heldout target identity')
        actual_targets[sid] = row['parent_id']
        for field in ('target','diagnostics'):
            item = row[field]
            if type(item) is not dict or set(item) != {'path','sha256'}:
                raise ValueError('invalid heldout inventory path/hash')
            base._relative_path(item['path'])
            _hash(item['sha256'], 'heldout inventory hash')
    if actual_targets != expected_targets:
        raise ValueError('test target inventory differs from source audit')
    return by_id


def _cross_check_separation(receipt, audit):
    # Use the data builder's rules on all audited candidates, including rejected
    # and held-out rows. No held-out target/native body is opened here.
    from cyclopeptide.data.joint_dataset import split_conflicts, _heldout
    rows = audit['records']
    sequences = {r['source_id']:r['receptor_sequences'] for r in rows}
    if split_conflicts(rows, sequences):
        raise ValueError('audited candidates contain undeclared cross-split overlap')
    registry = audit['heldout_registry']
    if type(registry) is not dict or set(registry) != {'source_datasets','parent_ids','source_ids'}:
        raise ValueError('invalid audit heldout registry')
    for values in registry.values():
        if (type(values) is not list or any(type(v) is not str or not v.strip() for v in values)
                or len(set(values)) != len(values)):
            raise ValueError('heldout registry requires unique nonblank strings')
    if any(r['split'] != 'test' and _heldout(r, registry) for r in rows):
        raise ValueError('audited training candidate violates heldout registry')
    evidence = audit['homology_evidence']
    if (type(evidence) is not dict or set(evidence) != {'status','method','provenance','summary'}
            or evidence['status'] not in ('provided','not-performed')
            or any(type(evidence[k]) is not str or not evidence[k].strip() for k in ('method','provenance'))
            or type(evidence['summary']) is not dict):
        raise ValueError('invalid audited homology evidence declaration')
    provided = evidence['status'] == 'provided'
    expected = 'declared-groups-not-independently-verified' if provided else 'not-performed'
    if receipt['homology_status'] != expected:
        raise ValueError('receipt homology status contradicts data audit')
    if provided:
        summary = evidence['summary']
        if (set(summary) != {'evidence_path','evidence_sha256'}
                or type(summary['evidence_path']) is not str or not summary['evidence_path'].strip()):
            raise ValueError('provided homology declaration lacks artifact binding')
        _hash(summary['evidence_sha256'], 'homology evidence hash')
        if any(r['homology_group'] is None for r in rows):
            raise ValueError('provided homology evidence lacks candidate group coverage')
    if receipt['training_ready']:
        if any(r['split'] in ('train','val') and r['status'] != 'passed' for r in rows):
            raise ValueError('ready receipt contains rejected training candidates')
        if any(r['target_status'] != 'passed' for r in rows):
            raise ValueError('ready receipt contains incomplete target sequence audit')
        if not receipt['counts']['train'] or not receipt['counts']['val']:
            raise ValueError('ready receipt requires nonempty train and val')


def _check_artifact_roles(root, audit, target_manifest, report, *, training_root=None, target_root=None):
    """Reject declared test/train path or inode aliases without opening bodies."""
    training_root = root if training_root is None else training_root
    target_root = root if target_root is None else target_root
    def path_for(item, directory=root):
        if type(item) is not dict or set(item) != {'path','sha256'}:
            raise ValueError('artifact role requires an exact path/hash reference')
        _hash(item['sha256'], 'artifact role hash')
        return base._safe_path(directory / base._relative_path(item['path']), require_exists=False)

    def identity(path):
        try:
            info = path.stat()
        except FileNotFoundError:
            return None
        return info.st_dev, info.st_ino

    forbidden = set()
    for row in target_manifest['targets']:
        forbidden.update(path_for(row[k], target_root) for k in ('target','diagnostics'))
    for row in audit['records']:
        if row['split'] == 'test':
            for key in ('source_observation_ref','target_observation_ref'):
                if key in row:
                    forbidden.add(path_for(row[key]))
    forbidden_identities = {value for p in forbidden if (value := identity(p)) is not None}
    train_refs = [(dict(path=r['path'],sha256=r['sha256']),training_root) for r in report['records']]
    train_refs += [(r['source_observation_ref'],root) for r in audit['records']
                   if r['split'] in ('train','val') and r['status']=='passed' and 'source_observation_ref' in r]
    for ref,directory in train_refs:
        path = path_for(ref,directory)
        if path in forbidden or identity(path) in forbidden_identities:
            raise ValueError('training record/mapping aliases a declared heldout artifact')


def admission(args):
    # Validate cheap numeric/mode/path limits before opening the receipt or
    # allocating a catalog. The base validator does not read manifest bodies.
    options = copy(args)
    if options.manifest is None:
        options.manifest = options.data_receipt
    base.validate_options(options)
    if not args.trust_local_inputs:
        raise ValueError('--trust-local-inputs is required before receipt access')
    path = base._safe_path(args.data_receipt)
    raw = base._read_bytes(path, args.max_manifest_bytes)
    receipt = base._decode_json(raw)
    if type(receipt) is not dict or set(receipt) != RECEIPT_FIELDS:
        raise ValueError('unexpected data preparation receipt fields')
    if receipt['schema'] != RECEIPT_SCHEMA or receipt['mode'] != 'build':
        raise ValueError('a build receipt is required, not an audit report')
    if receipt['interface_policy'] != POLICY:
        raise ValueError('data receipt must declare whole-receptor heavy-atom input')
    if receipt['training_started'] is not False or type(receipt['optimizer_steps']) is not int or receipt['optimizer_steps'] != 0:
        raise ValueError('data preparation receipt must not claim training')
    if type(receipt['training_ready']) is not bool:
        raise ValueError('training_ready must be an exact bool')
    reasons = receipt['readiness_reasons']
    if type(reasons) is not list or any(type(v) is not str or not v.strip() for v in reasons):
        raise ValueError('readiness_reasons must contain nonblank strings')
    if receipt['training_ready'] and reasons:
        raise ValueError('ready receipt cannot have blocking reasons')
    if receipt['homology_status'] not in ('not-performed', 'declared-groups-not-independently-verified'):
        raise ValueError('unknown homology evidence status')
    if receipt['training_ready'] and receipt['homology_status'] == 'not-performed':
        raise ValueError('ready receipt cannot omit homology declarations')
    for field in ('source_manifest_sha256', 'ccd_manifest_sha256'):
        _hash(receipt[field], field)
    for field in ('min_residues', 'max_residues'):
        if type(receipt[field]) is not int or receipt[field] < 1 or receipt[field] != getattr(args, field):
            raise ValueError('model length bounds must exactly match build receipt')
    if receipt['min_residues'] > receipt['max_residues']:
        raise ValueError('invalid receipt length bounds')
    artifacts = receipt['artifacts']
    if type(artifacts) is not dict or set(artifacts) != {'training_manifest', 'target_manifest', 'audit'}:
        raise ValueError('unexpected data receipt artifacts')
    if artifacts['training_manifest'] is None:
        raise ValueError('no prepared training manifest; real train/val data are not ready')
    manifest_path, manifest_value = _artifact(path.parent, artifacts['training_manifest'], 'training_manifest', args.max_manifest_bytes)
    _, audit = _artifact(path.parent, artifacts['audit'], 'audit', args.max_manifest_bytes)
    # Bind test inventory bytes only. No target/native body is fetched here.
    target_manifest_path, target_manifest = _artifact(path.parent, artifacts['target_manifest'], 'target_manifest', args.max_manifest_bytes)
    if args.manifest is not None and base._safe_path(args.manifest) != manifest_path:
        raise ValueError('--manifest cannot override the receipt-bound training manifest')
    if type(manifest_value) is not dict or type(manifest_value.get('records')) is not list:
        raise ValueError('invalid prepared training manifest')
    if any(row.get('split') not in ('train', 'val') for row in manifest_value['records'] if type(row) is dict):
        raise ValueError('prepared training manifest must contain train/val only')
    entries, report = base.load_manifest(manifest_path, max_bytes=args.max_manifest_bytes,
                                         max_records=args.max_staging_records)
    counts = receipt['counts']
    if (type(counts) is not dict or set(counts) != {'candidates', 'endpoint_passed', 'endpoint_rejected', 'train', 'val', 'test', 'targets'}
            or any(type(v) is not int or v < 0 for v in counts.values())):
        raise ValueError('receipt counts must be nonnegative exact integers')
    if (counts['candidates'] != counts['endpoint_passed'] + counts['endpoint_rejected']
            or counts['train'] + counts['val'] > counts['endpoint_passed']
            or not counts['targets'] <= counts['test'] <= counts['candidates']):
        raise ValueError('receipt candidate/endpoint/split counts are internally inconsistent')
    for split in ('train', 'val'):
        if counts.get(split) != report['counts'][split]:
            raise ValueError('receipt and training manifest counts differ')
    audited_sources = _cross_check_audit(receipt, audit, target_manifest, report)
    _check_artifact_roles(path.parent, audit, target_manifest, report,
                          training_root=manifest_path.parent, target_root=target_manifest_path.parent)
    staged_bytes = 0
    target_sizes = []
    for row in report['records']:
        record_path, value = _artifact(manifest_path.parent, {'path': row['path'], 'sha256': row['sha256']},
                              'training_record', args.max_record_bytes)
        staged_bytes += record_path.stat().st_size
        if staged_bytes > args.max_staging_bytes:
            raise ValueError('prepared JSON records exceed configured staging byte budget')
        if type(value) is not dict:
            raise ValueError('training record must be a JSON object')
        provenance = value.get('provenance')
        if type(provenance) is not dict or type(provenance.get('source_observation')) is not dict:
            raise ValueError('prepared training record requires source observation provenance')
        observed = provenance['source_observation']
        source = audited_sources[row['source_id']]['source']
        if observed.get('source') != source or observed.get('source_format') != source.get('format'):
            raise ValueError('training record source differs from audited source')
        source_hash_field = 'pdb_sha256' if source.get('format') == 'pdb' else 'source_sha256'
        if source.get('format') not in ('pdb','mmcif') or provenance.get(source_hash_field) != source['sha256']:
            raise ValueError('training record top-level source digest differs')
        observation_ref = provenance.get('source_observation_ref')
        if observation_ref is None or observation_ref != audited_sources[row['source_id']].get('source_observation_ref'):
            raise ValueError('training record source observation sidecar differs from audit')
        _, observation_raw = _artifact(path.parent, observation_ref, 'training_source_observation',
                                       args.max_record_bytes, decode=False)
        staged_bytes += len(observation_raw)
        if staged_bytes > args.max_staging_bytes:
            raise ValueError('prepared records and source mappings exceed staging byte budget')
        mask = value.get('interface_mask')
        coords = value.get('target_coordinates')
        if (type(mask) is not list or not mask or any(v is not True for v in mask)
                or type(coords) is not list or len(mask) != len(coords)):
            raise ValueError('every receptor heavy-atom row must be selected, without native pocket cropping')
        target_sizes.append(len(coords))
        if len(coords) > args.max_target_atoms:
            raise ValueError('whole receptor exceeds target atom budget; no cropping allowed')
    # Require the same actual CCD manifest used for data preparation. Catalog
    # compilation and each residue CIF are independently checked by base trainer.
    ccd_manifest = base._safe_path(args.ccd_library / 'verification-manifest.json')
    if _sha(base._read_bytes(ccd_manifest, args.max_manifest_bytes)) != receipt['ccd_manifest_sha256']:
        raise ValueError('CCD manifest differs from prepared data receipt')
    if type(args.max_slot_target_pairs) is not int or args.max_slot_target_pairs <= 0:
        raise ValueError('--max-slot-target-pairs must be a positive explicit resource budget')
    catalog = base._load_catalog(args)
    largest_pair_count = catalog.layout.num_atom_slots * max(target_sizes)
    if largest_pair_count > args.max_slot_target_pairs:
        raise ValueError('whole-receptor slot/target pairs exceed resource budget; no receptor cropping allowed')
    train_requested = args.mode == 'train' or args.train
    if train_requested and not receipt['training_ready']:
        raise ValueError('optimization blocked by data readiness: ' + '; '.join(reasons))
    return manifest_path, dict(schema='joint-denovo-training-admission-v1',
        receipt_sha256=_sha(raw), source_manifest_sha256=receipt['source_manifest_sha256'],
        training_manifest_sha256=artifacts['training_manifest']['sha256'],
        interface_policy=POLICY, training_ready=receipt['training_ready'],
        readiness_reasons=reasons, homology_status=receipt['homology_status'],
        declared_evidence_not_independent_homology_certification=True,
        max_slot_target_pairs=args.max_slot_target_pairs,
        largest_graph_slot_target_pairs=largest_pair_count,
        pair_count_is_not_a_peak_memory_guarantee=True,
        authorized_splits=['train', 'val'], test_records_opened=0,
        training_requested=train_requested)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = base.parser()
    parser.allow_abbrev = False
    parser.description = __doc__
    parser.add_argument('--data-receipt', type=Path, required=True)
    parser.add_argument('--max-slot-target-pairs', type=int, required=True,
                        help='Explicit per-graph compute guard; not a peak-memory guarantee. No target cropping.')
    args = parser.parse_args(argv)
    if args.mode == 'sample':
        raise ValueError('use evaluate_joint.py for independent de novo sampling')
    manifest, report = admission(args)
    args.output_dir = base._safe_path(args.output_dir, require_exists=False)
    if args.output_dir.exists():
        raise ValueError('output directory must not already exist')
    args.manifest = manifest
    base.validate_options(args)
    forwarded = []
    index = 0
    while index < len(argv):
        value = argv[index]
        if value in ('--data-receipt', '--manifest', '--max-slot-target-pairs'):
            index += 2
            continue
        if (value.startswith('--data-receipt=') or value.startswith('--manifest=')
                or value.startswith('--max-slot-target-pairs=')):
            index += 1
            continue
        forwarded.append(value)
        index += 1
    insertion = forwarded.index('--') if '--' in forwarded else len(forwarded)
    forwarded[insertion:insertion] = ['--manifest', str(manifest)]
    result = base.entrypoint(forwarded)
    # Base owns atomic directory creation. A nonzero return (including a race
    # with another output creator) never authorizes this wrapper to write there.
    if result == 0:
        sidecar = args.output_dir / 'denovo-admission.json'
        if args.output_dir.is_dir():
            base._write_json(sidecar, report)
    return result


def entrypoint(argv=None):
    try:
        return main(argv)
    except (ValueError, TypeError, OSError, KeyError, RuntimeError, ImportError, OverflowError) as error:
        print(json.dumps(dict(status='failed', error_type=type(error).__name__, error=str(error)), allow_nan=False), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    raise SystemExit(entrypoint())
