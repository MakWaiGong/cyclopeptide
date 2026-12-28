"""Pure de novo plan, row-binding, recipe identity and denominator contracts.

No file, checkpoint or structure loader is implemented here. The independent
CLI delegates those operations to the existing train_joint entry. Novelty is
relative to a supplied frozen train index, never a claim about all known peptides.
"""
from collections import Counter
import hashlib
import json
from pathlib import PurePosixPath
import re

from ..scoring.joint_endpoint import AXES, exact, finite, text


MANIFEST_SCHEMA = 'joint-denovo-target-manifest-v1'
CONTEXT_SCHEMA = 'joint-denovo-target-context-v1'
IDENTITY_SCHEMA = 'joint-recipe-identity-v1'
REFERENCE_SCHEMA = 'joint-denovo-training-reference-v1'
INTERFACE_POLICY = 'all-receptor-heavy-atoms'


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode('utf8')).hexdigest()


def sha(value, name):
    if type(value) is not str or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise ValueError(f'{name}: lowercase SHA256 required')


def relative_json_path(value):
    if (type(value) is not str or not value or '\\' in value or ':' in value or '\x00' in value
            or any(part in ('', '.', '..') for part in value.split('/'))
            or PurePosixPath(value).is_absolute() or PurePosixPath(value).suffix != '.json'):
        raise ValueError('path must be relative POSIX .json without traversal')
    return value


def validate_manifest(value, *, max_targets=10000):
    exact(value, ('schema', 'interface_policy', 'targets'), 'target manifest')
    if value['schema'] != MANIFEST_SCHEMA or value['interface_policy'] != INTERFACE_POLICY:
        raise ValueError('unsupported target manifest schema/interface policy')
    rows = value['targets']
    if type(rows) is not list or not 1 <= len(rows) <= max_targets:
        raise ValueError('target count outside configured limit')
    ids, paths = set(), set()
    for row in rows:
        exact(row, ('target_id', 'parent_id', 'split', 'target', 'diagnostics'), 'target row')
        for key in ('target_id', 'parent_id'):
            text(row[key], key)
        if row['split'] != 'test':
            raise ValueError('target manifest must contain test-only rows')
        if row['target_id'] in ids:
            raise ValueError('duplicate target_id')
        ids.add(row['target_id'])
        for key in ('target', 'diagnostics'):
            reference = row[key]
            exact(reference, ('path', 'sha256'), key)
            path = relative_json_path(reference['path'])
            if path in paths:
                raise ValueError('target/context paths must be unique')
            paths.add(path)
            sha(reference['sha256'], key + ' hash')
    return value


def _scope(value):
    if type(value) is not dict:
        raise ValueError('scope must be an explicit JSON object declaration')
    remaining = 4096

    def walk(item, depth):
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > 8:
            raise ValueError('scope exceeds bounded JSON depth/node limit')
        if type(item) is dict:
            if any(type(k) is not str for k in item):
                raise ValueError('scope requires string keys')
            for child in item.values():
                walk(child, depth+1)
        elif type(item) is list:
            for child in item:
                walk(child, depth+1)
        elif type(item) is float:
            finite(item, 'scope number')
        elif type(item) not in (str, int, bool, type(None)):
            raise ValueError('scope requires plain JSON')
    walk(value, 0)
    if len(json.dumps(value, allow_nan=False).encode()) > 65536:
        raise ValueError('scope exceeds byte limit')


def validate_target_context(value, target, target_sha256):
    """Bind every model row to every diagnostic receptor atom; never infer mapping."""
    exact(value, ('schema', 'target_sha256', 'coordinate_unit', 'coordinate_frame',
                  'atoms', 'model_to_full_rows', 'scope'), 'target context')
    if value['schema'] != CONTEXT_SCHEMA:
        raise ValueError('unsupported target context schema')
    sha(value['target_sha256'], 'context target hash')
    if value['target_sha256'] != target_sha256:
        raise ValueError('context target hash mismatch')
    if (value['coordinate_unit'] != 'angstrom' or value['coordinate_unit'] != target['coordinate_unit']
            or value['coordinate_frame'] != target['coordinate_frame']):
        raise ValueError('context target unit/frame mismatch')
    if not all(x is True for x in target['interface_mask']):
        raise ValueError('all-receptor-heavy-atoms requires interface_mask all true')
    atoms, mapping = value['atoms'], value['model_to_full_rows']
    size = len(target['target_coordinates'])
    if type(atoms) is not list or len(atoms) != size or not atoms:
        raise ValueError('context atoms must cover exactly every target row')
    if (type(mapping) is not list or len(mapping) != size
            or any(type(i) is not int for i in mapping) or set(mapping) != set(range(size))):
        raise ValueError('model_to_full_rows must be a complete integer bijection')
    ids = set()
    for atom in atoms:
        exact(atom, ('row_id', 'element', 'coordinates'), 'context atom')
        text(atom['row_id'], 'row_id')
        text(atom['element'], 'element')
        if atom['row_id'] in ids:
            raise ValueError('duplicate context atom row_id')
        ids.add(atom['row_id'])
        if atom['element'].upper() in ('H', 'D', 'T'):
            raise ValueError('target context must contain heavy atoms only')
        point = atom['coordinates']
        if type(point) is not list or len(point) != 3:
            raise ValueError('context coordinates require xyz rows')
        for coordinate in point:
            finite(coordinate, 'context coordinate')
    elements = {index: label for label, index in target['target_encoding']['target_elements'].items()}
    for model_row, full_row in enumerate(mapping):
        atom = atoms[full_row]
        if (atom['coordinates'] != target['target_coordinates'][model_row]
                or atom['element'] != elements[target['target_elements'][model_row]]):
            raise ValueError('context row coordinate/element binding mismatch')
    _scope(value['scope'])
    return value


def recipe_identity(residue_codes, closure, *, catalog_sha256):
    """V1 recipe identity: directed HT rotations; anchored SS chain + bridge.

    Not general molecular canonicalization. No reversal, tautomer equivalence,
    stereochemistry erasure or conformational equivalence is inferred.
    """
    from ..data.joint_catalog import STANDARD_RESIDUE_CODES
    sha(catalog_sha256, 'catalog hash')
    if (type(residue_codes) not in (list, tuple) or not residue_codes
            or any(type(code) is not str or code not in STANDARD_RESIDUE_CODES for code in residue_codes)):
        raise ValueError('explicit V1 standard residue codes required')
    codes = tuple(residue_codes)
    if type(closure) not in (list, tuple) or len(closure) != 3:
        raise ValueError('closure triple required')
    kind, first, second = closure
    if type(first) is not int or type(second) is not int:
        raise ValueError('closure positions must be integers')
    if kind == 'HT' and (first, second) == (-1, -1):
        canonical, rotation = min((codes[i:]+codes[:i], i) for i in range(len(codes)))
    elif (kind == 'SS' and 0 <= first < second < len(codes)
          and codes[first] == codes[second] == 'CYS'):
        canonical, rotation = codes, 0
    else:
        raise ValueError('invalid HT/SS recipe closure')
    payload = dict(schema=IDENTITY_SCHEMA, catalog_sha256=catalog_sha256,
                   residue_codes=list(canonical), closure=list(closure))
    return dict(key=IDENTITY_SCHEMA + ':sha256:' + digest_json(payload),
                canonical=payload, rotation=rotation)


def validate_seeds(seeds):
    if (type(seeds) is not list or not seeds or len(seeds) > 10000
            or any(type(seed) is not int or not 0 <= seed < 2**63 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError('seeds must be unique explicit integers in [0,2**63)')
    return seeds


def plan_attempts(targets, seeds, *, max_attempts=100000):
    validate_seeds(seeds)
    if len(targets)*len(seeds) > max_attempts:
        raise ValueError('fixed target x seed plan exceeds attempt cap')
    rows = []
    for target in targets:
        for seed in seeds:
            ordinal = len(rows)
            rows.append(dict(attempt_id=f'a{ordinal:06d}', ordinal=ordinal,
                target_id=target['target_id'], parent_id=target['parent_id'], seed=seed,
                prior_seed=int(hashlib.sha256(f'joint-prior-v1:{seed}'.encode()).hexdigest()[:15], 16),
                status='not_started', started=False, raw_present=False, artifact_present=False,
                sample_contract_verified=False, sampling_completed=False, decoded=False,
                diagnosed=False, model_calls=None, qualification_pass=None,
                axes={name: dict(status='not_evaluated', reason='attempt_not_started') for name in AXES},
                recipe=None, novelty=dict(status='unavailable', reason='reference_not_bound'),
                failure=None))
    return rows


def bound_training_manifest(reference, *, catalog_sha256, checkpoint_sha256, dataset_sha256):
    """Bind complete source metadata independently of recipe-index availability."""
    if reference is None:
        return None, dict(status='unavailable', reason='training_reference_not_supplied')
    exact(reference, ('schema', 'identity_schema', 'catalog_sha256', 'checkpoint_sha256',
                      'training_dataset_sha256', 'manifest_records', 'records'), 'training reference')
    if reference['schema'] != REFERENCE_SCHEMA or reference['identity_schema'] != IDENTITY_SCHEMA:
        raise ValueError('unsupported training reference identity schema')
    for key in ('catalog_sha256', 'checkpoint_sha256', 'training_dataset_sha256'):
        sha(reference[key], key)
    if (dataset_sha256 is None or reference['catalog_sha256'] != catalog_sha256
            or reference['checkpoint_sha256'] != checkpoint_sha256
            or reference['training_dataset_sha256'] != dataset_sha256):
        return None, dict(status='unavailable', reason='training_reference_binding_not_established')
    manifest = reference['manifest_records']
    if type(manifest) is not list or not manifest or len(manifest) > 1000000:
        raise ValueError('complete bounded training manifest metadata required')
    source_rows, parents = {}, {}
    for row in manifest:
        exact(row, ('source_id', 'parent_id', 'split', 'path', 'sha256'), 'training manifest row')
        text(row['source_id'], 'source_id')
        text(row['parent_id'], 'parent_id')
        relative_json_path(row['path'])
        sha(row['sha256'], 'record hash')
        if row['split'] not in ('train', 'val', 'test') or row['source_id'] in source_rows:
            raise ValueError('invalid training manifest split/source')
        if row['parent_id'] in parents and parents[row['parent_id']] != row['split']:
            raise ValueError('training reference parent split overlap')
        parents[row['parent_id']] = row['split']
        source_rows[row['source_id']] = row
    observed = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':'),
                                        allow_nan=False).encode('utf8')).hexdigest()
    if observed != dataset_sha256:
        return None, dict(status='unavailable', reason='training_manifest_digest_mismatch')
    return source_rows, dict(status='metadata_bound', reason='complete_checkpoint_dataset_manifest_digest')


def training_reference_keys(reference, *, catalog_sha256, checkpoint_sha256, dataset_sha256):
    source_rows, status = bound_training_manifest(reference, catalog_sha256=catalog_sha256,
        checkpoint_sha256=checkpoint_sha256, dataset_sha256=dataset_sha256)
    if source_rows is None:
        return None, status
    records = reference['records']
    if type(records) is not list or not records or len(records) > 1000000:
        raise ValueError('explicit nonempty bounded train reference records required')
    keys, sources = set(), set()
    for row in records:
        exact(row, ('source_id', 'parent_id', 'split', 'record_sha256', 'residue_codes', 'closure'),
              'training reference row')
        text(row['source_id'], 'source_id')
        text(row['parent_id'], 'parent_id')
        sha(row['record_sha256'], 'record hash')
        if row['split'] != 'train' or row['source_id'] in sources:
            raise ValueError('training reference must have unique train sources')
        source = source_rows.get(row['source_id'])
        if source is None or source['split'] != 'train' or (source['parent_id'], source['sha256']) != (row['parent_id'], row['record_sha256']):
            return None, dict(status='unavailable', reason='reference_record_manifest_binding_mismatch')
        sources.add(row['source_id'])
        keys.add(recipe_identity(row['residue_codes'], row['closure'],
                                 catalog_sha256=catalog_sha256)['key'])
    if sources != {source for source, row in source_rows.items() if row['split'] == 'train'}:
        return None, dict(status='unavailable', reason='incomplete_training_reference_coverage')
    return keys, dict(status='metadata_bound', scope='train bytes/recipe extraction still require verification',
                      records=len(records), unique_recipes=len(keys), binding='complete_manifest_metadata_hash_and_train_record_digests; recipe extraction is caller-declared')


def summarize_attempts(attempts, *, run_status, reference_status, independence_status='not_audited'):
    """All fixed-plan entries remain visible, including unstarted and failed rows."""
    started = [a for a in attempts if a['started']]
    decoded = [a for a in attempts if a['decoded']]
    qualified = [a for a in attempts if a['qualification_pass'] is True]
    unique = {a['recipe']['key'] for a in decoded if a['recipe'] is not None}
    valid_unique = {a['recipe']['key'] for a in qualified if a['recipe'] is not None}
    assessed = {a['recipe']['key'] for a in decoded if a['recipe'] is not None
                and a['novelty']['status'] == 'assessed'}
    novel = {a['recipe']['key'] for a in decoded if a['recipe'] is not None
             and a['novelty'].get('is_novel') is True}
    joint = sum(a['qualification_pass'] is True and a['novelty'].get('is_novel') is True for a in attempts)
    ratio = lambda numerator, denominator: dict(numerator=numerator, denominator=denominator,
                                                value=numerator/denominator if denominator else None)
    return dict(schema='joint-denovo-summary-v1', status=run_status, independence_status=independence_status,
        counts=dict(planned=len(attempts), started=len(started),
                    raw_artifacts=sum(a['artifact_present'] for a in attempts),
                    sampled=sum(a['sampling_completed'] for a in attempts),
                    sample_contract_verified=sum(a['sample_contract_verified'] for a in attempts),
                    decoded=len(decoded), diagnosed=sum(a['diagnosed'] for a in attempts),
                    qualified=len(qualified), qualification_unknown=sum(a['qualification_pass'] is None for a in started)),
        statuses=dict(Counter(a['status'] for a in attempts)),
        failures=dict(Counter(a['failure']['code'] for a in attempts if a['failure'])),
        axes={name: dict(Counter(a['axes'][name]['status'] for a in attempts)) for name in AXES},
        rates=dict(qualified_per_started=ratio(len(qualified), len(started)),
                   qualified_per_planned=ratio(len(qualified), len(attempts)),
                   unique_per_decoded=ratio(len(unique), len(decoded)),
                   unique_qualified_per_qualified=ratio(len(valid_unique), len(qualified)),
                   novel_unique_per_assessed_unique=ratio(len(novel), len(assessed)),
                   qualified_and_novel_per_started=(ratio(joint, len(started)) if reference_status['status'] == 'available' else
                       dict(numerator=None, denominator=len(started), value=None, status='unavailable'))),
        diversity=dict(identity_schema=IDENTITY_SCHEMA, unique_recipes=len(unique),
                       unique_qualified_recipes=len(valid_unique), conformer_diversity='not_implemented'),
        novelty=dict(reference=reference_status, assessed_unique=len(assessed), novel_unique=len(novel)),
        model_calls=dict(known_sum=sum(a['model_calls'] for a in started if a['model_calls'] is not None),
                         unknown_attempts=sum(a['model_calls'] is None for a in started)),
        by_target={key: dict(planned=sum(a['target_id'] == key for a in attempts),
                             started=sum(a['target_id'] == key and a['started'] for a in attempts),
                             qualified=sum(a['target_id'] == key and a['qualification_pass'] is True for a in attempts))
                   for key in dict.fromkeys(a['target_id'] for a in attempts)},
        energy=dict(status='not_requested', reason='no_energy_provider'),
        affinity=dict(status='not_requested', reason='no_affinity_provider'),
        limitation='qualification of four declared diagnostics only; not chemical validity, binding or activity')
