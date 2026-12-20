"""Diagnostic overlap audit of caller-supplied entity group identifiers.

The caller defines the entity and its equivalence relation before calling this
module. Identifiers are compared exactly; no filename parsing, normalization,
clustering, or claims about unobserved data are made. Repeated identifiers may
represent multiple records of the same entity and are counted, not discarded.
This audit does not allocate records to splits or establish data provenance.
"""

from collections import Counter
from collections.abc import Mapping
from itertools import combinations


SPLITS = ('train', 'validation', 'test')


def _summarize(name, values):
    if values is None:
        return {'provided': False, 'records': 0, 'missing': 0, 'counts': Counter()}
    if isinstance(values, (str, bytes, Mapping)):
        raise TypeError(f'{name} must be an iterable of group identifiers, not a string or mapping')
    counts = Counter()
    records = missing = 0
    for value in values:
        records += 1
        if value is None or (isinstance(value, str) and not value.strip()):
            missing += 1
        elif not isinstance(value, str):
            raise TypeError(f'{name} group identifiers must be strings or None')
        else:
            counts[value] += 1
    return {'provided': True, 'records': records, 'missing': missing, 'counts': counts}


def _complete(split):
    return split['provided'] and split['records'] > 0 and split['missing'] == 0


def _status(overlap, complete):
    if overlap:
        return 'leakage_detected'
    return 'verified_disjoint' if complete else 'unverifiable'


def _exposure(split, overlap):
    counts = split['counts']
    groups = len(counts)
    known_records = sum(counts.values())
    leaked_records = sum(counts[group] for group in overlap if group in counts)
    leaked_groups = len(counts.keys() & overlap)
    return {
        'overlapping_groups': leaked_groups,
        'observed_groups_denominator': groups,
        'observed_group_fraction': leaked_groups / groups if groups else None,
        'overlapping_records': leaked_records,
        'known_id_records_denominator': known_records,
        'observed_record_fraction': leaked_records / known_records if known_records else None,
    }


def audit_splits(splits):
    """Audit train/validation/test group overlap and return a JSON-safe report.

    ``splits`` maps these exact names to iterables of one string ID per record;
    a missing key or None means the split was not provided. None or blank IDs
    are missing. Nonblank IDs are compared literally, including whitespace and
    case. Duplicate IDs are allowed and reported as repeated records, since a
    group can legitimately contain multiple records. An empty or incomplete
    split makes a disjointness conclusion unverifiable, not clean.

    Fractions are explicitly *observed* quantities using either unique known
    groups or records with known IDs in the named split as denominator. They
    must not be treated as full-split leakage rates if identifiers are missing.
    No probability or completeness is inferred for absent identifiers.
    """
    if not isinstance(splits, Mapping):
        raise TypeError('splits must be a mapping')
    extra = set(splits) - set(SPLITS)
    if extra:
        raise ValueError(f'unexpected split names: {sorted(map(str, extra))}')
    data = {name: _summarize(name, splits.get(name)) for name in SPLITS}
    per_split = {}
    for name, split in data.items():
        counts = split['counts']
        per_split[name] = {
            'provided': split['provided'],
            'record_count': split['records'],
            'missing_id_count': split['missing'],
            'known_id_record_count': sum(counts.values()),
            'unique_group_count': len(counts),
            'duplicate_group_count': sum(n > 1 for n in counts.values()),
            'duplicate_record_count': sum(n - 1 for n in counts.values()),
            'duplicate_groups': {key: n for key, n in sorted(counts.items()) if n > 1},
            'complete': _complete(split),
        }

    pairs = {}
    leaked = set()
    for left, right in combinations(SPLITS, 2):
        overlap = data[left]['counts'].keys() & data[right]['counts'].keys()
        leaked.update(overlap)
        pairs[f'{left}__{right}'] = {
            'status': _status(overlap, _complete(data[left]) and _complete(data[right])),
            'overlapping_group_ids': sorted(overlap),
            'overlapping_group_count': len(overlap),
            'by_split': {name: _exposure(data[name], overlap) for name in (left, right)},
        }
    triple = set.intersection(*(set(data[name]['counts']) for name in SPLITS))
    test_overlap = set(data['test']['counts']) & (
        set(data['train']['counts']) | set(data['validation']['counts']))
    return {
        'status': _status(leaked, all(_complete(data[name]) for name in SPLITS)),
        'splits': per_split,
        'pairs': pairs,
        'three_way_overlapping_group_ids': sorted(triple),
        'three_way_overlapping_group_count': len(triple),
        'any_pair_overlapping_group_ids': sorted(leaked),
        'any_pair_overlapping_group_count': len(leaked),
        'any_pair_by_split': {name: _exposure(data[name], leaked) for name in SPLITS},
        'test_vs_train_validation': {
            'status': _status(test_overlap, all(_complete(data[name]) for name in SPLITS)),
            'overlapping_group_ids': sorted(test_overlap),
            'overlapping_group_count': len(test_overlap),
            'test_known_group_count': len(data['test']['counts']),
            'observed_test_group_fraction': (
                len(test_overlap) / len(data['test']['counts']) if data['test']['counts'] else None),
            'fraction_scope': 'observed_known_test_groups_only',
        },
        'fraction_scope': 'observed_known_ids_only',
    }
