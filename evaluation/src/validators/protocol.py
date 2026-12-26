"""v1 comparison contract for completed, anonymized numeric ledgers."""
import json
import re
from collections import Counter
from hashlib import sha256
from math import fsum
from statistics import mean

from evaluation.src.metrics.metrics import (check, compare_errors, coverage_matching, nonnegative,
                      paired_difference, random_pass_at_k, scalar)

STATUSES = ('ok', 'invalid', 'no_output', 'timeout', 'error')
TOKEN = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}')
COMMON = {'schema', 'kind', 'benchmark', 'split', 'evidence', 'methods', 'cases'}
EXTRA = {'events': {'attempts', 'k', 'gates'}, 'errors': {'metric', 'unit', 'baseline'},
         'ensemble': {'metric', 'unit', 'threshold'}}


def token(value):
    return isinstance(value, str) and TOKEN.fullmatch(value) is not None


def unique_names(values):
    return (type(values) is list and values and all(map(token, values))
            and len(values) == len(set(values)))


def validate_plan(plan, *, extended=False):
    check(type(plan) is dict and plan.get('schema') == 'cycle-eval/v1', 'unknown plan schema')
    kind = plan.get('kind')
    fields = EXTRA['errors'] if extended and kind == 'scalar' else EXTRA.get(kind) if isinstance(kind, str) else None
    check(fields is not None and set(plan) == COMMON | fields,
          'unexpected or incomplete plan fields')
    check(token(plan['benchmark']) and token(plan['split']), 'invalid benchmark/split')
    check(plan['evidence'] in ('synthetic', 'published', 'observed'), 'invalid evidence label')
    methods = plan['methods']
    check(type(methods) is dict and methods and all(token(m) and token(v) for m, v in methods.items()),
          'methods must map names to version labels')
    check(unique_names(plan['cases']), 'cases must be unique nonempty IDs')
    if kind == 'events':
        n, ks = plan['attempts'], plan['k']
        check(type(n) is int and 1 <= n <= 10000, 'attempts must be in [1,10000]')
        check(type(ks) is list and ks and all(type(k) is int and 1 <= k <= n for k in ks)
              and len(ks) == len(set(ks)), 'invalid or duplicate k')
        check(unique_names(plan['gates']) and (len(plan['gates']) <= 32 if extended else len(plan['gates']) == 2),
              'invalid gate count or names')
    else:
        check(token(plan['metric']) and token(plan['unit']), 'metric and unit required')
        if kind in ('errors', 'scalar'):
            check(token(plan['baseline']) and plan['baseline'] in methods, 'unknown baseline')
        if kind == 'ensemble':
            nonnegative(plan['threshold'], 'threshold')


def plan_id(plan):
    """Digest of the ordered case list, method versions and measurement contract."""
    validate_plan(plan)
    payload = json.dumps(plan, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return sha256(payload.encode('utf-8')).hexdigest()


def _index(plan, records, *, published_time_unknown=False):
    kind = plan['kind']
    cases, methods = set(plan['cases']), plan['methods']
    slots = plan.get('attempts', 1)
    fields = {'events': {'attempt', 'checks'}, 'errors': {'value'}, 'scalar': {'value'}, 'ensemble': {'distances'}}[kind]
    expected = {'case', 'method', 'status', 'elapsed_s'} | fields
    check(type(records) is list, 'expected a JSON array of records')
    index = {}
    for i, row in enumerate(records, 1):
        check(type(row) is dict and set(row) == expected, f'row {i}: incorrect fields')
        m, c, a = row['method'], row['case'], row.get('attempt', 1)
        check(token(c) and token(m) and m in methods and c in cases, f'row {i}: unplanned case or method')
        check(type(a) is int and 1 <= a <= slots, f'row {i}: attempt out of range')
        key = m, c, a
        check(key not in index, f'row {i}: duplicate planned slot')
        check(row['status'] in STATUSES, f'row {i}: invalid status')
        if not (published_time_unknown and row['elapsed_s'] is None):
            nonnegative(row['elapsed_s'], 'elapsed_s')
        payload = row[{'events': 'checks', 'errors': 'value', 'scalar': 'value', 'ensemble': 'distances'}[kind]]
        if row['status'] != 'ok':
            check(payload is None, f'row {i}: failed slots must have a null measurement')
        elif kind == 'events':
            check(type(payload) is dict and set(payload) == set(plan['gates'])
                  and all(type(b) is bool for b in payload.values()), f'row {i}: invalid gates')
        elif kind == 'errors':
            nonnegative(payload, 'error value')
        elif kind == 'scalar':
            scalar(payload)
        else:
            check(payload is not None, 'missing distances on completed slot')
        index[key] = row
    total = len(cases) * len(methods) * slots
    check(len(index) == total, f'incomplete ledger: {len(index)}/{total}; record failures explicitly')
    return index


def _case_events(plan, group):
    hits = [r['status'] == 'ok' and all(r['checks'].values()) for r in group]
    count = sum(hits)
    return {'joint_count': count, 'joint_all': count / len(group),
            **{f'first_{k}': int(any(hits[:k])) for k in plan['k']},
            **{f'random_{k}': random_pass_at_k(len(group), count, k) for k in plan['k']}}


def _events(plan, groups, cases=None):
    cases = cases if cases is not None else [_case_events(plan, group) for group in groups]
    joint = sum(case['joint_count'] for case in cases)
    n = plan['attempts']
    completed = sum(r['status'] == 'ok' for group in groups for r in group)
    by_gate = {g: sum(r['status'] == 'ok' and r['checks'][g] for group in groups for r in group)
               for g in plan['gates']}
    total = n * len(groups)
    return {'gate_counts': by_gate, 'joint_count': joint, 'joint_all': joint / total,
            'joint_completed': joint / completed if completed else None,
            'first_k': {str(k): mean(case[f'first_{k}'] for case in cases) for k in plan['k']},
            'random_k': {str(k): mean(case[f'random_{k}'] for case in cases) for k in plan['k']}}


def _method_summary(groups):
    rows = [r for group in groups for r in group]
    counts = Counter(r['status'] for r in rows)
    elapsed = None if any(r['elapsed_s'] is None for r in rows) else fsum(r['elapsed_s'] for r in rows)
    return {'planned': len(rows), 'counts': {s: counts[s] for s in STATUSES},
            'completion': counts['ok'] / len(rows), 'elapsed_s': elapsed,
            'covered_cases': sum(any(r['status'] == 'ok' for r in g) for g in groups)}


def evaluate(plan, ledger):
    """Return aggregate statistics only. Never imputes absent records or pools benchmarks."""
    digest = plan_id(plan)
    check(type(ledger) is dict and set(ledger) == {'plan_id', 'rows'} and ledger['plan_id'] == digest,
          'ledger does not match frozen plan')
    index = _index(plan, ledger['rows'])
    methods, cases = sorted(plan['methods']), plan['cases']
    result = {'schema': 'cycle-result/v1', 'evidence': plan['evidence'], 'model_runs': 0,
              'protocol': {k: v for k, v in plan.items() if k != 'cases'},
              'plan_id': digest, 'n_cases': len(cases), 'methods': {}}
    for m in methods:
        groups = [[index[m, c, a] for a in range(1, plan.get('attempts', 1) + 1)] for c in cases]
        rows = [r for group in groups for r in group]
        counts = Counter(r['status'] for r in rows)
        summary = {'planned': len(rows), 'counts': {s: counts[s] for s in STATUSES},
                   'completion': counts['ok'] / len(rows), 'elapsed_s': fsum(r['elapsed_s'] for r in rows),
                   'covered_cases': sum(any(r['status'] == 'ok' for r in g) for g in groups)}
        if plan['kind'] == 'events':
            summary.update(_events(plan, groups))
        result['methods'][m] = summary
    if plan['kind'] == 'errors':
        rows = [{m: index[m, c, 1]['value'] for m in methods} for c in cases]
        result['errors'] = compare_errors(rows, methods)
        base = plan['baseline']
        result['paired_vs_baseline'] = [paired_difference(rows, m, base) for m in methods if m != base]
    elif plan['kind'] == 'ensemble':
        per_case = []
        for c in cases:
            scores = {m: coverage_matching(index[m, c, 1]['distances'], plan['threshold'])
                      for m in methods if index[m, c, 1]['status'] == 'ok'}
            check(len({v['n_reference'] for v in scores.values()}) <= 1, 'reference size mismatch')
            per_case.append(scores)
        result['ensemble'] = {key: compare_errors([{m: r[m][key] if m in r else None for m in methods}
                                                    for r in per_case], methods)
                              for key in ('cov_r', 'cov_p', 'mat_r', 'mat_p')}
    return result
