"""Offline diagnostics for existing, independently measured ensemble distances.

This does not run models, process structures, select observations or establish
scientific validity. The historical v1/v2 protocols and their policies are not
used as defaults for this diagnostic format.
"""
from collections import Counter
import csv
from io import StringIO

from evaluation.src.aggregation.diagnostic_comparison import BOOTSTRAPS, SEED, _hash, _paired, canonical, digest
from evaluation.src.metrics.metrics import check, compare_values, coverage_matching, nonnegative
from evaluation.src.validators.protocol import token, unique_names


_METRICS = ('cov_r', 'mat_r', 'cov_p', 'mat_p')
_EXECUTION = ('ok', 'no_output', 'timeout', 'error', 'invalid', 'pending', 'unknown')
_RECONSTRUCTION = ('ok', 'not_required', 'failed', 'pending', 'unknown')
_FILTER = ('passed', 'not_required', 'rejected', 'not_run', 'pending', 'unknown')
_SELECTION = ('selected', 'excluded', 'not_run', 'pending', 'unknown')
_PAIR = ('ok', 'failed', 'not_measured', 'unknown')
_REVIEW = ('accepted', 'pending', 'conflict')
_UNRESOLVED = ('pending', 'unknown')
_FLAGS = ('references_missing', 'references_empty', 'review_conflict', 'review_pending',
          'unstarted_slots', 'unresolved_stages', 'failed_slots', 'zero_eligible', 'none_selected',
          'measurement_failed', 'measurement_incomplete')
_COUNTS = ('slots', 'started_slots', 'failed_slots', 'executions', 'retries', 'outputs', 'eligible', 'selected',
           'elapsed_ms_known', 'elapsed_ms_missing', 'reference_rows_known', 'references_missing',
           'pairs_expected_known', 'pairs_expected_unknown_cases') + tuple(
    f'{stage}_{state}' for stage, states in (
        ('execution', _EXECUTION), ('reconstruction', _RECONSTRUCTION), ('filter', _FILTER),
        ('selection', _SELECTION), ('pair', _PAIR)) for state in states)


def _fields(obj, keys, label):
    check(type(obj) is dict and obj.keys() == set(keys), f'{label}: missing or unexpected fields')


def _plan(plan):
    _fields(plan, ('schema', 'evidence', 'benchmark', 'split_sha256', 'metric', 'metric_version',
                   'unit', 'threshold', 'budget_basis', 'input_policy', 'methods', 'baseline',
                   'cases'), 'plan')
    check(plan['schema'] == 'ensemble-ledger/v1' and plan['evidence'] in ('synthetic', 'measured'),
          'unsupported ensemble ledger')
    check(_hash(plan['split_sha256']) and all(token(plan[k]) for k in
          ('benchmark', 'metric', 'metric_version', 'unit', 'input_policy')), 'invalid plan identity')
    nonnegative(plan['threshold'], 'threshold')
    check(plan['budget_basis'] in ('uniform', 'per_case', 'reference_count_disclosed'),
          'unknown budget basis')
    methods = plan['methods']
    check(type(methods) is list and len(methods) >= 2, 'need at least two methods')
    for item in methods:
        _fields(item, ('name', 'version', 'processing', 'run_sha256'), 'method')
        check(all(token(item[k]) for k in ('name', 'version', 'processing')) and _hash(item['run_sha256']),
              'invalid method metadata')
    names = [item['name'] for item in methods]
    check(unique_names(names) and plan['baseline'] in names, 'duplicate method or missing baseline')
    cases = plan['cases']
    check(type(cases) is list and cases, 'expected an ordered case list')
    for case in cases:
        _fields(case, ('id', 'slots'), 'case')
        check(type(case['slots']) is int and case['slots'] > 0, 'invalid slot budget')
    check(unique_names([case['id'] for case in cases]), 'invalid or duplicate case')
    if plan['budget_basis'] == 'uniform':
        check(len({case['slots'] for case in cases}) == 1, 'uniform budget varies across cases')
    return names


def _take(stream, where):
    obj = next(stream, None)
    check(type(obj) is dict, f'{where}: missing record or not an object')
    return obj


def _references(record, case):
    _fields(record, ('case', 'review', 'items'), 'references')
    check(record['case'] == case and record['review'] in _REVIEW, 'reference case or review mismatch')
    items = record['items']
    if items is None:
        check(record['review'] != 'accepted', 'missing references cannot have accepted review')
        return None
    check(type(items) is list, 'invalid reference list')
    ids = []
    for item in items:
        _fields(item, ('id', 'sha256'), 'reference')
        check(_hash(item['sha256']), 'invalid reference snapshot')
        ids.append(item['id'])
    check(not ids or unique_names(ids), 'invalid or duplicate reference occurrence')
    return ids


def _output(item, seen, selected, counts):
    _fields(item, ('id', 'raw_sha256', 'final_sha256', 'reconstruction', 'filter', 'selection'), 'output')
    key = item['id']
    check(token(key) and key not in seen and _hash(item['raw_sha256']), 'invalid or repeated output')
    seen.add(key)
    reconstruction, filtering, selection = (item[k] for k in ('reconstruction', 'filter', 'selection'))
    check(reconstruction in _RECONSTRUCTION and filtering in _FILTER and selection in _SELECTION,
          'invalid stage state')
    ready = reconstruction in ('ok', 'not_required')
    if ready:
        check(_hash(item['final_sha256']), 'missing final snapshot')
        if reconstruction == 'not_required':
            check(item['raw_sha256'] == item['final_sha256'], 'unprocessed snapshot changed')
    else:
        check(item['final_sha256'] is None, 'unavailable reconstruction has a final snapshot')
    check((filtering != 'not_run') == ready, 'filter does not follow reconstruction')
    eligible = filtering in ('passed', 'not_required')
    check((selection != 'not_run') == eligible, 'selection does not follow filter')
    if selection == 'selected':
        selected.add(key)
    counts['outputs'] += 1
    counts['eligible'] += int(eligible)
    counts[f'reconstruction_{reconstruction}'] += 1
    counts[f'filter_{filtering}'] += 1
    counts[f'selection_{selection}'] += 1


def _observations(record, case, method, counts):
    """Slot and retry order are list positions. IDs are local to case and method."""
    _fields(record, ('case', 'method', 'review', 'slots', 'columns'), 'observations')
    check(record['case'] == case['id'] and record['method'] == method and record['review'] in _REVIEW,
          'observation case, method or review mismatch')
    slots = record['slots']
    check(type(slots) is list and len(slots) == case['slots'], 'planned slot count mismatch')
    executions, outputs, selected = set(), set(), set()
    counts['slots'] = len(slots)
    for slot in slots:
        check(type(slot) is list, 'expected an ordered execution list per slot')
        counts['started_slots'] += int(bool(slot))
        counts['retries'] += max(0, len(slot) - 1)
        for attempt, run in enumerate(slot):
            _fields(run, ('id', 'status', 'elapsed_ms', 'outputs'), 'execution')
            key, status, elapsed = run['id'], run['status'], run['elapsed_ms']
            check(token(key) and key not in executions and status in _EXECUTION, 'invalid or repeated execution')
            check(not attempt or slot[attempt-1]['status'] in ('no_output', 'invalid', 'timeout', 'error'),
                  'retry after a successful or unresolved execution')
            executions.add(key)
            check(elapsed is None or (type(elapsed) is int and 0 <= elapsed <= 10**15), 'invalid duration')
            counts['elapsed_ms_missing'] += int(elapsed is None)
            if elapsed is not None:
                counts['elapsed_ms_known'] += elapsed
            counts['executions'] += 1
            counts[f'execution_{status}'] += 1
            items = run['outputs']
            check(type(items) is list and bool(items) == (status == 'ok'), 'execution/output mismatch')
            for item in items:
                _output(item, outputs, selected, counts)
        if slot and slot[-1]['status'] in ('invalid', 'timeout', 'error'):
            counts['failed_slots'] += 1
    columns = record['columns']
    check(type(columns) is list and (not columns or unique_names(columns)) and set(columns) == selected,
          'ordered columns must cover exactly the selected occurrences once')
    counts['selected'] = len(columns)
    return columns


def ensemble_manifest_id(plan, reference_sha256, observation_sha256):
    """Bind the complete declared plan and both original ordered file digests."""
    _plan(plan)
    check(_hash(reference_sha256) and _hash(observation_sha256), 'invalid manifest file digest')
    return digest(canonical(dict(schema='ensemble-manifest/v1', plan=plan,
                                 references=reference_sha256, observations=observation_sha256)))


def ensemble_batch_id(manifest_id, matrix_sha256, pair_sha256):
    check(all(map(_hash, (manifest_id, matrix_sha256, pair_sha256))), 'invalid batch digest')
    return digest(canonical(dict(schema='ensemble-batch/v1', manifest_id=manifest_id,
                                 matrices=matrix_sha256, pairs=pair_sha256)))


def _require_end(stream, label):
    sentinel = object()
    check(next(stream, sentinel) is sentinel, f'extra {label} record')


def _blocks(plan, names, references, observations):
    references, observations = iter(references), iter(observations)
    for position, case in enumerate(plan['cases'], 1):
        reference = _take(references, f'case {position} references')
        refs = _references(reference, case['id'])
        for method in names:
            counts = Counter()
            record = _take(observations, f'case {position}, method {method}')
            try:
                columns = _observations(record, case, method, counts)
            except ValueError as exc:
                raise ValueError(f'case {position}, method {method}: {exc}') from exc
            reviews = reference['review'], record['review']
            yield position, case['id'], method, refs, columns, reviews, counts
    _require_end(references, 'references')
    _require_end(observations, 'observations')


def validate_manifests(plan, references, observations):
    """Complete the inventory-only pass before any pair measurements are available."""
    for _ in _blocks(plan, _plan(plan), references, observations):
        pass


def _header(stream, kind, plan, manifest_id):
    record = _take(stream, kind)
    _fields(record, ('schema', 'manifest_id', 'measurement_sha256', 'metric', 'metric_version', 'unit'), kind)
    check(record['schema'] == f'ensemble-{kind}/v1' and _hash(record['measurement_sha256']),
          f'{kind}: incorrect measurement header')
    check(record['manifest_id'] == manifest_id, f'{kind}: wrong sealed manifest')
    check(all(record[k] == plan[k] for k in ('metric', 'metric_version', 'unit')),
          f'{kind}: metric or unit mismatch')
    return record['measurement_sha256']


def _measurements(matrices, pairs, case, method, refs, columns, counts):
    """Validate the full Cartesian product, even when review or processing is pending."""
    record = _take(matrices, 'matrix')
    _fields(record, ('case', 'method', 'rows', 'columns', 'distances'), 'matrix')
    check(record['case'] == case and record['method'] == method, 'matrix scope mismatch')
    check(record['rows'] == refs and record['columns'] == columns, 'ordered matrix axes differ from manifest')
    matrix = record['distances']
    if refs is None:
        counts['references_missing'] = 1
        counts['pairs_expected_unknown_cases'] = 1
    else:
        counts['reference_rows_known'] = len(refs)
        counts['pairs_expected_known'] = len(refs) * len(columns)
    if not refs or not columns:
        check(matrix is None, 'unavailable or empty axes require a null matrix')
        return None
    check(type(matrix) is list and len(matrix) == len(refs), 'matrix row count mismatch')
    for i, (ref, values) in enumerate(zip(refs, matrix, strict=True), 1):
        row = _take(pairs, f'pair row {i}')
        _fields(row, ('case', 'method', 'reference', 'cells'), f'pair row {i}')
        check(row['case'] == case and row['method'] == method and row['reference'] == ref,
              f'pair row {i}: scope or reference mismatch')
        cells = row['cells']
        check(type(values) is list and type(cells) is list and len(values) == len(columns) == len(cells),
              f'pair row {i}: column count mismatch')
        for j, (column, value, cell) in enumerate(zip(columns, values, cells, strict=True), 1):
            where = f'pair ({i},{j})'
            check(type(cell) is list and len(cell) == 3 and cell[0] == column and cell[1] in _PAIR,
                  f'{where}: column or status mismatch')
            status, measured = cell[1:]
            if status == 'ok':
                check(nonnegative(value, where) == nonnegative(measured, where),
                      f'{where}: distance disagrees with pair log')
            else:
                check(value is None and measured is None, f'{where}: unavailable measurement must be null')
            counts[f'pair_{status}'] += 1
    return matrix


def _flags(counts, reviews, refs):
    incomplete = any(counts[f'{step}_{state}'] for step in
                     ('execution', 'reconstruction', 'filter', 'selection') for state in _UNRESOLVED)
    unstarted = counts['started_slots'] != counts['slots']
    final = not incomplete and not unstarted and not counts['failed_slots'] and reviews[1] == 'accepted'
    flags = dict(references_missing=refs is None, references_empty=refs == [],
                 review_conflict='conflict' in reviews, review_pending='pending' in reviews,
                 unstarted_slots=unstarted, unresolved_stages=incomplete, failed_slots=bool(counts['failed_slots']),
                 zero_eligible=final and not counts['eligible'],
                 none_selected=final and not counts['selected'],
                 measurement_failed=bool(counts['pair_failed']),
                 measurement_incomplete=bool(counts['pair_not_measured'] or counts['pair_unknown']))
    return [name for name in _FLAGS if flags[name]]


def _counts(counts):
    return {**{k: counts[k] for k in _COUNTS},
            'elapsed_ms_total': None if counts['elapsed_ms_missing'] else counts['elapsed_ms_known']}


def _summarize(plan, names, cases):
    totals = {}
    for method in names:
        counts, reasons = Counter(), Counter()
        for case in cases:
            detail = case[method]
            counts.update({k: detail['counts'][k] for k in _COUNTS})
            reasons.update(detail['flags'])
        totals[method] = dict(counts=_counts(counts), flagged_cases={k: reasons[k] for k in _FLAGS},
                              measured_cases=sum(not case[method]['flags'] for case in cases))
    endpoints = {}
    for metric in _METRICS:
        rows = [{m: case[m]['metrics'][metric] for m in names} for case in cases]
        pairs = {}
        for m in names:
            if m == plan['baseline']:
                continue
            baseline = plan['baseline']
            pair = _paired(rows, m, baseline, 'mean', 'higher' if metric.startswith('cov_') else 'lower')
            pair.update(planned=len(rows), missing=len(rows)-pair['n'],
                        left_missing_only=sum(r[m] is None and r[baseline] is not None for r in rows),
                        right_missing_only=sum(r[m] is not None and r[baseline] is None for r in rows),
                        both_missing=sum(r[m] is None and r[baseline] is None for r in rows))
            pairs[m] = pair
        endpoints[metric] = dict(compare_values(rows, names), paired_vs_baseline=pairs,
                                 unit='fraction' if metric.startswith('cov_') else plan['unit'])
    return totals, endpoints


def audit_ensemble(plan, references, observations, matrices, pairs, *, manifest_id):
    """Read four ordered streams; the file-facing entry point checks the byte pins.

    One matrix at a time. The result identifies cases by plan position only. A
    nonempty fully measured matrix is summarized only after both reviews and all
    processing stages resolve. No missing-case penalty or ranking is computed.
    Pairwise uncertainty resamples complete cases, assumed independent by the
    caller; slots, retries, outputs and seeds are not independent units.
    """
    names = _plan(plan)
    check(_hash(manifest_id) or (plan['evidence'] == 'synthetic' and manifest_id is None),
          'missing sealed manifest ID')
    matrices, pairs = iter(matrices), iter(pairs)
    measurement = _header(matrices, 'matrices', plan, manifest_id)
    check(_header(pairs, 'pairs', plan, manifest_id) == measurement, 'measurement sources differ')
    cases = [{} for _ in plan['cases']]
    for pos, case, method, refs, columns, reviews, counts in _blocks(plan, names, references, observations):
        try:
            matrix = _measurements(matrices, pairs, case, method, refs, columns, counts)
            flags = _flags(counts, reviews, refs)
            values = dict.fromkeys(_METRICS)
            if not flags:
                summary = coverage_matching(matrix, plan['threshold'])
                values = {k: summary[k] for k in _METRICS}
            cases[pos-1][method] = dict(counts=_counts(counts), flags=flags, metrics=values)
            del matrix
        except ValueError as exc:
            raise ValueError(f'case {pos}, method {method}: {exc}') from exc
    _require_end(matrices, 'matrices')
    _require_end(pairs, 'pairs')
    totals, endpoints = _summarize(plan, names, cases)
    return dict(schema='ensemble-ledger-result/v1', diagnostic_only=True, model_runs=0,
                project_model_evaluated=False, scoring='premeasured_distances',
                 manifest_id=manifest_id, measurement_sha256=measurement,
                 protocol={k: v for k, v in plan.items() if k != 'cases'},
                 planned_cases=len(cases), accounting=totals, endpoints=endpoints, cases=cases,
                 inference=dict(unit='independent_case_assumed', complete_pairs_only=True,
                                missing='excluded_not_imputed', bootstrap='paired_percentile_nearest_rank',
                                replicates=BOOTSTRAPS, seed=SEED, multiplicity_adjusted=False))


def ensemble_files(result):
    """Case position is one-based in the independently retained plan."""
    stream = StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(['case_position', 'method', 'flags', *_COUNTS, 'elapsed_ms_total', *_METRICS])
    for i, methods in enumerate(result['cases'], 1):
        for method, detail in methods.items():
            writer.writerow([i, method, ';'.join(detail['flags']),
                             *(detail['counts'][key] for key in _COUNTS), detail['counts']['elapsed_ms_total'],
                             *(detail['metrics'][key] for key in _METRICS)])
    return {'cases.csv': stream.getvalue().encode('utf-8-sig')}
