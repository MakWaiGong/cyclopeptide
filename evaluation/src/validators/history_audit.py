"""Retrospective diagnostics on sealed anonymous counts and Boolean measurements.

No execution, ranking, rescheduling, model inputs, or assignment of missing outcomes.
The ledger declares costs and pairing; arithmetic cannot authenticate either one.
"""
from collections import Counter
from itertools import accumulate

from evaluation.src.aggregation.attribution import _count, paired_factorial
from evaluation.src.aggregation.comparison import canonical, digest
from evaluation.src.metrics.diagnostic_metrics import check, paired_difference
from evaluation.src.validators.protocol import STATUSES, token, unique_names


_STATES = (*STATUSES, 'partial', 'not_attempted')
_CELLS = ('00', '10', '01', '11')


def _fields(value, names, label):
    check(type(value) is dict and value.keys() == set(names), f'{label}: incorrect fields')


def _validate_plan(plan):
    _fields(plan, ('cases', 'round_sizes', 'arms', 'baseline', 'cells', 'gates', 'limits'), 'plan')
    arms, sizes, cases = plan['arms'], plan['round_sizes'], plan['cases']
    check(unique_names(arms) and len(arms) >= 2 and plan['baseline'] in arms, 'invalid arms or baseline')
    check(unique_names(plan['gates']) and len(plan['gates']) <= 32, 'invalid gates')
    check(type(sizes) is list and sizes and all(type(n) is int and n > 0 for n in sizes),
          'expected positive round sizes')
    check(type(cases) is dict and cases and all(map(token, cases)), 'invalid cases')
    slots = sum(sizes)
    seen = set()
    for ids in cases.values():
        check(unique_names(ids) and len(ids) == slots and seen.isdisjoint(ids),
              'missing, invalid or reused planned pair ID')
        seen.update(ids)
    limits = plan['limits']
    check(type(limits) is dict and limits and all(map(token, limits)), 'invalid cost categories')
    for value in limits.values():
        _count(value)
    cells = plan['cells']
    if cells is not None:
        _fields(cells, _CELLS, 'cells')
        check(unique_names(list(cells.values())) and set(cells.values()) <= set(arms),
              'expected four distinct planned arms')


def history_plan_id(plan):
    """Fingerprint the declared set of cases and the ordered slots within each case."""
    _validate_plan(plan)
    return digest(canonical({'schema': 'numeric-history-plan/v1', 'plan': plan}))


def _index(plan, rows):
    sizes = plan['round_sizes']
    starts = list(accumulate(sizes, initial=0))
    expected = len(plan['cases']) * len(plan['arms']) * starts[-1]
    check(type(rows) is list and len(rows) == expected, 'one explicit record per planned slot required')
    index = {}
    for number, row in enumerate(rows, 1):
        label = f'row {number}'
        _fields(row, ('case', 'arm', 'round', 'slot', 'pair_id', 'status', 'checks', 'cost'), label)
        case, arm, r, s = (row[k] for k in ('case', 'arm', 'round', 'slot'))
        check(token(case) and case in plan['cases'] and arm in plan['arms'], f'{label}: unplanned case or arm')
        check(type(r) is int and 1 <= r <= len(sizes) and type(s) is int and 1 <= s <= sizes[r-1],
              f'{label}: unplanned round or slot')
        position = starts[r-1] + s - 1
        check(row['pair_id'] == plan['cases'][case][position], f'{label}: wrong paired observation')
        key = arm, case, position
        check(key not in index, f'{label}: duplicate slot')
        status, checks, cost = row['status'], row['checks'], row['cost']
        check(status in _STATES, f'{label}: invalid status')
        _fields(cost, plan['limits'], label + ' cost')
        for value in cost.values():
            if value is not None:
                _count(value)
        if status == 'not_attempted':
            check(all(x == 0 for x in cost.values()), f'{label}: unused slot must have zero cost')
        if status in ('ok', 'partial'):
            _fields(checks, plan['gates'], label + ' checks')
            check(all(type(v) is bool or v is None for v in checks.values()) and
                  (None in checks.values()) == (status == 'partial'), f'{label}: inconsistent measurements')
        else:
            check(checks is None, f'{label}: unmeasured slot cannot have checks')
        index[key] = row
    return index


def _hit(row):
    return row['status'] == 'ok' and all(row['checks'].values())


def _summary(rows, plan):
    counts = Counter(row['status'] for row in rows)
    observed = [row['checks'] for row in rows if row['checks'] is not None]
    unmeasured = len(rows) - len(observed)
    hits = sum(map(_hit, rows))
    negatives = sum(False in values.values() for values in observed)
    gates = {}
    for gate in plan['gates']:
        passed = sum(values[gate] is True for values in observed)
        failed = sum(values[gate] is False for values in observed)
        gates[gate] = dict(passed=passed, failed=failed, unknown=len(observed)-passed-failed,
                           unmeasured=unmeasured)
    costs = {}
    for name in sorted(plan['limits']):
        values = [row['cost'][name] for row in rows]
        missing = values.count(None)
        subtotal = sum(v for v in values if v is not None)
        costs[name] = dict(known_subtotal=subtotal, missing=missing, total=None if missing else subtotal,
                           recorded=len(rows)-missing, record_coverage=(len(rows)-missing)/len(rows),
                           actual_cost_verified=False)
    unknown = len(rows) - hits - negatives
    decided = hits + negatives
    return dict(planned=len(rows), counts={s: counts[s] for s in _STATES}, gates=gates, costs=costs,
                joint=dict(passed=hits, failed=negatives, unknown=len(observed)-hits-negatives,
                           unmeasured=unmeasured,
                           unknown_total=unknown, decided=decided,
                           decision_coverage=decided/len(rows),
                           success_rate_on_decided=hits/decided if decided else None,
                           success_rate_bounds=[hits/len(rows), (hits+unknown)/len(rows)],
                           confirmed_per_planned=hits/len(rows),
                           rate_on_complete=hits/counts['ok'] if counts['ok'] else None))


def _account(plan, index, arm):
    positions = range(sum(plan['round_sizes']))
    groups = [[index[arm, case, i] for i in positions] for case in plan['cases']]
    report = _summary([row for group in groups for row in group], plan)
    report['cases_with_hit'] = sum(any(map(_hit, group)) for group in groups)
    report['rounds'] = []
    start = 0
    for size in plan['round_sizes']:
        report['rounds'].append(_summary([row for group in groups for row in group[start:start+size]], plan))
        start += size
    for name, cost in report['costs'].items():
        limit = plan['limits'][name]
        cost['limit'] = limit
        cost['status'] = ('exceeded' if cost['known_subtotal'] > limit else
                          'unknown' if cost['missing'] else 'within')
        # Missing nonnegative costs make the subtotal a lower bound, not a total.
        # A zero budget has no defined utilization ratio, even if spending is zero.
        cost['utilization'] = cost['total']/limit if limit and cost['total'] is not None else None
        cost['utilization_lower_bound'] = cost['known_subtotal']/limit if limit else None
        cost['excess'] = max(cost['total']-limit, 0) if cost['total'] is not None else None
        cost['excess_lower_bound'] = max(cost['known_subtotal']-limit, 0)
    return report


def _contrast(plan, index, reports, arms, *, factorial=False):
    # Equal grand totals do not establish an equal cost for the same observation.
    # Never rescue an unbalanced comparison by selecting only its cheap cases.
    blocked = []
    costs = [cost for arm in arms for cost in reports[arm]['costs'].values()]
    if any(cost['status'] == 'exceeded' for cost in costs):
        blocked.append('limit_exceeded')
    if any(cost['missing'] for cost in costs):
        blocked.append('unknown_cost')
    units = {}
    mismatches = complete = 0
    for case, ids in plan['cases'].items():
        values = dict.fromkeys(arms, 0)
        for i in range(len(ids)):
            rows = [index[arm, case, i] for arm in arms]
            # Compare every known category; a null never certifies agreement.
            if any(len({r['cost'][name] for r in rows if r['cost'][name] is not None}) > 1
                   for name in plan['limits']):
                mismatches += 1
            for row in rows:
                arm = row['arm']
                if row['status'] != 'ok':
                    values[arm] = None
                elif values[arm] is not None:
                    values[arm] += int(_hit(row))
        complete += int(None not in values.values())
        units[case] = values
    if mismatches:
        blocked.append('unequal_slot_cost')
    if not complete:
        blocked.append('no_complete_cases')
    estimate = None
    if not blocked:
        if factorial:
            paired = {case: {cell: row[plan['cells'][cell]] for cell in _CELLS}
                      for case, row in units.items()}
            estimate = paired_factorial(paired)
        else:
            estimate = paired_difference(list(units.values()), *arms)
    return dict(planned_cases=len(units), complete_cases=complete, incomplete_cases=len(units)-complete,
                unequal_cost_slots=mismatches, blocked_by=blocked, estimate=estimate)


def audit_history(payload, *, expected_plan_id=None):
    """Aggregate existing records only. Input byte authentication belongs to the CLI.

    Inference units are declared cases, not slots. Pair contrasts use joint pass
    counts per fully measured case. Totals always include every submitted slot.
    """
    _fields(payload, ('schema', 'evidence', 'plan', 'rows'), 'history')
    check(payload['schema'] == 'numeric-history/v1' and payload['evidence'] in ('synthetic', 'measured'),
          'unsupported history input')
    plan = payload['plan']
    stamp = history_plan_id(plan)
    if payload['evidence'] == 'measured' or expected_plan_id is not None:
        check(expected_plan_id == stamp, 'missing or incorrect trusted history plan ID')
    index = _index(plan, payload['rows'])
    reports = {arm: _account(plan, index, arm) for arm in plan['arms']}
    baseline = plan['baseline']
    pairs = {arm: _contrast(plan, index, reports, (arm, baseline))
             for arm in plan['arms'] if arm != baseline}
    four = None
    if plan['cells'] is not None:
        arms = tuple(plan['cells'][key] for key in _CELLS)
        four = _contrast(plan, index, reports, arms, factorial=True)
        four['cells'] = dict(zip(_CELLS, arms))
    return dict(schema='numeric-history-result/v1', evidence=payload['evidence'],
                plan_id=stamp, model_runs=0, project_model_evaluated=False, diagnostic_only=True,
                actual_cost_verified=False,
                n_cases=len(plan['cases']), round_sizes=plan['round_sizes'][:], accounting=reports,
                contrast_unit='joint_pass_count_per_complete_case', baseline=baseline,
                paired_vs_baseline=pairs, paired_factorial=four)
