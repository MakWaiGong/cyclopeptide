"""Arithmetic checks only. No reconstruction of individual outcomes from margins."""
from hashlib import sha256
import json
from statistics import mean

from evaluation.src.metrics.metrics import check, nonnegative


def _percent(value):
    check(nonnegative(value, 'percentage') <= 100, 'percentage exceeds 100')
    return value


def _count(n):
    check(type(n) is int and n > 0, 'expected a positive integer denominator')
    return n


def reported(root):
    file = root / 'data/manifests/reported-v1.json'
    return _reported_snapshot(file.read_bytes())


def _reported_snapshot(raw):
    data = json.loads(raw)
    return {'schema': 'cycle-result/v1', 'evidence': 'published_aggregate_arithmetic', 'model_runs': 0,
            'inputs': {'reported': sha256(raw).hexdigest()}, 'checks': check_tables(data)}


def check_tables(data):
    parents = data['RF-PepTune']
    groups = parents['target_rows']
    check(len(groups) == 3, 'incomplete parent table')
    for g in groups:
        n = _count(g[0])
        check(len(g) == 4 and all(type(v) is int and 0 <= v <= n for v in g[1:]),
              'invalid parent counts')
    check([sum(x) for x in zip(*groups)] == parents['pooled'], 'parent totals disagree')
    n, _, one, both = parents['pooled']
    parent_stats = {'n_parents': n, 'n_groups': len(groups),
                    'parent_weighted_diff_pp': 100 * (both - one) / _count(n),
                    'group_weighted_diff_pp': mean(100 * (b - a) / m for m, _, a, b in groups)}

    direct, cofold = data['DC-Flow']['direct'], data['DC-Flow']['cofold']
    check(len(direct['rows']) == 8 and len(cofold['rows']) == 10, 'incomplete DC-Flow table')
    total = _count(direct['targets'])
    check(_count(direct['ood']) + _count(direct['id']) == total, 'split sizes disagree')
    gaps = {}
    for m, overall, ood, inside in direct['rows']:
        check(m not in gaps, 'duplicate direct result')
        weighted = (_percent(ood) * direct['ood'] + _percent(inside) * direct['id']) / total
        gaps[m] = _percent(overall) - weighted
        # Both the displayed subgroup means and displayed overall have rounding error.
        check(abs(gaps[m]) <= 0.100001, 'split gap exceeds rounding tolerance')
    denominator = _count(cofold['targets']) * _count(cofold['final_per_target'])
    rates = {}
    for name, guide, post, hits, pct in cofold['rows']:
        key = f'{name};guide={guide};post={post}'
        check(key not in rates and type(hits) is int and 0 <= hits <= denominator, 'bad hit count')
        rates[key] = hits / denominator
        check(abs(rates[key] * 100 - _percent(pct)) <= .050001, 'strict hit mismatch')

    by_type = {}
    for topology, name, first, second, joint in data['GeoCycler']['rows']:
        check(_percent(joint) <= min(_percent(first), _percent(second)), 'impossible joint event')
        row = by_type.setdefault(topology, {})
        check(name not in row, 'duplicate topology-method row')
        row[name] = joint
    check(len(by_type) == 4 and all(set(r) == {'GeoCycler', 'CP-Composer'} for r in by_type.values()),
          'missing comparison')
    # Target-level marginal hits can come from two different attempts. The
    # reported joint column is used directly, not inferred from the marginals.
    geo = {t: r['GeoCycler'] - r['CP-Composer'] for t, r in by_type.items()}
    counts = {}
    for study in ('CPSea', 'FAR-DPO'):
        group = data[study]
        check(len(group['final_pct']) == {'CPSea': 3, 'FAR-DPO': 6}[study], 'missing final rate')
        counts[study] = _count(group['targets']) * _count(group['raw_per_target'])
        for pct in group['final_pct'].values():
            _percent(pct)
    far = data['FAR-DPO']
    check(len(far['jq']) == 4 and far['jq'].keys() <= far['final_pct'].keys(), 'incomplete JQ table')
    jq = {}
    for name, (hits, rate) in far['jq'].items():
        check(nonnegative(hits, 'hits') <= far['raw_per_target'], 'out of range JQ count')
        jq[name] = {'raw_fraction_from_mean': hits / far['raw_per_target'],
                    'conditional_fraction_reported': _percent(rate) / 100}
    return {'RF-PepTune': parent_stats, 'DC-Flow': {'split_discrepancy_pp': gaps,
            'direct_per_setting': total * _count(direct['per_target_per_configuration']),
            'cofold_final_per_setting': denominator, 'cofold_hit_fraction': rates},
            'GeoCycler_joint_diff_pp': geo, 'nominal_raw_per_method_not_pooled': counts,
            'FAR-DPO_JQ': jq}
