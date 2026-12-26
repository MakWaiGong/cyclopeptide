"""Finite-sample identities for anonymous measurements, not model predictions."""
from fractions import Fraction
from math import fsum

from evaluation.src.aggregation.attribution import _fields, _q, decompose, joint_counts, risk_partition
from evaluation.src.metrics.metrics import check
from evaluation.src.validators.protocol import token


def vector_risk(groups):
    """Empirical E||U-f(W)||²; average over observations, not dimensions or groups."""
    check(type(groups) is dict and groups and all(map(token, groups)), 'invalid groups')
    dimension = None
    for group in groups.values():
        _fields(group, ('values', 'prediction'))
        obs, pred = group['values'], group['prediction']
        check(type(pred) is list and pred and type(obs) is list and obs, 'empty vector or sample')
        if dimension is None:
            dimension = len(pred)
        check(len(pred) == dimension and all(type(x) is list and len(x) == dimension for x in obs),
              'mismatched vector dimensions')
    # Each scalar partition checks its orthogonality identity with exact rationals.
    axes = [risk_partition({k: dict(values=[v[j] for v in g['values']], prediction=g['prediction'][j])
                            for k, g in groups.items()}) for j in range(dimension)]
    return dict(n=axes[0]['n'], dimension=dimension,
                **{key: fsum(row[key] for row in axes)
                   for key in ('mse', 'within_variance', 'mean_deviation')})


def symmetric_bounds(before, after, bounds=None):
    """Sharp marginal ranges for extensions of the symmetric decomposition (§8).

    If L and R are the two unmatched masses, the missing contribution to the
    within term is (support_residual + L*x - R*y)/2. The contribution to the
    mix term takes the opposite signs on x,y. No missing mean is imputed.
    These are identification regions under the supplied range, not CIs.
    """
    base = decompose(before, after, bounds)
    within, mix = base['within_common'], base['mix_common']
    if base['support_equal']:
        return dict(summary=base, within=[within, within], mix=[mix, mix])
    if bounds is None:
        return dict(summary=base, within=None, mix=None)
    lo, hi = map(_q, bounds)
    # Keep unmatched *contributions* exact until the final conversion, even
    # when a tiny missing mass is multiplied by a large outcome bound.
    def unmatched(source, other, n):
        rows = [v for k, v in source.items() if k not in other]
        mass = Fraction(sum(v['n'] for v in rows), n)
        contribution = sum((Fraction(v['n'], n) * _q(v['mean']) for v in rows), Fraction())
        return mass, contribution

    left, lost = unmatched(before, after, base['n_before'])
    right, added = unmatched(after, before, base['n_after'])
    residual = added - lost
    lower, upper = left*lo - right*hi, left*hi - right*lo
    return dict(summary=base,
                within=[within + float((residual + v)/2) for v in (lower, upper)],
                mix=[mix + float((residual - v)/2) for v in (upper, lower)])


def paired_binary(planned, completed, a, b, both):
    """Paired binary observations only. No inferred table when the joint count is absent."""
    joint = joint_counts(planned, completed, a, b, both)
    check(both is not None, 'need the observed joint count')
    only_a, only_b = a - both, b - both
    discordant = only_a + only_b
    # Exact conditional McNemar test, doubled smaller tail, no mid-p correction.
    # The budget protects this small-table routine from unbounded integer sums.
    check(discordant <= 10000, 'too many discordant pairs for exact enumeration')
    p = None
    if discordant:
        tail = term = 1
        for i in range(1, min(only_a, only_b) + 1):
            term = term * (discordant - i + 1) // i
            tail += term
        p = min(1.0, 2 * tail / (1 << discordant))
    return dict(joint=joint, only_a=only_a, only_b=only_b, neither=completed-a-b+both,
                discordant=discordant, difference_a_minus_b=(a-b)/completed if completed else None,
                exact_two_sided_p=p)
