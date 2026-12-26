"""Descriptive mathematics for existing anonymous measurements. No model operations."""
from fractions import Fraction
from math import sqrt
from statistics import mean, stdev

from evaluation.src.metrics.metrics import check, scalar
from evaluation.src.validators.protocol import token


def _q(x):
    # Treat finite decimal measurements as written, not as binary-float ratios.
    return Fraction(str(scalar(x)))


def _fields(obj, keys):
    check(type(obj) is dict and set(obj) == set(keys), 'missing or unexpected fields')


def _count(n):
    check(type(n) is int and 0 <= n <= 10**15, 'expected nonnegative integer count')
    return n


def _strata(rows, lo, hi):
    check(type(rows) is dict and rows, 'expected nonempty strata')
    sizes, values = {}, {}
    for key, row in rows.items():
        check(token(key), 'invalid group label')
        _fields(row, ('n', 'mean'))
        sizes[key] = _count(row['n'])
        check(sizes[key] > 0, 'omit zero-support strata, do not supply a mean')
        values[key] = _q(row['mean'])
        if lo is not None:
            check(lo <= values[key] <= hi, 'mean outside declared outcome range')
    total = sum(sizes.values())
    return total, {k: Fraction(n, total) for k, n in sizes.items()}, values


def decompose(before, after, bounds):
    """Section 8: no common-set renormalization and no imputed counterfactuals."""
    lo = hi = None
    if bounds is not None:
        check(type(bounds) is list and len(bounds) == 2, 'expected [lower, upper]')
        lo, hi = map(_q, bounds)
        check(lo < hi, 'invalid outcome range')
    n0, p, x = _strata(before, lo, hi)
    n1, q, y = _strata(after, lo, hi)
    common = x.keys() & y.keys()
    left, right = x.keys() - common, y.keys() - common
    avg0 = sum(p[k] * x[k] for k in p)
    avg1 = sum(q[k] * y[k] for k in q)
    within = sum((p[k] + q[k]) * (y[k] - x[k]) / 2 for k in common)
    mix = sum((q[k] - p[k]) * (x[k] + y[k]) / 2 for k in common)
    lost = sum(p[k] * x[k] for k in left)
    added = sum(q[k] * y[k] for k in right)
    residual = avg1 - avg0 - within - mix - added + lost
    check(residual == 0, 'decomposition inconsistent')
    # Target population = after. Unknown before-means have only the given bounds.
    mass = sum(q[k] for k in right)
    base = avg1 - sum(q[k] * x[k] for k in common)
    interval = [float(base), float(base)] if mass == 0 else None
    if bounds is not None:
        interval = [float(base-mass*hi), float(base-mass*lo)]
    return dict(n_before=n0, n_after=n1, common_strata=len(common),
                support_equal=not left and not right, mean_before=float(avg0), mean_after=float(avg1),
                delta=float(avg1-avg0), within_common=float(within), mix_common=float(mix),
                before_only_mass=float(sum(p[k] for k in left)), after_only_mass=float(mass),
                support_residual=float(added-lost), arithmetic_residual=float(residual),
                after_standardized_bounds=interval)


def _effects(cells):
    _fields(cells, ('00', '10', '01', '11'))
    a, b, c, d = (_q(cells[k]) for k in ('00', '10', '01', '11'))
    ab = d - c - b + a
    return dict(simple_a=b-a, simple_b=c-a, interaction=ab,
                main_a=b-a+ab/2, main_b=c-a+ab/2, total=d-a)


def factorial(cells):
    """Section 9: four means identify contrasts, not paired uncertainty."""
    return {k: float(x) for k, x in _effects(cells).items()}


def paired_factorial(rows):
    """Use complete independent cases for every contrast and Wald intervals.

    Independence is a caller assumption, not established by case labels. The
    normal-approximation intervals are unadjusted and conditional on complete
    cases; they do not account for missingness or multiplicity.
    """
    check(type(rows) is dict and rows and all(map(token, rows)), 'expected keyed paired cases')
    data = []
    for row in rows.values():
        _fields(row, ('00', '10', '01', '11'))
        for value in row.values():
            if value is not None:
                scalar(value)
        if None not in row.values():
            data.append(_effects(row))
    n = len(data)
    effects = {k: float(mean(d[k] for d in data)) for k in data[0]} if n else None
    se = {k: stdev(d[k] for d in data)/sqrt(n) if n > 1 else None
          for k in ('main_a', 'main_b', 'interaction')}
    critical = 1.959963984540054
    intervals = {k: [effects[k] - critical * se[k], effects[k] + critical * se[k]]
                 if n > 1 else None for k in ('main_a', 'main_b')}
    return dict(planned=len(rows), paired=n, incomplete=len(rows)-n,
                effects=effects, interaction_se=se['interaction'],
                main_a_se=se['main_a'], main_b_se=se['main_b'],
                main_a_ci95=intervals['main_a'], main_b_ci95=intervals['main_b'],
                inference=dict(unit='independent_case_assumed', complete_cases_only=True,
                               ci95='normal_approximation_wald', multiplicity_adjusted=False))


def frechet(p, q):
    """Section 10: both marginals must refer to the same observation unit."""
    p, q = _q(p), _q(q)
    check(0 <= p <= 1 and 0 <= q <= 1, 'marginals must be fractions')
    return [float(max(0, p+q-1)), float(min(p, q))]


def joint_counts(planned, completed, a, b, both):
    """Counts on one common set. None = joint count not observed, not zero."""
    n, c, a, b = map(_count, (planned, completed, a, b))
    check(n > 0 and c <= n and max(a, b) <= c, 'invalid denominators')
    low, high = max(0, a+b-c), min(a, b)
    if both is not None:
        check(low <= _count(both) <= high, 'joint count inconsistent with margins')
        low = high = both
    known = low if low == high else None
    return dict(planned=n, completed=c, missing=n-c, completion=c/n, joint_observed=both,
                joint_count_bounds=[low, high], all_rate=known/n if known is not None else None,
                conditional_rate=known/c if c and known is not None else None,
                all_rate_bounds=[low/n, high/n], latent_rate_bounds=[low/n, (high+n-c)/n])


def risk_partition(groups):
    """Section 4: finite-sample squared risk when the prediction is constant per group."""
    check(type(groups) is dict and groups and all(map(token, groups)), 'invalid grouped measurements')
    risk = irreducible = deviation = n = 0
    for row in groups.values():
        _fields(row, ('values', 'prediction'))
        check(type(row['values']) is list and row['values'], 'empty measurement list')
        obs, f = list(map(_q, row['values'])), _q(row['prediction'])
        m = mean(obs)
        risk += sum((v-f)**2 for v in obs)
        irreducible += sum((v-m)**2 for v in obs)
        deviation += len(obs)*(m-f)**2
        n += len(obs)
    check(risk == irreducible + deviation, 'risk identity failed')
    return dict(n=n, mse=float(risk/n), within_variance=float(irreducible/n),
                mean_deviation=float(deviation/n))


def analyze(payload):
    """Anonymous scalar inputs only. No record identifiers are emitted."""
    _fields(payload, ('schema', 'evidence', 'analyses'))
    check(payload['schema'] == 'numeric-attribution/v1' and payload['evidence'] in
          ('synthetic', 'measured'), 'unsupported numerical attribution input')
    jobs = payload['analyses']
    functions = {'decompose': (decompose, ('before', 'after', 'bounds')),
                 'factorial': (factorial, ('cells',)), 'paired_factorial': (paired_factorial, ('rows',)),
                 'joint_counts': (joint_counts, ('planned', 'completed', 'a', 'b', 'both')),
                 'frechet': (frechet, ('p', 'q')), 'risk_partition': (risk_partition, ('groups',))}
    check(type(jobs) is dict and jobs and jobs.keys() <= functions.keys(), 'invalid analyses')
    result = {}
    for key in sorted(jobs):
        fn, fields = functions[key]
        _fields(jobs[key], fields)
        result[key] = fn(**jobs[key])
    return dict(schema='numeric-attribution-result/v1', evidence=payload['evidence'],
                model_runs=0, project_model_evaluated=False, analyses=result)


# Preserve the original lyt1 retrospective API.
from evaluation.src.aggregation.legacy_attribution import symmetric_decomposition, factorial_contrasts, pareto_indices
