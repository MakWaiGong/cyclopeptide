"""Pure numerical summaries of already measured quantities. No structure IO."""
from math import comb, isfinite, sqrt
from statistics import mean, median


def check(condition, message):
    if not condition:
        raise ValueError(message)


def nonnegative(x, field):
    check(type(x) in (int, float) and 0 <= x <= 1e100 and isfinite(x),
          f'{field}: expected a finite, nonnegative number <= 1e100')
    return x


def scalar(x):
    check(type(x) in (int, float) and -1e100 <= x <= 1e100, 'invalid scalar')
    return x


def describe(values):
    """Preserve undefined estimates as null. Missing is never a zero error."""
    return {'n': len(values), 'mean': mean(values) if values else None,
            'median': median(values) if values else None}


def rms_from_distances(errors):
    """RMS of precomputed pointwise distances, not of coordinate components."""
    check(type(errors) is list and errors, 'expected a nonempty list of distances')
    return sqrt(mean(nonnegative(x, 'pointwise error') ** 2 for x in errors))


def compare_values(rows, methods, *, signed=False):
    """One value per independent unit and method; preserve missingness."""
    check(rows and methods and len(set(methods)) == len(methods), 'empty or duplicate series')
    for row in rows:
        check(set(row) == set(methods), 'method mismatch; use explicit null for missing')
        for value in row.values():
            if value is not None:
                scalar(value) if signed else nonnegative(value, 'error')
    common = [r for r in rows if None not in r.values()]
    summaries = {}
    for method in methods:
        full = [r[method] for r in rows if r[method] is not None]
        summaries[method] = {'coverage': len(full) / len(rows), 'observed': describe(full),
                             'common': describe([r[method] for r in common])}
    return {'n_eligible': len(rows), 'n_common': len(common), 'methods': summaries}


def compare_errors(rows, methods):
    """One row per case, one comparable error per method, possibly missing."""
    return compare_values(rows, methods)


def paired_difference(rows, left, right):
    """Legacy v1 calculation; positive differences mean larger error for the left column."""
    diff = [r[left] - r[right] for r in rows if r[left] is not None and r[right] is not None]
    n = len(diff)
    result = dict(describe(diff), left=left, right=right, left_lower=sum(d < 0 for d in diff),
                  ties=diff.count(0), right_lower=sum(d > 0 for d in diff), delete_one_range=None)
    if n > 1:
        total = sum(diff)
        result['delete_one_range'] = [(total - max(diff)) / (n - 1), (total - min(diff)) / (n - 1)]
    return result


def paired_difference_v2(rows, left, right):
    """Use stable leave-one-out extremes without changing the v1 result contract."""
    result = paired_difference(rows, left, right)
    if result['n'] > 1:
        diff = [r[left] - r[right] for r in rows if r[left] is not None and r[right] is not None]
        ordered = sorted(diff)
        result['delete_one_range'] = [mean(ordered[:-1]), mean(ordered[1:])]
    return result


def random_pass_at_k(n, hits, k):
    """Exact probability of any success in k draws without replacement."""
    check(all(type(v) is int for v in (n, hits, k)) and 0 <= hits <= n and 1 <= k <= n,
          'invalid pass@k counts')
    if n - hits < k:
        return 1.0
    total = comb(n, k)
    return (total - comb(n - hits, k)) / total


def coverage_matching(distances, threshold):
    """Rows = reference, columns = observation. No alignment or atom mapping is inferred."""
    nonnegative(threshold, 'threshold')
    check(type(distances) is list and distances and type(distances[0]) is list and distances[0],
          'expected a nonempty numerical distance matrix')
    size = len(distances[0])
    for row in distances:
        check(type(row) is list and len(row) == size, 'ragged distance matrix')
        for x in row:
            nonnegative(x, 'distance')
    reference = [min(row) for row in distances]
    observed = [min(col) for col in zip(*distances)]
    return {'n_reference': len(reference), 'n_observed': len(observed),
            'cov_r': mean(x <= threshold for x in reference), 'mat_r': mean(reference),
            'cov_p': mean(x <= threshold for x in observed), 'mat_p': mean(observed)}
