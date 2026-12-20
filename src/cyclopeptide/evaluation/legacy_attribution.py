"""Retrospective statistics on frozen observations; no generation or search."""
from collections import defaultdict
from math import fsum, isfinite


def _mean(values):
    a = tuple(float(v) for v in values)
    if not a or not all(map(isfinite, a)):
        raise ValueError("expected non-empty finite observations")
    return fsum(a) / len(a)


def symmetric_decomposition(before, after):
    """Give identities mass proportional to their observed row counts.

    Each input is a sequence of (identity, scalar outcome). Refuse unequal
    supports: a missing conditional mean cannot be imputed as zero.
    """
    def grouped(rows):
        groups = defaultdict(list)
        for key, value in rows:
            groups[key].append(value)
        total = sum(map(len, groups.values()))
        if not total:
            raise ValueError("both conditions need observations")
        return {k: (len(v) / total, _mean(v)) for k, v in groups.items()}

    a, b = grouped(before), grouped(after)
    if a.keys() != b.keys():
        raise ValueError("unequal identity support; report coverage separately")
    by_identity = {}
    for key, (p0, m0) in a.items():
        p1, m1 = b[key]
        by_identity[key] = {
            "p0": p0, "p1": p1, "m0": m0, "m1": m1,
            "within": (p0 + p1) * (m1 - m0) / 2,
            "mix": (p1 - p0) * (m0 + m1) / 2,
        }
    mu0 = fsum(p * m for p, m in a.values())
    mu1 = fsum(p * m for p, m in b.values())
    return dict(mu0=mu0, mu1=mu1, delta=mu1-mu0, by_identity=by_identity,
                within=fsum(x["within"] for x in by_identity.values()),
                mix=fsum(x["mix"] for x in by_identity.values()))


def factorial_contrasts(rows):
    """Each row is the four outcomes for the SAME unit: 00, 10, 01, 11."""
    rows = tuple(tuple(float(x) for x in row) for row in rows)
    if not rows or any(len(row) != 4 for row in rows):
        raise ValueError("expected one complete 00/10/01/11 row per unit")
    baseline, only_a, only_b, both = map(_mean, zip(*rows))
    return dict(n=len(rows), means=dict(zip(("00", "10", "01", "11"),
                                           (baseline, only_a, only_b, both))),
                beta0=baseline, beta_a=only_a-baseline, beta_b=only_b-baseline,
                interaction=_mean(d-c-b+a for a, b, c, d in rows))


def pareto_indices(scores):
    """Non-dominated row indices for two maximized scores; retain exact ties."""
    values = tuple(tuple(float(x) for x in s) for s in scores)
    if any(len(s) != 2 or not all(isfinite(x) and 0 <= x <= 1 for x in s)
           for s in values):
        raise ValueError("expected pairs of finite scores on [0,1]")
    return tuple(i for i, (x, y) in enumerate(values)
                 if not any(a >= x and b >= y and (a > x or b > y)
                            for a, b in values))
