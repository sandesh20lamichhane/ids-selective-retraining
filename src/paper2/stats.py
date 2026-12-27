"""Exact signed-rank tests and Hodges-Lehmann intervals for Paper 2 (PREREG_45 section 3a).

Input rule
* Integers and fractions.Fraction values are used exactly. H1 and the other cost comparisons pass exact values,
  built from integer weighted-error counts with `cost_differences`, so equal differences stay tied.
* Floats (for example S1's balanced-accuracy differences) are rounded to 12 decimal places, symmetrically for both
  signs, before zeros and tied magnitudes are identified.
* NaN or infinite values raise ValueError. Undefined diagnostic values must be removed, and counted, before the call.

Signed-rank test (signed_rank_exact)
* n = number of observed values (zeros included); m = number of non-zero values.
* Zeros are dropped; the m non-zero |d| get average ranks for ties; all 2**m sign patterns are enumerated.
* One-sided p = share of patterns with positive-rank sum >= observed ('greater') or <= observed ('less');
  two-sided p = min(1, 2 * smaller one-sided p).
* m = 0 and n > 0: p = 1. n = 0: unavailable (p is None).
* Attainable floor: 2**-m one-sided, min(1, 2**(1-m)) two-sided.

Hodges-Lehmann (hodges_lehmann_exact)
* Estimate and interval from the Walsh averages of all n values, zeros included.
* Interval [W_(k), W_(M-k+1)], k the largest integer with P(W+ <= k-1) <= (1-conf)/2 under the exact no-ties
  null for n. 'reference_coverage' = 1 - 2 P(W+ <= k-1) is the no-ties reference coverage; it is not guaranteed
  when values tie. n <= 5 at 95%: no interval (ci is None).
"""
from fractions import Fraction
from itertools import product
from numbers import Integral, Rational

import numpy as np

DECIMALS = 12


def _canonical(d):
    vals = list(d)
    if all(isinstance(v, (Integral, Rational)) and not isinstance(v, bool) for v in vals):
        return [Fraction(v) for v in vals]
    arr = np.asarray(vals, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError('non-finite value passed to an exact test; remove undefined values first and count them')
    # symmetric rounding: round |x| and restore the sign, so +x and -x always get the same magnitude
    return [Fraction(round(abs(float(x)), DECIMALS)).limit_denominator(10 ** DECIMALS) * (1 if x >= 0 else -1)
            for x in arr]


def _average_ranks(mags):
    order = sorted(range(len(mags)), key=lambda i: mags[i])
    ranks = [0.0] * len(mags); i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and mags[order[j + 1]] == mags[order[i]]:
            j += 1
        for t in range(i, j + 1):
            ranks[order[t]] = (i + j) / 2 + 1
        i = j + 1
    return np.array(ranks)


def cost_differences(num_a, num_b, flows_per_stream=60_000):
    """Exact per-dataset differences (a - b) in cost units from integer weighted-error totals (10*FN + FP).

    num_a, num_b: dict dataset -> list of per-stream integer totals (same streams in both, in the same order).
    Returns dict dataset -> Fraction(sum(a) - sum(b), n_streams * flows_per_stream).
    """
    out = {}
    for ds in num_a:
        a, b = num_a[ds], num_b[ds]
        assert len(a) == len(b) and all(isinstance(x, Integral) for x in list(a) + list(b)), ds
        out[ds] = Fraction(int(sum(a)) - int(sum(b)), len(a) * flows_per_stream)
    return out


def signed_rank_exact(d, alternative='greater'):
    vals = _canonical(d)
    n = len(vals)
    nz = [v for v in vals if v != 0]
    m = len(nz)
    floor = (min(1.0, 2.0 ** (1 - m)) if alternative == 'two-sided' else 2.0 ** -m) if n else None
    base = dict(n=n, m=m, n_zero=n - m, p_floor=floor, alternative=alternative)
    if n == 0:
        return dict(base, p=None, w_plus=None)
    if m == 0:
        return dict(base, p=1.0, w_plus=0.0)
    r = _average_ranks([abs(v) for v in nz])
    w_obs = float(r[[v > 0 for v in nz]].sum())
    sums = np.array([float(np.dot(s, r)) for s in product((0, 1), repeat=m)])
    eps = 1e-9
    ge, le = float(np.mean(sums >= w_obs - eps)), float(np.mean(sums <= w_obs + eps))
    p = {'greater': ge, 'less': le, 'two-sided': min(1.0, 2 * min(ge, le))}[alternative]
    return dict(base, p=p, w_plus=w_obs)


def _null_cdf(n):
    """P(W+ <= w), w = 0..n(n+1)/2, exact no-ties null distribution for n values."""
    M = n * (n + 1) // 2
    counts = np.zeros(M + 1, dtype=np.int64); counts[0] = 1
    for r in range(1, n + 1):
        counts[r:] = counts[r:] + counts[:-r].copy()
    return np.cumsum(counts) / 2 ** n


def hodges_lehmann_exact(d, conf=0.95):
    vals = _canonical(d)
    n = len(vals)
    if n == 0:
        return dict(hl=None, ci=None, reference_coverage=None, n=0)
    walsh = sorted((vals[i] + vals[j]) / 2 for i in range(n) for j in range(i, n)); M = len(walsh)
    mid = M // 2
    est = float(walsh[mid]) if M % 2 else float((walsh[mid - 1] + walsh[mid]) / 2)
    cdf = _null_cdf(n); a = (1 - conf) / 2
    ok = np.nonzero(cdf <= a + 1e-12)[0]
    if len(ok) == 0:
        return dict(hl=est, ci=None, reference_coverage=None, n=n)
    k = int(ok[-1]) + 1
    return dict(hl=est, ci=(float(walsh[k - 1]), float(walsh[M - k])),
                reference_coverage=float(1 - 2 * cdf[k - 1]), n=n)
