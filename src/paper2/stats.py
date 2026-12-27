"""Exact Wilcoxon signed-rank test by exhaustive sign enumeration (PREREG_45 section 3a).

Rule used for H1, S1-S5 and every descriptive signed-rank test in Paper 2:
* zero differences are dropped (|d| <= 1e-12), giving n' non-zero values;
* the non-zero |d| are ranked, tied values get their average rank;
* all 2**n' sign patterns over those ranks are enumerated; the one-sided p is the share of patterns whose
  positive-rank sum is >= the observed one ('greater'), or <= ('less'); two-sided p = min(1, 2 * smaller side);
* n' = 0 gives p = 1; the attainable floor is 1 / 2**n' (one-sided) and is returned with the result.
"""
from itertools import product

import numpy as np
from scipy.stats import rankdata

ZERO_TOL = 1e-12


def signed_rank_exact(d, alternative='greater'):
    d = np.asarray(d, dtype=np.float64)
    nz = d[np.abs(d) > ZERO_TOL]
    n = len(nz)
    if n == 0:
        return dict(p=1.0, n_nonzero=0, n_zero=len(d), p_floor=1.0, w_plus=0.0)
    r = rankdata(np.abs(nz))                      # average ranks for ties
    w_obs = float(r[nz > 0].sum())
    sums = np.array([float(np.dot(s, r)) for s in product((0, 1), repeat=n)])
    eps = 1e-9
    ge, le = float(np.mean(sums >= w_obs - eps)), float(np.mean(sums <= w_obs + eps))
    p = {'greater': ge, 'less': le, 'two-sided': min(1.0, 2 * min(ge, le))}[alternative]
    return dict(p=p, n_nonzero=n, n_zero=len(d) - n, p_floor=1 / 2 ** n, w_plus=w_obs)


def _null_cdf(n):
    """P(W+ <= w) for w = 0..n(n+1)/2 under the exact no-ties null distribution with n values."""
    M = n * (n + 1) // 2
    counts = np.zeros(M + 1, dtype=np.int64); counts[0] = 1
    for r in range(1, n + 1):
        counts[r:] = counts[r:] + counts[:-r].copy()
    return np.cumsum(counts) / 2 ** n


def hodges_lehmann_exact(d, conf=0.95):
    """Hodges-Lehmann shift and exact CI from the Walsh averages of ALL values (zeros kept; PREREG_45 section 3a).

    The CI is [W_(k), W_(M-k+1)] over the M = n(n+1)/2 sorted Walsh averages, with k the largest integer such that
    P(W+ <= k-1) <= (1-conf)/2 under the exact no-ties null for n. Achieved coverage = 1 - 2 P(W+ <= k-1).
    If no k >= 1 exists (n <= 5 at 95%), the CI is unavailable (None) and harm cannot be declared.
    """
    d = np.asarray(d, dtype=np.float64); n = len(d)
    i, j = np.triu_indices(n)
    walsh = np.sort((d[i] + d[j]) / 2); M = len(walsh)
    est = float(np.median(walsh))
    cdf = _null_cdf(n); a = (1 - conf) / 2
    ok = np.nonzero(cdf <= a + 1e-12)[0]          # values w with P(W+ <= w) <= a
    if len(ok) == 0:
        return dict(hl=est, ci=None, coverage=None, n=n)
    k = int(ok[-1]) + 1
    return dict(hl=est, ci=(float(walsh[k - 1]), float(walsh[M - k])), coverage=float(1 - 2 * cdf[k - 1]), n=n)
