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
