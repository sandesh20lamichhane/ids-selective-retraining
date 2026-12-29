"""CUSUM of monitored errors against ADWIN at the same label cost (design/PLAN_73_77.md, notebook 74). Synthetic errors only.

A monitored row costs 10 (missed attack), 1 (false alarm) or 0. CUSUM: S = max(0, S + cost - (c0 + shift / 2)), alarm at S > h.
c0 = mean cost per row expected from the training rows, shift = 0.1 (one attack in five missed, at 5% attacks).
h = 95% quantile of the largest S over 30 windows without any change, simulated from the same expected errors. No other tuning.
'baseline off': the true false-alarm rate is higher than expected, as in Kitsune. Usage: python cusum_74.py out.csv
"""
import itertools, sys
import numpy as np, pandas as pd

def costs(rng, n, m, missed, fa, prevalence=0.05):
    """(n runs, windows, m rows); `missed` has one value per window"""
    att = rng.random((n, len(missed), m)) < prevalence
    return np.where(att, 10.0 * (rng.random(att.shape) < np.asarray(missed)[None, :, None]), 1.0 * (rng.random(att.shape) < fa))

def path(c, k):
    """largest S reached in every window"""
    n, w, m = c.shape; S = np.zeros(n); out = np.zeros((n, w))
    for t in range(w):
        for j in range(m):
            S = np.maximum(0, S + c[:, t, j] - k); out[:, t] = np.maximum(out[:, t], S)
    return out

rows, rng, N, SHIFT = [], np.random.default_rng(741), 4000, 0.1
for m, (fa_expected, fa_true) in itertools.product((25, 34, 50), ((0.0, 0.0), (0.02, 0.02), (0.0, 0.02), (0.02, 0.13))):
    c0 = 0.05 * 10 * 0.01 + 0.95 * fa_expected; k = c0 + SHIFT / 2
    h = np.quantile(path(costs(rng, N, m, [0.01] * 30, fa_expected), k).max(1), 0.95)
    for after in (0.01, 0.2, 0.4, 0.8):
        p = path(costs(rng, N, m, [0.01] * 10 + [after] * 10, fa_true), k) > h
        ok = ~p[:, :10].any(1); q = p[ok][:, 10:]; hit = q.any(1)
        rows.append(dict(labels_per_window=m, labels_in_30_windows=30 * m, fa_expected=fa_expected, fa_true=fa_true, missed_after_arrival=after, h=round(h, 2),
                         alarm_in_quiet=1 - ok.mean(), detected_if_quiet_was_quiet=hit.mean() if ok.any() else np.nan, median_delay=np.median(q[hit].argmax(1)) if hit.any() else np.nan))
D = pd.DataFrame(rows); D.to_csv(sys.argv[1], index=False); print(D.round(2).to_string(index=False))
