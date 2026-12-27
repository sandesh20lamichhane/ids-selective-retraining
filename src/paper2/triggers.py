"""Drift triggers for Paper 2 (notebook 44 diagnostics, notebook 45 main experiment).

Three triggers share everything except the score and the calibration windows (design/DIAG_44.md):

- T0, original v3:  score = mean of per-feature KS statistics; threshold calibrated on benign-only windows.
- T1, recalibrated: score = mean of per-feature KS statistics; threshold calibrated on windows that copy the quiet
                    traffic mix (benign calibration rows plus seen-family rows from the warm-up data, at the stream's
                    attack prevalence). Primary trigger.
- T2, sensitive:    score = mean of the k largest per-feature KS statistics, k = max(3, ceil(0.10 * p)), capped at p;
                    calibration as T1. Secondary trigger.

Common to all three: the reference starts as the warm-up benign rows; a trigger fires after `k_persist` (2)
consecutive windows above the threshold; after a fire the reference moves to the window that fired (notebook 26 v3).
Threshold = max(largest score over disjoint calibration windows, the 0.999 quantile of 200 random calibration
windows), as in `src.adaptation.trigger_v3.tau_v3`.
Calibration uses only data available before monitoring starts: the benign calibration pool and the warm-up rows.
Missing values are filled with the warm-up medians (`fill`) before any KS statistic is computed.
The trigger never sees labels and never sees the classifier, so its fires do not depend on any retraining policy.
"""
from __future__ import annotations
import math
import warnings
import numpy as np



def per_feature_ks(reference, window):
    """Per-feature two-sample KS statistics, identical to scipy.stats.ks_2samp(...).statistic feature by feature
    (as in src.monitoring.ks_monitor.per_feature_ks), but without computing p-values, in float64 throughout. scipy's
    exact p-value was what made notebook 44 run 2 slow; the statistic does not depend on the p-value method. Some
    scipy versions return the statistic in float32 for float32 input, so results agree with scipy to ~1e-7."""
    R = np.sort(np.asarray(reference, dtype=np.float64), axis=0)
    W = np.sort(np.asarray(window, dtype=np.float64), axis=0)
    n1, n2 = R.shape[0], W.shape[0]
    out = np.empty(R.shape[1])
    for j in range(R.shape[1]):
        a, b = R[:, j], W[:, j]
        allv = np.concatenate([a, b])
        cdf1 = np.searchsorted(a, allv, side='right') / n1               # full float64 precision throughout
        cdf2 = np.searchsorted(b, allv, side='right') / n2
        out[j] = np.max(np.abs(cdf1 - cdf2))
    return np.nan_to_num(out)

TRIGGERS = {
    'T0': dict(score='mean', calibration='benign'),
    'T1': dict(score='mean', calibration='matched'),
    'T2': dict(score='topk', calibration='matched'),
}


def warmup_medians(warm_X):
    """Per-feature medians of the warm-up rows, ignoring NaN; 0 only for a feature that is NaN in every warm-up row.
    (Corrected 2026-12-27: the earlier version returned 0 for every feature whenever the warm-up had no NaN at all,
    so a NaN appearing later in the stream was filled with 0 instead of the warm-up median.)"""
    X = np.asarray(warm_X, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)              # an all-NaN feature gives NaN, set to 0 below
        med = np.nanmedian(X, axis=0) if np.isnan(X).any() else np.median(X, axis=0)
    return np.nan_to_num(med).astype(np.float32)


def fill(X, med):
    X = np.asarray(X, dtype=np.float32)
    return np.where(np.isnan(X), med, X) if np.isnan(X).any() else X


def top_k(p):
    """Number of features averaged by T2: 10% of the features, rounded up, at least 3, at most p."""
    return int(min(p, max(3, math.ceil(0.10 * p))))


def window_score(feature_ks, kind):
    f = np.asarray(feature_ks, dtype=float)
    if kind == 'mean':
        return float(f.mean())
    if kind == 'topk':
        k = top_k(len(f))
        return float(np.sort(f)[-k:].mean())
    raise ValueError(kind)


def calibration_windows(cal_benign, seen_rows, window_size, prevalence, matched, seed):
    """Disjoint calibration windows, and a sampler for random ones.

    benign-only (T0): contiguous slices of the calibration pool, as in tau_v3.
    matched (T1, T2): each window = (window_size - n_att) calibration benign rows + n_att warm-up seen-family rows,
    n_att = round(prevalence * window_size). Benign rows are disjoint across the disjoint windows; seen rows are
    disjoint across them while the warm-up seen rows last, then drawn again in a new random order (reported).
    """
    cal_benign = np.asarray(cal_benign)
    rng = np.random.default_rng(seed)
    if not matched:
        disjoint = [cal_benign[a:a + window_size] for a in range(0, len(cal_benign) - window_size + 1, window_size)]
        def draw():
            return cal_benign[rng.choice(len(cal_benign), size=window_size, replace=False)]
        return disjoint, draw, 0
    seen_rows = np.asarray(seen_rows)
    n_att = int(round(prevalence * window_size)); n_ben = window_size - n_att
    assert 0 < n_att <= len(seen_rows), 'not enough warm-up seen-family rows for one calibration window'
    n_win = len(cal_benign) // n_ben
    order = np.concatenate([rng.permutation(len(seen_rows)) for _ in range(math.ceil(n_win * n_att / len(seen_rows)))])
    disjoint = [np.vstack([cal_benign[i * n_ben:(i + 1) * n_ben], seen_rows[order[i * n_att:(i + 1) * n_att]]])
                for i in range(n_win)]
    reuse = max(0, n_win * n_att - len(seen_rows))
    def draw():
        return np.vstack([cal_benign[rng.choice(len(cal_benign), size=n_ben, replace=False)],
                          seen_rows[rng.choice(len(seen_rows), size=n_att, replace=False)]])
    return disjoint, draw, reuse


def calibrate(reference, cal_benign, seen_rows, window_size, prevalence, trigger, *, n_perm=200, perm_q=0.999, seed=42):
    cfg = TRIGGERS[trigger]
    disjoint, draw, reuse = calibration_windows(cal_benign, seen_rows, window_size, prevalence,
                                                cfg['calibration'] == 'matched', seed)
    d = [window_score(per_feature_ks(reference, w), cfg['score']) for w in disjoint]
    p = [window_score(per_feature_ks(reference, draw()), cfg['score']) for _ in range(n_perm)]
    t_d, t_p = max(d), float(np.quantile(p, perm_q))
    return dict(trigger=trigger, tau_eff=max(t_d, t_p), tau_disjoint=t_d, tau_perm=t_p, n_disjoint=len(d),
                disjoint_mean=float(np.mean(d)), perm_mean=float(np.mean(p)),
                seen_rows_reused=reuse, k=top_k(np.asarray(reference).shape[1]) if cfg['score'] == 'topk' else None)


def run_trigger(reference0, windows, tau, trigger, *, k_persist=2, n_purchases=5, last_purchase_window=None):
    """Replay the trigger over the monitored windows (already filled). Model-free and label-free.

    A fire buys labels only while purchases remain and t <= last_purchase_window (a purchase after that window
    could not change any evaluated prediction). Returns per-window scores, exceedances, fires and purchases.
    """
    kind = TRIGGERS[trigger]['score']
    last = len(windows) - 2 if last_purchase_window is None else last_purchase_window
    ref, streak, left = reference0, 0, n_purchases
    scores, exceed, fires, buys, fks = [], [], [], [], []
    for t, W in enumerate(windows):
        f = per_feature_ks(ref, W); s = window_score(f, kind); e = s > tau
        streak = streak + 1 if e else 0
        if streak >= k_persist:
            fires.append(t); streak = 0; ref = W
            if left > 0 and t <= last:
                buys.append(t); left -= 1
        scores.append(s); exceed.append(bool(e)); fks.append(np.asarray(f, dtype=np.float32))
    return dict(scores=scores, exceed=exceed, fires=fires, purchases=buys, feature_ks=fks)
