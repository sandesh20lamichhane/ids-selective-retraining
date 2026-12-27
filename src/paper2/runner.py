"""Policy runner for Paper 2 (notebooks 43-45), written to design/DESIGN_42.md.

One stream = warm-up rows (benign + seen family), 30 monitored windows (10 quiet, 20 drift), and a benign
calibration pool shared by the dataset. Every policy starts from the same warm-up detector, scores every window
before it may retrain on that window's labels, and differs only in WHEN it retrains and WHICH labels it keeps.

Policies
- frozen: never retrains.
- triggered: v3 KS trigger (benign warm-up reference, tau from `tau_v3`, fires after `k_persist` consecutive
  exceedances, the reference moves to the window that fired, as in notebook 26 v3). At a fire it buys `per_retrain`
  labels drawn uniformly from the window just seen.
- periodic: the same number of retrains as the triggered run of the same stream, at evenly spaced windows
  (window round((j+1)*30/(n+1)) - 1, j = 0..n-1).
- random_time: the same number of retrains at windows drawn uniformly without replacement (seeded).
- periodic_fixed: a schedule fixed in advance, without any information from the stream: retrain at the end of
  every `fixed_every`-th window (default 6: windows 5, 11, 17, 23, 29) until the label budget is used.
- full_cumulative: retrains after every window on all of that window's labels (reference for secondary S1).
Optional `masks` (one boolean array per window) give a second set of counts on a subset of rows (for example rows
whose feature vector does not occur in the warm-up data), reported as tp_u/fp_u/fn_u/tn_u.
Memory: 'accumulate' = warm-up + all purchased labels; 'replace' = warm-up + the newest purchase only.
Total labels per stream are capped by `budget` (default 2,500 = 5 retrains of 500).
Labels can arrive `delay` windows late: a purchase made at window t is used to retrain at the end of window t+delay.
Missing values (from +/-inf) are filled with medians of the current training data, refitted at every retrain.
"""
from __future__ import annotations
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.adaptation.trigger_v3 import tau_v3
from src.monitoring.ks_monitor import per_feature_ks

RF_KW = dict(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
N_QUIET, N_DRIFT = 10, 20
FN_COST, FP_COST = 10, 1


class Detector:
    """Random forest with training-median imputation."""

    def __init__(self, X, y, rf_kw=None):
        X = np.asarray(X, dtype=np.float32)
        med = np.nanmedian(X, axis=0) if np.isnan(X).any() else np.zeros(X.shape[1], np.float32)
        self.med = np.nan_to_num(med)
        t = time.time()
        self.rf = RandomForestClassifier(**(rf_kw or RF_KW)).fit(self._fill(X), np.asarray(y))
        self.fit_s = time.time() - t

    def _fill(self, X):
        X = np.asarray(X, dtype=np.float32)
        if np.isnan(X).any():
            X = np.where(np.isnan(X), self.med, X)
        return X

    def predict(self, X):
        return self.rf.predict(self._fill(X))


def ks_score(reference, window):
    r = np.nan_to_num(np.asarray(reference, dtype=np.float32))
    w = np.nan_to_num(np.asarray(window, dtype=np.float32))
    return float(per_feature_ks(r, w).mean())


def calibrate_tau(warm_benign, cal_pool, window_size, seed=42, n_perm=200, perm_q=0.999):
    return tau_v3(np.nan_to_num(warm_benign), np.nan_to_num(cal_pool), [], window_size,
                  n_perm=n_perm, perm_q=perm_q, seed=seed)


def periodic_windows(n, n_windows=N_QUIET + N_DRIFT):
    return sorted({int(round((j + 1) * n_windows / (n + 1))) - 1 for j in range(n)})


def run_policy(policy, Xw, yw, windows, det0, warm_X, warm_y, *, tau=None, warm_benign=None,
               retrain_at=None, per_retrain=500, budget=2_500, memory='accumulate', delay=0,
               k_persist=2, seed=42, rf_kw=None, fixed_every=6, masks=None):
    """Replay one stream under one policy.

    Xw, yw: list of 30 window arrays. windows: unused placeholder kept for symmetry (None).
    retrain_at: list of window indices (periodic / random_time); ignored for triggered / frozen / full_cumulative.
    Returns dict(per_window=[...], fires=[...], retrain_windows=[...], labels=int, fit_s=float).
    """
    rng = np.random.default_rng(seed)
    cur = det0
    mem_X, mem_y = [], []
    pending = []                          # (due_window, X_batch, y_batch)
    labels_left = budget if policy != 'full_cumulative' else np.inf
    ref = warm_benign
    streak = 0
    rows, fires, retrains = [], [], []
    fit_s = 0.0
    for t, (X, y) in enumerate(zip(Xw, yw)):
        pred = cur.predict(X)
        tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
        score, exceed, buy = np.nan, False, False
        if policy == 'triggered':
            score = ks_score(ref, X); exceed = score > tau
            streak = streak + 1 if exceed else 0
            if streak >= k_persist:
                fires.append(t); streak = 0; ref = X
                buy = labels_left >= per_retrain
        elif policy in ('periodic', 'random_time'):
            buy = t in set(retrain_at) and labels_left >= per_retrain
        elif policy == 'periodic_fixed':
            buy = (t + 1) % fixed_every == 0 and labels_left >= per_retrain
        elif policy == 'full_cumulative':
            buy = True
        spent = 0
        if buy:
            k = len(X) if policy == 'full_cumulative' else per_retrain
            idx = rng.choice(len(X), size=k, replace=False)
            pending.append((t + delay, X[idx], y[idx])); spent = k
            labels_left -= k
        retrained, rt = False, 0.0
        due = [p for p in pending if p[0] == t]
        if due:
            pending = [p for p in pending if p[0] != t]
            for _, bx, by in due:
                if memory == 'replace':
                    mem_X, mem_y = [bx], [by]
                else:
                    mem_X.append(bx); mem_y.append(by)
            cur = Detector(np.concatenate([warm_X] + mem_X), np.concatenate([warm_y] + mem_y), rf_kw)
            rt = cur.fit_s; fit_s += rt; retrained = True; retrains.append(t)
        row = dict(window=t, tp=tp, fp=fp, fn=fn, tn=tn, labels=spent, retrained=retrained, fit_s=rt,
                   score=score, exceed=exceed)
        if masks is not None:
            m = np.asarray(masks[t], bool); pm, ym = pred[m], y[m]
            row.update(tp_u=int(((pm == 1) & (ym == 1)).sum()), fp_u=int(((pm == 1) & (ym == 0)).sum()),
                       fn_u=int(((pm == 0) & (ym == 1)).sum()), tn_u=int(((pm == 0) & (ym == 0)).sum()))
        rows.append(row)
    return dict(policy=policy, per_window=rows, fires=fires, retrain_windows=retrains,
                labels=int(sum(r['labels'] for r in rows)), fit_s=fit_s)


def summarize(run, onset_windows=(N_QUIET, N_QUIET + N_DRIFT // 2), recall_target=0.8, cap=10, budget=2_500):
    """Per-stream outcomes (DESIGN_42.md section 4)."""
    W = run['per_window']
    def agg(sel, sfx=''):
        tp = sum(W[i]['tp' + sfx] for i in sel); fp = sum(W[i]['fp' + sfx] for i in sel)
        fn = sum(W[i]['fn' + sfx] for i in sel); tn = sum(W[i]['tn' + sfx] for i in sel)
        n = tp + fp + fn + tn; P = tp + fn; N = tn + fp
        rec = tp / P if P else np.nan; spec = tn / N if N else np.nan
        if n == 0:
            return dict(cost=np.nan, bal_acc=np.nan, recall=np.nan, fa_per_10k_benign=np.nan,
                        miss_per_1k_attack=np.nan, cost_1_1=np.nan, cost_100_1=np.nan, rows=0)
        return dict(rows=n, cost=(FN_COST * fn + FP_COST * fp) / n, bal_acc=(rec + spec) / 2, recall=rec,
                    fa_per_10k_benign=1e4 * fp / N if N else np.nan, miss_per_1k_attack=1e3 * fn / P if P else np.nan,
                    cost_1_1=(fn + fp) / n, cost_100_1=(100 * fn + fp) / n)
    allw = list(range(len(W))); drift = [i for i in allw if i >= N_QUIET]
    no_onset = [i for i in allw if i not in onset_windows]
    out = {f'all_{k}': v for k, v in agg(allw).items()}
    out.update({f'drift_{k}': v for k, v in agg(drift).items()})
    out.update({f'noonset_{k}': v for k, v in agg(no_onset).items()})
    if 'tp_u' in W[0]:
        out.update({f'unseen_{k}': v for k, v in agg(allw, '_u').items()})
    for name, o in zip(('A', 'B'), onset_windows):
        delay = cap
        for d in range(cap):
            i = o + d
            if i < len(W):
                P = W[i]['tp'] + W[i]['fn']
                if P and W[i]['tp'] / P >= recall_target:
                    delay = d; break
        out[f'recovery_delay_{name}'] = delay
    out.update(labels=run['labels'], unused_budget=(budget - run['labels']) if run['policy'] != 'full_cumulative' else 0,
               retrains=len(run['retrain_windows']), fit_s=run['fit_s'],
               fires=len(run['fires']), quiet_false_fires=sum(1 for f in run['fires'] if f < N_QUIET))
    return out


def assemble(S, X, fam, stream, row_hash=None):
    """Arrays for one stream from a notebook-42 index table S (columns stream, segment, window, row, family).
    With row_hash (one hash per row of X), also a mask per window: rows whose vector does not occur in warm-up."""
    X = np.asarray(X, dtype=np.float32)
    s = S[S.stream == stream]
    w = s[s.segment == 'warmup']
    warm_X = X[w.row.to_numpy()]; warm_y = (w.family.to_numpy() != 'benign').astype(int)
    warm_benign = warm_X[warm_y == 0]
    cal = S[S.segment == 'calibration'].row.to_numpy()
    Xw, yw = [], []
    for t in range(N_QUIET + N_DRIFT):
        r = s[s.window == t]
        Xw.append(X[r.row.to_numpy()]); yw.append((r.family.to_numpy() != 'benign').astype(int))
    assert all(len(a) == len(Xw[0]) for a in Xw), 'windows differ in size'
    out = dict(warm_X=warm_X, warm_y=warm_y, warm_benign=warm_benign, cal_pool=X[cal], Xw=Xw, yw=yw)
    if row_hash is not None:
        seen = set(np.asarray(row_hash)[w.row.to_numpy()].tolist())
        out['unseen'] = [~np.isin(np.asarray(row_hash)[s[s.window == t].row.to_numpy()], list(seen))
                         for t in range(N_QUIET + N_DRIFT)]
    return out


def run_stream(A, *, seed=42, per_retrain=500, budget=2_500, delay=0, policies=None, rf_kw=None, fixed_every=6):
    """All policies on one assembled stream. Periodic and random-time copy the triggered run's retrain count."""
    policies = policies or ['frozen', 'triggered', 'periodic', 'periodic_fixed', 'random_time', 'triggered_replace',
                            'full_cumulative']
    t0 = time.time()
    det0 = Detector(A['warm_X'], A['warm_y'], rf_kw)
    cal = calibrate_tau(A['warm_benign'], A['cal_pool'], len(A['Xw'][0]), seed=seed)
    common = dict(det0=det0, warm_X=A['warm_X'], warm_y=A['warm_y'], tau=cal['tau_eff'], warm_benign=A['warm_benign'],
                  per_retrain=per_retrain, budget=budget, delay=delay, seed=seed, rf_kw=rf_kw,
                  fixed_every=fixed_every, masks=A.get('unseen'))
    runs = {}
    trig = run_policy('triggered', A['Xw'], A['yw'], None, **common)
    runs['triggered'] = trig
    n_bought = trig['labels'] // per_retrain
    for p in policies:
        if p in runs:
            continue
        if p == 'periodic':
            runs[p] = run_policy('periodic', A['Xw'], A['yw'], None, retrain_at=periodic_windows(n_bought), **common)
        elif p == 'random_time':
            rt = sorted(np.random.default_rng(seed + 1).choice(len(A['Xw']), size=n_bought, replace=False).tolist())
            runs[p] = run_policy('random_time', A['Xw'], A['yw'], None, retrain_at=rt, **common)
        elif p == 'triggered_replace':
            runs[p] = run_policy('triggered', A['Xw'], A['yw'], None, memory='replace', **common)
        elif p in ('frozen', 'full_cumulative', 'periodic_fixed'):
            runs[p] = run_policy(p, A['Xw'], A['yw'], None, **common)
    for p in ('periodic', 'random_time'):
        if p in runs:
            assert runs[p]['labels'] == trig['labels'], f'{p}: labels {runs[p]["labels"]} != triggered {trig["labels"]}'
    return runs, cal, time.time() - t0
