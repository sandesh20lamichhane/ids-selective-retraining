"""Policy runner for Paper 2 (notebooks 43-45), written to design/DESIGN_42.md.

One stream = warm-up rows (benign + seen family), 30 monitored windows (10 quiet, 20 drift), and a benign
calibration pool shared by the dataset. Every policy starts from the same warm-up detector, scores every window
before it may retrain on that window's labels, and differs only in WHEN it retrains and WHICH labels it keeps.

Policies
- frozen: never retrains.
- triggered: a drift trigger from `src/paper2/triggers.py` (T1 recalibrated mean-KS by default; T0 original v3;
  T2 top-k KS). It is label-free and model-free, so its fires are computed first (`run_trigger`). At a fire it buys
  `per_retrain` labels drawn uniformly from the window just seen.
- periodic: the same number of retrains as the triggered run of the same stream, at evenly spaced windows
  (window round((j+1)*30/(n+1)) - 1, j = 0..n-1).
- random_time: the same number of retrains at windows drawn uniformly without replacement (seeded) from the
  windows where a purchase can still matter.
- periodic_fixed: a schedule fixed in advance, without any information from the stream: buy every `fixed_every`
  windows, aligned so the last purchase is the last useful window (default 6 and no delay: windows 4, 10, 16, 22,
  28), until the label budget is used.
Purchase horizon (all policies, post-pilot correction 2026-12-27): no purchase is made at a window t with
t + delay > 28, because the retrained model would never score an evaluated window.
- full_cumulative: retrains after every window on all of that window's labels (reference for secondary S1).
Optional `masks` (one boolean array per window) give a second set of counts on a subset of rows (for example rows
whose feature vector does not occur in the warm-up data), reported as tp_u/fp_u/fn_u/tn_u.
Memory: 'accumulate' = warm-up + all purchased labels; 'replace' = warm-up + the newest purchase only.
Total labels per stream are capped by `budget` (default 2,500 = 5 retrains of 500).
Labels can arrive `delay` windows late: a purchase made at window t is used to retrain at the end of window t+delay.
Missing values (from +/-inf) are filled with the warm-up medians, fixed for the whole stream, in every detector and
in every KS statistic (post-pilot correction 2026-12-27; the pilot refitted medians at each retrain and used 0 in KS).
"""
from __future__ import annotations
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.paper2.triggers import calibrate, run_trigger, warmup_medians, fill

RF_KW = dict(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
N_QUIET, N_DRIFT = 10, 20
FN_COST, FP_COST = 10, 1


class Detector:
    """Random forest; missing values filled with fixed (warm-up) medians `med`."""

    def __init__(self, X, y, rf_kw=None, med=None):
        X = np.asarray(X, dtype=np.float32)
        self.med = warmup_medians(X) if med is None else np.asarray(med, np.float32)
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


def last_purchase_window(delay, n_windows=N_QUIET + N_DRIFT):
    """Latest window at which a purchase can still change an evaluated prediction."""
    return n_windows - 2 - delay


def fixed_windows(fixed_every, delay=0, n_windows=N_QUIET + N_DRIFT):
    last = last_purchase_window(delay, n_windows)
    return sorted(t for t in range(last, -1, -fixed_every))


def periodic_windows(n, n_windows=N_QUIET + N_DRIFT):
    return sorted({int(round((j + 1) * n_windows / (n + 1))) - 1 for j in range(n)})


def run_policy(policy, Xw, yw, det0, warm_X, warm_y, *, med, trig=None, retrain_at=None, per_retrain=500,
               budget=2_500, memory='accumulate', delay=0, seed=42, rf_kw=None, fixed_every=6, masks=None):
    """Replay one stream under one policy.

    Xw, yw: lists of the 30 monitored windows (Xw already filled with the warm-up medians).
    trig: output of `run_trigger` (policy 'triggered'); retrain_at: purchase windows (periodic, random_time).
    Returns dict(per_window=[...], fires=[...], retrain_windows=[...], labels=int, fit_s=float).
    """
    rng = np.random.default_rng(seed)
    n = len(Xw); last = last_purchase_window(delay, n)
    cur = det0
    mem_X, mem_y = [], []
    pending = []                          # (due_window, X_batch, y_batch)
    labels_left = budget if policy != 'full_cumulative' else np.inf
    if policy == 'triggered':
        plan = set(trig['purchases'])
    elif policy in ('periodic', 'random_time'):
        plan = set(retrain_at); assert max(plan, default=0) <= last, f'{policy}: purchase after window {last}'
    elif policy == 'periodic_fixed':
        plan = set(fixed_windows(fixed_every, delay, n))
    elif policy == 'full_cumulative':
        plan = set(range(last + 1))
    else:
        plan = set()
    rows, retrains = [], []
    fit_s = 0.0
    for t, (X, y) in enumerate(zip(Xw, yw)):
        pred = cur.predict(X)
        tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
        buy = t in plan and t <= last and labels_left >= (per_retrain if policy != 'full_cumulative' else 0)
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
            cur = Detector(np.concatenate([warm_X] + mem_X), np.concatenate([warm_y] + mem_y), rf_kw, med=med)
            rt = cur.fit_s; fit_s += rt; retrained = True; retrains.append(t)
        row = dict(window=t, tp=tp, fp=fp, fn=fn, tn=tn, labels=spent, retrained=retrained, fit_s=rt,
                   score=trig['scores'][t] if policy == 'triggered' else np.nan,
                   exceed=trig['exceed'][t] if policy == 'triggered' else False)
        if masks is not None:
            m = np.asarray(masks[t], bool); pm, ym = pred[m], y[m]
            row.update(tp_u=int(((pm == 1) & (ym == 1)).sum()), fp_u=int(((pm == 1) & (ym == 0)).sum()),
                       fn_u=int(((pm == 0) & (ym == 1)).sum()), tn_u=int(((pm == 0) & (ym == 0)).sum()))
        rows.append(row)
    return dict(policy=policy, per_window=rows, fires=list(trig['fires']) if policy == 'triggered' else [],
                retrain_windows=retrains, labels=int(sum(r['labels'] for r in rows)), fit_s=fit_s)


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


def run_stream(A, *, trigger='T1', prevalence=0.05, seed=42, per_retrain=500, budget=2_500, delay=0, policies=None,
               rf_kw=None, fixed_every=6, k_persist=2):
    """All policies on one assembled stream, for one trigger. Periodic and random-time copy that trigger's purchases."""
    policies = policies or ['frozen', 'triggered', 'periodic', 'periodic_fixed', 'random_time', 'triggered_replace',
                            'full_cumulative']
    t0 = time.time()
    med = warmup_medians(A['warm_X'])
    warm_X = fill(A['warm_X'], med); Xw = [fill(x, med) for x in A['Xw']]
    ref0 = warm_X[A['warm_y'] == 0]; seen = warm_X[A['warm_y'] == 1]
    cal = calibrate(ref0, fill(A['cal_pool'], med), seen, len(Xw[0]), prevalence, trigger, seed=seed)
    last = last_purchase_window(delay, len(Xw))
    trig = run_trigger(ref0, Xw, cal['tau_eff'], trigger, k_persist=k_persist, n_purchases=budget // per_retrain,
                       last_purchase_window=last)
    det0 = Detector(warm_X, A['warm_y'], rf_kw, med=med)
    common = dict(det0=det0, warm_X=warm_X, warm_y=A['warm_y'], med=med, per_retrain=per_retrain, budget=budget,
                  delay=delay, seed=seed, rf_kw=rf_kw, fixed_every=fixed_every, masks=A.get('unseen'))
    runs = {'triggered': run_policy('triggered', Xw, A['yw'], trig=trig, **common)}
    n_bought = len(trig['purchases'])
    for p in policies:
        if p in runs:
            continue
        if p == 'periodic':
            runs[p] = run_policy('periodic', Xw, A['yw'], retrain_at=periodic_windows(n_bought), **common)
        elif p == 'random_time':
            rt = sorted(np.random.default_rng(seed + 1).choice(last + 1, size=n_bought, replace=False).tolist())
            runs[p] = run_policy('random_time', Xw, A['yw'], retrain_at=rt, **common)
        elif p == 'triggered_replace':
            runs[p] = run_policy('triggered', Xw, A['yw'], trig=trig, memory='replace', **common)
        elif p in ('frozen', 'full_cumulative', 'periodic_fixed'):
            runs[p] = run_policy(p, Xw, A['yw'], **common)
    for p in ('periodic', 'random_time'):
        if p in runs:
            assert runs[p]['labels'] == runs['triggered']['labels'], f'{p}: labels differ from triggered'
    return runs, cal, time.time() - t0
