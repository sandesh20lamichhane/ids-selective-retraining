"""Notebook 48 (Paper 2, exploratory): KS, MMD and C2ST with two reference mixtures, alone (48A) and as retraining
triggers (48B). Written to design/PLAN_48.md.

Designed after the results of notebooks 45-47 were seen. `triggers.py`, `runner.py`, `stats.py`, `main45.py` and
`main47.py` are used unchanged. Six configurations = 3 detectors x 2 references; none is selected or tuned here.

Row layout of every scored window: 1,900 benign rows, then 100 attack rows. The real window and its matched control
have the same benign rows at the same positions; only the last 100 rows differ.
"""
from __future__ import annotations

import os
import time
import tracemalloc
from fractions import Fraction

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from src.paper2.main45 import N_STREAMS, N_WIN, ONSETS, WIN, _policy_record, practical, test_row
from src.paper2.main47 import Replay, check_tau, ks_sorted, sort_cols, window_rows
from src.paper2.runner import (N_QUIET, Detector, periodic_windows, run_policy)
from src.paper2.triggers import calibration_windows, fill, warmup_medians

DETECTORS, REFS = ('KS', 'MMD', 'C2ST'), ('R0', 'R1')
CONFIGS = [f'{d}_{r}' for d in DETECTORS for r in REFS]
N_ATT, N_BEN = 100, 1_900                       # 5% attacks
N_RANDOM, PERM_Q, K, N_BUY, LAST = 200, 0.999, 2, 5, N_WIN - 2
N_ORACLE_BEN, N_ORACLE_KNOWN, ORACLE_CUT, ORACLE_FLOOR = 4_000, 500, 0.5, 0.005
TIE = 1e-9                                      # scores (and bounds) closer than this are equal
RECALL_CUT, DEGRADED_MIN = 0.8, 5               # as in notebook 47
MIN_CLASS_FOLD = 100                            # grouped C2ST folds: rows of each class needed in each fold
FOLDS = np.random.default_rng(48).permutation(np.arange(WIN) % 2)        # position folds, the same everywhere
EVENTS = {n: list(range(o, o + 10)) for n, o in ONSETS.items()}
JOBS = os.cpu_count() or 1


# ---------------------------------------------------------------- rows
def disjoint(**sets):
    """Stops the run if two named sets of rows overlap."""
    names = list(sets)
    for i, a in enumerate(names):
        assert len(np.unique(sets[a])) == len(sets[a]), f'a row is used twice in {a}'
        for b in names[i + 1:]:
            n = len(np.intersect1d(sets[a], sets[b]))
            assert n == 0, f'{n} rows are in both {a} and {b}'


def choose_rows(S, fam, plan, s, *, i, seed):
    """Every row identity used for stream s of dataset number i, with the overlap checks of PLAN_48 sections 2-5."""
    ss = S[S.stream == s]; wu = ss[ss.segment == 'warmup']
    b = (wu.family == 'benign').to_numpy()
    rng = np.random.default_rng([48, i, s])
    ben, known = rng.permutation(wu.row.to_numpy()[b]), rng.permutation(wu.row.to_numpy()[~b])
    f_ = wu.family[~b].iloc[0]
    assert len(ben) == 10_000 and len(known) == 1_000 and (wu.family[~b] == f_).all()
    common = ben[:N_BEN]
    refs = dict(R0=np.r_[common, ben[N_BEN:N_BEN + N_ATT]], R1=np.r_[common, known[:N_ATT]])
    cal_known, pool = known[N_ATT:], S.row[S.segment == 'calibration'].to_numpy()
    # the frozen sampler of notebook 45, applied to row numbers instead of rows
    dis, draw, reuse = calibration_windows(pool[:, None], cal_known[:, None], WIN, N_ATT / WIN, True, seed)
    cal = [w[:, 0] for w in dis] + [draw()[:, 0] for _ in range(N_RANDOM)]
    assert reuse == 0 and len(dis) == len(pool) // N_BEN
    disjoint(**{f'calibration window {j}': cal[j] for j in range(len(dis))})
    rows = window_rows(S, s)
    assert all(len(a) == N_BEN and len(c) == N_ATT for a, c in rows)
    real = [np.r_[a, c] for a, c in rows]
    ctrl = [real[t] if t < N_QUIET else np.r_[rows[t][0], plan[s][t]] for t in range(N_WIN)]
    used = np.union1d(S.row.to_numpy(), np.concatenate([r for p in plan.values() for r in p.values()]))
    free = np.random.default_rng([48, i, 99]).permutation(np.setdiff1d(np.flatnonzero(fam == f_), used))
    ok = free[s * N_ORACLE_KNOWN:(s + 1) * N_ORACLE_KNOWN]
    assert len(ok) == N_ORACLE_KNOWN, f'{f_}: not enough unused rows for the oracle'
    ob = ben[2_000:2_000 + N_ORACLE_BEN]
    evaluation = np.unique(np.concatenate(real + ctrl)); calibration = np.unique(np.concatenate(cal))
    disjoint(R0=refs['R0'], calibration=calibration, evaluation=evaluation, oracle_negatives=np.r_[ob, ok])
    disjoint(R1=refs['R1'], calibration=calibration, evaluation=evaluation, oracle_negatives=np.r_[ob, ok])
    assert (refs['R0'][:N_BEN] == refs['R1'][:N_BEN]).all() and (fam[refs['R0']] == 'benign').all()
    return dict(warm=wu.row.to_numpy(), warm_y=(~b).astype(int), benign=ben, refs=refs, cal=cal, n_disjoint=len(dis),
                real=real, ctrl=ctrl, bandwidth=ben[6_000:8_000], oracle_neg=np.r_[ob, ok], pool=pool, known_family=f_)


# ---------------------------------------------------------------- scores
class MMD:
    """Square root of the biased (V-statistic) MMD^2. Rank mapping and bandwidths are fixed from the warm-up."""

    def __init__(self, benign, bandwidth_rows):
        self.s = np.sort(np.asarray(benign, np.float64), 0)
        a = self.rank(bandwidth_rows).astype(np.float64); h = len(a) // 2
        d = _sqd(a[:h], a[h:]); d = d[d > 1e-9]
        self.h2 = float(np.median(d)) if len(d) else None             # squared median positive distance
        self.defined = self.h2 is not None

    def rank(self, X):
        X = np.asarray(X, np.float64); n = len(self.s)
        return np.column_stack([(np.searchsorted(self.s[:, j], X[:, j], 'left') + np.searchsorted(self.s[:, j], X[:, j], 'right'))
                                / (2 * n) for j in range(X.shape[1])]).astype(np.float32)

    def k(self, a, b):
        """Mean of the three kernels exp(-d^2 / (2 (m h)^2)), m = 2, 1, 0.5, over all pairs (inputs: ranks)."""
        u = _sqd(a, b); u *= -1 / (8 * self.h2); np.exp(u, out=u); tot = u.mean(dtype=np.float64)
        for _ in range(2):
            u *= u; u *= u; tot += u.mean(dtype=np.float64)           # u^4 is the next smaller bandwidth
        return tot / 3

    @staticmethod
    def join(ww, wr, rr):
        return float(np.sqrt(max(0.0, ww - 2 * wr + rr)))

    def distance(self, A, B):
        a, b = self.rank(A), self.rank(B)
        return self.join(self.k(a, a), self.k(a, b), self.k(b, b))


def _sqd(a, b):
    d = (-2 * a) @ b.T
    d += (a ** 2).sum(1)[:, None]; d += (b ** 2).sum(1)[None]
    return np.maximum(d, 0, out=d)


def hgb(X, y):
    return HistGradientBoostingClassifier(max_iter=50, max_leaf_nodes=15, min_samples_leaf=20, early_stopping=False,
                                          random_state=0).fit(X, y)


def auc(r, w):
    s = np.sort(r)
    return float((np.searchsorted(s, w, 'left') + np.searchsorted(s, w, 'right')).mean() / (2 * len(s)))


def bal_acc(r, w):
    return float(((r < 0.5).mean() + (w >= 0.5).mean()) / 2)


def c2st(ref, W, control=None):
    """Held-out AUC and balanced accuracy, mean of the two position folds. With `control`: also the family part of the
    difference to the control window (the classifiers fitted on W, applied to the held-out rows of both)."""
    out = np.zeros(4)
    for f in (0, 1):
        tr, te = FOLDS != f, FOLDS == f; n = int(tr.sum())
        m = hgb(np.vstack([ref[tr], W[tr]]), np.r_[np.zeros(n), np.ones(n)])
        p = lambda X: m.predict_proba(X[te])[:, 1]
        r, w = p(ref), p(W); out[:2] += auc(r, w), bal_acc(r, w)
        if control is not None:
            c = p(control); out[2:] += auc(r, w) - auc(r, c), bal_acc(r, w) - bal_acc(r, c)
    return out / 2


def group_folds(inv, n_ref):
    """Folds that keep identical vectors together: largest groups first, each to the fold with fewer rows so far."""
    size = np.bincount(inv); order = np.random.default_rng(48).permutation(len(size))
    order = order[np.argsort(-size[order], kind='stable')]
    fold, n = np.empty(len(size), int), [0, 0]
    for g in order:
        f = int(n[1] < n[0]); fold[g] = f; n[f] += size[g]
    fold = fold[inv]
    ok = all((fold[part] == f).sum() >= MIN_CLASS_FOLD for part in (slice(0, n_ref), slice(n_ref, None)) for f in (0, 1))
    return fold, ok


def c2st_grouped(ref, W):
    """Duplicate-grouped sensitivity: (AUC or NaN if infeasible, share of held-out rows of the main folds whose vector
    also occurs in the training fold)."""
    Z = np.vstack([ref, W]); y = np.r_[np.zeros(len(ref)), np.ones(len(W))]
    inv = np.unique(Z, axis=0, return_inverse=True)[1].ravel()
    pos = np.r_[FOLDS, FOLDS]
    dup = float(np.mean([np.isin(inv[pos == f], inv[pos != f]).mean() for f in (0, 1)]))
    fold, ok = group_folds(inv, len(ref))
    if not ok:
        return np.nan, dup
    a, w = [], []
    for f in (0, 1):
        tr, te = fold != f, fold == f
        assert all(len(np.unique(y[k])) == 2 for k in (tr, te))
        p = hgb(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
        a.append(auc(p[y[te] == 0], p[y[te] == 1])); w.append(te.sum())
    return float(np.average(a, weights=w)), dup


def _job(kind, *arrays):
    with threadpool_limits(1):                                        # one thread: the same trees on every machine size
        t = time.perf_counter()
        r = c2st(*arrays) if kind == 'c2st' else c2st_grouped(*arrays)
        return r, time.perf_counter() - t


def parallel(jobs):
    return Parallel(n_jobs=JOBS, max_nbytes=None)(delayed(_job)(*j) for j in jobs)


# ---------------------------------------------------------------- one detector on one stream
class Scorer:
    """Scores of (reference, window) pairs, cached. Keys: 'R0', 'R1', ('q'|'real'|'ctrl', t); quiet windows are shared."""

    def __init__(self, detector, get, windows, mmd=None):
        self.d, self.get, self.windows, self.mmd = detector, get, windows, mmd
        self.cache, self.prep, self.self_k = {}, {}, {}

    def ready(self, key):
        """Prepared form of a stored window or reference: sorted columns (KS), ranks (MMD) or the rows (C2ST)."""
        if key not in self.prep:
            X = self.get(self.windows[key])
            self.prep[key] = sort_cols(X) if self.d == 'KS' else self.mmd.rank(X) if self.d == 'MMD' else X
        return self.prep[key]

    def kk(self, key):
        if key not in self.self_k:
            r = self.ready(key); self.self_k[key] = self.mmd.k(r, r)
        return self.self_k[key]

    def score(self, ref, win, ahead=()):
        if (ref, win) not in self.cache:
            if self.d == 'KS':
                self.cache[ref, win] = float(ks_sorted(self.ready(ref), self.ready(win)).mean())
            elif self.d == 'MMD':
                self.cache[ref, win] = MMD.join(self.kk(win), self.mmd.k(self.ready(win), self.ready(ref)), self.kk(ref))
            else:                                                     # C2ST: a few of the next windows in parallel
                todo = [win] + [w for w in ahead if (ref, w) not in self.cache][:JOBS - 1]
                for w, (r, _) in zip(todo, parallel([('c2st', self.ready(ref), self.ready(w)) for w in todo])):
                    self.cache[ref, w] = float(r[0])
        return self.cache[ref, win]

    def calibration(self, cal, refs=REFS):
        """Scores of the calibration windows against each reference: {reference: array}."""
        out = {r: np.empty(len(cal)) for r in refs}
        if self.d == 'C2ST':
            for r in refs:
                res = parallel(('c2st', self.ready(r), self.get(c)) for c in cal)
                out[r][:] = [a[0] for a, _ in res]
            return out
        for j, c in enumerate(cal):
            X = self.get(c)
            if self.d == 'KS':
                w = sort_cols(X)
                for r in refs:
                    out[r][j] = ks_sorted(self.ready(r), w).mean()
            else:
                w = self.mmd.rank(X); ww = self.mmd.k(w, w)
                for r in refs:
                    out[r][j] = MMD.join(ww, self.mmd.k(w, self.ready(r)), self.kk(r))
        return out


def arm(name, t):
    return ('q' if t < N_QUIET else name, t)


def threshold(scores, n_disjoint):
    return max(float(np.max(scores[:n_disjoint])), float(np.quantile(scores[n_disjoint:], PERM_Q)))


def operate(sc, ref, tau, name):
    """The alarm rule of triggers.run_trigger: two windows in a row above tau; the reference moves to the firing window."""
    cur, streak, left = ref, 0, N_BUY
    out = dict(scores=[], exceed=[], fires=[], purchases=[], updated=[])
    keys = [arm(name, t) for t in range(N_WIN)]
    for t, k in enumerate(keys):
        s = sc.score(cur, k, keys[t + 1:]); e = s > tau
        out['scores'].append(s); out['exceed'].append(bool(e)); out['updated'].append(cur != ref)
        streak = streak + 1 if e else 0
        if streak >= K:
            out['fires'].append(t); streak = 0; cur = k
            if left > 0 and t <= LAST:
                out['purchases'].append(t); left -= 1
    return out


# ---------------------------------------------------------------- oracle (a yardstick that uses labels)
def two_in_a_row(flags):
    f = np.asarray(flags, bool)
    return bool((f[1:] & f[:-1]).any())


def oracle(rows, get, cal_get, event):
    """PLAN_48 section 5. Model f scores the event windows of parity f and learned the new family from the others."""
    w = EVENTS[event]; neg = rows['oracle_neg']; cal = np.unique(np.concatenate(rows['cal']))
    out = dict(tau=[], real=np.empty(10), ctrl=np.empty(10), thresholds=np.empty(10), cal_max=[])
    dup = []
    for f in (0, 1):
        own = [t for t in w if t % 2 == f]; pos = np.concatenate([rows['real'][t][N_BEN:] for t in w if t % 2 != f])
        scored = np.unique(np.concatenate([rows[a][t] for a in ('real', 'ctrl') for t in own]))
        disjoint(training=np.r_[neg, pos], calibration=cal, scored=scored)
        Xp = get(pos)
        with threadpool_limits(1):
            m = hgb(np.vstack([get(neg), Xp]), np.r_[np.zeros(len(neg)), np.ones(len(pos))])
            share = lambda X: float((m.predict_proba(X)[:, 1] >= ORACLE_CUT).mean())
            c = np.array([share(cal_get(j)) for j in range(len(rows['cal']))])   # the full calibration set, per model
            tau = max(ORACLE_FLOOR, threshold(c, rows['n_disjoint']))
            for t in own:
                out['real'][t - w[0]], out['ctrl'][t - w[0]] = share(get(rows['real'][t])), share(get(rows['ctrl'][t]))
                out['thresholds'][t - w[0]] = tau
        out['tau'].append(tau); out['cal_max'].append(float(c.max()))
        seen = {r.tobytes() for r in np.ascontiguousarray(Xp)}
        dup += [r.tobytes() in seen for t in own for r in np.ascontiguousarray(get(rows['real'][t][N_BEN:]))]
    out['real_detected'] = two_in_a_row(out['real'] > out['thresholds'])
    out['ctrl_detected'] = two_in_a_row(out['ctrl'] > out['thresholds'])
    out['duplicate_share'] = float(np.mean(dup))
    return out


# ---------------------------------------------------------------- 48A, one stream
def cost_probe(sc, rows, get, n=3):
    """Single-thread seconds per scored window (median) and peak extra memory (MB) for one window, warm-up mapping done."""
    ref = sc.ready('R0'); sec = []
    def once(X):
        if sc.d == 'KS':
            ks_sorted(ref, sort_cols(X)).mean()
        elif sc.d == 'MMD':
            w = sc.mmd.rank(X); MMD.join(sc.mmd.k(w, w), sc.mmd.k(w, ref), sc.kk('R0'))
        else:
            c2st(ref, X)
    with threadpool_limits(1):
        for t in range(n):
            X = get(rows['real'][t]); t0 = time.perf_counter(); once(X); sec.append(time.perf_counter() - t0)
        tracemalloc.start(); once(X); peak = tracemalloc.get_traced_memory()[1] / 1e6; tracemalloc.stop()
    return dict(seconds_per_window=float(np.median(sec)), peak_mb=peak)


def run_a(S, X, fam, plan, s, r45, *, i, seed):
    """All of 48A for one stream. r45: the notebook 45 checkpoint of the stream."""
    t0 = time.time(); rows = choose_rows(S, fam, plan, s, i=i, seed=seed)
    warm = np.asarray(X[rows['warm']], np.float32); med = warmup_medians(warm)
    get = lambda r: fill(X[r], med)
    benign = get(S.row[(S.stream == s) & (S.segment == 'warmup') & (S.family == 'benign')].to_numpy())
    # T1 exactly as in notebook 45, before anything new
    tau = r45['trig']['T1']['tau']; check_tau(warm, rows['warm_y'], X[rows['pool']], tau, prevalence=0.05, seed=seed)
    sr = [sort_cols(get(r)) for r in rows['real']]; sw = sort_cols(benign)
    a = Replay(sw, sr).run(tau)
    c = Replay(sw, [sr[t] if t < N_QUIET else sort_cols(get(rows['ctrl'][t])) for t in range(N_WIN)]).run(tau)
    err = float(np.max(np.abs(np.array(a['scores']) - np.array(r45['trig']['T1']['scores']))))
    assert err < 1e-9 and a['fires'] == list(r45['trig']['T1']['fires']) and \
        a['purchases'] == list(r45['trig']['T1']['purchases']) and c['fires'] == list(r45['control']['T1']['fires']), \
        f'stream {s}: T1 of notebook 45 not reproduced'
    del sr, sw
    windows = {**{r: rows['refs'][r] for r in REFS}, **{arm('real', t): rows['real'][t] for t in range(N_WIN)},
               **{arm('ctrl', t): rows['ctrl'][t] for t in range(N_WIN)}}
    out = dict(stream=s, known_family=rows['known_family'], features=X.shape[1], configs={}, cost={}, bounds={},
               t1=dict(fires=a['fires'], control_fires=c['fires'], purchases=a['purchases'], max_score_error=err),
               frozen_recall=list(r45['frozen_recall']), frozen_cost=list(r45['frozen_cost']),
               calibration=dict(disjoint=rows['n_disjoint'], random=N_RANDOM, distinct_known_rows=int(len(np.unique(
                   np.concatenate([w[N_BEN:] for w in rows['cal']])))), most_uses_of_one_row=int(np.unique(np.concatenate(rows['cal']),
                                                                                                         return_counts=True)[1].max())))
    mmd = MMD(benign, get(rows['bandwidth'])); swap = range(N_QUIET, N_WIN)
    new, old = (lambda t: get(rows['real'][t][N_BEN:])), (lambda t: get(rows['ctrl'][t][N_BEN:]))
    out['bounds']['KS'] = [float(ks_sorted(sort_cols(new(t)), sort_cols(old(t))).mean()) for t in swap]
    out['bounds']['MMD'] = [mmd.distance(new(t), old(t)) for t in swap] if mmd.defined else None
    for d in DETECTORS:
        t1 = time.time()
        if d == 'MMD' and not mmd.defined:                            # never a silent detector: excluded and counted
            for r in REFS:
                out['configs'][f'{d}_{r}'] = dict(defined=False, reason='no positive distance among the bandwidth rows')
            continue
        sc = Scorer(d, get, windows, mmd); cal = sc.calibration(rows['cal']); t2 = time.time()
        for r in REFS:
            cf = dict(defined=True, tau=threshold(cal[r], rows['n_disjoint']), cal=cal[r].tolist())
            if d == 'C2ST':
                cf.update(c2st_details(sc, r))
            cf['fixed_real'] = [sc.score(r, arm('real', t)) for t in range(N_WIN)]
            cf['fixed_ctrl'] = [sc.score(r, arm('ctrl', t)) for t in range(N_WIN)]
            assert np.isfinite([*cf['fixed_real'], *cf['fixed_ctrl'], *cf['cal'], cf['tau']]).all(), f'{d}_{r}: score not finite'
            cf['real'], cf['ctrl'] = operate(sc, r, cf['tau'], 'real'), operate(sc, r, cf['tau'], 'ctrl')
            if d != 'C2ST':
                diff = np.abs(np.array(cf['fixed_real']) - cf['fixed_ctrl'])[N_QUIET:]
                assert (diff <= N_ATT / WIN * np.array(out['bounds'][d]) + 1e-5).all(), f'{d}_{r}: bound violated'
            out['configs'][f'{d}_{r}'] = cf
        out['cost'][d] = dict(cost_probe(sc, rows, get), calibration_wall_s=t2 - t1, monitoring_wall_s=time.time() - t2, processes=JOBS)
        del sc
    t1 = time.time(); cal_get = lambda j: get(rows['cal'][j])
    out['oracle'] = {e: oracle(rows, get, cal_get, e) for e in EVENTS}
    out['cost']['oracle_wall_s'] = time.time() - t1; out['seconds'] = time.time() - t0
    return out


def c2st_details(sc, r):
    """Fixed-reference C2ST for every window: scores (into the cache), family part, duplicates, grouped sensitivity."""
    ref = sc.ready(r); main, keys = [], []
    for t in range(N_WIN):
        for a in ('real', 'ctrl'):
            k = arm(a, t)
            if k not in keys:
                keys.append(k); ctl = (sc.ready(('ctrl', t)),) if k[0] == 'real' else ()
                main.append(('c2st', ref, sc.ready(k), *ctl))
    res = dict(zip(keys, (x for x, _ in parallel(main))))
    grp = dict(zip(keys, (x for x, _ in parallel([('grouped', ref, sc.ready(k)) for k in keys]))))
    for k, v in res.items():
        sc.cache[r, k] = float(v[0])
    fam = np.array([res['real', t][2:] for t in range(N_QUIET, N_WIN)])
    assert (np.abs(fam[:, 0]) <= N_ATT / WIN + 1e-12).all() and (np.abs(fam[:, 1]) <= N_ATT / WIN / 2 + 1e-12).all(), \
        'C2ST family part outside its limit'
    each = lambda a, D, j: [float(D[arm(a, t)][j]) for t in range(N_WIN)]
    return dict(balanced_real=each('real', res, 1), balanced_ctrl=each('ctrl', res, 1), family_part=fam[:, 0].tolist(),
                grouped_real=each('real', grp, 0), grouped_ctrl=each('ctrl', grp, 0), duplicates_real=each('real', grp, 1),
                duplicates_ctrl=each('ctrl', grp, 1))


# ---------------------------------------------------------------- 48B, one stream
def run_b(A, recA, r45, *, seed, repeat_t1, rf_kw=None):
    """Triggered runs of the six configurations and their periodic comparators (same number of purchases). Equal purchase
    windows give the same run, so each distinct set of windows is run once. A: runner.assemble. Notebook 45's frozen run
    is repeated in every stream; its T1 and fixed-schedule runs where repeat_t1."""
    t0 = time.time(); med = warmup_medians(A['warm_X']); warm = fill(A['warm_X'], med); Xw = [fill(x, med) for x in A['Xw']]
    det0 = Detector(warm, A['warm_y'], rf_kw, med=med); done = {}
    common = dict(det0=det0, warm_X=warm, warm_y=A['warm_y'], med=med, seed=seed, rf_kw=rf_kw)
    def at(w):
        w = tuple(int(t) for t in w)
        if w not in done:
            r = run_policy('periodic', Xw, A['yw'], retrain_at=w, **common); done[w] = _policy_record(r, 2_500)
            assert tuple(done[w]['retrain_windows']) == w and done[w]['labels'] == 500 * len(w)
        return dict(done[w])
    out = dict(stream=recA['stream'], policies={}, repeated=['frozen'])
    old = {k[3:]: v for k, v in r45['policies'].items() if k.startswith('T1:')}
    same = lambda p, w: [at(w)[k] for k in ('all_num', 'drift_num', 'labels')] == [old[p][k] for k in ('all_num', 'drift_num', 'labels')]
    assert same('frozen', ()), 'frozen run of notebook 45 not reproduced'
    if repeat_t1:
        for p in ('triggered', 'periodic', 'periodic_fixed'):
            assert same(p, old[p]['retrain_windows']), f'{p} run of notebook 45 not reproduced'
            out['repeated'].append(p)
    for c, cf in recA['configs'].items():
        if not cf['defined']:
            continue
        w = cf['real']['purchases']; f = cf['real']['fires']
        out['policies'][f'{c}:triggered'] = dict(at(w), fires=len(f), quiet_false_fires=sum(t < N_QUIET for t in f))
        out['policies'][f'{c}:periodic'] = at(periodic_windows(len(w)))
    for p in ('frozen', 'triggered', 'periodic', 'periodic_fixed'):
        out['policies'][f'T1:{p}'] = old[p]
    out['runs'] = len(done); out['seconds'] = time.time() - t0
    return out


# ---------------------------------------------------------------- 48A tables
def higher(r, c):
    """1 if the real score is above the control score, 0.5 if they are equal (within TIE), 0 if below."""
    d = np.asarray(r, float) - np.asarray(c, float)
    return np.where(np.abs(d) <= TIE, 0.5, (d > 0).astype(float))


def pair_name(real, ctrl):
    return {(1, 1): 'both', (1, 0): 'real only', (0, 1): 'control only', (0, 0): 'neither'}[int(real), int(ctrl)]


def window_status(tau, ctrl, bound):
    """Status of each window for the fixed reference (PLAN_48 section 4). `bound` = p * D(A_new, A_known)."""
    gap = tau - np.asarray(ctrl, float); b = np.asarray(bound, float)
    return np.select([gap < 0, np.abs(b - gap) <= TIE, b < gap], ['control over the threshold', 'equal to the gap', 'below the gap'],
                     'inconclusive')


def first_in(fires, w):
    h = [t for t in fires if t in w]
    return h[0] if h else None


def event_table(R):
    """One row per event and configuration (T1 included). R: {dataset: [run_a records]}."""
    out = []
    for ds, recs in R.items():
        for r in recs:
            recall = np.array(r['frozen_recall'], float)
            for e, w in EVENTS.items():
                o = r['oracle'][e]; deg = int((recall[w] < RECALL_CUT).sum()); k = [t - N_QUIET for t in w]
                base = dict(dataset=ds, stream=r['stream'], event=e, degraded=deg >= DEGRADED_MIN,
                            oracle=pair_name(o['real_detected'], o['ctrl_detected']))
                for c in ['T1', *r['configs']]:
                    cf = r['t1'] if c == 'T1' else r['configs'][c]
                    row = dict(base, config=c, defined=c == 'T1' or cf['defined'])
                    if row['defined']:
                        fr, fc = (cf['fires'], cf['control_fires']) if c == 'T1' else (cf['real']['fires'], cf['ctrl']['fires'])
                        a, b = first_in(fr, w), first_in(fc, w)
                        row.update(real=a is not None, control=b is not None, pair=pair_name(a is not None, b is not None),
                                   delay=np.nan if a is None else a - w[0], delay_missed_10=10 if a is None else a - w[0],
                                   alarm_while_degraded=a is not None and recall[a] < RECALL_CUT)
                    if row['defined'] and c != 'T1':
                        x, y = np.array(cf['fixed_real'])[w], np.array(cf['fixed_ctrl'])[w]; h = higher(x, y)
                        row.update(higher=h.mean(), tied=(h == 0.5).mean(), rise=np.median(x - y), gap=np.median(cf['tau'] - y))
                        if c.startswith('C2ST'):
                            f = np.array(cf['family_part'])[k]; g, q = np.array(cf['grouped_real'])[w], np.array(cf['grouped_ctrl'])[w]
                            ok = np.isfinite(g) & np.isfinite(q)
                            row.update(family_part=np.median(f), refit_part=np.median(x - y - f), grouped_pairs=int(ok.sum()),
                                       grouped_higher=higher(g[ok], q[ok]).mean() if ok.any() else np.nan,
                                       duplicate_share=np.mean([np.array(cf['duplicates_real'])[w], np.array(cf['duplicates_ctrl'])[w]]))
                        else:
                            D = np.array(r['bounds'][c.split('_')[0]])[k]; st = window_status(cf['tau'], y, N_ATT / WIN * D)
                            g = cf['tau'] - y
                            row.update({f'windows {n}': int((st == n).sum()) for n in STATUS})
                            row['necessary_share'] = np.median((g / D)[(g > 0) & (D > 0)]) if ((g > 0) & (D > 0)).any() else np.nan
                    out.append(row)
    return pd.DataFrame(out)


STATUS = ('below the gap', 'equal to the gap', 'inconclusive', 'control over the threshold')


def lead(E):
    """Lead measure of 48A, exact: {config: {dataset: (real only - control only) / defined events}}."""
    out = {}
    for c, d in E[E.defined].groupby('config', sort=False):
        out[c] = {ds: Fraction(int((g.pair == 'real only').sum()) - int((g.pair == 'control only').sum()), len(g))
                  for ds, g in d.groupby('dataset', sort=False)}
    return out


def holm_table(rows):
    """Holm over the given tests. `p_holm` is the final adjusted p-value and the only one to interpret. The two lower bounds are
    2^-m of the test times the multiplier of a step, before the running maximum: the final value can never be below the
    bound of its own step, but it can be higher because of earlier steps, so a bound is never itself an adjusted p-value."""
    T = pd.DataFrame(rows).copy(); k = len(T); p = T.p.fillna(1.0).to_numpy(float)
    order = np.argsort(p, kind='stable'); run = 0.0
    for rank, j in enumerate(order):
        run = max(run, min(1.0, (k - rank) * p[j])); i = T.index[j]
        T.loc[i, 'holm_rank'], T.loc[i, 'multiplier'], T.loc[i, 'p_holm'] = rank + 1, k - rank, run
        T.loc[i, 'lower_bound_first_step'] = min(1.0, k * T.p_floor.iloc[j]) if T.p_floor.iloc[j] is not None else 1.0
        T.loc[i, 'lower_bound_this_step'] = min(1.0, (k - rank) * T.p_floor.iloc[j]) if T.p_floor.iloc[j] is not None else 1.0
    none = T.p.isna()                                                # no defined dataset: ranked last, reported as missing
    T['wording'] = np.where(none, 'not available', np.where(T.p_holm < 0.05, 'evidence in this exploratory study', 'no evidence shown'))
    T.loc[none, 'p_holm'] = np.nan
    return T


def leave_out(d, labs):
    f = {k: float(v) for k, v in d.items()}
    med = lambda v: float(np.median(v)) if v else np.nan              # nothing left: missing, not 0
    lolo = {L: med([v for k, v in f.items() if labs[k] != L]) for L in sorted(set(labs[k] for k in f))}
    lodo = {o: med([v for k, v in f.items() if k != o]) for o in f}
    return dict(leave_one_lab_out=lolo, leave_one_dataset_out=lodo)


def threshold_free_table(E, labs):
    """Threshold-free measure by dataset: one row per configuration and dataset, and one summary row per configuration.
    Undefined events are left out and counted; a dataset without defined events stays missing and is never set to 0."""
    rows, summ = [], []
    for c in CONFIGS:
        X = E[E.config == c]; v = {}
        for ds in labs:
            g = X[X.dataset == ds]; d = g[g.defined]; v[ds] = float(d.higher.mean()) if len(d) else np.nan
            rows.append(dict(config=c, dataset=ds, lab=labs[ds], events=len(d), undefined_events=len(g) - len(d), window_pairs=10 * len(d),
                             real_above_control=v[ds], tied_share=float(d.tied.mean()) if len(d) else np.nan))
        ok = {k: x for k, x in v.items() if np.isfinite(x)}; d = X[X.defined]
        summ.append(dict(config=c, **v, datasets=len(ok), mean=float(np.mean(list(ok.values()))) if ok else np.nan,
                         median=float(np.median(list(ok.values()))) if ok else np.nan, tied_share=float(d.tied.mean()) if len(d) else np.nan,
                         undefined_events=len(X) - len(d),
                         **{f'median without {L}': x for L, x in (leave_out(ok, labs)['leave_one_lab_out'] if ok else {}).items()}))
    return pd.DataFrame(rows), pd.DataFrame(summ)


def lead_tests(L, labs):
    rows = []
    for c in CONFIGS:
        d = L.get(c, {}); v = [float(x) for x in d.values()]
        rows.append(dict(test_row(c, d, 'greater'), mean=float(np.mean(v)) if v else np.nan, **{k: float(x) for k, x in d.items()},
                         **leave_out(d, labs)))
    return holm_table(rows)


def contrasts(L):
    """Direct paired differences between configurations, per dataset. Effects only, no test."""
    out = []
    pairs = [(f'{d}_R1', f'{d}_R0') for d in DETECTORS] + [(f'{d}_{r}', f'KS_{r}') for r in REFS for d in ('MMD', 'C2ST')]
    for a, b in pairs:
        ds = [x for x in L.get(a, {}) if x in L.get(b, {})]; v = {x: float(L[a][x]) - float(L[b][x]) for x in ds}
        out.append(dict(contrast=f'{a} - {b}', median=float(np.median(list(v.values()))) if v else np.nan,
                        mean=float(np.mean(list(v.values()))) if v else np.nan, above=sum(x > 0 for x in v.values()),
                        equal=sum(x == 0 for x in v.values()), below=sum(x < 0 for x in v.values()), **v))
    return pd.DataFrame(out)


def alarm_table(R):
    """Exceedances, alarms and reference updates counted separately, per 100 windows, in quiet windows and in the drift
    windows of the matched controls; operational ones also split by whether the reference had been updated."""
    out = []
    for c in CONFIGS:
        for part, a, w in (('quiet windows', 'real', range(N_QUIET)), ('control windows 10-29', 'ctrl', range(N_QUIET, N_WIN))):
            n = fx = ex = al = nu = eu = 0
            for recs in R.values():
                for r in recs:
                    cf = r['configs'][c]
                    if not cf['defined']:
                        continue
                    e, u = np.array(cf[a]['exceed'])[list(w)], np.array(cf[a]['updated'])[list(w)]
                    n += len(e); fx += int((np.array(cf[f'fixed_{a}'])[list(w)] > cf['tau']).sum()); ex += int(e.sum())
                    al += sum(t in w for t in cf[a]['fires']); nu += int(u.sum()); eu += int(e[u].sum())
            pc = lambda x, m: 100 * x / m if m else np.nan
            out.append(dict(config=c, part=part, windows=n, fixed_exceed_per_100=pc(fx, n), exceed_per_100=pc(ex, n),
                            alarms_and_updates=al, alarms_per_100=pc(al, n), windows_after_an_update=nu,
                            exceed_per_100_initial_reference=pc(ex - eu, n - nu), exceed_per_100_after_an_update=pc(eu, nu)))
    return pd.DataFrame(out)


def relevance_table(R):
    """Fixed-reference score against the frozen classifier's error: Spearman per stream, AUROC per dataset."""
    out = []
    for c in CONFIGS:
        for ds, recs in R.items():
            rho, y, s, und = [], [], [], 0
            for r in recs:
                cf = r['configs'][c]
                if not cf['defined']:
                    und += 1; continue
                x, z = np.array(cf['fixed_real']), np.array(r['frozen_cost'], float)
                if np.ptp(x) == 0 or np.ptp(z) == 0:
                    und += 1
                else:
                    rho.append(float(spearmanr(x, z).statistic))
                y += list(np.array(r['frozen_recall'], float) < RECALL_CUT); s += list(x)
            out.append(dict(config=c, dataset=ds, spearman_mean=float(np.mean(rho)) if rho else np.nan, undefined_streams=und,
                            auroc=float(roc_auc_score(y, s)) if 0 < sum(y) < len(y) else np.nan, degraded_windows=int(sum(y))))
    return pd.DataFrame(out)


def oracle_reading(E):
    """Section 5 readings. 'Could not reach' is said of the fixed reference only: in operation it may have moved."""
    def one(r):
        if not r.defined:
            return 'detector undefined'
        if r.pair == 'both':
            return 'alarm also without a new family'
        if r.oracle != 'real only':
            return 'not shown to be recognisable with these features'
        if r.pair == 'real only':
            return 'new family visible to both in this pair'
        if r.pair == 'control only':
            return 'recognisable with labels; alarm only in the control'
        if r.get('windows below the gap', 0) == 10:
            return 'recognisable with labels; fixed-reference score could not reach the threshold through the swap'
        return 'recognisable with labels; not detected'
    X = E[E.config != 'T1'].copy(); X['reading'] = X.apply(one, axis=1)
    return X


def bound_table(E):
    X = E[E.defined & E.config.str.startswith(('KS', 'MMD'))]; b = X['windows below the gap']
    g = X.assign(all_10=b == 10, nine=b == 9).groupby('config', sort=False)
    return g.agg(events=('event', 'size'), **{n: (f'windows {n}', 'sum') for n in STATUS}, events_10_of_10=('all_10', 'sum'),
                 events_9_of_10=('nine', 'sum'), median_necessary_share=('necessary_share', 'median')).reset_index()


def summary_a(E):
    """Counts per configuration, T1 beside them."""
    out = []
    for c, d in E.groupby('config', sort=False):
        u, d = int((~d.defined).sum()), d[d.defined]; n = d.pair.value_counts(); g = d[d.degraded]
        out.append(dict(config=c, undefined_events=u, events=len(d), **{k: int(n.get(k, 0)) for k in ('both', 'real only', 'control only', 'neither')},
                        median_delay=d.delay.median(), mean_delay_missed_10=d.delay_missed_10.mean(), degraded_events=len(g),
                        degraded_detected=int(g.real.sum()), first_alarm_while_degraded=int(d.alarm_while_degraded.sum()),
                        real_above_control=d.groupby('dataset').higher.mean().median(), tied=d.tied.dropna().mean()))
    return pd.DataFrame(out)


def cost_table(R):
    out = []
    for ds, recs in R.items():
        for d in DETECTORS:
            c = [r['cost'][d] for r in recs if d in r['cost']]
            if c:
                out.append(dict(dataset=ds, features=recs[0]['features'], detector=d, **{k: float(np.median([x[k] for x in c])) for k in c[0]}))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 48B tables
def _cost(r, p):
    return Fraction(r['policies'][p]['all_num'], r['policies'][p]['all_n'])


def cost_diff(B, a, b):
    """Exact dataset means of error(a) - error(b) over the streams in which both exist."""
    out, base = {}, {}
    for ds, recs in B.items():
        k = [r for r in recs if a in r['policies'] and b in r['policies']]
        if k:
            out[ds] = sum((_cost(r, a) - _cost(r, b) for r in k), Fraction(0)) / len(k)
            base[ds] = sum((_cost(r, a) for r in k), Fraction(0)) / len(k)
    return out, base


def retraining_tests(B, labs):
    rows = []
    for c in CONFIGS:
        d, base = cost_diff(B, f'{c}:periodic', f'{c}:triggered'); rel = practical(d, base)
        t = test_row(c, d, 'greater'); med = float(np.median(list(rel.values()))) if rel else np.nan
        t['harm'] = bool(t['p_two_sided'] is not None and t['p_two_sided'] < 0.05 and t['median'] < 0 and t['ci_high'] < 0)
        n = [len(r['policies'][f'{c}:triggered']['retrain_windows']) for v in B.values() for r in v if f'{c}:triggered' in r['policies']]
        rows.append(dict(t, median_relative_reduction=med, meets_10_percent=med >= 0.10, streams=len(n),
                         streams_without_purchase=sum(x == 0 for x in n), **{k: float(v) for k, v in d.items()}, **leave_out(d, labs)))
    return holm_table(rows)


def against_table(B):
    """Triggered runs against frozen, the fixed schedule and T1, always with the labels of both sides."""
    out = []
    for c in CONFIGS:
        a = f'{c}:triggered'
        for b in ('T1:frozen', 'T1:periodic_fixed', 'T1:triggered', f'{c}:periodic'):
            d, base = cost_diff(B, b, a); rel = practical(d, base)
            use = [r['policies'] for v in B.values() for r in v if a in r['policies']]
            out.append(dict(config=c, against=b, median_reduction=float(np.median([float(x) for x in d.values()])) if d else np.nan,
                            median_relative_reduction=float(np.median(list(rel.values()))) if rel else np.nan,
                            datasets_lower=sum(x > 0 for x in d.values()), datasets_equal=sum(x == 0 for x in d.values()),
                            datasets_higher=sum(x < 0 for x in d.values()), streams=len(use),
                            labels_mean=float(np.mean([p[a]['labels'] for p in use])) if use else np.nan,
                            labels_mean_other=float(np.mean([p[b]['labels'] for p in use])) if use else np.nan))
    return pd.DataFrame(out)


def policy_rows(B):
    keep = ('all_cost', 'all_bal_acc', 'all_recall', 'all_fa_per_10k_benign', 'all_miss_per_1k_attack', 'drift_cost', 'labels', 'unused_budget',
            'recovery_delay_A', 'recovery_delay_B', 'fires', 'quiet_false_fires')
    return pd.DataFrame([dict(dataset=ds, stream=r['stream'], policy=p, **{k: v[k] for k in keep}, purchase_windows=str(v['retrain_windows']))
                         for ds, recs in B.items() for r in recs for p, v in r['policies'].items()])
