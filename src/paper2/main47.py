"""Notebook 47 (Paper 2, exploratory): why trigger T1 stayed inactive. Written to design/PLAN_47.md.

Designed after the notebook 45 and 46 results were seen. No model is trained, no hypothesis is tested and no trigger is
proposed. `triggers.py`, `runner.py`, `main45.py` and `main46.py` are used unchanged.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.paper2.main45 import N_STREAMS, N_WIN, ONSETS, WIN
from src.paper2.runner import N_QUIET
from src.paper2.triggers import calibrate, fill, top_k, warmup_medians

LAST, K, N_BUY, EV_LEN = N_WIN - 2, 2, 5, 10
MULT = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)
RECALL_CUT, DEGRADED_MIN, OUT_OF_REACH_MIN = 0.8, 5, 9
EVENTS = {n: range(o, o + EV_LEN) for n, o in ONSETS.items()}


# ---------------------------------------------------------------- KS on pre-sorted columns, and the trigger replay
def sort_cols(X):
    return np.sort(np.asarray(X, dtype=np.float64), axis=0)


def ks_sorted(R, W):
    """triggers.per_feature_ks for columns already sorted (same formula, same values)."""
    n1, n2 = R.shape[0], W.shape[0]
    out = np.empty(R.shape[1])
    for j in range(R.shape[1]):
        a, b = R[:, j], W[:, j]
        if a[0] == a[-1] == b[0] == b[-1]:
            out[j] = 0.0; continue
        v = np.concatenate([a, b])
        out[j] = np.max(np.abs(np.searchsorted(a, v, side='right') / n1 - np.searchsorted(b, v, side='right') / n2))
    return np.nan_to_num(out)


class Replay:
    """T1 on one sequence of windows. KS values are cached by (reference, window), so many settings are cheap."""

    def __init__(self, ref_sorted, windows_sorted):
        self.ref, self.W, self.cache = ref_sorted, windows_sorted, {}

    def ks(self, ref, t):
        if (ref, t) not in self.cache:
            self.cache[(ref, t)] = ks_sorted(self.ref if ref < 0 else self.W[ref], self.W[t])
        return self.cache[(ref, t)]

    def fixed(self):
        """KS of every window against the warm-up reference: array (windows, features)."""
        return np.vstack([self.ks(-1, t) for t in range(len(self.W))])

    def run(self, tau, k=K):
        """Same rule as triggers.run_trigger with score 'mean'."""
        ref, streak, left = -1, 0, N_BUY
        scores, fires, buys = [], [], []
        for t in range(len(self.W)):
            s = float(self.ks(ref, t).mean())
            streak = streak + 1 if s > tau else 0
            if streak >= k:
                fires.append(t); streak = 0; ref = t
                if left > 0 and t <= LAST:
                    buys.append(t); left -= 1
            scores.append(s)
        return dict(scores=scores, fires=fires, purchases=buys)


def detected(fires):
    return {n: any(t in w for t in fires) for n, w in EVENTS.items()}


# ---------------------------------------------------------------- one stream
def window_rows(S, s):
    ss = S[S.stream == s]
    out = []
    for t in range(N_WIN):
        w = ss[ss.window == t]
        b = (w.family == 'benign').to_numpy()
        out.append((w.row.to_numpy()[b], w.row.to_numpy()[~b]))
    return out


def reference(S, X, s):
    w = S[(S.stream == s) & (S.segment == 'warmup')]
    warm = np.asarray(X[w.row.to_numpy()], dtype=np.float32)
    med = warmup_medians(warm)
    return sort_cols(fill(warm, med)[w.family.to_numpy() == 'benign']), med


def check_tau(warm_X, warm_y, cal_pool, tau, *, prevalence, seed):
    """Recalibrates T1 as runner.run_stream does and compares with the saved threshold."""
    med = warmup_medians(warm_X); w = fill(warm_X, med)
    c = calibrate(w[warm_y == 0], fill(cal_pool, med), w[warm_y == 1], WIN, prevalence, 'T1', seed=seed)
    assert abs(c['tau_eff'] - tau) < 1e-9, f'threshold not reproduced: {c["tau_eff"]} vs saved {tau}'
    return c


def analyse_stream(S, X, s, control_rows, r45, *, seed):
    """KS measurements at 5% and the persistence/threshold replays. r45: the notebook 45 checkpoint of this stream."""
    t0 = time.time()
    ref, med = reference(S, X, s)
    rows = window_rows(S, s)
    get = lambda r: sort_cols(fill(X[r], med))
    real = Replay(ref, [get(np.r_[b, a]) for b, a in rows])
    if control_rows is None:
        raise ValueError(f'stream {s}: no matched control')
    ctrl_w = [real.W[t] if t < N_QUIET else get(np.r_[rows[t][0], control_rows[t]]) for t in range(N_WIN)]
    ctrl = Replay(ref, ctrl_w)
    tau = r45['trig']['T1']['tau']
    wu = S[(S.stream == s) & (S.segment == 'warmup')]
    cal = check_tau(np.asarray(X[wu.row.to_numpy()], np.float32), (wu.family.to_numpy() != 'benign').astype(int),
                    X[S.row[S.segment == 'calibration'].to_numpy()], tau, prevalence=0.05, seed=seed)
    a, c = real.run(tau), ctrl.run(tau)
    # reproduction of notebook 45
    err = float(np.max(np.abs(np.array(a['scores']) - np.array(r45['trig']['T1']['scores']))))
    assert err < 1e-9, f'stream {s}: scores differ from notebook 45 by {err}'
    assert a['fires'] == list(r45['trig']['T1']['fires']) and a['purchases'] == list(r45['trig']['T1']['purchases']), \
        f'stream {s}: fires or purchases differ from notebook 45'
    assert c['fires'] == list(r45['control']['T1']['fires']), f'stream {s}: control fires differ from notebook 45'
    p = ref.shape[1]
    shift = np.zeros((N_WIN, p))
    for t in range(N_QUIET, N_WIN):
        shift[t] = ks_sorted(ctrl_w[t], real.W[t])
    out = dict(stream=s, tau=tau, features=p, scores=a['scores'], fires=a['fires'], purchases=a['purchases'],
               control_fires=c['fires'], ks_real=real.fixed(), ks_control=ctrl.fixed(), shift=shift,
               benign_score=[float(ks_sorted(ref, get(b)).mean()) for b, _ in rows],
               frozen_recall=list(r45['frozen_recall']), max_score_error=err, tau_disjoint=cal['tau_disjoint'], tau_perm=cal['tau_perm'], replays=[])
    for m in MULT:
        for k in (2, 1):
            fr, fc = real.run(tau * m, k)['fires'], ctrl.run(tau * m, k)['fires']
            out['replays'].append(dict(multiplier=m, persistence=k, real=fr, control=fc))
    out['seconds'] = time.time() - t0
    return out


def analyse_level(A, saved, *, prevalence, seed):
    """T1 scores of one stream at another prevalence (A: main46.stream_at), checked against notebook 46's record
    `saved` (tau, fires, purchases)."""
    t0 = time.time(); tau = saved['tau']
    check_tau(A['warm_X'], A['warm_y'], A['cal_pool'], tau, prevalence=prevalence, seed=seed)
    warm = np.asarray(A['warm_X'], dtype=np.float32); med = warmup_medians(warm)
    R = Replay(sort_cols(fill(warm, med)[A['warm_y'] == 0]), [sort_cols(fill(x, med)) for x in A['Xw']])
    r = R.run(tau)
    assert r['fires'] == list(saved['fires']) and r['purchases'] == list(saved['purchases']), \
        f'fires or purchases differ from notebook 46: {r["fires"]} vs {saved["fires"]}'
    return dict(tau=tau, fixed_scores=R.fixed().mean(1).tolist(), fires=r['fires'], purchases=r['purchases'],
                seconds=time.time() - t0)


# ---------------------------------------------------------------- tables (PLAN_47 section 2)
def _two_in_a_row(flags):
    f = np.asarray(flags, bool)
    return bool((f[1:] & f[:-1]).any())


def category(scores, tau, fires, purchases):
    """Q1/Q3 category; `scores` against the warm-up reference (the reference never moved before the last fire)."""
    if purchases:
        return 'active'
    if fires:
        return 'late'
    s = np.asarray(scores)
    if (s[N_QUIET:] > tau).any():
        return 'persistence'
    q = s[:N_QUIET].max()
    if any(_two_in_a_row(s[list(w)] > q) for w in EVENTS.values()):
        return 'threshold'
    return 'score'


def single_feature_signal(ks_real, ks_ctrl, w):
    """Number of features that signal in real only, and in control only (benchmark), within event windows w."""
    q = ks_real[:N_QUIET].max(0); w = list(w)
    hi_r, hi_c = ks_real[w] > q, ks_ctrl[w] > q
    pair = lambda a, b: int(((a[1:] & a[:-1]) & ~(b[1:] | b[:-1])).any(0).sum())
    return pair(hi_r, hi_c), pair(hi_c, hi_r)


def stream_tables(R, inactive_all_levels):
    """R: {dataset: [analyse_stream records]}. inactive_all_levels: set of (dataset, stream) inactive at 2, 5, 10%."""
    st, ev, wn, pt, ac = [], [], [], [], []
    for ds, recs in R.items():
        for r in recs:
            tau = r['tau']; sr, sc = r['ks_real'].mean(1), r['ks_control'].mean(1)
            ceil = r['shift'].mean(1); s = r['stream']; inactive = not r['purchases']
            assert (sr <= sc + ceil + 1e-9).all(), f'{ds} s{s}: bound violated'
            ctrl_buys = [t for t in r['control_fires'] if t <= LAST]
            if inactive:
                st.append(dict(dataset=ds, stream=s, always_inactive=(ds, s) in inactive_all_levels,
                               category=category(sr, tau, r['fires'], r['purchases']),
                               control_category=category(sc, tau, r['control_fires'], ctrl_buys), tau=tau,
                               quiet_median=float(np.median(sr[:N_QUIET])), quiet_max=float(sr[:N_QUIET].max()),
                               drift_median=float(np.median(sr[N_QUIET:])), drift_max=float(sr[N_QUIET:].max()),
                               max_ratio=float(sr[N_QUIET:].max() / tau),
                               quiet_windows_exceeding=int((sr[:N_QUIET] > tau).sum()),
                               windows_exceeding=int((sr[N_QUIET:] > tau).sum()),
                               control_windows_exceeding=int((sc[N_QUIET:] > tau).sum()),
                               degraded_windows=int((np.array(r['frozen_recall'])[N_QUIET:] < RECALL_CUT).sum())))
            else:
                rise = float(np.median(sr[N_QUIET:]) - np.median(sr[:N_QUIET]))
                rise_c = float(np.median(sc[N_QUIET:]) - np.median(sr[:N_QUIET]))
                b = np.array(r['benign_score'])
                ac.append(dict(dataset=ds, stream=s, fires=str(r['fires']), control_fires=str(r['control_fires']),
                               rise_real=rise, rise_control=rise_c, control_share=rise_c / rise if rise > 0 else np.nan,
                               rise_benign_rows=float(np.median(b[N_QUIET:]) - np.median(b[:N_QUIET]))))
            det = detected(r['fires'])
            for n, w in EVENTS.items():
                i = list(w); gap = tau - sc[i]; oor = ceil[i] < gap
                nr, nc = single_feature_signal(r['ks_real'], r['ks_control'], w)
                deg = int((np.array(r['frozen_recall'])[i] < RECALL_CUT).sum())
                ev.append(dict(dataset=ds, stream=s, event=n, inactive=inactive, detected=det[n],
                               windows_out_of_reach=int(oor.sum()), out_of_reach=bool(oor.sum() >= OUT_OF_REACH_MIN),
                               median_gap=float(np.median(gap)), median_ceiling=float(np.median(ceil[i])),
                               median_change=float(np.median(sr[i] - sc[i])), degraded_windows=deg,
                               degraded=deg >= DEGRADED_MIN, signal_features=nr, swapped_features=nc,
                               marginal_signal=nr > nc, max_feature_shift=float(r['shift'][i].max())))
            for t in range(N_WIN):
                wn.append(dict(dataset=ds, stream=s, window=t, tau=tau, score_real=sr[t], score_control=sc[t],
                               score_benign_rows=r['benign_score'][t], ceiling=ceil[t], score_used_by_t1=r['scores'][t],
                               frozen_recall=r['frozen_recall'][t]))
            for x in r['replays']:
                dr, dc = detected(x['real']), detected(x['control'])
                for n in EVENTS:
                    first = next((t for t in x['real'] if t in EVENTS[n]), None)
                    pt.append(dict(alarm_in_degraded=first is not None and r['frozen_recall'][first] < RECALL_CUT, dataset=ds, stream=s, multiplier=x['multiplier'], persistence=x['persistence'],
                                   event=n, real=dr[n], control=dc[n],
                                   quiet_fires=sum(t < N_QUIET for t in x['real']) if n == 'A' else 0))
    return {k: pd.DataFrame(v) for k, v in dict(streams=st, events=ev, windows=wn, replays=pt, active=ac).items()}


def persistence_table(P, by=()):
    """Events detected in real and control, split, and quiet fires, per setting."""
    P = P.assign(both=P.real & P.control, real_only=P.real & ~P.control, control_only=~P.real & P.control)
    g = P.groupby([*by, 'multiplier', 'persistence'], sort=False)
    T = g.agg(events=('real', 'size'), real=('real', 'sum'), control=('control', 'sum'), both=('both', 'sum'),
              alarm_in_degraded=('alarm_in_degraded', 'sum'), real_only=('real_only', 'sum'), control_only=('control_only', 'sum'), quiet_fires=('quiet_fires', 'sum'))
    T['missed'] = T.events - T.real
    T['quiet_fires_per_100'] = 100 * T.quiet_fires / (T.events / len(EVENTS) * N_QUIET)
    return T.reset_index()


def persistence_gain(P):
    """At T1's own tau: what persistence 1 adds over 2 (blocked and prevented; PLAN_47 Q4)."""
    x = P[P.multiplier == 1.0].pivot_table(index=['dataset', 'stream', 'event'], columns='persistence',
                                           values=['real', 'control'], aggfunc='first').astype(bool)
    gr, gc = x['real'][1] & ~x['real'][2], x['control'][1] & ~x['control'][2]
    q = P[P.multiplier == 1.0].groupby('persistence').quiet_fires.sum()
    n = P[(P.multiplier == 1.0) & (P.persistence == 1)].shape[0] / len(EVENTS)
    out = dict(real_gained=int(gr.sum()), control_gained=int(gc.sum()),
               real_gained_specific=int((gr & ~x['control'][1]).sum()), real_gained_also_control=int((gr & x['control'][1]).sum()),
               control_gained_only=int((gc & ~x['real'][1]).sum()),
               extra_quiet_fires=int(q[1] - q[2]), extra_quiet_fires_per_100=float(100 * (q[1] - q[2]) / (n * N_QUIET)))
    out['reading'] = ('suppressed some family-specific alarms' if out['real_gained_specific'] > out['control_gained_only']
                      else 'no evidence that family-specific alarms were suppressed')
    return out


def prevalence_table(L, always):
    """L: {(dataset, stream): {level: dict(tau, fixed_scores, purchases)}}."""
    rows = []
    for (ds, s), by in L.items():
        for p, r in sorted(by.items()):
            f = np.asarray(r['fixed_scores'])
            rows.append(dict(dataset=ds, stream=s, level=p, always_inactive=(ds, s) in always, bought=len(r['purchases']) > 0,
                             tau=r['tau'], quiet_median=float(np.median(f[:N_QUIET])),
                             drift_median=float(np.median(f[N_QUIET:])), drift_max=float(f[N_QUIET:].max()), max_ratio=float(f[N_QUIET:].max() / r['tau']),
                             windows_exceeding=int((f[N_QUIET:] > r['tau']).sum()),
                             headroom=float(r['tau'] - f[N_QUIET:].max())))
    T = pd.DataFrame(rows)
    w = T.pivot(index=['dataset', 'stream', 'always_inactive'], columns='level', values=['tau', 'drift_median'])
    lo, hi = min(T.level), max(T.level)
    C = pd.DataFrame(dict(tau_change=w['tau'][hi] - w['tau'][lo],
                          drift_median_change=w['drift_median'][hi] - w['drift_median'][lo])).reset_index()
    C['reading'] = np.where(C.tau_change >= C.drift_median_change, 'threshold kept pace', 'score gained on the threshold')
    return T, C


def episodes(recall):
    """Runs of consecutive windows with recall below the cut: list of (first, last)."""
    bad = [v < RECALL_CUT for v in recall]; out, start = [], None
    for t, b in enumerate(bad + [False]):
        if b and start is None:
            start = t
        elif not b and start is not None:
            out.append((start, t - 1)); start = None
    return out


def episode_table(R):
    """Q6: degraded episodes of the frozen model and T1's response; one row per episode, and one per stream."""
    ep, st = [], []
    for ds, recs in R.items():
        for r in recs:
            buys = r['purchases']; E = episodes(r['frozen_recall'])
            deg = [t for a, b in E for t in range(a, b + 1)]
            for a, b in E:
                nxt = [t for t in buys if t >= a]
                ep.append(dict(dataset=ds, stream=r['stream'], inactive=not buys, first=a, last=b, windows=b - a + 1,
                               answered=bool(nxt), delay=(nxt[0] - a) if nxt else np.nan,
                               mean_recall=float(np.mean(r['frozen_recall'][a:b + 1]))))
            st.append(dict(dataset=ds, stream=r['stream'], inactive=not buys, episodes=len(E), degraded_windows=len(deg),
                           degraded_without_later_purchase=sum(not any(t >= d for t in buys) for d in deg),
                           longest_episode=max((b - a + 1 for a, b in E), default=0)))
    cols = ['dataset', 'stream', 'inactive', 'first', 'last', 'windows', 'answered', 'delay', 'mean_recall']
    return pd.DataFrame(ep, columns=cols), pd.DataFrame(st)


def summaries(ks):
    """mean (T1), top-k (T2's k) and maximum of per-feature KS, per window."""
    k = top_k(ks.shape[1])
    return dict(mean=ks.mean(1), topk=np.sort(ks, axis=1)[:, -k:].mean(1), max=ks.max(1))


def dilution_table(R):
    """Q7: per event and summary, does it rise above its own quiet maximum in two windows in a row?"""
    rows = []
    for ds, recs in R.items():
        for r in recs:
            a, c = summaries(r['ks_real']), summaries(r['ks_control'])
            for name in a:
                q = a[name][:N_QUIET].max()
                for n, w in EVENTS.items():
                    i = list(w)
                    rows.append(dict(dataset=ds, stream=r['stream'], inactive=not r['purchases'], event=n, summary=name,
                                     real=_two_in_a_row(a[name][i] > q), control=_two_in_a_row(c[name][i] > q),
                                     ratio_to_quiet_max=float(a[name][i].max() / q) if q > 0 else np.nan,
                                     real_minus_control=float(np.median(a[name][i] - c[name][i]))))
    return pd.DataFrame(rows)


def dilution_summary(D):
    D = D.assign(both=D.real & D.control, real_only=D.real & ~D.control, control_only=~D.real & D.control)
    T = D.groupby('summary', sort=False).agg(events=('real', 'size'), both=('both', 'sum'), real_only=('real_only', 'sum'),
                                             control_only=('control_only', 'sum'),
                                             median_ratio_to_quiet_max=('ratio_to_quiet_max', 'median'),
                                             median_real_minus_control=('real_minus_control', 'median'))
    T['net'] = T.real_only - T.control_only
    return T, ('dilution supported' if max(T.net['topk'], T.net['max']) > T.net['mean'] else 'dilution not supported')
