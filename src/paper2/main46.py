"""Notebook 46 (Paper 2 robustness analyses), written to design/PLAN_46.md and PREREG_45.md section 5.

Every result here is robustness: no claim rests on it alone. The policy code (`runner.py`), the triggers
(`triggers.py`) and the exact tests (`stats.py`) are used unchanged from the pre-registration commit d4d05f2; the
analysis helpers come from `main45.py` (notebook 45) unchanged. This module only builds the variant streams,
runs T1 with its budget-matched periodic comparator, and tabulates the H1 comparison under each variant.
"""
from __future__ import annotations

import time
from fractions import Fraction

import numpy as np
import pandas as pd

from src.paper2.main45 import N_STREAMS, N_WIN, WIN, _counts, _policy_record, practical, test_row
from src.paper2.runner import N_QUIET, run_stream

POLICIES = ['frozen', 'triggered', 'periodic']
PREV_LEVELS = (0.02, 0.05, 0.10)
PREV_SEED = 4600
EXPECTED_DROP = {('unsw_nb15_full', 3), ('ton_iot_full', 3), ('5g_nidd', 3)}   # PREREG_45 section 5
WARM_BENIGN, CAL_BENIGN = 10_000, 12_000
BENIGN_PER_STREAM = WARM_BENIGN + N_WIN * (WIN - int(WIN * 0.05))           # 67,000 (notebook 42)


# ---------------------------------------------------------------- one stream, one variant
def run_variant(A, *, seed, prevalence=0.05, per_retrain=500, budget=2_500, delay=0, rf_kw=None):
    """T1 frozen / triggered / periodic on one assembled stream. Returns a plain dict (checkpointed)."""
    t0 = time.time()
    runs, cal, _ = run_stream(A, trigger='T1', prevalence=prevalence, seed=seed, per_retrain=per_retrain,
                              budget=budget, delay=delay, policies=POLICIES, rf_kw=rf_kw)
    out = dict(policies={}, settings=dict(prevalence=prevalence, per_retrain=per_retrain, budget=budget, delay=delay))
    for p in POLICIES:
        rec = _policy_record(runs[p], budget)
        c = _counts(runs[p]['per_window'], list(range(N_WIN)))
        rec.update(all_tp=c['tp'], all_fp=c['fp'], all_fn=c['fn'], all_tn=c['tn'])
        out['policies'][f'T1:{p}'] = rec
    tr = runs['triggered']
    out['trig'] = dict(tau=cal['tau_eff'], fires=list(tr['fires']),
                       purchases=[w['window'] for w in tr['per_window'] if w['labels']])
    assert runs['periodic']['labels'] == tr['labels'], 'periodic labels differ from triggered'
    out['seconds'] = time.time() - t0
    return out


# ---------------------------------------------------------------- matched prevalence streams (R7)
def benign_slice(S, fam, s):
    """The stream's benign slice as notebook 42 cut it; returns (its 67,000 rows, the rows after them in the slice)."""
    ben = np.flatnonzero(fam == 'benign')
    cal = ben[-CAL_BENIGN:]; rest = ben[:-CAL_BENIGN]; L = len(rest) // N_STREAMS
    assert set(cal.tolist()) == set(S.row[S.segment == 'calibration'].tolist()), 'calibration pool differs from notebook 42'
    bb = rest[s * L: s * L + BENIGN_PER_STREAM]
    own = S[(S.stream == s) & (S.family == 'benign')].row
    assert set(bb.tolist()) == set(own.tolist()), f'stream {s}: benign slice differs from notebook 42'
    return bb, rest[s * L + BENIGN_PER_STREAM:(s + 1) * L]


def prevalence_plan(S, fam, levels=PREV_LEVELS, seed=PREV_SEED):
    """Extra attack rows per (level, stream, window) and the rule table (PLAN_46 section 2, R7).

    For a level above 5%, each window needs round(2000 p) - 100 extra rows of its attack family, taken from that
    family's rows that no notebook 42 stream uses, in one fixed random order per family, stream 0-4 and window
    0-29 in order, never twice. A stream that cannot be filled takes nothing. Returns (extras, table), extras =
    {level: {stream: {window: rows}}} for streams that fit at that level.
    """
    used = np.unique(S.row.to_numpy())
    ev = S[S.window >= 0]
    extras, table = {}, []
    for p in levels:
        n_att = int(round(p * WIN)); extras[p] = {}
        rng = np.random.default_rng(seed)
        fams = sorted(set(ev.family) - {'benign'})
        pools = {f: rng.permutation(np.setdiff1d(np.flatnonzero(fam == f), used)) for f in fams}
        ptr = {f: 0 for f in fams}
        for s in range(N_STREAMS):
            ss = ev[ev.stream == s]
            need = {}
            for t in range(N_WIN):
                w = ss[ss.window == t]; a = w[w.family != 'benign']
                f = a.family.iloc[0]
                need.setdefault(f, []).append((t, max(0, n_att - len(a)), len(a)))
            ok, rows_t = True, {}
            trial = dict(ptr)
            for f, lst in need.items():
                total = sum(k for _, k, _ in lst)
                own_used = min(n_att, lst[0][2]) * len(lst)
                left = len(pools[f]) - trial[f]
                fits = total <= left
                table.append(dict(level=p, stream=s, family=f, windows=len(lst), rows_needed=n_att * len(lst),
                                  rows_available=own_used + left, fits=fits))
                if not fits:
                    ok = False; continue
                for t, k, _ in lst:
                    rows_t[t] = pools[f][trial[f]:trial[f] + k]; trial[f] += k
            if ok:
                ptr = trial; extras[p][s] = rows_t
        taken = [r for s_ in extras[p].values() for r in s_.values() if len(r)]
        if taken:
            allr = np.concatenate(taken)
            assert len(np.unique(allr)) == len(allr), f'{p}: an extra attack row is used twice'
            assert len(np.intersect1d(allr, used)) == 0, f'{p}: an extra row is used by a notebook 42 stream'
    T = pd.DataFrame(table)
    kept = [s for s in range(N_STREAMS) if all(s in extras[p] for p in levels)]
    return extras, T, kept


def stream_at(S, X, fam, s, p, extras, ben_extra, seed=PREV_SEED):
    """Stream s at prevalence p, in runner.assemble's format. At 5% the windows are exactly notebook 42's."""
    X = np.asarray(X, dtype=np.float32)
    ss = S[S.stream == s]
    w0 = ss[ss.segment == 'warmup']
    warm_X = X[w0.row.to_numpy()]; warm_y = (w0.family.to_numpy() != 'benign').astype(int)
    cal = S[S.segment == 'calibration'].row.to_numpy()
    n_att = int(round(p * WIN)); n_ben = WIN - n_att
    k_ben = max(0, n_ben - (WIN - int(WIN * 0.05)))
    if k_ben:
        assert len(ben_extra) >= k_ben * N_WIN, f'stream {s}: {len(ben_extra)} spare benign rows in its slice, {k_ben * N_WIN} needed'
    Xw, yw, rows = [], [], []
    for t in range(N_WIN):
        w = ss[ss.window == t]
        if n_att == int(WIN * 0.05):
            r = w.row.to_numpy()
        else:
            ben = w.row[w.family == 'benign'].to_numpy(); att = w.row[w.family != 'benign'].to_numpy()
            att = att[:n_att] if n_att <= len(att) else np.r_[att, extras[p][s][t]]
            ben = ben[:n_ben] if n_ben <= len(ben) else np.r_[ben, ben_extra[t * k_ben:(t + 1) * k_ben]]
            r = np.random.default_rng(seed + 1000 * s + t).permutation(np.r_[ben, att])
            assert len(r) == WIN and int((fam[r] != 'benign').sum()) == n_att, f'stream {s} window {t}: size or prevalence wrong'
        rows.append(r); Xw.append(X[r]); yw.append((fam[r] != 'benign').astype(int))
    allr = np.concatenate(rows)
    assert len(np.unique(allr)) == len(allr), f'stream {s} at {p}: a row is used twice'
    return dict(warm_X=warm_X, warm_y=warm_y, warm_benign=warm_X[warm_y == 0], cal_pool=X[cal], Xw=Xw, yw=yw), rows


# ---------------------------------------------------------------- analysis
def counts_from_rates(rec, P, N):
    """FN and FP of one notebook 45 policy record, recovered from its saved rates and checked against 10 FN + FP."""
    fn = rec['all_miss_per_1k_attack'] * P / 1e3; fp = rec['all_fa_per_10k_benign'] * N / 1e4
    fn_i, fp_i = int(round(fn)), int(round(fp))
    assert abs(fn - fn_i) < 1e-6 and abs(fp - fp_i) < 1e-6, 'counts not recoverable'
    assert 10 * fn_i + fp_i == rec['all_num'], 'recovered counts do not match the saved total'
    return fn_i, fp_i


def add_counts(R45, P=3_000, N=57_000):
    """Adds all_fn / all_fp to notebook 45 records (T1 triggered, periodic, frozen) in place."""
    for recs in R45.values():
        for r in recs:
            for p in ('T1:triggered', 'T1:periodic', 'T1:frozen'):
                rec = r['policies'][p]
                rec['all_fn'], rec['all_fp'] = counts_from_rates(rec, P, N)
    return R45


def cost(rec, fn_weight=10):
    if fn_weight == 10:
        return Fraction(rec['all_num'], rec['all_n'])
    return Fraction(fn_weight * rec['all_fn'] + rec['all_fp'], rec['all_n'])


def h1_diffs(R, fn_weight=10):
    """Per-dataset exact mean over streams of cost(periodic) - cost(triggered), and the periodic mean cost."""
    d, base = {}, {}
    for ds, recs in R.items():
        assert recs, f'{ds}: no streams'
        d[ds] = sum((cost(r['policies']['T1:periodic'], fn_weight) - cost(r['policies']['T1:triggered'], fn_weight)
                     for r in recs), Fraction(0)) / len(recs)
        base[ds] = sum((cost(r['policies']['T1:periodic'], fn_weight) for r in recs), Fraction(0)) / len(recs)
    return d, base


def h1_row(name, d, base, *, unit='dataset', note='robustness; no claim alone'):
    row = test_row(name, d, 'greater', note=note)
    r = practical(d, base)
    vals = [float(v) for v in d.values()]
    row.update(unit=unit, min=float(np.min(vals)), max=float(np.max(vals)),
               practical_median_relative_reduction=float(np.median(list(r.values()))),
               positive=int(sum(v > 0 for v in vals)), negative=int(sum(v < 0 for v in vals)))
    row['practical_threshold_met'] = row['practical_median_relative_reduction'] >= 0.10
    row['harm'] = bool(row['p_two_sided'] is not None and row['p_two_sided'] < 0.05 and row['median'] < 0
                       and not np.isnan(row['ci_high']) and row['ci_high'] < 0)
    row['reading'] = ('consistent with notebook 45' if (row['p'] >= 0.05 and not row['harm']
                                                        and not row['practical_threshold_met'])
                      else 'differs (under this setting only)')
    return row


def by_dataset(name, d, base, d45):
    rows = []
    for ds in d:
        rows.append(dict(analysis=name, dataset=ds, d_i=float(d[ds]), d_i_exact=str(d[ds]),
                         r_i=practical({ds: d[ds]}, {ds: base[ds]})[ds],
                         sign=int(np.sign(float(d[ds]))),
                         nb45_d_i=float(d45[ds]) if ds in d45 else np.nan,
                         nb45_sign=int(np.sign(float(d45[ds]))) if ds in d45 else np.nan))
    return rows


def operational(name, R):
    keep = ['all_cost', 'all_bal_acc', 'all_fa_per_10k_benign', 'all_miss_per_1k_attack', 'recovery_delay_A',
            'recovery_delay_B', 'labels', 'unused_budget', 'retrains', 'fit_s', 'quiet_false_fires']
    rows = []
    for ds, recs in R.items():
        for r in recs:
            for p, rec in r['policies'].items():
                if p in ('T1:frozen', 'T1:triggered', 'T1:periodic'):
                    rows.append(dict(analysis=name, dataset=ds, stream=r['stream'], policy=p,
                                     **{k: rec.get(k, np.nan) for k in keep}))
    return rows
