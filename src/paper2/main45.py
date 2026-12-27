"""Notebook 45 (Paper 2 main experiment): per-stream runs, matched controls and the pre-registered analysis.

Everything here follows preregistration/PREREG_45.md as frozen at commit d4d05f2. The policy code
(`runner.py`), the triggers (`triggers.py`) and the exact tests (`stats.py`) are used unchanged; notebook 45 checks
that they are byte-identical to the frozen commit before it runs.
"""
from __future__ import annotations

import time
from fractions import Fraction

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.paper2.runner import FN_COST, FP_COST, N_DRIFT, N_QUIET, run_stream, summarize
from src.paper2.stats import hodges_lehmann_exact, signed_rank_exact
from src.paper2.triggers import TRIGGERS, fill, per_feature_ks, run_trigger, warmup_medians, window_score

PRIMARY = [  # dataset, clean file, lab, extra columns removed (same as notebook 42)
    ('unsw_nb15_full', 'unsw_nb15_full', 'UNSW Canberra', ['sttl', 'dttl', 'ct_state_ttl']),
    ('ton_iot_full', 'ton_iot_full', 'UNSW Canberra', []),
    ('cicids2017', 'cicids2017', 'CIC', []),
    ('cse_cic_ids2018', 'cse_cic_ids2018', 'CIC', []),
    ('ctu_13', 'ctu_13', 'CTU', []),
    ('5g_nidd', '5g_nidd', 'Oulu', []),
    ('kitsune', 'kitsune', 'Ben-Gurion', []),
    ('n_baiot', 'n_baiot', 'Ben-Gurion', []),
]
N_STREAMS, WIN = 5, 2_000
N_WIN = N_QUIET + N_DRIFT
ONSETS = {'A': N_QUIET, 'B': N_QUIET + N_DRIFT // 2}
FLOWS_STREAM = N_WIN * WIN                       # 60,000
CONTROL_SEED = 42 + 1000                         # PREREG_45 section 5a
T1_POLICIES = ['frozen', 'triggered', 'periodic', 'periodic_fixed', 'random_time', 'triggered_replace',
               'full_cumulative']
SUBSETS = {'all': list(range(N_WIN)), 'drift': list(range(N_QUIET, N_WIN)),
           'noonset': [t for t in range(N_WIN) if t not in ONSETS.values()]}

key = lambda c: ''.join(ch for ch in str(c).lower() if ch.isalnum())


# ---------------------------------------------------------------- data
def load_dataset(clean_dir, file, extra):
    """Same loading as notebook 42 (row positions in the stream index refer to this frame)."""
    df = pd.read_parquet(clean_dir / f'{file}.parquet')
    fam = df.pop('family').astype(str).to_numpy()
    if 'time' in df:
        df.pop('time')
    df = df.drop(columns=[c for c in df.columns if key(c) in {key(e) for e in extra}])
    for e in extra:
        assert not any(key(c) == key(e) for c in df.columns), f'{e} still present'
    Xdf = df.apply(pd.to_numeric, errors='coerce').astype('float32').replace([np.inf, -np.inf], np.nan)
    H = pd.util.hash_pandas_object(Xdf, index=False).to_numpy()        # same row hash as notebook 42
    return Xdf.to_numpy(), fam, H


def control_plan(S, fam):
    """Replacement rows for the matched no-new-family controls (PREREG_45 section 5a), by row identity.

    For each seen family: its rows not used anywhere in the dataset's stream index, sorted by row index, permuted
    once with default_rng(CONTROL_SEED) (families in sorted name order, one generator per dataset). Streams 0-4 in
    order, windows 10-29 in order, take the next rows without replacement, one per novel-family row replaced.
    Returns {stream: {window: rows}} for streams that fit, and {stream: reason} for streams skipped.
    """
    used = np.unique(S.row.to_numpy())
    rng = np.random.default_rng(CONTROL_SEED)
    seen_of = {s: S[(S.stream == s) & (S.segment == 'warmup') & (S.family != 'benign')].family.iloc[0]
               for s in range(N_STREAMS)}
    pools = {}
    for f_ in sorted(set(seen_of.values())):
        pools[f_] = rng.permutation(np.setdiff1d(np.flatnonzero(fam == f_), used))
    ptr = {f_: 0 for f_ in pools}
    plan, skipped, taken = {}, {}, []
    for s in range(N_STREAMS):
        f_ = seen_of[s]; need = {}
        for t in range(N_QUIET, N_WIN):
            w = S[(S.stream == s) & (S.window == t)]
            need[t] = int((w.family != 'benign').sum())
        total = sum(need.values())
        if ptr[f_] + total > len(pools[f_]):
            skipped[s] = f'{f_}: {len(pools[f_]) - ptr[f_]} unused rows left, {total} needed'
            continue
        plan[s] = {}
        for t in range(N_QUIET, N_WIN):
            rows = pools[f_][ptr[f_]:ptr[f_] + need[t]]; ptr[f_] += need[t]
            plan[s][t] = rows; taken.append(rows)
    if taken:
        allr = np.concatenate(taken)
        assert len(np.intersect1d(allr, used)) == 0, 'a control row is used by a real stream'
        assert len(np.unique(allr)) == len(allr), 'a control row is used twice'
        for s, by_t in plan.items():
            assert all((fam[r] == seen_of[s]).all() for r in by_t.values()), 'control row of the wrong family'
    return plan, skipped, seen_of


# ---------------------------------------------------------------- one stream
def _counts(per_window, sel, sfx=''):
    tp = sum(per_window[i]['tp' + sfx] for i in sel); fp = sum(per_window[i]['fp' + sfx] for i in sel)
    fn = sum(per_window[i]['fn' + sfx] for i in sel); tn = sum(per_window[i]['tn' + sfx] for i in sel)
    return dict(num=int(FN_COST * fn + FP_COST * fp), n=int(tp + fp + fn + tn), tp=int(tp), fp=int(fp), fn=int(fn),
                tn=int(tn))


def _policy_record(run, budget):
    W = run['per_window']
    rec = dict(summarize(run, budget=budget), retrain_windows=list(run['retrain_windows']))
    for name, sel in SUBSETS.items():
        c = _counts(W, sel)
        rec[f'{name}_num'], rec[f'{name}_n'] = c['num'], c['n']
    if 'tp_u' in W[0]:
        c = _counts(W, SUBSETS['all'], '_u')
        rec['unseen_num'], rec['unseen_n'] = c['num'], c['n']
    return rec


def run_one_stream(A, S, s, control_rows, X, *, seed, prevalence=0.05, per_retrain=500, budget=2_500, rf_kw=None):
    """rf_kw=None uses the pre-registered forest (runner.RF_KW); other values are for code tests only."""
    """All pre-registered runs for one stream. Returns a plain dict (checkpointed by the notebook)."""
    t0 = time.time()
    out = dict(stream=s, policies={}, trig={}, control={})
    # T1: every policy; T2 and T0: triggered and its budget-matched periodic comparator
    for trig, pols in (('T1', T1_POLICIES), ('T2', ['triggered', 'periodic']), ('T0', ['triggered', 'periodic'])):
        runs, cal, _ = run_stream(A, trigger=trig, prevalence=prevalence, seed=seed, per_retrain=per_retrain,
                                  budget=budget, policies=pols, rf_kw=rf_kw)
        for p, r in runs.items():
            if p in pols:
                out['policies'][f'{trig}:{p}'] = _policy_record(r, budget)
        tr = runs['triggered']
        out['trig'][trig] = dict(tau=cal['tau_eff'], tau_disjoint=cal['tau_disjoint'], tau_perm=cal['tau_perm'],
                                 fires=list(tr['fires']), purchases=[w['window'] for w in tr['per_window'] if w['labels']],
                                 scores=[w['score'] for w in tr['per_window']])
        if trig == 'T1':
            fz = runs['frozen']['per_window']
            out['frozen_cost'] = [(FN_COST * w['fn'] + FP_COST * w['fp']) / (w['tp'] + w['fp'] + w['fn'] + w['tn'])
                                  for w in fz]
            out['frozen_recall'] = [w['tp'] / (w['tp'] + w['fn']) if (w['tp'] + w['fn']) else np.nan for w in fz]
    # fixed-reference scores (relevance) and the control replay use the same preprocessing as run_stream
    med = warmup_medians(A['warm_X'])
    warm_X = fill(A['warm_X'], med); ref0 = warm_X[A['warm_y'] == 0]
    Xw = [fill(x, med) for x in A['Xw']]
    fks = [per_feature_ks(ref0, w) for w in Xw]
    out['score_fixed'] = {'mean': [window_score(f, 'mean') for f in fks], 'topk': [window_score(f, 'topk') for f in fks]}
    if control_rows is not None:
        ss = S[S.stream == s]; Xc = []
        for t in range(N_WIN):
            w = ss[ss.window == t]
            if t < N_QUIET:
                Xc.append(Xw[t]); continue
            ben = w.row[w.family == 'benign'].to_numpy()
            Xc.append(fill(X[np.r_[ben, control_rows[t]]], med))
            assert len(Xc[-1]) == len(Xw[t]), 'control window size differs'
        for trig in TRIGGERS:
            r = run_trigger(ref0, Xc, out['trig'][trig]['tau'], trig, k_persist=2, n_purchases=budget // per_retrain,
                            last_purchase_window=N_WIN - 2)
            out['control'][trig] = dict(fires=list(r['fires']))
    out['seconds'] = time.time() - t0
    return out


# ---------------------------------------------------------------- analysis
def _frac_cost(rec, subset):
    return Fraction(rec[f'{subset}_num'], rec[f'{subset}_n']) if rec[f'{subset}_n'] else None


def dataset_diffs(R, a, b, subset='all'):
    """Exact per-dataset mean over streams of cost(a) - cost(b). R: {dataset: [stream records]}."""
    out = {}
    for ds, recs in R.items():
        vals = []
        for r in recs:
            ca, cb = _frac_cost(r['policies'][a], subset), _frac_cost(r['policies'][b], subset)
            if ca is None or cb is None:
                raise ValueError(f'{ds} stream {r["stream"]}: no rows in subset {subset} (missing primary outcome)')
            vals.append(ca - cb)
        out[ds] = sum(vals, Fraction(0)) / len(vals)
    return out


def dataset_mean_cost(R, a, subset='all'):
    return {ds: sum((_frac_cost(r['policies'][a], subset) for r in recs), Fraction(0)) / len(recs)
            for ds, recs in R.items()}


def test_row(name, d, alternative, *, scale_shift=0.0, note=''):
    vals = list(d.values())
    t = signed_rank_exact(vals, alternative)
    hl = hodges_lehmann_exact(vals)
    two = signed_rank_exact(vals, 'two-sided')
    med = float(np.median([float(v) for v in vals])) if vals else np.nan
    ci = hl['ci']
    return dict(test=name, alternative=alternative, n=t['n'], m=t['m'], zeros=t['n_zero'], p=t['p'],
                p_two_sided=two['p'], p_floor=t['p_floor'], median=med - scale_shift,
                hl=(hl['hl'] - scale_shift) if hl['hl'] is not None else np.nan,
                ci_low=(ci[0] - scale_shift) if ci else np.nan, ci_high=(ci[1] - scale_shift) if ci else np.nan,
                ci_reference_coverage=hl['reference_coverage'], note=note)


def holm(pvals):
    order = np.argsort(pvals); m = len(pvals); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i])); adj[i] = run
    return adj


def practical(d, base):
    r = {}
    for ds in d:
        if base[ds] == 0:
            r[ds] = 0.0 if d[ds] == 0 else -1.0
        else:
            r[ds] = float(d[ds] / base[ds])
    return r


def primary_and_secondary(R, labs):
    rows = []
    d1 = dataset_diffs(R, 'T1:periodic', 'T1:triggered')
    h1 = test_row('H1 periodic(T1) - triggered(T1)', d1, 'greater')
    base = dataset_mean_cost(R, 'T1:periodic'); r = practical(d1, base)
    h1['practical_median_relative_reduction'] = float(np.median(list(r.values())))
    h1['practical_threshold_met'] = h1['practical_median_relative_reduction'] >= 0.10
    h1['supported'] = h1['p'] is not None and h1['p'] < 0.05
    h1['harm'] = bool(h1['p_two_sided'] is not None and h1['p_two_sided'] < 0.05 and h1['median'] < 0
                      and not np.isnan(h1['ci_high']) and h1['ci_high'] < 0)
    dsn = list(d1)
    h1['lodo_medians'] = [float(np.median([float(d1[x]) for x in dsn if x != o])) for o in dsn]
    h1['lolo_medians'] = {L: float(np.median([float(d1[x]) for x in dsn if labs[x] != L])) for L in sorted(set(labs.values()))}
    rows.append(h1)
    # S1: margin-shifted balanced-accuracy differences (floats, rounded by stats.py); reported unshifted
    s1 = {ds: float(np.mean([r_['policies']['T1:triggered']['all_bal_acc'] - r_['policies']['T1:full_cumulative']['all_bal_acc']
                             for r_ in recs])) + 0.01 for ds, recs in R.items()}
    sec = [test_row('S1 non-inferiority BA(triggered) - BA(full) + 0.01', s1, 'greater', scale_shift=0.01,
                    note='effect and CI on the unshifted scale; margin -0.01'),
           test_row('S2 fixed - triggered', dataset_diffs(R, 'T1:periodic_fixed', 'T1:triggered'), 'greater'),
           test_row('S3 random - triggered', dataset_diffs(R, 'T1:random_time', 'T1:triggered'), 'greater'),
           test_row('S4 replace - accumulate', dataset_diffs(R, 'T1:triggered_replace', 'T1:triggered'), 'two-sided'),
           test_row('S5 periodic(T2) - triggered(T2)', dataset_diffs(R, 'T2:periodic', 'T2:triggered'), 'greater')]
    adj = holm(np.array([s['p'] for s in sec]))
    for s, a in zip(sec, adj):
        s['p_holm'] = float(a); s['significant_holm'] = bool(a < 0.05)
    rows += sec
    rows.append(test_row('Robustness: periodic(T0) - triggered(T0)', dataset_diffs(R, 'T0:periodic', 'T0:triggered'),
                         'greater', note='not in the Holm set'))
    return pd.DataFrame(rows), d1


def sensitivity(R, labs, d1):
    rows = []
    for sub in ('unseen', 'noonset', 'drift'):
        d = dataset_diffs(R, 'T1:periodic', 'T1:triggered', sub)
        rows.append(test_row(f'H1 on {sub} rows/windows', d, 'greater', note='sensitivity, no claim alone'))
    lab_means = {}
    for L in sorted(set(labs.values())):
        v = [d1[x] for x in d1 if labs[x] == L]
        lab_means[L] = sum(v, Fraction(0)) / len(v)
    rows.append(test_row('H1 at lab level (5 lab means)', lab_means, 'greater', note='direction check, floor 1/32'))
    return pd.DataFrame(rows)


def policy_table(R):
    rows = []
    for ds, recs in R.items():
        for r in recs:
            for p, rec in r['policies'].items():
                rows.append(dict(dataset=ds, stream=r['stream'], policy=p,
                                 **{k: v for k, v in rec.items() if k != 'retrain_windows'},
                                 retrain_windows=str(rec['retrain_windows'])))
    return pd.DataFrame(rows)


def _events(fires, purchases, budget_n=5):
    ev = {}
    for name, o in ONSETS.items():
        hit = [f for f in fires if o <= f <= o + 9]
        first = hit[0] if hit else None
        ev[name] = dict(detected=first is not None, delay=(first - o) if first is not None else np.nan,
                        with_budget=first is not None and first in purchases)
    return ev


def diagnostics(R):
    """PREREG_45 section 5a: events, quiet fires, budget, relevance, controls. Descriptive only."""
    ev_rows, rel_rows, ctl_rows = [], [], []
    for ds, recs in R.items():
        for r in recs:
            rec_ = np.array(r['frozen_recall'], float); cost_ = np.array(r['frozen_cost'], float)
            for trig, tinfo in r['trig'].items():
                ev = _events(tinfo['fires'], tinfo['purchases'])
                purch = tinfo['purchases']
                for name, e in ev.items():
                    ev_rows.append(dict(dataset=ds, stream=r['stream'], trigger=trig, event=name, **e,
                                        quiet_fires=sum(1 for f in tinfo['fires'] if f < N_QUIET),
                                        budget_gone_before_B=len(purch) >= 5 and max(purch) < ONSETS['B']))
                score = np.array(r['score_fixed'][TRIGGERS[trig]['score']], float)
                const = np.ptp(score) == 0 or np.ptp(cost_) == 0
                rho = np.nan if const else float(spearmanr(score, cost_).statistic)
                rel_rows.append(dict(dataset=ds, stream=r['stream'], trigger=trig, spearman=rho, spearman_defined=not const,
                                     score=list(score), degraded=list((rec_ < 0.8).astype(int))))
                if trig in r['control']:
                    cev = _events(r['control'][trig]['fires'], [])
                    for name in ONSETS:
                        ctl_rows.append(dict(dataset=ds, stream=r['stream'], trigger=trig, event=name,
                                             real=ev[name]['detected'], control=cev[name]['detected'],
                                             real_delay=ev[name]['delay'], control_delay=cev[name]['delay']))
    EV, REL, CTL = pd.DataFrame(ev_rows), pd.DataFrame(rel_rows), pd.DataFrame(ctl_rows)
    out = {}
    # per dataset and trigger
    g = EV.groupby(['dataset', 'trigger'])
    out['events'] = g.agg(events=('detected', 'size'), detected=('detected', 'sum'), with_budget=('with_budget', 'sum'),
                          median_delay=('delay', 'median')).reset_index()
    q = EV[EV.event == 'A'].groupby(['dataset', 'trigger'])
    out['events'] = out['events'].merge(q.agg(quiet_fires_per_100=('quiet_fires', lambda x: 100 * x.sum() / (N_QUIET * len(x))),
                                              streams_budget_gone_before_B=('budget_gone_before_B', 'sum')).reset_index())
    out['events']['missed'] = out['events'].events - out['events'].detected
    rel = []
    for (ds, trig), h in REL.groupby(['dataset', 'trigger']):
        y = np.concatenate([np.array(v) for v in h.degraded]); sc = np.concatenate([np.array(v) for v in h.score])
        auc = float(roc_auc_score(y, sc)) if 0 < y.sum() < len(y) else np.nan
        dfn = h[h.spearman_defined]
        rel.append(dict(dataset=ds, trigger=trig, spearman_mean=float(dfn.spearman.mean()) if len(dfn) else np.nan,
                        undefined_streams=int((~h.spearman_defined).sum()), auroc_pooled=auc, degraded_windows=int(y.sum())))
    out['relevance'] = pd.DataFrame(rel)
    tests = []
    for trig, h in out['relevance'].groupby('trigger'):
        v = h.dropna(subset=['spearman_mean'])
        t = signed_rank_exact(v.spearman_mean.tolist(), 'two-sided')
        tests.append(dict(trigger=trig, measure='dataset mean Spearman vs 0', missing_datasets=int(len(h) - len(v)),
                          undefined_streams=int(h.undefined_streams.sum()), median=float(v.spearman_mean.median()) if len(v) else np.nan,
                          n=t['n'], m=t['m'], p_two_sided=t['p'], p_floor=t['p_floor']))
    if len(CTL):
        CTL['pair'] = np.select([CTL.real & CTL.control, CTL.real & ~CTL.control, ~CTL.real & CTL.control],
                                ['both', 'real only', 'control only'], 'neither')
        CTL['delay_diff'] = CTL.real_delay - CTL.control_delay
        pt = CTL.groupby(['dataset', 'trigger']).agg(pairs=('real', 'size'), real_detected=('real', 'sum'),
                                                     control_detected=('control', 'sum')).reset_index()
        pt['real_rate'] = pt.real_detected / pt.pairs; pt['control_rate'] = pt.control_detected / pt.pairs
        pt['rate_diff'] = pt.real_rate - pt.control_rate
        counts = CTL.groupby(['trigger', 'pair']).size().unstack(fill_value=0).reset_index()
        dd = CTL[CTL.pair == 'both'].groupby('trigger').delay_diff.agg(['count', 'median', 'mean']).reset_index()
        out['control_pairs'], out['control_counts'], out['control_delay'] = pt, counts, dd
        for trig, h in pt.groupby('trigger'):
            t = signed_rank_exact([Fraction(int(a) - int(c), int(n)) for a, c, n in
                                   zip(h.real_detected, h.control_detected, h.pairs)], 'two-sided')
            tests.append(dict(trigger=trig, measure='dataset real - control detection rate', missing_datasets=0,
                              undefined_streams=0, median=float(h.rate_diff.median()), n=t['n'], m=t['m'],
                              p_two_sided=t['p'], p_floor=t['p_floor']))
    out['tests'] = pd.DataFrame(tests)
    out['event_rows'], out['control_rows'] = EV, CTL
    return out
