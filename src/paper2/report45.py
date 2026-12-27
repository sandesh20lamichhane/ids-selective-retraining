"""Reporting step for notebook 45 (PREREG_45 addendum 1, 2026-12-27): reads the saved stream checkpoints only.

It changes no run, model, trigger, test or decision rule. It adds what the frozen sections 3-5a ask to be reported
and notebook 45's own tables leave out, and fixes the control-comparison counts:
* every test row reports n (observed datasets), m (non-zero), zeros and missing datasets;
* dataset-level values, with the median and range over datasets, for every 5a measure, including detection delay;
* datasets with no matched control pair are listed as unavailable and counted as missing (notebook 45 dropped them
  silently and reported 0 missing);
* H1 per-dataset d_i and r_i, with range; S2 labels and unused budget; per-dataset operational outcomes;
* sensitivity subsets: a stream with no rows in a subset is left out of its dataset mean and counted.
The tests and estimates themselves are the frozen ones (`stats.py`, and `main45.primary_and_secondary`).
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.paper2.main45 import N_QUIET, ONSETS, dataset_diffs, dataset_mean_cost, practical, primary_and_secondary
from src.paper2.stats import hodges_lehmann_exact, signed_rank_exact
from src.paper2.triggers import TRIGGERS


def test_row(name, values, alternative, *, missing=0, scale_shift=0.0, note=''):
    """Exact test on the finite dataset values (dict dataset -> value or None); None counts as missing."""
    obs = {k: v for k, v in values.items() if v is not None and not (isinstance(v, float) and np.isnan(v))}
    missing = missing + (len(values) - len(obs))
    vals = list(obs.values())
    t = signed_rank_exact(vals, alternative); two = signed_rank_exact(vals, 'two-sided')
    hl = hodges_lehmann_exact(vals); ci = hl['ci']
    f = [float(v) for v in vals]
    return dict(test=name, alternative=alternative, n=t['n'], m=t['m'], zeros=t['n_zero'], missing=missing,
                p=t['p'], p_two_sided=two['p'], p_floor=t['p_floor'],
                median=(float(np.median(f)) - scale_shift) if f else np.nan,
                min=(min(f) - scale_shift) if f else np.nan, max=(max(f) - scale_shift) if f else np.nan,
                hl=(hl['hl'] - scale_shift) if hl['hl'] is not None else np.nan,
                ci_low=(ci[0] - scale_shift) if ci else np.nan, ci_high=(ci[1] - scale_shift) if ci else np.nan,
                ci_reference_coverage=hl['reference_coverage'], note=note)


def summary(series):
    s = pd.Series(series, dtype=float).dropna()
    return dict(datasets=int(len(s)), missing=int(len(series) - len(s)),
                median=float(s.median()) if len(s) else np.nan, min=float(s.min()) if len(s) else np.nan,
                max=float(s.max()) if len(s) else np.nan)


# ------------------------------------------------------------ sections 3 and 4
def primary_report(R, labs):
    T, d1 = primary_and_secondary(R, labs)          # frozen tests and verdicts, unchanged
    base = dataset_mean_cost(R, 'T1:periodic'); r = practical(d1, base)
    H1 = pd.DataFrame(dict(dataset=list(d1), lab=[labs[d] for d in d1], d_i=[float(d1[d]) for d in d1],
                           d_i_exact=[str(d1[d]) for d in d1], c_periodic=[float(base[d]) for d in d1],
                           r_i=[r[d] for d in d1]))
    # the same tests recomputed with n, m, zeros, missing and range; p-values must equal the frozen table
    S1 = {ds: float(np.mean([x['policies']['T1:triggered']['all_bal_acc'] - x['policies']['T1:full_cumulative']['all_bal_acc']
                             for x in recs])) + 0.01 for ds, recs in R.items()}
    spec = [('H1 periodic(T1) - triggered(T1)', d1, 'greater', 0.0),
            ('S1 non-inferiority BA(triggered) - BA(full) + 0.01', S1, 'greater', 0.01),
            ('S2 fixed - triggered', dataset_diffs(R, 'T1:periodic_fixed', 'T1:triggered'), 'greater', 0.0),
            ('S3 random - triggered', dataset_diffs(R, 'T1:random_time', 'T1:triggered'), 'greater', 0.0),
            ('S4 replace - accumulate', dataset_diffs(R, 'T1:triggered_replace', 'T1:triggered'), 'two-sided', 0.0),
            ('S5 periodic(T2) - triggered(T2)', dataset_diffs(R, 'T2:periodic', 'T2:triggered'), 'greater', 0.0),
            ('Robustness: periodic(T0) - triggered(T0)', dataset_diffs(R, 'T0:periodic', 'T0:triggered'), 'greater', 0.0)]
    full = pd.DataFrame([test_row(n_, v, alt, scale_shift=sh) for n_, v, alt, sh in spec])
    assert list(full.test) == list(T.test) and np.allclose(full.p, T.p) and np.allclose(full.p_two_sided, T.p_two_sided)
    keep = ['p_holm', 'significant_holm', 'supported', 'harm', 'practical_median_relative_reduction',
            'practical_threshold_met', 'lodo_medians', 'lolo_medians']
    T = full.join(T[[c for c in keep if c in T]])
    rng = dict(d_i_min=H1.d_i.min(), d_i_max=H1.d_i.max(), r_i_min=H1.r_i.min(), r_i_max=H1.r_i.max())
    # S2: labels used and unused budget, next to the test
    lab_rows = []
    for ds, recs in R.items():
        for pol in ('T1:periodic_fixed', 'T1:triggered'):
            lab_rows.append(dict(dataset=ds, policy=pol,
                                 labels=np.mean([x['policies'][pol]['labels'] for x in recs]),
                                 unused_budget=np.mean([x['policies'][pol]['unused_budget'] for x in recs])))
    S2L = pd.DataFrame(lab_rows).pivot(index='dataset', columns='policy')
    S2L.columns = [f'{a}_{b.split(":")[1]}' for a, b in S2L.columns]
    return T, H1, rng, S2L.reset_index()


# ------------------------------------------------------------ section 5
def _subset_values(R, a, b, subset):
    out, dropped = {}, 0
    for ds, recs in R.items():
        v = []
        for x in recs:
            pa, pb = x['policies'][a], x['policies'][b]
            if pa.get(f'{subset}_n', 0) and pb.get(f'{subset}_n', 0):
                v.append(Fraction(pa[f'{subset}_num'], pa[f'{subset}_n']) - Fraction(pb[f'{subset}_num'], pb[f'{subset}_n']))
            else:
                dropped += 1
        out[ds] = (sum(v, Fraction(0)) / len(v)) if v else None
    return out, dropped


def sensitivity_report(R, labs, d1):
    rows = []
    for sub in ('unseen', 'noonset', 'drift'):
        v, dropped = _subset_values(R, 'T1:periodic', 'T1:triggered', sub)
        rows.append(test_row(f'H1 on {sub} rows/windows', v, 'greater',
                             note=f'sensitivity; streams with no rows in the subset: {dropped}'))
    lab_means = {}
    for L in sorted(set(labs.values())):
        v = [d1[x] for x in d1 if labs[x] == L]
        lab_means[L] = sum(v, Fraction(0)) / len(v)
    rows.append(test_row('H1 at lab level (5 lab means)', lab_means, 'greater', note='direction check, floor 1/32'))
    lolo = {L: float(np.median([float(d1[x]) for x in d1 if labs[x] != L])) for L in sorted(set(labs.values()))}
    return pd.DataFrame(rows), lolo


OPS = ['all_cost', 'all_bal_acc', 'all_fa_per_10k_benign', 'all_miss_per_1k_attack', 'recovery_delay_A',
       'recovery_delay_B', 'labels', 'unused_budget', 'retrains', 'fit_s', 'quiet_false_fires']


def operational_report(R):
    rows = []
    for ds, recs in R.items():
        for pol in recs[0]['policies']:
            d = dict(dataset=ds, policy=pol)
            for k in OPS:
                d[k] = float(np.nanmean([x['policies'][pol][k] for x in recs]))
            rows.append(d)
    by_ds = pd.DataFrame(rows)
    over = by_ds.groupby('policy')[OPS].agg(['median', 'min', 'max'])
    over.columns = [f'{a}_{b}' for a, b in over.columns]
    return by_ds, over.reset_index()


# ------------------------------------------------------------ section 5a
def _first_fire(fires, onset):
    hit = [f for f in fires if onset <= f <= onset + 9]
    return hit[0] if hit else None


def diagnostics_report(R):
    ds_rows, rel_rows, pair_rows, ctl_ds = [], [], [], []
    datasets = list(R)
    for ds, recs in R.items():
        for trig in ('T1', 'T2', 'T0'):
            det = wb = ev = gone = qf = 0; delays = []; rhos = []; undefined = 0; ys, scs = [], []
            pairs = rd = cd = 0; ddiff = []; cnt = dict(both=0, real_only=0, control_only=0, neither=0)
            for x in recs:
                t = x['trig'][trig]; purch = t['purchases']
                for name, o in ONSETS.items():
                    ev += 1; f = _first_fire(t['fires'], o)
                    if f is not None:
                        det += 1; delays.append(f - o); wb += int(f in purch)
                    if trig in x.get('control', {}):
                        cf = _first_fire(x['control'][trig]['fires'], o)
                        pairs += 1; rd += f is not None; cd += cf is not None
                        key = ('both' if f is not None and cf is not None else 'real_only' if f is not None
                               else 'control_only' if cf is not None else 'neither')
                        cnt[key] += 1
                        if key == 'both':
                            ddiff.append((f - o) - (cf - o))
                        pair_rows.append(dict(dataset=ds, stream=x['stream'], trigger=trig, event=name, pair=key,
                                              real_delay=(f - o) if f is not None else np.nan,
                                              control_delay=(cf - o) if cf is not None else np.nan))
                gone += int(len(purch) >= 5 and max(purch) < ONSETS['B'])
                qf += sum(1 for f in t['fires'] if f < N_QUIET)
                score = np.array(x['score_fixed'][TRIGGERS[trig]['score']], float)
                cost = np.array(x['frozen_cost'], float); rec = np.array(x['frozen_recall'], float)
                if np.ptp(score) == 0 or np.ptp(cost) == 0:
                    undefined += 1
                else:
                    rhos.append(float(spearmanr(score, cost).statistic))
                ys.append((rec < 0.8).astype(int)); scs.append(score)
            y = np.concatenate(ys); sc = np.concatenate(scs)
            n_str = len(recs)
            ds_rows.append(dict(dataset=ds, trigger=trig, streams=n_str, events=ev, detected=det, missed=ev - det,
                                detection_rate=det / ev, with_budget=wb, with_budget_rate=wb / ev,
                                mean_delay=float(np.mean(delays)) if delays else np.nan,
                                median_delay=float(np.median(delays)) if delays else np.nan,
                                quiet_fires_per_100=100 * qf / (N_QUIET * n_str),
                                streams_budget_gone_before_B=gone, budget_gone_rate=gone / n_str))
            rel_rows.append(dict(dataset=ds, trigger=trig, spearman_mean=float(np.mean(rhos)) if rhos else np.nan,
                                 undefined_streams=undefined, auroc_pooled=float(roc_auc_score(y, sc)) if 0 < y.sum() < len(y) else np.nan,
                                 degraded_windows=int(y.sum()), windows=int(len(y))))
            ctl_ds.append(dict(dataset=ds, trigger=trig, pairs=pairs, available=pairs > 0,
                               real_detected=rd, control_detected=cd,
                               real_rate=rd / pairs if pairs else np.nan, control_rate=cd / pairs if pairs else np.nan,
                               rate_diff=Fraction(rd - cd, pairs) if pairs else None, **cnt,
                               delay_diff_n=len(ddiff), delay_diff_median=float(np.median(ddiff)) if ddiff else np.nan))
    DS, REL, CTL, PAIRS = pd.DataFrame(ds_rows), pd.DataFrame(rel_rows), pd.DataFrame(ctl_ds), pd.DataFrame(pair_rows)
    # median and range over datasets, per trigger and measure
    over = []
    for trig in ('T1', 'T2', 'T0'):
        d = DS[DS.trigger == trig].set_index('dataset'); rl = REL[REL.trigger == trig].set_index('dataset')
        c = CTL[CTL.trigger == trig].set_index('dataset')
        for meas, ser in [('detection_rate', d.detection_rate), ('with_budget_rate', d.with_budget_rate),
                          ('missed', d.missed), ('mean_delay', d.mean_delay), ('quiet_fires_per_100', d.quiet_fires_per_100),
                          ('budget_gone_rate', d.budget_gone_rate), ('spearman_mean', rl.spearman_mean),
                          ('auroc_pooled', rl.auroc_pooled), ('control_real_rate', c.real_rate),
                          ('control_control_rate', c.control_rate),
                          ('control_rate_diff', c.rate_diff.map(lambda v: float(v) if v is not None else np.nan)),
                          ('control_delay_diff_median', c.delay_diff_median)]:
            over.append(dict(trigger=trig, measure=meas, **summary(ser.reindex(datasets))))
    OVER = pd.DataFrame(over)
    tests = []
    for trig in ('T1', 'T2', 'T0'):
        rl = REL[REL.trigger == trig].set_index('dataset').reindex(datasets)
        vals = {k: (None if np.isnan(v) else v) for k, v in rl.spearman_mean.items()}
        row = test_row(f'{trig}: dataset mean Spearman vs 0', vals, 'two-sided', note='descriptive')
        row['undefined_streams'] = int(rl.undefined_streams.sum()); tests.append(row)
        c = CTL[CTL.trigger == trig].set_index('dataset').reindex(datasets)
        row = test_row(f'{trig}: real - control detection rate', dict(c.rate_diff), 'two-sided', note='descriptive')
        row['undefined_streams'] = 0
        row['unavailable_datasets'] = '|'.join(c.index[~c.available.astype(bool)]) or ''
        tests.append(row)
    TESTS = pd.DataFrame(tests)
    CTL['rate_diff'] = CTL.rate_diff.map(lambda v: float(v) if v is not None else np.nan)
    return dict(dataset_events=DS, dataset_relevance=REL, dataset_controls=CTL, over_datasets=OVER,
                tests=TESTS, control_pairs=PAIRS)
