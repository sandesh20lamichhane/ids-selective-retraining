"""Notebook 49 (Paper 2, exploratory): the retraining comparison with a second classifier. Written to design/PLAN_49.md.

Designed after notebooks 45-48 were read. No detector is run: the purchase windows are the saved ones of notebooks 45 and
48, because alarms do not depend on the classifier. `runner.py`, `stats.py`, `main45.py` and `main48.py` are used unchanged.

Every schedule of a stream is replayed twice with the same code: with the pre-registered random forest, as a consistency
check against the saved errors, and with histogram gradient boosting. The random forest results that are shown are always
the saved ones.
"""
from __future__ import annotations

import os
import time
from fractions import Fraction

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from threadpoolctl import threadpool_limits

from src.paper2.main45 import N_WIN, ONSETS, _policy_record, practical, test_row
from src.paper2.main48 import CONFIGS, cost_diff, leave_out, retraining_tests
from src.paper2.runner import FN_COST, FP_COST, N_QUIET, RF_KW, fixed_windows, periodic_windows
from src.paper2.triggers import fill, warmup_medians

# PLAN_49 section 3. Library defaults written out, except early_stopping (the default switches it on above 10,000 rows).
HGB_KW = dict(max_iter=100, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0, max_bins=255,
              early_stopping=False, random_state=42)
LABELS, BUDGET = 500, 2_500
BORDER = 1e-9                                          # a probability this close to 0.5 can change class through rounding
TRIGGERS = ['T1', *CONFIGS]
BEFORE_ARRIVALS = (9, 19)                              # matched schedule for two purchases, one window before each arrival
ONSET = sorted(ONSETS.values())
PARTS = {'quiet': list(range(N_QUIET)), 'arrival': ONSET, 'other drift': [t for t in range(N_QUIET, N_WIN) if t not in ONSET]}
RECALL_CUT, DEGRADED_MIN = 0.8, 5
JOBS = os.cpu_count() or 1


# ---------------------------------------------------------------- replay of saved schedules
def schedules(r45, r48):
    """{policy: purchase windows} from the saved records of one stream: T1 with frozen and fixed, and the six configurations."""
    out = {p: tuple(r45['policies'][p]['retrain_windows']) for p in ('T1:frozen', 'T1:triggered', 'T1:periodic', 'T1:periodic_fixed')}
    out.update({f'{c}:{p}': tuple(r48['policies'][f'{c}:{p}']['retrain_windows']) for c in CONFIGS for p in ('triggered', 'periodic')})
    assert out['T1:frozen'] == () and list(out['T1:periodic_fixed']) == fixed_windows(6), 'frozen or fixed schedule not as registered'
    assert list(out['T1:triggered']) == list(r45['trig']['T1']['purchases']), 'T1 purchases differ inside the notebook 45 record'
    for t in TRIGGERS:
        assert list(out[f'{t}:periodic']) == periodic_windows(len(out[f'{t}:triggered'])), f'{t}: saved periodic windows are not the matched schedule'
    return out


def n_models(plans):
    """Models needed per classifier for the schedules of one stream."""
    return len({w[:i] for w in plans.values() for i in range(len(w) + 1)})


def purchased_rows(windows, sizes, seed):
    """Positions bought in each purchase window, drawn as in runner.run_policy."""
    rng = np.random.default_rng(seed)
    return [rng.choice(sizes[t], size=LABELS, replace=False) for t in windows]


def window_counts(p, y):
    """Counts of one window from the attack probabilities, with the feasible range of FN and FP under rounding at 0.5."""
    pred, near = p[:, 1] > p[:, 0], np.abs(p[:, 1] - 0.5) < BORDER; a = y == 1
    fn_min, fp_min = int((a & ~pred & ~near).sum()), int((~a & pred & ~near).sum())
    return dict(tp=int((a & pred).sum()), fp=int((~a & pred).sum()), fn=int((a & ~pred).sum()), tn=int((~a & ~pred).sum()),
                fn_min=fn_min, fn_max=fn_min + int((a & near).sum()), fp_min=fp_min, fp_max=fp_min + int((~a & near).sum()))


def _fit_and_score(kind, kw, X, y, windows, labels):
    with threadpool_limits(1):                         # one thread per model: the parallel work is over models
        model = HistGradientBoostingClassifier(**kw) if kind == 'HGB' else RandomForestClassifier(**dict(kw, n_jobs=1))
        t0 = time.time(); model.fit(X, y); fit_s = time.time() - t0
        assert list(model.classes_) == [0, 1]
        return fit_s, [window_counts(model.predict_proba(x), z) for x, z in zip(windows, labels)]


def replay(kind, kw, warm_X, warm_y, Xw, yw, plans, seed):
    """All schedules of one stream with one classifier. A model depends only on the purchases made so far, so schedules that
    begin alike share models. A window is predicted before anything is bought in it. Returns {windows: run}, a run as in
    runner.run_policy plus the purchased rows, and the number of models."""
    sizes = [len(x) for x in Xw]; plans = sorted(set(plans)); last_use = {}
    for w in plans:
        assert list(w) == sorted(set(w)) and len(w) * LABELS <= BUDGET and (not w or w[-1] <= N_WIN - 2), f'schedule {w} is not allowed'
        for i in range(len(w) + 1):
            last_use[w[:i]] = max(last_use.get(w[:i], 0), w[i] if i < len(w) else N_WIN - 1)
    def job(w):
        rows = purchased_rows(w, sizes, seed); first = w[-1] + 1 if w else 0; use = range(first, last_use[w] + 1)
        X = np.concatenate([warm_X] + [Xw[t][r] for t, r in zip(w, rows)]); y = np.concatenate([warm_y] + [yw[t][r] for t, r in zip(w, rows)])
        return delayed(_fit_and_score)(kind, kw, X, y, [Xw[t] for t in use], [yw[t] for t in use])
    keys = sorted(last_use); done = dict(zip(keys, Parallel(n_jobs=JOBS)(job(w) for w in keys))); out = {}
    for w in plans:
        per = []
        for t in range(N_WIN):
            k = tuple(v for v in w if v < t)
            per.append(dict(window=t, labels=LABELS if t in w else 0, **done[k][1][t - (k[-1] + 1 if k else 0)]))
        out[w] = dict(policy='replay', per_window=per, fires=[], retrain_windows=list(w), labels=LABELS * len(w),
                      fit_s=sum(done[w[:i]][0] for i in range(1, len(w) + 1)), rows=purchased_rows(w, sizes, seed))
    return out, len(keys)


# ---------------------------------------------------------------- consistency check of the random forest
def _whole(x, what):
    assert abs(x - round(x)) < 1e-6, f'{what}: the saved rate does not give a whole number ({x})'
    return int(round(x))


def saved_counts(rec):
    """FN and FP of the three parts of the stream, recovered from a saved policy record of notebook 45 or 48B."""
    s = {}
    for k in ('all', 'drift', 'noonset'):
        n = rec[f'{k}_rows']; att = n * 0.05
        fn, fp = _whole(rec[f'{k}_miss_per_1k_attack'] * att / 1e3, k), _whole(rec[f'{k}_fa_per_10k_benign'] * (n - att) / 1e4, k)
        assert FN_COST * fn + FP_COST * fp == rec[f'{k}_num'], f'{k}: saved rates and the saved error total disagree'
        s[k] = np.array([fn, fp])
    arrival = s['all'] - s['noonset']
    return {'quiet': s['all'] - s['drift'], 'arrival': arrival, 'other drift': s['drift'] - arrival}


def compare(where, saved, W, sel):
    """Saved FN and FP against the feasible range of the replay. Outside the range: stop. Any difference is returned."""
    out = []
    for name, value in zip(('fn', 'fp'), saved):
        new, lo, hi = (sum(W[t][name + x] for t in sel) for x in ('', '_min', '_max'))
        assert lo <= value <= hi, f'random forest not reproduced, {where}, {name}: saved {value}, feasible {lo} to {hi}'
        if new != value:
            out.append(dict(where=where, count=name, saved=int(value), replay=new, feasible_min=lo, feasible_max=hi))
    return out


def check_forest(runs, plans, r45, r48):
    """Every policy against its saved record, part by part, and the frozen run window by window."""
    diff = []
    for p, w in plans.items():
        rec = (r45 if p.startswith('T1:') else r48)['policies'][p]; assert rec['labels'] == runs[w]['labels'], f'{p}: labels differ'
        for part, v in saved_counts(rec).items():
            diff += compare(f'{p}, {part}', v, runs[w]['per_window'], PARTS[part])
    W = runs[()]['per_window']
    for t in range(N_WIN):
        P, n = W[t]['tp'] + W[t]['fn'], sum(W[t][k] for k in ('tp', 'fp', 'fn', 'tn'))
        fn = _whole((1 - r45['frozen_recall'][t]) * P, f'window {t}'); fp = _whole((r45['frozen_cost'][t] * n - FN_COST * fn) / FP_COST, f'window {t}')
        diff += compare(f'T1:frozen, window {t}', (fn, fp), W, [t])
    return diff


# ---------------------------------------------------------------- one stream
def run_stream(A, r45, r48, *, seed, rf_kw=None, hgb_kw=None):
    """A: runner.assemble. r45, r48: saved records of this stream (r48: part B). Policy records have the form of notebook 48B."""
    t0 = time.time(); assert r45['stream'] == r48['stream'], 'records of different streams'
    med = warmup_medians(A['warm_X']); warm = fill(A['warm_X'], med); Xw = [fill(x, med) for x in A['Xw']]
    plans = schedules(r45, r48); args = (warm, A['warm_y'], Xw, A['yw'], plans.values(), seed)
    rf, _ = replay('RF', rf_kw or RF_KW, *args); differences = check_forest(rf, plans, r45, r48); t1 = time.time()
    hgb, models = replay('HGB', hgb_kw or HGB_KW, *args); assert models == n_models(plans)
    for w, h in hgb.items():
        assert len(h['rows']) == len(w) and all(np.array_equal(a, b) for a, b in zip(h['rows'], rf[w]['rows'])), f'{w}: the classifiers bought different rows'
        first = w[0] if w else N_WIN - 1
        assert h['per_window'][:first + 1] == [dict(x, labels=y['labels']) for x, y in zip(hgb[()]['per_window'], h['per_window'])][:first + 1], \
            f'{w}: not the frozen run before the first purchase'
    for t in TRIGGERS:
        assert hgb[plans[f'{t}:triggered']]['labels'] == hgb[plans[f'{t}:periodic']]['labels'], f'{t}: labels differ from the matched schedule'
    saved = {p: (r45 if p.startswith('T1:') else r48)['policies'][p] for p in plans}
    recall = {k: [x['tp'] / (x['tp'] + x['fn']) for x in r[()]['per_window']] for k, r in (('HGB', hgb),)}
    return dict(stream=r45['stream'], policies={p: _policy_record(hgb[w], BUDGET) for p, w in plans.items()}, forest=saved, schedules=plans,
                forest_differences=differences, frozen_recall=dict(recall, RF=list(r45['frozen_recall'])), models=models,
                windows={k: {w: r['per_window'] for w, r in x.items()} for k, x in (('RF', rf), ('HGB', hgb))},
                seconds_forest=t1 - t0, seconds=time.time() - t0)


# ---------------------------------------------------------------- tables. R: {dataset: [run_stream records]}
def forest_view(R):
    """The same records with the saved random forest results in place of gradient boosting."""
    return {ds: [dict(r, policies=r['forest']) for r in v] for ds, v in R.items()}


def possible_nonzero(R, t, without=None):
    """Datasets that can differ from zero: trigger and matched schedule bought in different windows in at least one stream."""
    return [ds for ds, v in R.items() if any(r['schedules'][f'{t}:triggered'] != r['schedules'][f'{t}:periodic'] != without for r in v)]


def primary_test(R, labs):
    """T1: matched periodic minus triggered, as H1 of notebook 45."""
    d, base = cost_diff(R, 'T1:periodic', 'T1:triggered'); rel = practical(d, base); t = test_row('T1', d, 'greater')
    assert t['m'] <= len(possible_nonzero(R, 'T1')), 'a difference where the schedules are equal'
    med = float(np.median(list(rel.values())))
    return pd.DataFrame([dict(t, harm=bool(t['p_two_sided'] < 0.05 and t['median'] < 0 and t['ci_high'] < 0), median_relative_reduction=med,
                              meets_10_percent=med >= 0.10, streams_without_purchase=sum(not r['schedules']['T1:triggered'] for v in R.values() for r in v),
                              **{k: float(v) for k, v in d.items()})])


def leave_out_table(R, labs):
    """Medians of the absolute and relative timing advantage over all datasets, and without each dataset and each lab."""
    rows = []
    for t in TRIGGERS:
        d, base = cost_diff(R, f'{t}:periodic', f'{t}:triggered')
        for scale, x in (('absolute', {k: float(v) for k, v in d.items()}), ('relative', practical(d, base))):
            o = leave_out(x, labs); rows.append(dict(trigger=t, scale=scale, all_datasets=float(np.median(list(x.values()))),
                                                     **{f'without {k}': v for k, v in {**o['leave_one_dataset_out'], **o['leave_one_lab_out']}.items()}))
    return pd.DataFrame(rows)


def classifier_table(R):
    """Timing advantage of both classifiers per dataset and the paired difference, absolute and relative. Descriptive, no test."""
    F, rows = forest_view(R), []
    for t in TRIGGERS:
        (dh, bh), (df, bf) = (cost_diff(x, f'{t}:periodic', f'{t}:triggered') for x in (R, F)); rh, rf = practical(dh, bh), practical(df, bf)
        for scale, h, f in (('absolute', dh, df), ('relative', rh, rf)):
            for name, v in (('gradient boosting', h), ('random forest', f), ('difference', {k: h[k] - f[k] for k in h})):
                x = [float(v[k]) for k in v]
                rows.append(dict(trigger=t, scale=scale, row=name, **{k: float(v[k]) for k in v}, median=float(np.median(x)), lowest=min(x), highest=max(x)))
    return pd.DataFrame(rows)


def schedule_sensitivity(R):
    """Differences set to 0 where the matched schedule is (9, 19). All streams and datasets stay in the denominator. No p-value."""
    rows = []
    for t in TRIGGERS:
        d, base, k = {}, {}, 0
        for ds, v in R.items():
            c = lambda r, p: Fraction(r['policies'][f'{t}:{p}']['all_num'], r['policies'][f'{t}:{p}']['all_n'])
            hit = [r['schedules'][f'{t}:periodic'] == BEFORE_ARRIVALS for r in v]; k += sum(hit)
            d[ds] = sum((Fraction(0) if h else c(r, 'periodic') - c(r, 'triggered') for r, h in zip(v, hit)), Fraction(0)) / len(v)
            base[ds] = sum((c(r, 'periodic') for r in v), Fraction(0)) / len(v)
        full, m = cost_diff(R, f'{t}:periodic', f'{t}:triggered')[0], len(possible_nonzero(R, t, BEFORE_ARRIVALS)); med = lambda x: float(np.median([float(y) for y in x.values()]))
        rows.append(dict(trigger=t, streams=sum(map(len, R.values())), datasets=len(R), streams_9_19=k, median=med(full), median_9_19_set_to_0=med(d),
                         median_relative_9_19_set_to_0=med(practical(d, base)), nonzero_possible=len(possible_nonzero(R, t)), nonzero_possible_9_19_set_to_0=m,
                         floor_one_sided=2.0 ** -m, floor_two_sided=min(1.0, 2.0 ** (1 - m)), **{ds: float(x) for ds, x in d.items()}))
    return pd.DataFrame(rows)


def against_table(R):
    """Triggered runs against frozen and the fixed schedule, and the fixed schedule against frozen, with the labels of both sides."""
    rows = []
    pairs = [(f'{t}:triggered', b) for t in TRIGGERS for b in ('T1:frozen', 'T1:periodic_fixed')] + [('T1:periodic_fixed', 'T1:frozen')]
    for name, X in (('gradient boosting', R), ('random forest', forest_view(R))):
        for a, b in pairs:
            d, base = cost_diff(X, b, a); mean = lambda p: float(np.mean([r['policies'][p]['labels'] for v in X.values() for r in v]))
            rows.append(dict(classifier=name, policy=a, against=b, median_reduction=float(np.median([float(x) for x in d.values()])),
                             median_relative_reduction=float(np.median(list(practical(d, base).values()))), datasets_lower=sum(x > 0 for x in d.values()),
                             datasets_equal=sum(x == 0 for x in d.values()), datasets_higher=sum(x < 0 for x in d.values()), labels=mean(a), labels_against=mean(b)))
    return pd.DataFrame(rows)


def event_table(R):
    """The events of each stream: degraded with the frozen model of each classifier or not."""
    return pd.DataFrame([dict(dataset=ds, stream=r['stream'], event=e, **{k: sum(x < RECALL_CUT for x in v[o:o + 10]) >= DEGRADED_MIN for k, v in r['frozen_recall'].items()})
                         for ds, recs in R.items() for r in recs for e, o in ONSETS.items()])


def policy_rows(R):
    keep = ('all_cost', 'all_bal_acc', 'all_recall', 'all_fa_per_10k_benign', 'all_miss_per_1k_attack', 'drift_cost', 'labels', 'recovery_delay_A', 'recovery_delay_B', 'fit_s')
    return pd.DataFrame([dict(classifier=c, dataset=ds, stream=r['stream'], policy=p, **{k: v[k] for k in keep}, purchase_windows=str(list(r['schedules'][p])))
                         for c, X in (('gradient boosting', R), ('random forest', forest_view(R))) for ds, recs in X.items() for r in recs for p, v in r['policies'].items()])


def window_rows(R):
    """Counts of every replayed window, for the independent recheck."""
    return pd.DataFrame([dict(classifier=c, dataset=ds, stream=r['stream'], purchase_windows=str(list(w)), **x)
                         for ds, recs in R.items() for r in recs for c, runs in r['windows'].items() for w, per in runs.items() for x in per])


def difference_rows(R):
    cols = ['dataset', 'stream', 'where', 'count', 'saved', 'replay', 'feasible_min', 'feasible_max']
    return pd.DataFrame([dict(dataset=ds, stream=r['stream'], **x) for ds, recs in R.items() for r in recs for x in r['forest_differences']], columns=cols)


def secondary_tests(R, labs):
    """The six configurations, Holm over six (main48.retraining_tests on these records)."""
    T = retraining_tests(R, labs)
    for _, x in T.iterrows():
        assert x.m <= len(possible_nonzero(R, x.test)), f'{x.test}: a difference where the schedules are equal'
    return T


def readings(P, S, A):
    """The facts that the readings of PLAN_49 section 6 refer to."""
    p = P.iloc[0]; f = A[(A.classifier == 'gradient boosting') & (A.policy == 'T1:periodic_fixed')].iloc[0]
    return dict(T1_p_below_005=bool(p.p < 0.05), T1_harm=bool(p.harm), T1_meets_10_percent=bool(p.meets_10_percent),
                configurations_with_p_holm_below_005=S.test[S.p_holm < 0.05].tolist(), configurations_with_harm=S.test[S.harm].tolist(),
                fixed_schedule_lowers_error_in_datasets=int(f.datasets_lower), informative_about_timing=bool(f.datasets_lower >= 5))
