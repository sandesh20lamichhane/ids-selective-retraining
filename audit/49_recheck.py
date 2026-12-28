"""Independent recheck of notebook 49. Usage (repository root): python -I audit/49_recheck.py [results folder]

Imports nothing from src/. Starts from the saved counts of every window (49_window_counts.csv) and the committed files of
notebooks 45 and 48. It cannot recompute the models or the counts, which need the datasets.
"""
import json, sys
from ast import literal_eval
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]; O = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'results' / '49'
LAB = {'unsw_nb15_full': 'UNSW Canberra', 'ton_iot_full': 'UNSW Canberra', 'cicids2017': 'CIC', 'cse_cic_ids2018': 'CIC',
       'ctu_13': 'CTU', '5g_nidd': 'Oulu', 'kitsune': 'Ben-Gurion', 'n_baiot': 'Ben-Gurion'}
CONF = [f'{d}_{r}' for d in ('KS', 'MMD', 'C2ST') for r in ('R0', 'R1')]; TRIG = ['T1', *CONF]
HGB, RF = 'gradient boosting', 'random forest'; bad = 0


def check(name, ok):
    global bad; bad += not ok; print('ok  ' if ok else 'FAIL', name)


def near(a, b, tol=1e-9):
    return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), atol=tol, rtol=0))


def matched(n):
    return tuple(int(round((j + 1) * 30 / (n + 1))) - 1 for j in range(n))


def p_values(d):
    """Exact signed-rank p, one-sided (above 0) and two-sided, by listing all sign patterns; zeros dropped, average ranks."""
    x = [v for v in d if v != 0]; m = len(x)
    if not m: return 1.0, 1.0, 0
    mag = [abs(v) for v in x]; rank = [sum(b < a for b in mag) + (mag.count(a) + 1) / 2 for a in mag]
    w = sum(r for r, v in zip(rank, x) if v > 0); s = [sum(r for r, k in zip(rank, z) if k) for z in product((0, 1), repeat=m)]
    up, lo = sum(v >= w for v in s) / 2 ** m, sum(v <= w for v in s) / 2 ** m
    return up, min(1.0, 2 * min(up, lo)), m


def median(d):
    return float(np.median([float(v) for v in d]))


# ---------------------------------------------------------------- the saved counts
W = pd.read_csv(O / '49_window_counts.csv'); W['w'] = W.purchase_windows.map(lambda x: tuple(literal_eval(x))); W['classifier'] = W.classifier.map({'HGB': HGB, 'RF': RF})
g = W.groupby(['classifier', 'dataset', 'stream', 'w'])
check('172 schedules for each classifier in 40 streams, 30 windows each', len(g) == 344 and (g.window.nunique() == 30).all() and (g.size() == 30).all() and W.groupby(['dataset', 'stream']).ngroups == 40)
check('every window: 100 attacks and 1,900 benign rows; 500 labels exactly in the purchase windows', (W.tp + W.fn == 100).all() and (W.fp + W.tn == 1900).all() and all((x == 500) == (t in w) and x in (0, 500) for x, t, w in zip(W.labels, W.window, W.w)))
check('counts inside their feasible ranges', ((W.fn_min <= W.fn) & (W.fn <= W.fn_max) & (W.fp_min <= W.fp) & (W.fp <= W.fp_max)).all())
W['before'] = [tuple(v for v in w if v < t) for w, t in zip(W.w, W.window)]
check('schedules with the same purchases so far have the same counts', (W.groupby(['classifier', 'dataset', 'stream', 'before', 'window'])[['fn', 'fp']].nunique() == 1).all().all())
border = {c: int(((x.fn_max - x.fn_min) + (x.fp_max - x.fp_min)).sum()) for c, x in W.drop_duplicates(['classifier', 'dataset', 'stream', 'before', 'window']).groupby('classifier')}
print('     borderline rows over all distinct model and window pairs:', border)
N = {k: dict(all=10 * int(x.fn.sum()) + int(x.fp.sum()), drift=10 * int(x.fn[x.window >= 10].sum()) + int(x.fp[x.window >= 10].sum()), fn=int(x.fn.sum()), fp=int(x.fp.sum())) for k, x in g}

# ---------------------------------------------------------------- schedules, from notebooks 45 and 48
A = pd.read_csv(ROOT / 'results/45/45_per_stream_policy.csv'); B = pd.read_csv(ROOT / 'results/48/48B_policies.csv'); S48 = pd.read_csv(ROOT / 'results/48/48A_window_scores.csv')
plan = {(r.dataset, r.stream, r.policy): tuple(literal_eval(r.retrain_windows)) for r in A.itertuples() if r.policy in ('T1:frozen', 'T1:triggered', 'T1:periodic', 'T1:periodic_fixed')}
for (ds, s, c), x in S48[S48.alarm_real & (S48.window <= 28)].groupby(['dataset', 'stream', 'config']): plan[ds, s, f'{c}:triggered'] = tuple(sorted(x.window)[:5])
keys = [(ds, s) for ds in LAB for s in range(5)]
for ds, s in keys:
    for c in CONF:
        plan.setdefault((ds, s, f'{c}:triggered'), ()); plan[ds, s, f'{c}:periodic'] = matched(len(plan[ds, s, f'{c}:triggered']))
P = pd.read_csv(O / '49_policies.csv'); P['w'] = P.purchase_windows.map(lambda x: tuple(literal_eval(x)))
check('purchase windows equal those derived from the alarms of notebooks 45 and 48', len(P) == 2 * 40 * 16 and all(plan[r.dataset, r.stream, r.policy] == r.w for r in P.itertuples()) and all(plan[ds, s, 'T1:periodic'] == matched(len(plan[ds, s, 'T1:triggered'])) for ds, s in keys))
check('labels equal between every trigger and its matched schedule', all(len(plan[ds, s, f'{t}:triggered']) == len(plan[ds, s, f'{t}:periodic']) for ds, s in keys for t in TRIG))

# ---------------------------------------------------------------- random forest replay against the committed results
def num(c, ds, s, p, k='all'): return N[c, ds, s, plan[ds, s, p]][k]
ok = True
for T in (A[A.policy.isin(['T1:frozen', 'T1:triggered', 'T1:periodic', 'T1:periodic_fixed'])], B):
    for r in T.itertuples():
        ok &= num(RF, r.dataset, r.stream, r.policy) == round(r.all_cost * 60_000) and num(RF, r.dataset, r.stream, r.policy, 'drift') == round(r.drift_cost * 40_000)
        ok &= num(RF, r.dataset, r.stream, r.policy, 'fn') == round(3 * r.all_miss_per_1k_attack) and num(RF, r.dataset, r.stream, r.policy, 'fp') == round(5.7 * r.all_fa_per_10k_benign)
check('random forest replay equals the committed results of notebooks 45 and 48 (misses, false alarms, drift error)', ok)
check('no difference listed in the notebook', len(pd.read_csv(O / '49_forest_check.csv')) == 0)
check('policy table equals the window counts, both classifiers', near(P.all_cost, [N[r.classifier, r.dataset, r.stream, r.w]['all'] / 60_000 for r in P.itertuples()]) and near(P.drift_cost, [N[r.classifier, r.dataset, r.stream, r.w]['drift'] / 40_000 for r in P.itertuples()])
      and near(P.all_miss_per_1k_attack, [N[r.classifier, r.dataset, r.stream, r.w]['fn'] / 3 for r in P.itertuples()], 1e-6) and near(P.all_fa_per_10k_benign, [N[r.classifier, r.dataset, r.stream, r.w]['fp'] / 5.7 for r in P.itertuples()], 1e-6))

# ---------------------------------------------------------------- tests
def mean(c, p): return {ds: F(sum(num(c, ds, s, p) for s in range(5)), 300_000) for ds in LAB}
def diff(c, a, b): x, y = mean(c, a), mean(c, b); return {ds: x[ds] - y[ds] for ds in LAB}
def rel(c, a, b): d, x = diff(c, a, b), mean(c, a); return {ds: float(d[ds] / x[ds]) for ds in LAB}
adv = {(c, t): diff(c, f'{t}:periodic', f'{t}:triggered') for c in (HGB, RF) for t in TRIG}; radv = {(c, t): rel(c, f'{t}:periodic', f'{t}:triggered') for c in (HGB, RF) for t in TRIG}
def row_ok(r, t):
    d = adv[HGB, t]; one, two, m = p_values(list(d.values())); v = [float(x) for x in d.values()]; walsh = sorted((v[i] + v[j]) / 2 for i in range(8) for j in range(i, 8))
    med = median(radv[HGB, t].values()); ci = (walsh[3], walsh[-4])          # n = 8: k = 4, the largest with P(W <= 3) <= 0.025
    return near([r[ds] for ds in LAB], v) and near([r.p, r.p_two_sided, r.m, r['median'], r.hl, r.ci_low, r.ci_high, r.median_relative_reduction, r.p_floor], [one, two, m, median(v), np.median(walsh), *ci, med, 2.0 ** -m]) \
        and r.harm == (two < .05 and ci[1] < 0 and median(v) < 0) and r.meets_10_percent == (med >= .1)
T1 = pd.read_csv(O / '49_T1_test.csv').iloc[0]; Q = pd.read_csv(O / '49_secondary_tests.csv').set_index('test')
check('T1: differences, exact p-values, interval, median, benchmark, harm', row_ok(T1, 'T1'))
check('six configurations: the same', all(row_ok(Q.loc[c], c) for c in CONF))
x = [float(v) for v in adv[HGB, 'T1'].values() if v != 0]; check('T1 one-sided p equals scipy', near(wilcoxon(x, alternative='greater', method='exact').pvalue, T1.p))
p = {c: p_values(list(adv[HGB, c].values()))[0] for c in CONF}; run, h = 0, {}
for k, c in enumerate(sorted(CONF, key=lambda c: p[c])): run = max(run, min(1, (6 - k) * p[c])); h[c] = run
check('Holm over the six', near([h[c] for c in CONF], Q.p_holm[CONF]))

# ---------------------------------------------------------------- descriptive tables
C = pd.read_csv(O / '49_classifiers.csv').set_index(['trigger', 'scale', 'row']); ok = len(C) == 42
for t in TRIG:
    for scale, X in (('absolute', adv), ('relative', radv)):
        a, b = X[HGB, t], X[RF, t]
        for name, d in ((HGB, a), (RF, b), ('difference', {k: a[k] - b[k] for k in a})):
            r = C.loc[(t, scale, name)]; v = [float(d[k]) for k in LAB]; ok &= near([r[k] for k in LAB], v) and near([r['median'], r.lowest, r.highest], [np.median(v), min(v), max(v)])
check('both classifiers side by side, absolute and relative, with the paired difference', ok)
h1 = pd.read_csv(ROOT / 'results/45/report/45r_h1_by_dataset.csv'); q48 = pd.read_csv(ROOT / 'results/48/48B_lead_tests.csv').set_index('test')
check('random forest rows equal H1 of notebook 45 and the tests of 48B', near(sorted(float(v) for v in adv[RF, 'T1'].values()), sorted(h1[[c for c in h1 if c in ('d_i', 'd', 'difference')][0]])) and all(near([q48.loc[c, ds] for ds in LAB], [float(v) for v in adv[RF, c].values()]) for c in CONF))
L = pd.read_csv(O / '49_leave_out.csv').set_index(['trigger', 'scale']); ok = True
for t in TRIG:
    for scale, X in (('absolute', adv), ('relative', radv)):
        d = X[HGB, t]; r = L.loc[(t, scale)]; ok &= near(r.all_datasets, median(d.values()))
        ok &= all(near(r[f'without {o}'], median(v for k, v in d.items() if k != o)) for o in LAB) and all(near(r[f'without {o}'], median(v for k, v in d.items() if LAB[k] != o)) for o in set(LAB.values()))
check('all leave-one-dataset-out and leave-one-lab-out medians', ok)
Z = pd.read_csv(O / '49_schedule_sensitivity.csv').set_index('trigger'); ok = True
for t in TRIG:
    hit = {k: plan[(*k, f'{t}:periodic')] == (9, 19) for k in keys}; zero = {ds: sum((F(num(HGB, ds, s, f'{t}:periodic') - num(HGB, ds, s, f'{t}:triggered'), 60_000) for s in range(5) if not hit[ds, s]), F(0)) / 5 for ds in LAB}
    differ = lambda skip: len({k[0] for k in keys if plan[(*k, f'{t}:triggered')] != plan[(*k, f'{t}:periodic')] and not (skip and hit[k])}); r = Z.loc[t]
    ok &= near([r[ds] for ds in LAB], [float(v) for v in zero.values()]) and near([r.streams_9_19, r.median_9_19_set_to_0, r.nonzero_possible, r.nonzero_possible_9_19_set_to_0, r.floor_one_sided, r.floor_two_sided], [sum(hit.values()), median(zero.values()), differ(0), differ(1), 2.0 ** -differ(1), 2.0 ** (1 - differ(1))])
check('schedule sensitivity and attainable limits', ok); check('attainable limits equal the table of PLAN_49', Z.nonzero_possible.tolist() == [7, 7, 7, 6, 6, 4, 7] and Z.nonzero_possible_9_19_set_to_0.tolist() == [5, 5, 5, 5, 5, 4, 6] and Z.streams_9_19.tolist() == [4, 4, 3, 3, 3, 2, 8])
G = pd.read_csv(O / '49_against.csv'); ok = len(G) == 30
for r in G.itertuples():
    d, q = diff(r.classifier, r.against, r.policy), rel(r.classifier, r.against, r.policy); lab = lambda p: 500 * np.mean([len(plan[(*k, p)]) for k in keys])
    ok &= near([r.median_reduction, r.median_relative_reduction, r.datasets_lower, r.datasets_equal, r.datasets_higher, r.labels, r.labels_against], [median(d.values()), median(q.values()), sum(v > 0 for v in d.values()), sum(v == 0 for v in d.values()), sum(v < 0 for v in d.values()), lab(r.policy), lab(r.against)])
check('against frozen and the fixed schedule, with labels', ok)
E = pd.read_csv(O / '49_events.csv'); Y = W[W.w == ()].set_index(['classifier', 'dataset', 'stream', 'window']).fn
deg = lambda c, r: sum(Y[c, r.dataset, r.stream, t] > 20 for t in range(*((10, 20) if r.event == 'A' else (20, 30)))) >= 5
check('degraded events: 52 random forest, 53 gradient boosting, 49 both', all(deg(RF, r) == r.RF and deg(HGB, r) == r.HGB for r in E.itertuples()) and (E.RF.sum(), E.HGB.sum(), (E.RF & E.HGB).sum()) == (52, 53, 49))
M = json.loads((O / '49_meta.json').read_text()); sh = lambda f: sha256((ROOT / f).read_bytes()).hexdigest()
check('metadata: plan hash, frozen settings, 80 input records, readings', M['plan_sha256'] == sh('design/PLAN_49.md') and M['gradient_boosting'] == dict(max_iter=100, learning_rate=.1, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0, max_bins=255, early_stopping=False, random_state=42)
      and len(M['input_sha256']) == 80 and M['models_per_classifier'] == W.groupby(['dataset', 'stream']).before.nunique().sum() and M['facts']['fixed_schedule_lowers_error_in_datasets'] == sum(v > 0 for v in diff(HGB, 'T1:frozen', 'T1:periodic_fixed').values())
      and not M['facts']['T1_p_below_005'] and M['facts']['configurations_with_p_holm_below_005'] == [])
print('all checks passed' if not bad else f'{bad} CHECKS FAILED'); sys.exit(bool(bad))
