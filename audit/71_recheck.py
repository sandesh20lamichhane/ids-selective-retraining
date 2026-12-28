"""Independent recheck of the notebook 71 results from its saved tables (imports nothing from src/).
Usage, from the repository root: python audit/71_recheck.py"""
import json, sys
from fractions import Fraction as Fr
from itertools import product
import numpy as np, pandas as pd

R, S = 'results/71/', 'results/71/repeat45/'; done = []
def check(name, ok, detail=''):
    done.append(bool(ok)); print('ok   ' if ok else 'FAIL ', name, f' {detail}' if str(detail) else '')
KEY = ['dataset', 'stream', 'policy']
W = pd.read_csv(S + '71_window_counts.csv.gz'); Q = pd.read_csv('results/45/45_per_stream_policy.csv'); N = pd.read_csv(S + '71_fn_fp_totals.csv')
C = pd.read_csv(S + '71_comparison.csv'); SC = pd.read_csv(S + '71_scores.csv.gz'); TH = pd.read_csv(S + '71_thresholds.csv'); M = json.load(open(R + '71_meta.json'))

# 1. window counts of the repeat
G = W.groupby(KEY, sort=False)
check('440 policy runs with 30 windows each', len(G) == 440 and (G.size() == 30).all() and W.groupby(['dataset', 'stream']).ngroups == 40)
check('every window has 100 attacks and 1,900 benign rows', ((W.tp + W.fn) == 100).all() and ((W.fp + W.tn) == 1900).all())
check('every count lies inside its borderline range', ((W.fn >= W.fn_min) & (W.fn <= W.fn_max) & (W.fp >= W.fp_min) & (W.fp <= W.fp_max)).all())

# 2. repeat against the saved results of notebook 45, from the counts
g = G[['fn', 'fp', 'labels']].sum().reset_index(); q = Q.copy(); q['fn45'] = q.all_miss_per_1k_attack * 3; q['fp45'] = q.all_fa_per_10k_benign * 5.7
m = g.merge(q, on=KEY, suffixes=('', '_45')); ints = np.allclose(m.fn45, m.fn45.round(), atol=1e-6) and np.allclose(m.fp45, m.fp45.round(), atol=1e-6)
check('FN and FP of all 440 runs equal the counts behind the table of notebook 45', len(m) == 440 and ints and (m.fn == m.fn45.round()).all() and (m.fp == m.fp45.round()).all(), f'{g.fn.sum()} FN, {g.fp.sum()} FP')
check('cost-weighted error of all 440 runs', np.abs((10 * m.fn + m.fp) / 60000 - m.all_cost).max() < 1e-12)
check('labels of all 440 runs', (m.labels == m.labels_45).all(), f'{int(m.labels.sum())} labels')
check('totals table of the notebook agrees with the window counts', (N.merge(g, on=KEY).eval('fn_repeat == fn and fp_repeat == fp and fn_saved == fn and fp_saved == fp')).all() and len(N) == 440)
P = pd.read_csv(S + 'repeat_45_per_stream_policy.csv'); num = Q.select_dtypes('number').columns.drop('fit_s');          # fit_s: seconds, not a result
a, b = P.sort_values(KEY).reset_index(drop=True), Q.sort_values(KEY).reset_index(drop=True)
check('policy table, every column', list(a.columns) == list(b.columns) and all(np.array_equal(a[c].to_numpy(float), b[c].to_numpy(float), equal_nan=True) or np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float))) < 1e-12 for c in num)
      and all(a[c].fillna('').equals(b[c].fillna('')) for c in Q.columns.drop('fit_s') if c not in num), f'{len(P)} rows, {len(Q.columns) - 1} columns, fitting time left out')
o = C.outcome.value_counts().to_dict(); check('840 compared items, all exactly equal', o == {'exactly equal': 840} and (C.differences == 0).all() and C.groupby(['dataset', 'stream']).size().eq(21).all(), o)

# 3. thresholds, alarms and purchases of the repeat are consistent with its scores
j = SC.merge(TH[['dataset', 'stream', 'trigger', 'threshold', 'purchases', 'alarms']], on=['dataset', 'stream', 'trigger'], suffixes=('', '_t'))
check('120 trigger runs, thresholds agree', len(TH) == 120 and len(j) == 3600 and np.allclose(j.threshold, j.threshold_t, atol=0, rtol=1e-12))
lists = lambda c: {k: v[v[c]].window.tolist() for k, v in SC.groupby(['dataset', 'stream', 'trigger'])}
al, pu = lists('alarm'), lists('purchase'); check('alarm and purchase lists agree with the window table', all(al[(r.dataset, r.stream, r.trigger)] == json.loads(r.alarms) and pu[(r.dataset, r.stream, r.trigger)] == json.loads(r.purchases) for r in TH.itertuples()))
check('no alarm without a score above the threshold', (SC[SC.alarm].score > SC[SC.alarm].threshold).all(), f'{int(SC.alarm.sum())} alarms, {int(SC.purchase.sum())} purchases')

# 4. H1 and S2 again from the counts of the repeat, exact
def signed_rank(d):
    d = [x for x in d if x]; r = [Fr(2 * sum(abs(y) < abs(x) for y in d) + sum(abs(y) == abs(x) for y in d) + 1, 2) for x in d]; w = sum(k for k, x in zip(r, d) if x > 0)
    s = [sum(k for k, z in zip(r, z_) if z) for z_ in product((0, 1), repeat=len(d))]; up, lo = sum(x >= w for x in s) / len(s), sum(x <= w for x in s) / len(s); return up, min(1, 2 * min(up, lo)), len(d)
cost = {k: Fr(int(10 * v.fn.sum() + v.fp.sum()), 300000) for k, v in g.groupby(['dataset', 'policy'])}; T = pd.read_csv('results/45/45_tests.csv').set_index('test'); I = pd.read_csv(S + '71_inference.csv').set_index('test')
for t, a, b in (('H1 periodic(T1) - triggered(T1)', 'T1:periodic', 'T1:triggered'), ('S2 fixed - triggered', 'T1:periodic_fixed', 'T1:triggered'), ('S3 random - triggered', 'T1:random_time', 'T1:triggered'), ('S4 replace - accumulate', 'T1:triggered_replace', 'T1:triggered'), ('S5 periodic(T2) - triggered(T2)', 'T2:periodic', 'T2:triggered')):
    p, two, nz = signed_rank([cost[(d, a)] - cost[(d, b)] for d in g.dataset.unique()]); p = two if T.loc[t, 'alternative'] == 'two-sided' else p
    check(f'{t}: p from the repeat', abs(p - T.loc[t, 'p']) < 1e-12 and abs(p - I.loc[t, 'p_repeat']) < 1e-12 and abs(two - I.loc[t, 'p_two_sided_repeat']) < 1e-12, f'p {p:.4f}, two-sided {two:.4f}, {nz} nonzero')
check('inference table: 7 rows, same p, same conclusion', len(I) == 7 and I.same_p.all() and I.same_conclusion.all() and np.allclose(I.holm_saved.dropna(), I.holm_repeat.dropna()))
check('no cell of the saved tables differs', len(pd.read_csv(S + '71_table_differences.csv')) == 0 and M['cells_that_differ'] == 0)

# 5. datasets
A = pd.read_csv(R + '71_row_checks.csv'); check('row checks: 8 checks in 8 datasets', len(A) == 64 and A.ok.all())
F = pd.read_csv(R + '71_future_data.csv'); check('future data: nothing before the replacement changed, and something later did', len(F) == 60 and F.ok.all() and (F.differences == 0).all() and F.changed_later.all(), f'{len(F)} runs')
V = pd.read_csv(R + '71_missing_summary.csv'); vf = pd.read_csv(R + '71_missing_by_feature.csv.gz'); check('missing values', len(V) == 40 and V.missing_cells.sum() == 0 and len(vf) == V.features.sum(), f'{int(V.missing_cells.sum())} missing cells, {len(vf)} feature rows')
E = pd.read_csv(R + '71_equal_vectors.csv'); check('equal feature vectors: 40 streams, shares between 0 and 1', len(E) == 40 and E.drop(columns=['dataset', 'stream']).stack().between(0, 1).all())
check('all 19 dataset checks of the notebook passed and the stop rule does not apply', len(M['checks']) == 19 and all(M['checks'].values()) and M['verdict']['stop'] is False)
print(f'{sum(done)} checks passed, {len(done) - sum(done)} failed'); sys.exit(0 if all(done) else 1)
