"""Independent recheck of notebook 48. Usage: python audit/48_recheck.py <folder with the 40 A_*.pkl checkpoints> [results folder]

Recomputes thresholds, alarms, event counts, tests, bounds, oracle and retraining comparisons from the saved scores and errors with its own code
(nothing is imported from src/paper2). It cannot recompute the scores or the models themselves: those need the datasets.
"""
import itertools, json, pickle, sys
from ast import literal_eval
from fractions import Fraction as F
from pathlib import Path
import numpy as np, pandas as pd

CK, RES = Path(sys.argv[1]), Path(sys.argv[2] if len(sys.argv) > 2 else 'results/48')
R45 = Path(__file__).resolve().parents[1] / 'results' / '45' / '45_per_stream_policy.csv'
LAB = dict(unsw_nb15_full='UNSW Canberra', ton_iot_full='UNSW Canberra', cicids2017='CIC', cse_cic_ids2018='CIC', ctu_13='CTU',
           kitsune='Ben-Gurion', n_baiot='Ben-Gurion'); LAB['5g_nidd'] = 'Oulu'
DS = ['unsw_nb15_full', 'ton_iot_full', 'cicids2017', 'cse_cic_ids2018', 'ctu_13', '5g_nidd', 'kitsune', 'n_baiot']
CF = [f'{d}_{r}' for d in ('KS', 'MMD', 'C2ST') for r in ('R0', 'R1')]
csv = lambda n: pd.read_csv(RES / f'{n}.csv')
done = []


def check(name, ok):
    done.append(bool(ok)); print('PASS' if ok else 'FAIL', name)


def near(a, b, tol=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.all((np.abs(a - b) <= tol) | (np.isnan(a) & np.isnan(b))))


def alarms(scores, tau):
    fires, run = [], 0
    for t, s in enumerate(scores):
        run = run + 1 if s > tau else 0
        if run == 2:
            fires.append(t); run = 0
    return fires


def p_greater(d):
    """Exact one-sided signed-rank p-value by enumerating all signs (zeros dropped, average ranks)."""
    d = [x for x in d if x != 0]; m = len(d)
    if not m:
        return 1.0, 0
    a = [abs(x) for x in d]; rank = [sum(y < x for y in a) + F(sum(y == x for y in a) + 1, 2) for x in a]
    obs = sum(r for r, x in zip(rank, d) if x > 0)
    hit = sum(sum(r for r, s in zip(rank, signs) if s) >= obs for signs in itertools.product((0, 1), repeat=m))
    return hit / 2 ** m, m


def holm(p):
    o = sorted(range(len(p)), key=lambda i: p[i]); out, top = [0] * len(p), 0
    for k, i in enumerate(o):
        top = max(top, min(1, (len(p) - k) * p[i])); out[i] = top
    return out


meta = json.loads((RES / '48_meta.json').read_text())
raw = {(d, s): pickle.loads((CK / f'A_{d}_{s}.pkl').read_bytes()) for d in DS for s in range(5)}
check('40 stream records, one code commit and one plan', {(r['code'], r['plan']) for r in raw.values()} == {(meta['code_commit'], meta['plan_sha256'])})
A = {k: r['record'] for k, r in raw.items()}
check('full settings: 6 disjoint and 200 random calibration windows, 30 windows, 6 defined configurations in every stream',
      all(r['calibration']['disjoint'] == 6 and r['calibration']['random'] == 200 and list(r['configs']) == CF and
          all(c['defined'] and len(c['cal']) == 206 and len(c['fixed_real']) == 30 for c in r['configs'].values()) for r in A.values()))
check('thresholds from the 206 saved calibration scores', all(abs(max(max(c['cal'][:6]), np.quantile(c['cal'][6:], .999)) - c['tau']) < 1e-12
                                                             for r in A.values() for c in r['configs'].values()))
check('alarms, exceedances and purchases follow the two-window rule', all(
    alarms(c[a]['scores'], c['tau']) == c[a]['fires'] and [s > c['tau'] for s in c[a]['scores']] == c[a]['exceed'] and
    [t for t in c[a]['fires'] if t <= 28][:5] == c[a]['purchases'] for r in A.values() for c in r['configs'].values() for a in ('real', 'ctrl')))
check('before the first alarm the operating score is the fixed-reference score', all(
    c[a]['scores'][:(c[a]['fires'] or [29])[0] + 1] == c['fixed_' + a][:(c[a]['fires'] or [29])[0] + 1] for r in A.values() for c in r['configs'].values() for a in ('real', 'ctrl')))
check('real and control agree in every quiet window', all(c['fixed_real'][:10] == c['fixed_ctrl'][:10] for r in A.values() for c in r['configs'].values()))
W = csv('48A_window_scores').set_index(['dataset', 'stream', 'config', 'window']).sort_index()
check('window score file equals the records', len(W) == 7200 and all(near(W.loc[(d, s, c)].operational_real, x['real']['scores'], 1e-12) and near(W.loc[(d, s, c)].fixed_control, x['fixed_ctrl'], 1e-12)
                                                                     for (d, s), r in A.items() for c, x in r['configs'].items()))

# events
rows = []
for (d, s), r in A.items():
    for e, o in (('A', 10), ('B', 20)):
        w = range(o, o + 10); q = r['oracle'][e]; two = lambda f: any(f[i] and f[i + 1] for i in range(9))
        orc = two(q['real'] > q['thresholds']), two(q['ctrl'] > q['thresholds'])
        for c in ['T1', *CF]:
            x = r['t1'] if c == 'T1' else r['configs'][c]
            fr, fc = (x['fires'], x['control_fires']) if c == 'T1' else (x['real']['fires'], x['ctrl']['fires'])
            a, b = [t for t in fr if t in w], [t for t in fc if t in w]
            row = dict(dataset=d, stream=s, event=e, config=c, real=bool(a), control=bool(b), delay=a[0] - o if a else np.nan, oreal=orc[0], octrl=orc[1],
                       degraded=sum(r['frozen_recall'][t] < .8 for t in w) >= 5)
            if c != 'T1':
                df = np.array(x['fixed_real'])[o:o + 10] - np.array(x['fixed_ctrl'])[o:o + 10]
                row['higher'] = np.where(abs(df) <= 1e-9, .5, df > 0).mean(); row['tied'] = (abs(df) <= 1e-9).mean()
                if c[:4] != 'C2ST':
                    b_ = .05 * np.array(r['bounds'][c[:-3]])[o - 10:o]; gap = x['tau'] - np.array(x['fixed_ctrl'])[o:o + 10]
                    row['below'] = int(((gap >= 0) & (b_ < gap - 1e-9)).sum()); row['over'] = int((gap < 0).sum())
                    row['bound_ok'] = bool((abs(df) <= b_ + 1e-5).all())
            rows.append(row)
E = pd.DataFrame(rows); X = csv('48A_events'); k = ['dataset', 'stream', 'event', 'config']
J = E.merge(X, on=k, suffixes=('', '_f')); assert len(J) == len(E) == 560
check('560 event rows: detections, delays, degraded, oracle, threshold-free values', (J.real == J.real_f).all() and (J.control == J.control_f).all() and near(J.delay, J.delay_f) and
      (J.degraded == J.degraded_f).all() and near(J.higher, J.higher_f) and near(J.tied, J.tied_f) and
      (J.oracle == np.select([J.oreal & J.octrl, J.oreal, J.octrl], ['both', 'real only', 'control only'], 'neither')).all())
K = E[E.below.notna()] if 'below' in E else E
check('KS and MMD: the family-swap bound holds in every window; window status counts', K.bound_ok.astype(bool).all() and near(J.below, J['windows below the gap']) and near(J.over, J['windows control over the threshold']))
print('  events below the gap in all 10 windows, by configuration:', K[K.below == 10].groupby('config', sort=False).size().to_dict())
fam = np.array([np.abs(r['configs'][c]['family_part']).max() for r in A.values() for c in ('C2ST_R0', 'C2ST_R1')]); check('C2ST family part within 0.05 in every window', fam.max() <= .05 + 1e-12)
t1 = E[E.config == 'T1']; check('T1 counts of notebook 45: 15 both, 1 real only, 0 control only, 64 neither',
                                (int((t1.real & t1.control).sum()), int((t1.real & ~t1.control).sum()), int((~t1.real & t1.control).sum())) == (15, 1, 0))

# lead measure of 48A
T = csv('48A_lead_tests').set_index('test'); p = []; L = {}
for c in CF:
    e = E[E.config == c]; L[c] = [F(int((g.real & ~g.control).sum() - (~g.real & g.control).sum()), len(g)) for g in (e[e.dataset == d] for d in DS)]
    p.append(p_greater(L[c])[0])
check('48A lead measure, exact p-values and Holm', near([[float(v) for v in L[c]] for c in CF], T.loc[CF, DS]) and near(p, T.loc[CF, 'p']) and near(holm(p), T.loc[CF, 'p_holm']))
TF = csv('48A_threshold_free').set_index('config'); m = E[E.config != 'T1'].groupby(['config', 'dataset']).higher.mean().unstack()
check('threshold-free measure by dataset, mean, median', near(m.loc[CF, DS], TF.loc[CF, DS]) and near(m.loc[CF].mean(axis=1), TF.loc[CF, 'mean']) and near(m.loc[CF].median(axis=1), TF.loc[CF, 'median']))
AL = csv('48A_alarm_rates').set_index(['config', 'part']); ok = True
for c in CF:
    for part, a, w in (('quiet windows', 'real', range(10)), ('control windows 10-29', 'ctrl', range(10, 30))):
        x = [r['configs'][c] for r in A.values()]; al = sum(t in w for y in x for t in y[a]['fires']); ex = sum(y[a]['scores'][t] > y['tau'] for y in x for t in w); fx = sum(y['fixed_' + a][t] > y['tau'] for y in x for t in w)
        n = 40 * len(w); g = AL.loc[(c, part)]; ok &= near([al, 100 * ex / n, 100 * fx / n], [g.alarms_and_updates, g.exceed_per_100, g.fixed_exceed_per_100])
check('alarm and exceedance rates', ok)

# 48B
P = csv('48B_policies'); P['w'] = P.purchase_windows.map(literal_eval); P['num'] = (P.all_cost * 60_000).round().astype(int)
check('errors are whole counts over 60,000 rows; 640 policy rows', near(P.num / 60_000, P.all_cost, 1e-12) and len(P) == 640)
P = P.set_index(['dataset', 'stream', 'policy']); ok = True
for (d, s), r in A.items():
    for c in CF:
        a, b = P.loc[(d, s, c + ':triggered')], P.loc[(d, s, c + ':periodic')]; w = r['configs'][c]['real']['purchases']; n = len(w)
        ok &= a.w == w and b.w == sorted({round((j + 1) * 30 / (n + 1)) - 1 for j in range(n)}) and a.labels == b.labels == 500 * n
check('triggered purchases are the alarms; the periodic schedule buys the same number of labels', ok)
O = pd.read_csv(R45).set_index(['dataset', 'stream', 'policy']); names = ['T1:frozen', 'T1:triggered', 'T1:periodic', 'T1:periodic_fixed']
check('notebook 45 runs unchanged', all(abs(O.loc[(d, s, q), 'all_cost'] - P.loc[(d, s, q), 'all_cost']) < 1e-9 for d, s in A for q in names))


def diff(a, b):
    v = [F(int(sum(P.loc[(d, s, a), 'num'] - P.loc[(d, s, b), 'num'] for s in range(5))), 300_000) for d in DS]
    base = [F(int(sum(P.loc[(d, s, a), 'num'] for s in range(5))), 300_000) for d in DS]
    return v, float(np.median([float(x / y) for x, y in zip(v, base)]))


T = csv('48B_lead_tests').set_index('test'); G = {c: diff(c + ':periodic', c + ':triggered') for c in CF}; p = [p_greater(G[c][0])[0] for c in CF]
check('48B lead measure, relative change, exact p-values and Holm', near([[float(x) for x in G[c][0]] for c in CF], T.loc[CF, DS]) and near([G[c][1] for c in CF], T.loc[CF, 'median_relative_reduction']) and
      near(p, T.loc[CF, 'p']) and near(holm(p), T.loc[CF, 'p_holm']))
Q = csv('48B_against').set_index(['config', 'against'])
check('comparisons with frozen, the fixed schedule and T1', all(near([np.median([float(x) for x in v]), rel, sum(x > 0 for x in v)], [Q.loc[(c, b), 'median_reduction'], Q.loc[(c, b), 'median_relative_reduction'], Q.loc[(c, b), 'datasets_lower']])
                                                                for c in CF for b in names if b != 'T1:periodic' for v, rel in [diff(b, c + ':triggered')]))
print(f'{sum(done)} of {len(done)} checks passed')
lolo = lambda v: {l: round(float(np.median([float(x) for x, d in zip(v, DS) if LAB[d] != l])), 4) for l in sorted(set(LAB.values()))}
c = 'C2ST_R1'
print('\nC2ST_R1 events (real only, control only, both) by dataset:', {d: tuple(int(x) for x in ((g.real & ~g.control).sum(), (~g.real & g.control).sum(), (g.real & g.control).sum())) for d in DS for g in [E[(E.config == c) & (E.dataset == d)]]})
print('leave one lab out, 48A:', lolo(L[c]), '| 48B:', lolo(G[c][0]))
print('48B against T1:', [round(float(x), 4) for x in diff('T1:triggered', c + ':triggered')[0]], '| labels by dataset, C2ST_R1 and T1:', [(int(np.mean([P.loc[(d, s, c + ':triggered'), 'labels'] for s in range(5)])), int(np.mean([P.loc[(d, s, 'T1:triggered'), 'labels'] for s in range(5)]))) for d in DS])
sys.exit(0 if all(done) else 1)
