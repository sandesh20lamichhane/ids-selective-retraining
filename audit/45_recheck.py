"""Independent recheck of notebook 45, the primary analysis. Usage, from anywhere:

    python audit/45_recheck.py [folder that holds the result folders 42, 45, ... of Drive]

Imports nothing from src/. Starts from the saved rates of every stream and policy (45_per_stream_policy.csv), recovers whole FN and FP counts,
builds every dataset difference as an exact fraction, and only then runs the tests. The rows per event (45_diag_event_rows.csv,
45_diag_control_rows.csv) are read from results/45 or, if they are not there, from the folder that is given. Without them these checks are
listed as UNAVAILABLE and are not counted as passed. Models and scores need the datasets and are checked by notebook 71.
"""
import ast, sys
from fractions import Fraction as Fr
from itertools import product
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / 'results' / '45'; EXTRA = Path(sys.argv[1]) if len(sys.argv) > 1 else None
DS = ['unsw_nb15_full', 'ton_iot_full', 'cicids2017', 'cse_cic_ids2018', 'ctu_13', '5g_nidd', 'kitsune', 'n_baiot']
LAB = dict(zip(DS, ['UNSW Canberra', 'UNSW Canberra', 'CIC', 'CIC', 'CTU', 'Oulu', 'Ben-Gurion', 'Ben-Gurion'])); LABS = sorted(set(LAB.values()))
N, ATT, BEN = 60_000, 3_000, 57_000; count = dict(ok=0, FAIL=0, UNAVAILABLE=0)


def check(name, good, detail=''):
    k = 'UNAVAILABLE' if good is None else 'ok' if good else 'FAIL'; count[k] += 1; print(f'{k:12s}{name}' + (f'  [{detail}]' if detail else ''))


def near(a, b, tol=1e-9):
    a, b = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(b, float))
    return a.shape == b.shape and bool(np.all((np.abs(a - b) <= tol) | (np.isnan(a) & np.isnan(b))))


# ---------------------------------------------------------------- the exact rules of PREREG_45 section 3a, written again
def signed_rank(d, side):
    d = [x for x in d if x != 0]; m = len(d)
    if not m: return 1.0, 0
    a = [abs(x) for x in d]; r = [2 * sum(y < x for y in a) + sum(y == x for y in a) + 1 for x in a]             # twice the average rank: whole numbers
    w = sum(k for k, x in zip(r, d) if x > 0); s = [sum(k for k, z in zip(r, sg) if z) for sg in product((0, 1), repeat=m)]
    up, down = Fr(sum(x >= w for x in s), 2 ** m), Fr(sum(x <= w for x in s), 2 ** m)
    return float(up if side == 'greater' else min(Fr(1), 2 * min(up, down))), m


def shift_interval(d):
    """Median of the pair averages (zeros kept) and the interval from the exact null distribution of n values without ties."""
    n = len(d); W = sorted((d[i] + d[j]) / 2 for i in range(n) for j in range(i, n)); M = len(W)
    sums = [sum(i + 1 for i in range(n) if sg[i]) for sg in product((0, 1), repeat=n)]; cdf = lambda q: Fr(sum(x <= q for x in sums), 2 ** n)
    k = 0
    while cdf(k) <= Fr(1, 40): k += 1                                                                            # the largest k with P(W <= k - 1) <= 0.025
    return (W[(M - 1) // 2] + W[M // 2]) / 2, (W[k - 1], W[M - k]) if k else (None, None), float(1 - 2 * cdf(k - 1)) if k else np.nan


def median(v):
    v = sorted(v); n = len(v); return (v[(n - 1) // 2] + v[n // 2]) / 2


def holm(p):
    order = sorted(range(len(p)), key=lambda i: p[i]); out, run = [0.0] * len(p), 0.0
    for k, i in enumerate(order): run = max(run, min(1.0, (len(p) - k) * p[i])); out[i] = run
    return out


mean = lambda v: sum(v, Fr(0)) / len(v)


# ---------------------------------------------------------------- counts
P = pd.read_csv(RES / '45_per_stream_policy.csv'); K = ['dataset', 'stream', 'policy']
POL = [f'T1:{p}' for p in ('frozen', 'triggered', 'periodic', 'periodic_fixed', 'random_time', 'triggered_replace', 'full_cumulative')] + ['T2:triggered', 'T2:periodic', 'T0:triggered', 'T0:periodic']
check('440 runs: 8 datasets, 5 streams, 11 policies, each once', len(P) == 440 and set(map(tuple, P[K].values)) == set(product(DS, range(5), POL)))
whole = True
for part, n in dict(all=60_000, drift=40_000, noonset=56_000).items():
    fn, fp = P[f'{part}_miss_per_1k_attack'] * n * .05 / 1e3, P[f'{part}_fa_per_10k_benign'] * n * .95 / 1e4
    P[f'{part}_fn'], P[f'{part}_fp'] = fn.round().astype(int), fp.round().astype(int)
    whole &= (P[f'{part}_n'] == n).all() and near(fn, P[f'{part}_fn'], 1e-6) and near(fp, P[f'{part}_fp'], 1e-6) and (10 * P[f'{part}_fn'] + P[f'{part}_fp'] == P[f'{part}_num']).all()
check('the saved rates give whole FN and FP, and 10 FN + FP is the saved total', whole)
P['ba'] = [(1 - Fr(int(a), ATT) + 1 - Fr(int(b), BEN)) / 2 for a, b in zip(P.all_fn, P.all_fp)]
check('error, recall, balanced accuracy and the 1:1 and 100:1 errors follow from the counts', near(P.all_cost, P.all_num / N) and near(P.all_recall, 1 - P.all_fn / ATT) and near(P.all_bal_acc, [float(x) for x in P.ba])
      and near(P.all_cost_1_1, (P.all_fn + P.all_fp) / N) and near(P.all_cost_100_1, (100 * P.all_fn + P.all_fp) / N))
Q = P.set_index(K); row = lambda d, s, p: Q.loc[(d, s, p)]; win = {k: tuple(ast.literal_eval(v)) for k, v in Q.retrain_windows.items()}
M = {0: (), 1: (14,), 2: (9, 19), 3: (7, 14, 21), 4: (5, 11, 17, 23), 5: (4, 9, 14, 19, 24)}
runs = [(d, s) for d in DS for s in range(5)]
check('purchases: 500 labels each, at most five, none after window 28; unused budget is the rest', all(len(win[d, s, p]) <= 5 and all(0 <= w <= 28 for w in win[d, s, p]) and row(d, s, p).labels == 500 * len(win[d, s, p])
      and row(d, s, p).unused_budget == 2500 - row(d, s, p).labels and row(d, s, p).retrains == len(win[d, s, p]) for d, s in runs for p in POL if p != 'T1:full_cumulative'))
check('full-label policy: retrains after windows 0 to 28 on 58,000 labels', all(win[d, s, 'T1:full_cumulative'] == tuple(range(29)) and row(d, s, 'T1:full_cumulative').labels == 58_000 for d, s in runs))
check('matched schedules follow from the number of purchases; fixed schedule 4, 10, 16, 22, 28; frozen never', all(win[d, s, f'{t}:periodic'] == M[len(win[d, s, f'{t}:triggered'])] for d, s in runs for t in ('T1', 'T2', 'T0'))
      and all(win[d, s, 'T1:periodic_fixed'] == (4, 10, 16, 22, 28) and win[d, s, 'T1:frozen'] == () for d, s in runs))
seed = {(d, s): 4500 + 10 * i + s for i, d in enumerate(DS) for s in range(5)}
check('random-time windows: as many as T1 bought, drawn with the registered seed', all(win[d, s, 'T1:random_time'] == tuple(sorted(np.random.default_rng(seed[d, s] + 1).choice(29, size=len(win[d, s, 'T1:triggered']), replace=False).tolist())) for d, s in runs))
check('replace memory buys in the same windows as T1', all(win[d, s, 'T1:triggered_replace'] == win[d, s, 'T1:triggered'] for d, s in runs))
check('streams without a purchase equal the frozen model', all(row(d, s, p).all_num == row(d, s, 'T1:frozen').all_num for d, s in runs for p in POL if not win[d, s, p]))
n1 = [len(win[d, s, 'T1:triggered']) for d, s in runs]; check('T1 bought labels in 12 of 40 streams, 27 purchases, 337.5 labels per stream', (sum(x > 0 for x in n1), sum(n1), 500 * sum(n1) / 40) == (12, 27, 337.5))

# ---------------------------------------------------------------- differences first, then the tests
num = lambda d, s, p, part='all': Fr(int(row(d, s, p)[f'{part}_num']), int(row(d, s, p)[f'{part}_n']))
def diff(a, b, part='all'): return {d: mean([num(d, s, a, part) - num(d, s, b, part) for s in range(5)]) for d in DS}
D = {'H1 periodic(T1) - triggered(T1)': (diff('T1:periodic', 'T1:triggered'), 'greater'),
     'S1 non-inferiority BA(triggered) - BA(full) + 0.01': ({d: mean([Q.ba[d, s, 'T1:triggered'] - Q.ba[d, s, 'T1:full_cumulative'] for s in range(5)]) + Fr(1, 100) for d in DS}, 'greater'),
     'S2 fixed - triggered': (diff('T1:periodic_fixed', 'T1:triggered'), 'greater'), 'S3 random - triggered': (diff('T1:random_time', 'T1:triggered'), 'greater'),
     'S4 replace - accumulate': (diff('T1:triggered_replace', 'T1:triggered'), 'two-sided'), 'S5 periodic(T2) - triggered(T2)': (diff('T2:periodic', 'T2:triggered'), 'greater'),
     'Robustness: periodic(T0) - triggered(T0)': (diff('T0:periodic', 'T0:triggered'), 'greater')}
H = pd.read_csv(RES / '45_h1_dataset_differences.csv').set_index('dataset'); d1 = D['H1 periodic(T1) - triggered(T1)'][0]
check('H1 differences are the saved fractions', all(Fr(H.d_i_exact[d]) == d1[d] and H.lab[d] == LAB[d] for d in DS))


def test_line(name, saved, d, side, shift=Fr(0)):
    v = list(d.values()); p, m = signed_rank(v, side); two, _ = signed_rank(v, 'two-sided'); hl, (lo, hi), cover = shift_interval(v); floor = 2.0 ** -m if side == 'greater' else min(1.0, 2.0 ** (1 - m))
    good = saved.alternative == side and (saved.n, saved.m, saved.zeros) == (len(v), m, len(v) - m) and near([saved.p, saved.p_two_sided, saved.p_floor], [p, two, floor], 0)
    good &= near([saved['median'], saved.hl], [float(median(v) - shift), float(hl - shift)]) and near([saved.ci_low, saved.ci_high, saved.ci_reference_coverage], [float(lo - shift), float(hi - shift), cover] if lo is not None else [np.nan] * 3)
    check(name, good, f'n {len(v)}, m {m}, p {p:.4f}, two-sided {two:.4f}, smallest possible {floor:.4f}'); return p, two, float(median(v) - shift), float(hi - shift) if hi is not None else np.nan


T = pd.read_csv(RES / '45_tests.csv').set_index('test'); check('the seven registered tests are in the table, in order', list(T.index) == list(D)); got = {}
for name, (d, side) in D.items(): got[name] = test_line(name, T.loc[name], d, side, Fr(1, 100) if name.startswith('S1') else Fr(0))
S = [n for n in D if n[0] == 'S']; h = holm([got[n][0] for n in S])
check('Holm over S1 to S5: adjusted values and decisions', near([T.p_holm[n] for n in S], h) and [str(T.significant_holm[n]) for n in S] == [str(x < .05) for x in h], ', '.join(f'{x:.3f}' for x in h))
base = {d: mean([num(d, s, 'T1:periodic') for s in range(5)]) for d in DS}; rel = {d: d1[d] / base[d] if base[d] else (Fr(0) if d1[d] == 0 else Fr(-1)) for d in DS}
p, two, med, hi = got['H1 periodic(T1) - triggered(T1)']; t = T.iloc[0]
check('H1: median relative reduction, 10% benchmark, support and harm rule', near(t.practical_median_relative_reduction, float(median(rel.values()))) and str(t.practical_threshold_met) == str(median(rel.values()) >= Fr(1, 10))
      and str(t.supported) == str(p < .05) and str(t.harm) == str(bool(two < .05 and med < 0 and hi < 0)), f'{float(median(rel.values())):+.4%}')
R = pd.read_csv(RES / 'report' / '45r_tests.csv').iloc[0]; without = lambda f: float(median([d1[d] for d in DS if not f(d)]))
check('H1: all medians without one dataset and without one lab', near(ast.literal_eval(R.lodo_medians), [without(lambda d: d == o) for o in DS]) and near(list(ast.literal_eval(R.lolo_medians).values()), [without(lambda d: LAB[d] == L) for L in ast.literal_eval(R.lolo_medians)]))
G = pd.read_csv(RES / 'report' / '45r_h1_by_dataset.csv').set_index('dataset'); check('H1 by dataset in the report', all(Fr(G.d_i_exact[d]) == d1[d] and near([G.c_periodic[d], G.r_i[d]], [float(base[d]), float(rel[d])]) for d in DS))
Z = pd.read_csv(RES / '45_sensitivity.csv').set_index('test')
for part in ('unseen', 'noonset', 'drift'): test_line(f'sensitivity: H1 on {part}', Z.loc[f'H1 on {part} rows/windows'], diff('T1:periodic', 'T1:triggered', part), 'greater')
test_line('sensitivity: H1 at lab level', Z.loc['H1 at lab level (5 lab means)'], {L: mean([d1[d] for d in DS if LAB[d] == L]) for L in LABS}, 'greater')
O = pd.read_csv(RES / '45_operational_by_policy.csv').set_index('policy'); check('means by policy', near(O.to_numpy(), P.groupby('policy')[list(O.columns)].mean().loc[O.index].to_numpy()))

# ---------------------------------------------------------------- reasons for a zero (PLAN_71 section 2, point 2)
print('\nZero stream differences by reason. 1: no labels bought; 2: identical runs; 3: other training data, equal error. could: streams that can differ at all')
def reason(d, s, a, b):
    wa, wb = win[d, s, a], win[d, s, b]; memory = 'replace' in a or 'replace' in b
    return 1 if not wa and not wb else 2 if wa == wb and (not memory or len(wa) < 2) else 3
PAIRS = {'H1': ('T1:periodic', 'T1:triggered'), 'S1': ('T1:triggered', 'T1:full_cumulative'), 'S2': ('T1:periodic_fixed', 'T1:triggered'), 'S3': ('T1:random_time', 'T1:triggered'), 'S4': ('T1:triggered_replace', 'T1:triggered'), 'S5': ('T2:periodic', 'T2:triggered'), 'T0': ('T0:periodic', 'T0:triggered')}
rows, ds_rows, sound = [], [], True
for (name, (a, b)), (full, (d, _)) in zip(PAIRS.items(), D.items()):
    val = (lambda x, s, p: Q.ba[x, s, p]) if name == 'S1' else num; e = {(x, s): val(x, s, a) - val(x, s, b) for x, s in runs}; why = {k: reason(*k, a, b) for k in e}
    sound &= all(why[k] == 3 for k in e if e[k] != 0)                                                                                     # equal data can never give different errors
    z = [why[k] for k in e if e[k] == 0]; rows.append(dict(test=name, n=8, m=sum(v != 0 for v in d.values()), streams=40, could=sum(v == 3 for v in why.values()), zero=len(z), reason_1=z.count(1), reason_2=z.count(2), reason_3=z.count(3)))
    for x in DS:
        if d[x] == 0: nz = sum(e[x, s] != 0 for s in range(5)); sound &= nz != 1; ds_rows.append(dict(test=name, dataset=x, streams_that_differ=nz, reasons='4: cancellation' if nz else ', '.join(map(str, sorted({why[x, s] for s in range(5)})))))
print(pd.DataFrame(rows).to_string(index=False)); print('\nDatasets with a difference of exactly 0:'); print(pd.DataFrame(ds_rows).to_string(index=False)); print()
check('every zero has a reason, and runs with the same data have the same error', sound)

# ---------------------------------------------------------------- alarms
def table(name):
    for f in (RES / name, EXTRA / '45' / name if EXTRA else None):
        if f is not None and f.exists(): return pd.read_csv(f)
tt = pd.read_csv(RES / '45_diag_tests.csv')
L = pd.read_csv(RES / '45_diag_relevance.csv'); good = True
for t_, g in L.groupby('trigger'):
    two, m = signed_rank([Fr(round(x * 10 ** 12), 10 ** 12) for x in g.spearman_mean], 'two-sided'); u = tt[(tt.trigger == t_) & tt.measure.str.contains('Spearman')].iloc[0]; good &= near([u.p_two_sided, u.m, u['median']], [two, m, g.spearman_mean.median()])
check('relevance: descriptive tests over datasets', good)
E, C = table('45_diag_event_rows.csv'), table('45_diag_control_rows.csv')
if E is None or C is None:
    for name in ('detected events, delays and quiet alarms', 'controls: pairs, rates and tests'): check(name, None, 'needs 45_diag_event_rows.csv and 45_diag_control_rows.csv')
else:
    X = pd.read_csv(RES / 'report' / '45r_diag_dataset_events.csv').set_index(['dataset', 'trigger']); good = len(E) == 240 and len(C) == 240
    for (d, t_), g in E.groupby(['dataset', 'trigger']):
        x = X.loc[(d, t_)]; q = g[g.event == 'A'].quiet_fires.sum(); dl = g.delay.dropna()
        good &= len(g) == 10 and (x.detected, x.with_budget) == (g.detected.sum(), g.with_budget.sum()) and near([x.mean_delay, x.median_delay, x.quiet_fires_per_100], [dl.mean(), dl.median(), 100 * q / 50]) and dl.between(0, 9).all()
    det = E.groupby('trigger').detected.sum(); check('detected events, delays and quiet alarms by dataset', good, f'T1 detects {det.T1} of 80')
    quiet = P[P.policy.isin(['T1:triggered', 'T2:triggered', 'T0:triggered'])]; a = quiet.assign(trigger=quiet.policy.str[:2]).set_index(['dataset', 'stream', 'trigger']).quiet_false_fires; b = E[E.event == 'A'].set_index(['dataset', 'stream', 'trigger']).quiet_fires
    check('quiet alarms of the event rows equal those of the policy records', (a.sort_index() == b.sort_index()).all(), f'T1 {int(b.xs("T1", level=2).sum())} in 400 windows')
    J = C.merge(E, on=['dataset', 'stream', 'trigger', 'event']); check('the control table repeats the real alarms', len(J) == 240 and (J.real == J.detected).all() and near(J.real_delay, J.delay))
    pair = {(True, True): 'both', (True, False): 'real only', (False, True): 'control only', (False, False): 'neither'}; C['mine'] = [pair[bool(r), bool(c)] for r, c in zip(C.real, C.control)]
    Y = pd.read_csv(RES / 'report' / '45r_diag_dataset_controls.csv').set_index(['dataset', 'trigger']); good = (C.mine == C.pair).all(); n_ = C[C.trigger == 'T1'].mine.value_counts()
    for t_, g in C.groupby('trigger'):
        d = {x: Fr(int(h_.real.sum()) - int(h_.control.sum()), len(h_)) for x, h_ in g.groupby('dataset')}; two, m = signed_rank(list(d.values()), 'two-sided'); u = tt[(tt.trigger == t_) & tt.measure.str.contains('control')].iloc[0]
        good &= near([u.p_two_sided, u.m, u['median']], [two, m, float(median(d.values()))]) and all((Y.loc[(x, t_)].real_detected, Y.loc[(x, t_)].control_detected) == (h_.real.sum(), h_.control.sum()) for x, h_ in g.groupby('dataset'))
    check('controls: pairs, rates and descriptive tests', good, 'T1: ' + ', '.join(f'{k} {v}' for k, v in n_.items()))

print(f"\n{count['ok']} passed, {count['FAIL']} failed, {count['UNAVAILABLE']} unavailable"); sys.exit(count['FAIL'] > 0)
