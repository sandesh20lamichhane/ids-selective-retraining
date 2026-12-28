"""Independent recheck of notebook 70. Usage: python audit/70_recheck.py <folder with the result files of notebook 70>

Uses only the saved counts per window, the saved alarms and purchases, and the frozen schedule file. It does not import the code of
the notebook. It cannot recompute models or detector scores, which need the datasets.
"""
import ast, itertools, json, sys
from fractions import Fraction as Fr
from pathlib import Path
import numpy as np, pandas as pd

OUT = Path(sys.argv[1]); ROOT = Path(__file__).resolve().parents[1]; ok = bad = 0
DS = ['unsw_nb15_full', 'ton_iot_full', 'cicids2017', 'cse_cic_ids2018', 'ctu_13', '5g_nidd', 'kitsune', 'n_baiot']
TR = ['T1', 'KS_R0', 'KS_R1', 'MMD_R0', 'MMD_R1', 'C2ST_R0', 'C2ST_R1']; FIX = (4, 10, 16, 22, 28); M = {1: (14,), 2: (9, 19), 3: (7, 14, 21), 4: (5, 11, 17, 23), 5: (4, 9, 14, 19, 24)}
OFF = {n: [tuple(v + k for v in w) for k in range(-30, 31) if 0 <= w[0] + k and w[-1] + k <= 28] for n, w in M.items()}; OFF_FIX = [tuple(v + k for v in FIX) for k in range(-4, 1)]


def check(name, good):
    global ok, bad
    ok += bool(good); bad += not good; print('ok  ' if good else 'FAIL', name)


def same(a, b, tol=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float); return a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a, b, atol=tol, rtol=0, equal_nan=True)


def signed_rank(d, side):
    d = [x for x in d if x != 0]; m = len(d)
    if not m: return 1.0
    a = [abs(x) for x in d]; r = [sum(y < x for y in a) + Fr(sum(y == x for y in a) + 1, 2) for x in a]; w = sum(k for k, x in zip(r, d) if x > 0)
    s = [sum(k for k, z in zip(r, z_) if z) for z_ in itertools.product((0, 1), repeat=m)]; up, dn = sum(x >= w for x in s) / len(s), sum(x <= w for x in s) / len(s)
    return up if side == 'greater' else min(1.0, 2 * min(up, dn))


def holm(p):
    o = np.argsort(p, kind='stable'); out = np.empty(len(p)); run = 0
    for k, j in enumerate(o): run = max(run, min(1, (len(p) - k) * p[j])); out[j] = run
    return out


rel = lambda d, b: [float(d[k] / b[k]) if b[k] else (0. if d[k] == 0 else -1.) for k in DS]
mean = lambda x: sum(x, Fr(0)) / len(x)
read = lambda f: pd.read_csv(OUT / f)

# ---- counts
W = read('70_window_counts.csv.gz'); W['w'] = W.windows.map({s: tuple(ast.literal_eval(s)) for s in W.windows.unique()}); W['e'] = 10 * W.fn + W.fp
check('every window has 2,000 rows, 5% attacks and is stored once', (W[['tp', 'fp', 'fn', 'tn']].sum(axis=1) == 2000).all() and (W.tp + W.fn == 100).all() and not W.duplicated(['pattern', 'dataset', 'stream', 'memory', 'windows', 'window']).any())
check('30 windows per run', (W.groupby(['pattern', 'dataset', 'stream', 'memory', 'windows']).size() == 30).all())
check('no purchase after window 28 and at most 5 purchases', all(len(w) <= 5 and (not w or w[-1] <= 28) and list(w) == sorted(set(w)) for w in W.w.unique()))
C = {k: g.sort_values('window')[['tp', 'fp', 'fn', 'tn']].to_numpy() for k, g in W.groupby(['pattern', 'dataset', 'stream', 'memory', 'w'], sort=False)}
E = {k: int(10 * c[:, 2].sum() + c[:, 1].sum()) for k, c in C.items()}; err = lambda p, d, s, w, mem='everything': Fr(E[p, d, s, mem, w], 60_000)
group = lambda p, d, s, ws: Fr(sum(E[p, d, s, 'everything', w] for w in ws), 60_000 * len(ws))
T = pd.read_csv(ROOT / 'design' / 'schedules_70.csv'); R = {}
for x in T[T.kind == 'random'].itertuples(): R.setdefault((x.dataset, int(x.stream), int(x.purchases)), []).append(tuple(ast.literal_eval(x.windows)))
check('all planned schedules are present in all 40 streams', all(('sudden', d, s, 'everything', w) in C for d in DS for s in range(5) for w in [(), *OFF_FIX, *(w for n in OFF for w in OFF[n]), *(w for n in range(2, 6) for w in R[d, s, n])]))
fz = lambda p, d, s: C[p, d, s, 'everything', ()]
check('frozen runs: false alarms equal in all patterns; misses follow the moved rows', all(np.array_equal(fz(p, d, s)[:, 1], fz('sudden', d, s)[:, 1]) for p in ('gradual', 'recurring') for d in DS for s in range(5))
      and all(np.array_equal(fz('recurring', d, s)[:, 2], fz('sudden', d, s)[[*range(15), *range(20, 25), *range(15, 20), *range(25, 30)], 2]) for d in DS for s in range(5)))
pre = True
for (p, d, s, mem, w), c in C.items():
    first = w[0] if w else 29; pre &= np.array_equal(c[:first + 1], fz(p, d, s)[:first + 1])
check('every run equals frozen up to its first purchase', pre)

# ---- purchases
P = read('70_purchases.csv.gz'); check('500 rows in every purchase', (P[['benign', 'known', 'A', 'B']].sum(axis=1) == 500).all())
a = P.assign(att=P.known + P.A + P.B).pivot_table(index=['dataset', 'stream', 'windows', 'purchase'], columns='pattern', values='att').dropna(); check('a schedule buys the same number of attack rows in every pattern', len(a) and a.nunique(axis=1).eq(1).all())
arr = lambda p, t: 'none' if t < 10 else 'A' if (t < 20 if p != 'recurring' else (t // 5) % 2 == 0) else 'B'
check('arriving family and its purchased rows', all(x.arriving == arr(x.pattern, x.window) and (x.arriving == 'none' or x.arriving_rows == getattr(x, x.arriving)) for x in P.itertuples()))
g = P[P.pattern != 'gradual']; check('sudden and recurring purchases hold only the family of their window', ((g.window < 10) == (g.known > 0)).all() and (g[g.arriving == 'A'].B == 0).all() and (g[g.arriving == 'B'].A == 0).all() and (g[g.arriving != 'none'].arriving_rows > 0).all())

# ---- alarms -> purchases
Z = read('70B_scores.csv.gz'); BUY = {}; rule = True
for (p, d, s, t), g in Z.groupby(['pattern', 'dataset', 'stream', 'trigger'], sort=False):
    g = g.sort_values('window'); run = 0; fires = []
    for w, x in zip(g.window, g.score > g.threshold):
        run = run + 1 if x else 0
        if run == 2: fires.append(w); run = 0
    BUY[p, d, s, t] = tuple(int(w) for w in g.window[g.purchase]); rule &= fires == g.window[g.alarm].tolist() and BUY[p, d, s, t] == tuple(f for f in fires if f <= 28)[:5]
check('alarms and purchases follow from the saved scores', rule)
prev = {('sudden', x.dataset, x.stream, x.trigger): x for x in read('70A_share_beaten.csv').itertuples()}
for d in DS:
    for s in range(5):
        for t in TR: x = prev.get(('sudden', d, s, t)); BUY['sudden', d, s, t] = tuple(ast.literal_eval(x.windows)) if x else ()

# ---- tests
def compare(p, t, base):
    b = {d: mean([base(p, d, s, len(BUY[p, d, s, t])) for s in range(5)]) for d in DS}; e = {d: mean([err(p, d, s, BUY[p, d, s, t]) for s in range(5)]) for d in DS}; return {d: b[d] - e[d] for d in DS}, b
off = lambda p, d, s, n: group(p, d, s, OFF[n]) if n else err(p, d, s, ()); mat = lambda p, d, s, n: err(p, d, s, M[n] if n else ())
def tests(name, X, p, base, hol):
    good, ps = True, []
    for x in X.itertuples():
        d, b = compare(p or x.pattern, x.test, base); v = [d[k] for k in DS]; ps.append(signed_rank(v, 'greater')); row = X.loc[x.Index]
        good &= same(row[DS], v) and same([x.p, x.p_two_sided, x.median, x.median_relative_reduction], [ps[-1], signed_rank(v, 'two'), np.median([float(z) for z in v]), np.median(rel(d, b))]) and x.m == sum(z != 0 for z in v) and bool(x.meets_10_percent) == (np.median(rel(d, b)) >= .1)
    check(name, good and len(X) == hol and (hol == 1 or same(X.p_holm, holm(np.array(ps)))))
X = read('70A_offset_tests.csv'); tests('70A: T1 against the offset mean', X[X.test == 'T1'], 'sudden', off, 1); tests('70A: six configurations, Holm over six', X[X.test != 'T1'], 'sudden', off, 6)
X = read('70B_tests.csv')
for f, g in X.groupby('family', sort=False): tests(f'70B: {f}', g, None, mat, len(g))
check('70B: families of 2, 6 and 6 tests', X.groupby('family', sort=False).size().tolist() == [2, 6, 6])

X = read('70A_random_comparison.csv').set_index(['trigger', 'dataset']); good = True
for t in TR:
    for d in DS:
        dif, se = [], 0
        for s in range(5):
            w = BUY['sudden', d, s, t]; n = len(w); ws = [()] if not n else OFF[1] if n == 1 else R[d, s, n]; dif.append(group('sudden', d, s, ws) - err('sudden', d, s, w)); se += np.std([E['sudden', d, s, 'everything', z] / 60_000 for z in ws], ddof=1) ** 2 / 20 if n > 1 else 0
        x = X.loc[(t, d)]; good &= same([x.difference, x.sampling_error], [mean(dif), np.sqrt(se) / 5])
check('70A: comparison with the random schedules and its sampling error', good)

X = read('70A_named_schedules.csv'); good = len(X) == 48
for x in X.itertuples():
    w = tuple(ast.literal_eval(x.windows)); ws = OFF_FIX if x.schedule == 'fixed' else OFF[len(w)]; v = {z: mean([err('sudden', x.dataset, s, z) for s in range(5)]) for z in ws}; a = sorted(v.values())
    good &= same([x.error, x.mean_of_offsets, x.rank, x.best_error, x.worst_error], [v[w], mean(list(v.values())), sum(z < v[w] for z in a) + (a.count(v[w]) + 1) / 2, a[0], a[-1]])
check('70A: named schedules, offset means, ranks, best and worst', good)
X = read('70A_five_purchases.csv').set_index(['row', 'quantity']); base = {d: mean([err('sudden', d, s, ()) for s in range(5)]) for d in DS}; good = True
for name, f in (('fixed (4, 10, 16, 22, 28)', lambda d, s: [FIX]), ('mean of the 5 positions of the fixed schedule', lambda d, s: OFF_FIX), ('matched (4, 9, 14, 19, 24)', lambda d, s: [M[5]]), ('mean of the 9 positions of the matched schedule', lambda d, s: OFF[5]), ('mean of the 20 random schedules', lambda d, s: R[d, s, 5])):
    v = rel({d: base[d] - mean([group('sudden', d, s, f(d, s)) for s in range(5)]) for d in DS}, base); x = X.loc[(name, 'relative reduction against frozen')]; good &= same(x[DS], v) and same([x['median']], [np.median(v)])
check('70A: schedules with 2,500 labels', good)
X = read('70A_budget_curve.csv'); good = True
for n in range(1, 6):
    x = X[(X.kind == 'mean of all offsets') & (X.labels == 500 * n)].iloc[0]; good &= same(x[DS], [mean([group('sudden', d, s, OFF[n]) for s in range(5)]) for d in DS])
    if n > 1: x = X[(X.kind == 'mean of 20 random schedules') & (X.labels == 500 * n)].iloc[0]; good &= same(x[DS], [mean([group('sudden', d, s, R[d, s, n]) for s in range(5)]) for d in DS])
check('70A: label budget curve', good)
X = read('70A_single_purchase.csv'); check('70A: single purchases', all(same(x[DS], rel({d: base[d] - mean([err('sudden', d, s, (int(x.window),)) for s in range(5)]) for d in DS}, base)) for _, x in X.iterrows()) and len(X) == 29)

# ---- 70B detection
EV = dict(gradual={'A': (10, 20), 'B': (20, 30)}, recurring={'A first': (10, 15), 'B first': (15, 20), 'A return': (20, 25), 'B return': (25, 30)}); X = read('70B_detection.csv').set_index(['pattern', 'trigger', 'event']); good = True
F = {(p, d, s, t): (g.window[g.alarm].tolist(), g.window[g.control_alarm].tolist()) for (p, d, s, t), g in Z.groupby(['pattern', 'dataset', 'stream', 'trigger'], sort=False)}; name = {(1, 1): 'both', (1, 0): 'real only', (0, 1): 'control only', (0, 0): 'neither'}
for p in EV:
    for t in TR:
        for e, (a, b) in EV[p].items():
            for pre_, lo in (('', a), ('strict: ', a + 1)):
                k = [name[tuple(int(any(lo <= f < b for f in x)) for x in F[p, d, s, t])] for d in DS for s in range(5) if (p, d, s, t) in F]; good &= all(X.loc[(p, t, e), pre_ + q] == k.count(q) for q in name.values())
check('70B: alarms per event under both rules', good)

# ---- 70C
new = lambda p, d, s: err(p, d, s, FIX, 'newest'); X = read('70C_sudden_test.csv').iloc[0]; d_ = {d: mean([new('sudden', d, s) - err('sudden', d, s, FIX) for s in range(5)]) for d in DS}
check('70C: sudden streams, two-sided test', same(X[DS], [d_[d] for d in DS]) and same([X.p], [signed_rank(list(d_.values()), 'two')]))
check('70C: both arms equal up to window 10', all(np.array_equal(C[p, d, s, 'newest', FIX][:11], C[p, d, s, 'everything', FIX][:11]) for p in ('sudden', 'recurring') for d in DS for s in range(5)))
X = read('70C_returns.csv'); good = True
for x in X[X.dataset != 'median'].itertuples():
    lo, hi = map(int, x.windows.split('-'))
    for arm in ('everything', 'newest'):
        c = sum(C['recurring', x.dataset, s, arm, FIX][lo:hi + 1].sum(0) for s in range(5)); good &= same([X.loc[x.Index, f'recall {arm}'], X.loc[x.Index, f'error {arm}']], [c[0] / (c[0] + c[2]), (10 * c[2] + c[1]) / c.sum()])
check('70C: recall and error by period', good)
m = json.loads((OUT / '70_meta.json').read_text()); check('metadata: plan and code commits', len(m['code_commit']) == 40 and m['design_commit'].startswith('ed1e1a7'))
print(f'\n{ok} of {ok + bad} checks passed'); sys.exit(bad > 0)
