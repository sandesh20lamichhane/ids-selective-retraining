"""Part A of the final audit (design/PLAN_71.md, section 2) and the provenance checks of section 5. One command:

    python audit/71_audit.py [--extra FOLDER] [--out FOLDER]

--extra: a folder with the result folders of Drive (42, 45, 46, 47, 48 ...) for files that are not in the repository. Without it the checks that
need them are listed as UNAVAILABLE. An unavailable check never counts as passed. --out: where the tables are written (default results/71/audit).
Imports nothing from src/. Nothing is written into the result folders of earlier notebooks.
"""
import argparse, ast, hashlib, json, pickle, re, subprocess, sys
from fractions import Fraction as Fr
from itertools import product
from pathlib import Path
import numpy as np, pandas as pd

a_ = argparse.ArgumentParser(); a_.add_argument('--extra', type=Path); a_.add_argument('--out', type=Path); a_ = a_.parse_args()
ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / 'results'; EXTRA = a_.extra; OUT = a_.out or RES / '71' / 'audit'; OUT.mkdir(parents=True, exist_ok=True)
DS = ['unsw_nb15_full', 'ton_iot_full', 'cicids2017', 'cse_cic_ids2018', 'ctu_13', '5g_nidd', 'kitsune', 'n_baiot']; RUNS = [(d, s) for d in DS for s in range(5)]
CF = [f'{d}_{r}' for d in ('KS', 'MMD', 'C2ST') for r in ('R0', 'R1')]; TR = ['T1', *CF]; FIXED = (4, 10, 16, 22, 28)
MATCHED = {n: tuple(sorted({round((j + 1) * 30 / (n + 1)) - 1 for j in range(n)})) for n in range(6)}
LINES = []; read = lambda f: pd.read_csv(RES / f); tup = lambda s: tuple(int(x) for x in ast.literal_eval(s)); sha = lambda b: hashlib.sha256(b).hexdigest()


def check(part, name, good, detail=''):
    k = 'UNAVAILABLE' if good is None else 'pass' if good else 'FAIL'; LINES.append(dict(part=part, check=name, result=k, detail=str(detail))); print(f'{k:12s}{name}' + (f'  [{detail}]' if detail != '' else ''), flush=True)


def head(t): print(f'\n== {t}', flush=True)


# ================================================================ 1. the rechecks of every notebook
head('1. Independent rechecks')
def folder(n, sub):
    f = EXTRA / n / sub if EXTRA else None; return f if f is not None and f.is_dir() and any(f.glob('*.pkl')) else None
def recheck(n, args=(), optional=''):
    r = subprocess.run([sys.executable, '-I', '-W', 'ignore', str(ROOT / 'audit' / f'{n}_recheck.py'), *map(str, args)], cwd=ROOT, capture_output=True, text=True); (OUT / f'recheck_{n}.txt').write_text(r.stdout + r.stderr); t = r.stdout
    if n == 46:                                                                   # this script prints comparisons and has no exit code of its own
        m = re.findall(r'match (True|False)', t); fine = r.returncode == 0 and len(m) == 24 and set(m) == {'True'}; check('1', 'recheck of notebook 46', fine, f'{m.count("True")} of {len(m)} comparisons'); return
    bad = len(re.findall(r'^FAIL', t, re.M)); good = len(re.findall(r'^(?:ok|PASS)\b', t, re.M)); check('1', f'recheck of notebook {n}', r.returncode == 0 and bad == 0 and good > 0, f'{good} checks passed, {bad} failed')
    for x in re.findall(r'^UNAVAILABLE\s*(.+)$', t, re.M): check('1', f'recheck of notebook {n}: {x}', None)
recheck(45, [EXTRA] if EXTRA else []); recheck(46); c47, c48 = folder('47', 'checkpoints'), folder('48', 'checkpoints')
recheck(47, [c47] if c47 else [])
if not c47: check('1', 'recheck of notebook 47: tables per feature', None, 'needs 47/checkpoints')
if c48: recheck(48, [c48])
else: check('1', 'recheck of notebook 48', None, 'needs 48/checkpoints')
recheck(49); recheck(70, [RES / '70'])

# ================================================================ 2. the ledger of all p-values
head('2. Every p-value: family, unit, attainable values, Holm')
def holm(p):
    o = sorted(range(len(p)), key=lambda i: p[i]); out, run = [0.0] * len(p), 0.0
    for k, i in enumerate(o): run = max(run, min(1.0, (len(p) - k) * p[i])); out[i] = run
    return out
def p_values(d, side):
    """Exact p from differences; ties found after rounding to 12 decimals, as in the frozen rule."""
    d = [round(x, 12) for x in d]; d = [x for x in d if x]; m = len(d); a = [abs(x) for x in d]; r = [2 * sum(y < x for y in a) + sum(y == x for y in a) + 1 for x in a]
    if not m: return 1.0, 1.0, 0
    w = sum(k for k, x in zip(r, d) if x > 0); s = np.array([sum(k for k, z in zip(r, g) if z) for g in product((0, 1), repeat=m)]); up, dn = float((s >= w).mean()), float((s <= w).mean()); two = min(1.0, 2 * min(up, dn))
    return (up if side == 'greater' else two), two, m
L = []
def add(nb, T, family, status, unit='dataset', name=None, holm_family=False, note=''):
    for i, x in enumerate(T.to_dict('records')):
        d = [x[k] for k in DS if k in x]; L.append(dict(notebook=nb, test=name(x) if name else x['test'], family=family if isinstance(family, str) else family(x), status=status if isinstance(status, str) else status(x), unit=unit if isinstance(unit, str) else unit(x), alternative=x.get('alternative', 'two-sided'),
                 n=x['n'], nonzero=x['m'], zeros=x['n'] - x['m'], missing=x.get('missing', x.get('missing_datasets', 0)), p=x.get('p', x['p_two_sided']), p_two_sided=x['p_two_sided'], smallest_possible=x['p_floor'], holm_position=np.nan, p_holm=x.get('p_holm', np.nan) if holm_family else np.nan, note=note, values8=d if len(d) == 8 else None))
s45 = {'H': 'primary', 'S': 'secondary', 'R': 'robustness'}
T45 = read('45/45_tests.csv'); add(45, T45[T45.test.str.match('H|R')], 'none (single test)', lambda x: s45[x['test'][0]]); add(45, T45[T45.test.str.match('S')], 'S1 to S5', 'secondary', holm_family=True)
add(45, read('45/45_sensitivity.csv'), 'none (sensitivity)', 'descriptive', unit=lambda x: 'lab' if 'lab level' in x['test'] else 'dataset'); add(45, read('45/45_diag_tests.csv'), 'none (diagnostics)', 'descriptive', name=lambda x: f"{x['trigger']}: {x['measure']}")
add(46, read('46/46_tests.csv'), 'none (robustness)', 'robustness', unit=lambda x: x['unit'])
add(48, read('48/48A_lead_tests.csv'), '48A, six configurations', 'exploratory', holm_family=True, name=lambda x: '48A ' + x['test']); add(48, read('48/48B_lead_tests.csv'), '48B, six configurations', 'exploratory', holm_family=True, name=lambda x: '48B ' + x['test'])
add(49, read('49/49_T1_test.csv'), 'none (single test)', 'exploratory'); add(49, read('49/49_secondary_tests.csv'), '49, six configurations', 'exploratory', holm_family=True)
T = read('70/70A_offset_tests.csv'); add(70, T[T.test == 'T1'], 'none (single test)', 'exploratory', name=lambda x: '70A ' + x['test']); add(70, T[T.test != 'T1'], '70A, six configurations', 'exploratory', holm_family=True, name=lambda x: '70A ' + x['test'])
add(70, read('70/70B_tests.csv'), lambda x: '70B, ' + x['family'], 'exploratory', holm_family=True, name=lambda x: f"70B {x['pattern']} {x['test']}"); add(70, read('70/70C_sudden_test.csv'), 'none (single test)', 'exploratory', name=lambda x: '70C ' + x['test'])
L = pd.DataFrame(L); ok = True; planned = {'S1 to S5': 5, '48A, six configurations': 6, '48B, six configurations': 6, '49, six configurations': 6, '70A, six configurations': 6, '70B, T1, two patterns': 2, '70B, six configurations, gradual': 6, '70B, six configurations, recurring': 6}
H = L[L.p_holm.notna()]; check('2', 'the Holm families have the sizes that were frozen', H.family.value_counts().to_dict() == planned, f'{len(planned)} families, {len(H)} tests')
for f, g in H.groupby('family'):
    ok &= np.allclose(holm(g.p.tolist()), g.p_holm, atol=1e-12); L.loc[g.sort_values('p', kind='stable').index, 'holm_position'] = range(1, len(g) + 1)
check('2', 'Holm values recomputed inside each family, none across notebooks', ok, f'smallest adjusted value {H.p_holm.min():.3f}')
listed = {tuple(np.round([x.p, x.p_two_sided], 12)) for x in L.itertuples()}; found = []
for f in sorted(RES.glob('4[5-9]/**/*.csv*')) + sorted(RES.glob('70/*.csv*')):
    T = pd.read_csv(f)
    if 'p_two_sided' in T: found += [(f.name, tuple(np.round([x.get('p', x['p_two_sided']), x['p_two_sided']], 12)) in listed) for x in T.to_dict('records')]
check('2', 'every table with p-values is in the ledger', all(x for _, x in found), f'{len(found)} values in {len({n for n, _ in found})} tables, {len(L)} tests in the ledger')
floor = np.where(L.alternative == 'two-sided', np.minimum(1.0, 2.0 ** (1 - L.nonzero)), 2.0 ** -L.nonzero); check('2', 'smallest possible p follows from the number of nonzero values', np.allclose(floor, L.smallest_possible, atol=0))
grid = lambda p, m: float(p * 2 ** m).is_integer(); two_ok = all(grid(x.p, x.nonzero) and grid(x.p_two_sided, x.nonzero) and x.p_two_sided >= min(1.0, 2.0 ** (1 - x.nonzero)) and x.p >= x.smallest_possible for x in L.itertuples())
again = [(p_values(x.values8, x.alternative), x) for x in L.itertuples() if x.values8 is not None]; exact = all(abs(q[0] - x.p) < 1e-12 and abs(q[1] - x.p_two_sided) < 1e-12 and q[2] == x.nonzero for q, x in again)
check('2', 'every p is a value that its nonzero differences allow', two_ok); check('2', 'p and the number of nonzero values follow from the saved dataset differences, ties included', exact, f'{len(again)} tests with saved differences; the others are recomputed in their recheck')
u = L[L.unit == 'stream']; check('2', 'no test uses more than eight values, and none counts streams, schedules or classifiers as datasets', (L.n <= 8).all() and set(L.unit) <= {'dataset', 'lab', 'stream'} and set(u.test) == {'R8 UNSW with TTL, streams', 'R9 CIC-IoT-2023 flood, streams'} and set(L[L.unit == 'lab'].test) == {'H1 at lab level (5 lab means)'},
      'two robustness rows of notebook 46 use the 5 streams of one dataset and are labelled so')
below = L[(L.p < .05) | (L.p_two_sided < .05)]; print(below[['notebook', 'test', 'status', 'nonzero', 'p', 'p_two_sided', 'p_holm']].to_string(index=False)); check('2', 'no planned test is below 0.05 in its planned direction, except the descriptive relevance rows of 45', set(below[below.p < .05].status) <= {'descriptive'} and below[below.p < .05].test.str.contains('Spearman').all(), f'{len(below)} rows with a one-sided or two-sided value below 0.05')
sup = L[(L.notebook == 70) & (L.test == '70B gradual MMD_R1')].iloc[0]; g = L[L.family == '70B, six configurations, gradual']; h2 = holm(g.p_two_sided.tolist())[list(g.test).index(sup.test)]
extra = dict(sup.drop('values8'), test='70B gradual MMD_R1, harm flag', alternative='two-sided', p=sup.p_two_sided, smallest_possible=2.0 ** (1 - sup.nonzero), family='not planned: two-sided values of the six configurations, gradual', status='supplementary', p_holm=h2, holm_position=1, note='added after reading, kept apart from the planned one-sided tests')
check('2', 'supplementary value of the harm flag (MMD with R1, gradual)', abs(h2 - .1875) < 1e-12 and sup.p_two_sided == .03125, f'two-sided {sup.p_two_sided}, supplementary Holm {h2}'); L = pd.concat([L.drop(columns='values8'), pd.DataFrame([extra])], ignore_index=True); L.to_csv(OUT / '71_tests.csv', index=False)

# ================================================================ 3. labels and purchase deadline
head('3. Labels, equal budgets and the purchase deadline')
P45 = read('45/45_per_stream_policy.csv'); P45['w'] = P45.retrain_windows.map(tup); P45['num'] = P45.all_num; Q45 = P45.set_index(['dataset', 'stream', 'policy'])
P48 = read('48/48B_policies.csv'); P48['w'] = P48.purchase_windows.map(tup); P49 = read('49/49_policies.csv'); P49['w'] = P49.purchase_windows.map(tup); BUY = {('45', d, s, p): w for (d, s, p), w in Q45.w.items()}
for P in (P48, P49): P['num'] = (P.all_cost * 60_000).round().astype(int); assert np.allclose(P.num / 60_000, P.all_cost, atol=1e-12)
P48 = P48.drop_duplicates(['dataset', 'stream', 'policy']); Q48 = P48.set_index(['dataset', 'stream', 'policy']); Q49 = P49.set_index(['classifier', 'dataset', 'stream', 'policy'])
W70 = read('70/70_window_counts.csv.gz'); W70['w'] = W70.windows.map({s: tup(s) for s in W70.windows.unique()}); W70['e'] = 10 * W70.fn + W70.fp; E70 = W70.groupby(['pattern', 'dataset', 'stream', 'memory', 'w'], sort=False).e.sum().to_dict()
limit = lambda w: len(w) <= 5 and list(w) == sorted(set(w)) and all(0 <= x <= 28 for x in w)
check('3', '45, 48, 49, 70 (no delay): at most five purchases, 2,500 labels, last purchase in window 28', all(limit(w) for p, w in zip(P45.policy, P45.w) if p != 'T1:full_cumulative') and all(limit(w) for w in [*P48.w, *P49.w, *W70.w.unique()])
      and all((P.labels[P.policy != 'T1:full_cumulative'] == 500 * P.w[P.policy != 'T1:full_cumulative'].map(len)).all() for P in (P45, P48, P49)), f'{len(P45) + len(P48) + len(P49)} runs, {W70.w.nunique()} schedules')
pairs = [(Q45.w, t) for t in ('T1', 'T2', 'T0')] + [(Q48.w, c) for c in CF] + [(Q49.w[k], t) for k in ('gradient boosting', 'random forest') for t in TR]
check('3', 'every comparison called matched has equal labels, and the matched schedule follows from the number of purchases', all(q[d, s, f'{t}:periodic'] == MATCHED[len(q[d, s, f'{t}:triggered'])] for q, t in pairs for d, s in RUNS), f'{len(pairs) * 40} pairs')
O46 = read('46/46_operational.csv'); per = O46.analysis.map({'R5_labels250': 250, 'R6_labels1000': 1000}).fillna(500); trig, peri = (O46[O46.policy == f'T1:{p}'].reset_index(drop=True) for p in ('triggered', 'periodic'))
check('3', '46: labels are purchases times the batch, at most 2,500, equal for the trigger and its matched schedule', (O46.labels == per * O46.retrains).all() and (O46.labels <= 2500).all() and (O46.unused_budget == 2500 - O46.labels).all() and (trig[['analysis', 'dataset', 'stream', 'labels']] == peri[['analysis', 'dataset', 'stream', 'labels']]).all().all())
C46, VAR = {}, {'R3_delay1': (1, 'R3_delay1'), 'R4_delay3': (3, 'R4_delay3'), 'R5_labels250': (0, 'R5_labels250'), 'R6_labels1000': (0, 'R6_labels1000'), 'R7_prev02': (0, 'R7 prevalence 2%'), 'R7_prev10': (0, 'R7 prevalence 10%'), 'R8_unsw_ttl': (0, 'R8 UNSW with TTL'), 'R9_cic_iot': (0, 'R9 CIC-IoT-2023 flood')}
base = EXTRA / '46' / 'checkpoints' if EXTRA else None
if base is not None and base.is_dir():
    for v in VAR:
        for f in sorted((base / v).glob('*.pkl')): d, s = f.stem.rsplit('_', 1); C46[v, d, int(s)] = pickle.loads(f.read_bytes())
want46 = {(v, x.dataset, x.stream) for v, (_, a) in VAR.items() for x in trig[trig.analysis == a].itertuples()}
if not C46:
    for n in ('46, triggered: retraining window = purchase window + label delay', '46, periodic: schedule built again from its formula, retraining window = purchase window + label delay', '46: purchase window + label delay is at most 28'): check('3', n, None, 'needs 46/checkpoints')
else:
    a = b = c = set(C46) == want46; last = {}; O = O46.set_index(['analysis', 'dataset', 'stream', 'policy'])
    for (v, d, s), r in C46.items():
        delay, name = VAR[v]; buy = list(map(int, r['trig']['purchases'])); tw, pw = (list(map(int, r['policies'][f'T1:{p}']['retrain_windows'])) for p in ('triggered', 'periodic')); own = [w for w in r['trig']['fires'] if w <= 28 - delay][:2500 // int(r['settings']['per_retrain'])]
        a &= [w + delay for w in buy] == tw and own == buy and len(buy) == O.loc[(name, d, s, 'T1:triggered')].retrains and r['settings']['delay'] == delay
        b &= [w + delay for w in sorted({round((j + 1) * 30 / (len(buy) + 1)) - 1 for j in range(len(buy))})] == pw and len(pw) == O.loc[(name, d, s, 'T1:periodic')].retrains
        c &= all(w <= 28 for w in tw + pw); last[delay] = max([last.get(delay, 0), *(w - delay for w in tw + pw)])
    n = len(C46); check('3', '46, triggered: retraining window = purchase window + label delay', a, f'{n} runs; purchases also follow from the saved alarms'); check('3', '46, periodic: schedule built again from its formula, retraining window = purchase window + label delay', b, f'{n} runs'); check('3', '46: purchase window + label delay is at most 28', c, 'latest purchase window by delay: ' + ', '.join(f'{k}: {v}' for k, v in sorted(last.items())))

# ================================================================ 4. reasons for a zero
head('4. Zero differences in all comparisons of two policies. 1: no labels, 2: identical runs, 3: other training data and equal error, 4: cancellation')
Z, Zd, sound = [], [], True
def zeros(nb, test, pairs, table=None):
    """pairs: {(dataset, stream): (error difference, purchases a, purchases b, same data?)}; same data None means unknown."""
    global sound; why = {k: 1 if not a and not b else 2 if same else None if same is None else 3 for k, (e, a, b, same) in pairs.items()}; z = [why[k] for k in pairs if pairs[k][0] == 0]; sound &= all(why[k] in (3, None) for k in pairs if pairs[k][0] != 0)
    dd = {d: sum((v[0] for (x, _), v in pairs.items() if x == d), Fr(0)) for d in dict.fromkeys(k[0] for k in pairs)}; m = sum(v != 0 for v in dd.values()); by = len(dd) if len(dd) > 1 else 0
    Z.append(dict(notebook=nb, test=test, n=len(dd), nonzero=m, streams=len(pairs), can_differ='unknown' if None in why.values() else sum(v == 3 for v in why.values()), zero_streams=len(z), **{f'reason_{i}': z.count(i) for i in (1, 2, 3)}, reason_unknown=z.count(None), datasets_by_cancellation=0))
    for d, v in dd.items():
        if v == 0: nz = sum(x[0] != 0 for (q, _), x in pairs.items() if q == d); sound &= nz != 1; Z[-1]['datasets_by_cancellation'] += nz > 1; Zd.append(dict(notebook=nb, test=test, dataset=d, streams_that_differ=nz, reasons='4' if nz else ', '.join(sorted({str(w or 'unknown') for (q, _), w in why.items() if q == d}))))
    if table is not None: sound &= m == table
    return dd
m45 = T45.set_index('test').m; two = lambda q, d, s, a, b, mem=False: (Fr(int(q.num[d, s, a]) - int(q.num[d, s, b]), 60_000), q.w[d, s, a], q.w[d, s, b], q.w[d, s, a] == q.w[d, s, b] and (not mem or len(q.w[d, s, a]) < 2))
for name, a, b in (('H1 periodic(T1) - triggered(T1)', 'T1:periodic', 'T1:triggered'), ('S2 fixed - triggered', 'T1:periodic_fixed', 'T1:triggered'), ('S3 random - triggered', 'T1:random_time', 'T1:triggered'), ('S4 replace - accumulate', 'T1:triggered_replace', 'T1:triggered'), ('S5 periodic(T2) - triggered(T2)', 'T2:periodic', 'T2:triggered'), ('Robustness: periodic(T0) - triggered(T0)', 'T0:periodic', 'T0:triggered')):
    zeros(45, name, {(d, s): two(Q45, d, s, a, b, 'replace' in a) for d, s in RUNS}, m45[name])
ba = lambda x: (Fr(x.all_fa_per_10k_benign * 5.7).limit_denominator(1), Fr(x.all_miss_per_1k_attack * 3).limit_denominator(1)); sc = lambda x: 1 - (ba(x)[0] / 57_000 + ba(x)[1] / 3_000) / 2
zeros(45, 'S1 non-inferiority BA(triggered) - BA(full) + 0.01', {(d, s): (sc(Q45.loc[(d, s, 'T1:triggered')]) - sc(Q45.loc[(d, s, 'T1:full_cumulative')]), Q45.w[d, s, 'T1:triggered'], (0,), False) for d, s in RUNS})
m46 = read('46/46_tests.csv').set_index('test').m; inv = {a: v for v, (_, a) in VAR.items()}
for name in dict.fromkeys(trig.analysis):
    g, h_ = trig[trig.analysis == name], peri[peri.analysis == name]; pairs = {}; size = {'R7 prevalence 2%': .02, 'R7 prevalence 10%': .10}.get(name, .05)
    for x, y in zip(g.itertuples(), h_.itertuples()):
        d, s = x.dataset, x.stream; e = Fr(round((y.all_cost - x.all_cost) * 60_000), 60_000); r = C46.get((inv.get(name), d, s)); n = x.retrains
        same = Q45.w[d, s, 'T1:triggered'] == Q45.w[d, s, 'T1:periodic'] if name == 'R7 prevalence 5%' else True if n == 0 else r['policies']['T1:triggered']['retrain_windows'] == r['policies']['T1:periodic']['retrain_windows'] if r else None
        pairs[d, s] = (e, (0,) * n, (0,) * n, same)
    zeros(46, name, pairs, m46.get(name))
m48, m49 = read('48/48B_lead_tests.csv').set_index('test').m, pd.concat([read('49/49_T1_test.csv'), read('49/49_secondary_tests.csv')]).set_index('test').m
for t in CF: zeros(48, f'48B {t}', {(d, s): two(Q48, d, s, f'{t}:periodic', f'{t}:triggered') for d, s in RUNS}, m48[t])
G49 = P49[P49.classifier == 'gradient boosting'].set_index(['dataset', 'stream', 'policy'])
for t in TR: zeros(49, t, {(d, s): two(G49, d, s, f'{t}:periodic', f'{t}:triggered') for d, s in RUNS}, m49[t])
OFF = {n: [tuple(v + k for v in w) for k in range(-30, 31) if w[0] + k >= 0 and w[-1] + k <= 28] for n, w in MATCHED.items() if n}; B = read('70/70B_scores.csv.gz'); ma, mb, mc = read('70/70A_offset_tests.csv').set_index('test').m, read('70/70B_tests.csv').set_index(['pattern', 'test']).m, read('70/70C_sudden_test.csv').m[0]
err = lambda p, d, s, w, mem='everything': Fr(int(E70[p, d, s, mem, w]), 60_000); own = lambda t, d, s: Q45.w[d, s, 'T1:triggered'] if t == 'T1' else Q48.w[d, s, f'{t}:triggered']
for t in TR: zeros(70, f'70A {t}', {(d, s): ((sum((err('sudden', d, s, w) for w in OFF[len(b)]), Fr(0)) / len(OFF[len(b)]) if b else err('sudden', d, s, ())) - err('sudden', d, s, b), b, b, False) for d, s in RUNS for b in [own(t, d, s)]}, ma[t])
S70 = {k: tuple(int(w) for w in g.window[g.purchase]) for k, g in B.groupby(['pattern', 'trigger', 'dataset', 'stream'])}
for p in ('gradual', 'recurring'):
    for t in TR: zeros(70, f'70B {p} {t}', {(d, s): (err(p, d, s, MATCHED[len(b)]) - err(p, d, s, b), b, b, MATCHED[len(b)] == b) for d, s in RUNS for b in [S70.get((p, t, d, s), ())]}, mb[p, t])
zeros(70, '70C newest only - everything', {(d, s): (err('sudden', d, s, FIXED, 'newest') - err('sudden', d, s, FIXED), FIXED, FIXED, False) for d, s in RUNS}, mc)
Z, Zd = pd.DataFrame(Z), pd.DataFrame(Zd); Z.to_csv(OUT / '71_zero_reasons.csv', index=False); Zd.to_csv(OUT / '71_zero_datasets.csv', index=False); print(Z.to_string(index=False))
check('4', 'every zero has a reason, the nonzero counts agree with the tests, and runs with the same data have the same error', sound, f'{len(Z)} comparisons, {int(Z.zero_streams.sum())} zero stream differences, {int(Z.datasets_by_cancellation.sum())} datasets by cancellation')
if Z.reason_unknown.sum(): check('4', '46: reason 2 or 3 for zeros of streams with purchases', None, f'needs 46/checkpoints for {int(Z.reason_unknown.sum())} streams')

# ================================================================ 5. agreement between notebooks
head('5. Agreement between notebooks, only where rows, classifier, preprocessing, policy, detector, reference and pattern are the same')
rf = P49[P49.classifier == 'random forest']; W49 = read('49/49_window_counts.csv'); W49 = W49[W49.classifier == 'RF'].assign(w=lambda x: x.purchase_windows.map(tup)); W47 = read('47/47_windows.csv')
def errors(name, items):
    items = list(items); bad = [k for k, a, b in items if a != b]; check('5', name, len(items) > 0 and not bad, f'{len(items)} runs equal' if not bad else f'{len(bad)} differ: {bad[:3]}')
errors('45 and 49, random forest: frozen, T1, matched, fixed', ((k, int(Q45.num[k[1:]]), int(v)) for k, v in rf[rf.policy.str.startswith('T1:')].set_index(['classifier', 'dataset', 'stream', 'policy']).num.items()))
errors('48 and 49, random forest: six configurations and their matched schedules', ((k, int(Q48.num[k]), int(v)) for k, v in rf[~rf.policy.str.startswith('T1:')].set_index(['dataset', 'stream', 'policy']).num.items()))
errors('45 and 70: every accumulating schedule of 45 that 70 ran again, S3, S5 and T0 runs included', (((d, s, p), int(Q45.num[d, s, p]), int(E70['sudden', d, s, 'everything', Q45.w[d, s, p]])) for d, s, p in Q45.index if p not in ('T1:triggered_replace', 'T1:full_cumulative') and ('sudden', d, s, 'everything', Q45.w[d, s, p]) in E70))
errors('48 and 70: every schedule', (((d, s, p), int(Q48.num[d, s, p]), int(E70['sudden', d, s, 'everything', Q48.w[d, s, p]])) for d, s, p in Q48.index))
key = ['dataset', 'stream', 'w', 'window']; J = W49.merge(W70[(W70.pattern == 'sudden') & (W70.memory == 'everything')], on=key, suffixes=('', '_70')); check('5', '49 and 70: random forest counts of every window', len(J) == len(W49) and all((J[c] == J[f'{c}_70']).all() for c in ('tp', 'fp', 'fn', 'tn')), f'{len(J)} windows')
q = O46[O46.analysis == 'R7 prevalence 5%']; errors('45 and 46: 5% prevalence streams', (((x.dataset, x.stream, x.policy), round(x.all_cost * 60_000), int(Q45.num[x.dataset, x.stream, x.policy])) for x in q.itertuples()))
q = O46[O46.analysis.isin(['R3_delay1', 'R4_delay3', 'R5_labels250', 'R6_labels1000']) & ((O46.policy == 'T1:frozen') | (O46.labels == 0))]; errors('45 and 46: runs without a purchase under other delays and batch sizes', (((x.analysis, x.dataset, x.stream, x.policy), round(x.all_cost * 60_000), int(Q45.num[x.dataset, x.stream, 'T1:frozen'])) for x in q.itertuples()))
J = W47.merge(W70[(W70.pattern == 'sudden') & (W70.memory == 'everything') & (W70.windows == '[]')], on=['dataset', 'stream', 'window']); check('5', '47 and 70: recall of the frozen model in every window', len(J) == 1200 and np.allclose(J.frozen_recall, J.tp / (J.tp + J.fn), atol=1e-12), f'{len(J)} windows')
J = B[(B.trigger == 'T1') & (B.window < 10)].merge(W47, on=['dataset', 'stream', 'window']); check('5', '47 and 70B: T1 scores in the quiet windows, and thresholds', len(J) == 800 and (J.score - J.score_used_by_t1).abs().max() <= 1e-9 and (J.threshold - J.tau).abs().max() <= 1e-9, f'largest difference {(J.score - J.score_used_by_t1).abs().max():.1e}')
W48 = read('48/48A_window_scores.csv'); J = B[(B.trigger != 'T1') & (B.window < 10)].merge(W48.rename(columns=dict(config='trigger')), on=['dataset', 'stream', 'trigger', 'window']); dif = (J.score - J.operational_real).abs().groupby(J.trigger).max()
check('5', '48A and 70B: scores of the six configurations in the quiet windows, and thresholds', len(J) == len(B[(B.trigger != 'T1') & (B.window < 10)]) and dif.max() <= 1e-9 and (J.threshold - J.tau).abs().max() <= 1e-9, 'largest difference ' + ', '.join(f'{k} {v:.0e}' for k, v in dif.items()))
print('Not compared, because the conditions differ on purpose: gradient boosting in 49; the references R0 and R1 with T1 in 48; drift windows of the gradual and recurring patterns in 70B; newest-only memory in 70C; other delays, batch sizes, prevalences and datasets in 46 after a purchase.')

# ================================================================ 6. provenance
head('6. Commits, plans and hashes')
git = lambda *c: subprocess.run(['git', '-C', str(ROOT), *c], capture_output=True, text=True)
ROLES = {45: ('preregistration/PREREG_45.md', 'd4d05f2', 'd4d05f2', 'bd38e6d', '80e0fd2', 'cbb3306'), 48: ('design/PLAN_48.md', '4a35298', '0f79d1e', '0f79d1e', 'f05ea99', '9e4f4c9'), 49: ('design/PLAN_49.md', 'a0c9ce8', '358a0f5', '358a0f5', '97e8b75', 'b098b4a'), 70: ('design/PLAN_70.md', 'ed1e1a7', 'f852add', 'f852add', 'd9adae7', '7f3c363')}
if git('cat-file', '-e', 'bd38e6d').returncode: check('6', 'commit roles and plan hashes', None, 'needs the full git history')
else:
    show = lambda c, f: subprocess.run(['git', '-C', str(ROOT), 'show', f'{c}:{f}'], capture_output=True).stdout; text, table = [], []
    for n, (plan, appr, rec, code, rel, res) in ROLES.items():
        full = {k: git('rev-parse', c).stdout.strip() for k, c in zip(('approved_text', 'approval_recorded', 'code', 'released', 'results'), (appr, rec, code, rel, res))}; when = {f'{k}_time': git('show', '-s', '--format=%cI', c).stdout.strip() for k, c in full.items()}
        meta = json.loads((RES / f'{n}/{n}_meta.json').read_text()) if (RES / f'{n}/{n}_meta.json').exists() else json.loads((EXTRA / f'{n}/{n}_meta.json').read_text()) if EXTRA and (EXTRA / f'{n}/{n}_meta.json').exists() else None
        table.append(dict(notebook=n, plan=plan, **full, **when, sha256_approved_text=sha(show(appr, plan)), sha256_at_approval_commit=sha(show(rec, plan)), sha256_at_code_commit=sha(show(code, plan)), sha256_saved_by_the_run=(meta or {}).get('plan_sha256', 'not saved')))
        nb = next(x for x in git('ls-tree', '--name-only', rel, 'notebooks/').stdout.split() if re.search(rf'/{n}_(?!main_report).*ipynb', x)); src = ''.join(''.join(c['source']) for c in json.loads(show(rel, nb))['cells']); pinned = re.search(r'CODE_COMMIT = "([0-9a-f]{40})"', src).group(1)
        d = git('diff', '--stat', appr, rec, '--', plan).stdout.strip().splitlines(); text.append(f'===== {plan}: approved text {appr} against the text at the approval commit {rec}\n' + (git('diff', '-U0', appr, rec, '--', plan).stdout or 'no difference\n'))
        if meta is None: check('6', f'{n}: code commit and plan hash saved by the run', None, f'needs {n}_meta.json')
        else: check('6', f'{n}: the released notebook pins the code that the run recorded' + (', and the saved plan hash is the plan at that commit' if 'plan_sha256' in meta else ''), pinned == full['code'] == meta['code_commit'] and meta.get('plan_sha256', sha(show(code, plan))) == sha(show(code, plan)), f'plan: {d[-1].strip() if d else "approved text and text at approval are equal"}')
        check('6', f'{n}: the plan is unchanged since the approval was recorded', sha((ROOT / plan).read_bytes()) == sha(show(rec, plan)))
    frozen = git('diff', '--stat', 'bd38e6d', 'HEAD', '--', 'src/paper2/runner.py', 'src/paper2/triggers.py', 'src/paper2/stats.py', 'src/paper2/main45.py').stdout + git('diff', '--stat', 'HEAD', '--', 'src/paper2/runner.py', 'src/paper2/triggers.py', 'src/paper2/stats.py', 'src/paper2/main45.py').stdout
    check('6', 'runner.py, triggers.py, stats.py and main45.py are unchanged since notebook 45 ran', not frozen); pd.DataFrame(table).to_csv(OUT / '71_provenance.csv', index=False); (OUT / '71_plan_differences.txt').write_text('\n'.join(text))

# ================================================================ 7. repository copies against the originals on Drive
head('7. Result files in the repository against their originals on Drive')
rows = []
for n in ('45', '46', '47', '48', '49', '70'):
    for f in sorted(x for x in (RES / n).rglob('*') if x.is_file() and x.suffix in ('.csv', '.gz', '.json')):
        g = EXTRA / f.relative_to(RES) if EXTRA else None
        if g is None or not g.exists(): rows.append(dict(file=str(f.relative_to(RES)), result='no original found', detail='')); continue
        if sha(f.read_bytes()) == sha(g.read_bytes()): rows.append(dict(file=str(f.relative_to(RES)), result='identical file', detail='')); continue
        if f.suffix == '.json': rows.append(dict(file=str(f.relative_to(RES)), result='identical content' if json.loads(f.read_text()) == json.loads(g.read_text()) else 'DIFFERENT', detail='')); continue
        a, b = pd.read_csv(f, dtype=str, keep_default_na=False), pd.read_csv(g, dtype=str, keep_default_na=False); left = [c for c in b if c not in a]; same = len(a) == len(b) and all(c in b for c in a) and a.equals(b[list(a.columns)])
        rows.append(dict(file=str(f.relative_to(RES)), result='DIFFERENT' if not same else 'identical content' if not left else 'identical, columns left out', detail=', '.join(left)))
K = pd.DataFrame(rows); K.to_csv(OUT / '71_copies.csv', index=False); v = K.result.value_counts().to_dict(); made_here = {'46_reproduction_check.json', '48_exploratory_five_purchases.csv', '48_exploratory_leave_out.csv', '48_exploratory_schedules.csv', '48_exploratory_thresholds.csv', '47_exploratory_inactive_vs_fixed.csv', '45r_diag_median_delay_supplement.csv'}
gone = [x for x in K.file[K.result == 'no original found'] if Path(x).name not in made_here]; q = K[~K.result.isin(['identical file', 'no original found'])]; print(q.to_string(index=False) if len(q) else 'every original that was found is the identical file')
check('7', 'no copy in the repository differs from its original', 'DIFFERENT' not in v and len(K) > len(gone) if EXTRA else None, ', '.join(f'{k}: {n}' for k, n in v.items()) if EXTRA else 'needs the result folders of Drive')
if EXTRA and gone: check('7', 'originals of all copies', None, f'{len(gone)} files not found: ' + ', '.join(gone[:4]) + (' ...' if len(gone) > 4 else ''))

LINES = pd.DataFrame(LINES); LINES.to_csv(OUT / '71_checks.csv', index=False); n = LINES.result.value_counts()
print(f"\n{n.get('pass', 0)} passed, {n.get('FAIL', 0)} failed, {n.get('UNAVAILABLE', 0)} unavailable (not counted as passed). Tables in {OUT}"); sys.exit(n.get('FAIL', 0) > 0)
