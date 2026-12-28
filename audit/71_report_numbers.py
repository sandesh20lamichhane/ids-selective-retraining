"""Numbers printed in the main tables of RESULTS_45 to RESULTS_70 against the saved result files, at the precision that is printed (imports nothing from src/).
Usage, from the repository root: python audit/71_report_numbers.py"""
import re, sys
import pandas as pd
from decimal import Decimal as D

DS = ['unsw_nb15_full', 'ton_iot_full', 'cicids2017', 'cse_cic_ids2018', 'ctu_13', '5g_nidd', 'kitsune', 'n_baiot']
NAME = dict(zip(['UNSW-NB15', 'TON_IoT', 'CICIDS2017', 'CSE-CIC-IDS2018', 'CTU-13', '5G-NIDD', 'Kitsune', 'N-BaIoT'], DS)); LABEL = {v: k for k, v in NAME.items()}
CONF = {'KS_R0': 'KS, R0', 'KS_R1': 'KS, R1', 'MMD_R0': 'MMD, R0', 'MMD_R1': 'MMD, R1', 'C2ST_R0': 'C2ST, R0', 'C2ST_R1': 'C2ST, R1'}
read = lambda f: pd.read_csv('results/' + f); good, bad = 0, []; TEXT = {}
def text(nb):
    if nb not in TEXT: TEXT[nb] = open(f'results/{nb}/RESULTS_{nb}.md', encoding='utf-8').read().replace('−', '-').replace('**', '')
    return TEXT[nb]
def same(printed, value):
    s = printed.replace(',', ''); d = len(s.split('.')[1]) if '.' in s else 0; return abs(abs(float(s)) - abs(value)) <= 0.5 * 10 ** -d + 1e-9 and (float(s) == 0 or value == 0 or (float(s) > 0) == (value > 0) or not s[0] in '+-')
def note(where, printed, value):
    global good
    ok = printed is not None and same(printed, value); good += ok
    if not ok: bad.append(f'{where}: printed {printed}, saved {value:.7g}')
def table(nb, head, label, values, skip=0):
    """The first table row after the text `head` that starts with `label`: its numbers, in order, against `values` (None = not compared)."""
    t = text(nb); i = t.index(head); m = re.search(r'^\s*\| ' + re.escape(label) + r' \|(.*)\|\s*$', t[i:], re.M); where = f'{nb}, {head[:30]}..., {label}'
    if not m: bad.append(where + ': row not found'); return
    n = re.findall(r'[-+]?\d[\d,]*(?:\.\d+)?', ' | '.join(m.group(1).split('|')[skip:]))
    if len(n) < len(values): bad.append(f'{where}: {len(n)} numbers, {len(values)} expected'); return
    for p, v in zip(n, values):
        if v is not None: note(where, p, float(v))
def prose(nb, pattern, *values):
    m = re.search(pattern, re.sub(r'\s+', ' ', text(nb)))
    if not m: bad.append(f'{nb}: text not found: {pattern}'); return
    for p, v in zip(m.groups(), values): note(f'{nb}, "{pattern[:50]}"', p, float(v))
N = r'([-+]?\d[\d,]*(?:\.\d+)?)'

# 45
T = read('45/45_tests.csv').set_index('test'); h = T.loc['H1 periodic(T1) - triggered(T1)']
prose('45', f'one-sided p = {N} and two-sided p = {N}, both matching. HL {N}, CI \\[{N}, {N}\\], median d_i {N}\\.', h.p, h.p_two_sided, h.hl, h.ci_low, h.ci_high, h['median'])
prose('45', f'Median relative reduction {N}%', 100 * h.practical_median_relative_reduction)
for k, lab in (('S1', 'S1 non-inferiority vs full-label (BA, margin -0.01)'), ('S2', 'S2 fixed schedule - triggered'), ('S4', 'S4 replace - accumulate (two-sided)'), ('S5', 'S5 T2 periodic - T2 triggered')):
    r = T[T.index.str.startswith(k)].iloc[0].copy(); table('45', '## Secondary', lab, [r.p, r.p_holm, r['median']])
r = T[T.index.str.startswith('S3')].iloc[0]; table('45', '## Secondary', 'S3 random-time - triggered', [r.p, r.p_holm])
r = T[T.index.str.startswith('Robustness')].iloc[0]; table('45', '## Secondary', 'T0 robustness (not in Holm)', [r.p]); prose('45', f'T0 robustness \\(not in Holm\\) \\| {N} \\| . \\| {N}', r.p, r['median'])
H = read('45/report/45r_h1_by_dataset.csv').set_index('dataset'); E = read('45/report/45r_diag_dataset_events.csv'); E = E[E.trigger == 'T1'].set_index('dataset'); P = read('45/45_per_stream_policy.csv'); L = P[P.policy == 'T1:triggered'].groupby('dataset').labels.mean()
for d in DS:
    m = re.search(r'^\| ' + LABEL[d] + r' \| [^|]+ \|([^|]*)\|([^|]*)\|([^|]*)\|([^|]*)\|', text('45')[text('45').index('H1 by dataset'):], re.M); x = [re.findall(N, c)[-1] for c in m.groups()]
    for p, v in zip(x, (H.d_i[d], 100 * H.r_i[d], L[d], E.detected[d])): note(f'45, H1 by dataset, {d}', p, float(v))
R = read('45/45_diag_relevance.csv'); a = R[R.trigger == 'T1']
prose('45', f'\\(median {N}, range {N}-{N}; descriptive two-sided', a.spearman_mean.median(), a.spearman_mean.min(), a.spearman_mean.max()); prose('45', f'recall < 0.8\\): median {N}, range {N}-{N}', a.auroc_pooled.median(), a.auroc_pooled.min(), a.auroc_pooled.max())

# 46
T = read('46/46_tests.csv').set_index('test')
for t, lab in {'R1 cost ratio 1:1': 'R1 cost ratio 1:1', 'R2 cost ratio 100:1': 'R2 cost ratio 100:1', 'R3_delay1': 'R3 label delay 1 window', 'R4_delay3': 'R4 label delay 3 windows', 'R5_labels250': 'R5 250 labels per retrain', 'R6_labels1000': 'R6 1,000 labels per retrain', 'R7 prevalence 2%': 'R7 prevalence 2% (37 streams)',
               'R7 prevalence 5%': 'R7 prevalence 5% (same 37, from nb45)', 'R7 prevalence 10%': 'R7 prevalence 10% (37 streams)', 'R8 UNSW with TTL (8 datasets)': 'R8 UNSW-NB15 with TTL, in the 8 datasets'}.items():
    r = T.loc[t]; table('46', '## Results', lab, [r.positive, r.negative, r.zeros, r.p, r.p_two_sided, 100 * r.practical_median_relative_reduction])

# 47
P = read('47/47_persistence_threshold.csv')
for k, lab in ((2, '2 windows (T1)'), (1, '1 window')):
    r = P[(P.multiplier == 1) & (P.persistence == k)].iloc[0]; table('47', '## 3. Persistence', lab, [r.real, r.control, r.missed, r.alarm_in_degraded, r.quiet_fires_per_100])
I = read('47/47_inactive_streams.csv'); prose('47', f'was a median {N} of the threshold \\(range {N}-{N}\\)', I.max_ratio.median(), I.max_ratio.min(), I.max_ratio.max())
V = read('47/47_prevalence.csv'); m = V[V.always_inactive].groupby('level').max_ratio.median(); prose('47', f'Highest drift score / threshold, median: {N}, {N} and {N} at', m[.02], m[.05], m[.1])
E = read('47/47_events.csv'); e = E[E.inactive]; prose('47', f'Median gap to the threshold {N}; median largest possible rise {N}; median change that occurred {N}\\.', e.median_gap.median(), e.median_ceiling.median(), e.median_change.median())
G = read('47/47_dilution.csv'); G = G[G.inactive]
for s, lab in (('mean', 'Mean (T1)'), ('topk', 'Top-k'), ('max', 'Maximum')):
    g = G[G.summary == s]; a, b, c = int((g.real & g.control).sum()), int((g.real & ~g.control).sum()), int((~g.real & g.control).sum()); table('47', '## 6. Feature dilution', lab, [a, b, c, b - c])
X = read('47/47_exploratory_inactive_vs_fixed.csv'); prose('47', f'median relative reduction {N}% \\(range {N}% to {N}%', *(100 * v for v in (X.relative_reduction.median(), X.relative_reduction.min(), X.relative_reduction.max())))

# 48
S = read('48/48A_summary.csv').set_index('config'); A = read('48/48A_alarm_rates.csv'); F = read('48/48A_threshold_free.csv').set_index('config'); T = read('48/48A_lead_tests.csv').set_index('test'); B = read('48/48B_lead_tests.csv').set_index('test'); Q = read('48/48B_policies.csv')
rate = lambda c, p: A[(A.config == c) & A.part.str.contains(p)].alarms_per_100.iloc[0]
for c, lab in CONF.items():
    s = S.loc[c]; t = T.loc[c]; table('48', '## 1. 48A', lab, [s.both, s['real only'], s['control only'], s.neither, rate(c, 'quiet'), rate(c, 'control'), t['median'], t['mean'], t.p_holm, F['median'][c]])
    b = B.loc[c]; v = b[DS].astype(float); table('48', '## 2. 48B', lab, [b['median'], 100 * b.median_relative_reduction, (v > 1e-12).sum(), (v.abs() <= 1e-12).sum(), (v < -1e-12).sum(), b.p_holm, Q[Q.policy == f'{c}:triggered'].labels.mean(), b.streams_without_purchase])

# 49
T = read('49/49_T1_test.csv').iloc[0]; h45 = read('45/45_h1_dataset_differences.csv').set_index('dataset').d_i; diff = []
for d in DS:
    diff.append(T[d] - h45[d]); table('49', '## 1. T1, primary', LABEL[d], [T[d], h45[d], diff[-1]])
table('49', '## 1. T1, primary', 'Median', [T['median'], h45.median(), pd.Series(diff).median()]); table('49', '## 1. T1, primary', 'Median, relative', [100 * T.median_relative_reduction, 100 * h.practical_median_relative_reduction])
prose('49', f'One-sided p = {N}, two-sided p = {N} .*?Hodges-Lehmann estimate {N}, interval {N} to {N}\\.', T.p, T.p_two_sided, T.hl, T.ci_low, T.ci_high)
S = read('49/49_secondary_tests.csv').set_index('test')
for c, lab in CONF.items():
    s, b = S.loc[c], B.loc[c]; v = s[DS].astype(float); table('49', '## 2. Six', lab, [s['median'], 100 * s.median_relative_reduction, (v > 1e-12).sum(), (v.abs() <= 1e-12).sum(), (v < -1e-12).sum(), s.p_holm, b['median'], 100 * b.median_relative_reduction, b.p_holm])
A = read('49/49_against.csv'); A = A[A.classifier == 'gradient boosting']
for p, q, a, b in (('T1:periodic_fixed', 'T1:frozen', 'Fixed schedule', 'frozen'), ('T1:triggered', 'T1:frozen', 'T1', 'frozen'), ('T1:triggered', 'T1:periodic_fixed', 'T1', 'fixed schedule'), ('C2ST_R1:triggered', 'T1:frozen', 'C2ST, R1', 'frozen'), ('C2ST_R1:triggered', 'T1:periodic_fixed', 'C2ST, R1', 'fixed schedule')):
    r = A[(A.policy == p) & (A.against == q)]
    if len(r) != 1: bad.append(f'49, against: {p} {q}: {len(r)} saved rows'); continue
    r = r.iloc[0]; table('49', '## 5. Against', f'{a} | {b}', [100 * abs(r.median_relative_reduction), r.datasets_lower, r.datasets_equal, r.datasets_higher, r.labels, r.labels_against])

# 70
O = read('70/70A_offset_tests.csv').set_index('test'); t1, c = O.loc['T1'], O.loc['C2ST_R1']
for d in DS: table('70', '## 2. 70A', LABEL[d], [t1[d], h45[d], c[d], B.loc['C2ST_R1', d]])
table('70', '## 2. 70A', 'Median', [t1['median'], h45.median(), c['median'], B.loc['C2ST_R1', 'median']]); table('70', '## 2. 70A', 'Median, relative', [100 * t1.median_relative_reduction, 100 * h.practical_median_relative_reduction, 100 * c.median_relative_reduction, 100 * B.loc['C2ST_R1', 'median_relative_reduction']])
prose('70', f'one-sided p = {N}, two-sided {N}, 7 nonzero .*? Hodges-Lehmann {N}, interval {N} to {N}\\.', t1.p, t1.p_two_sided, t1.hl, t1.ci_low, t1.ci_high)
for k, lab in CONF.items():
    s = O.loc[k]; v = s[DS].astype(float); table('70', '| Configuration |', lab, [100 * s.median_relative_reduction, (v > 1e-12).sum(), (v.abs() <= 1e-12).sum(), (v < -1e-12).sum(), s.p, s.p_holm])
C = read('70/70A_budget_curve.csv').set_index(['kind', 'labels'])['median']; kinds = {k for k, _ in C.index}; kind = lambda s: next(k for k in sorted(kinds) if s in k)
prose('70', f'over the eight datasets; frozen {N}\\)', C[(kind('frozen'), 0)])
for n in (500, 1000, 1500, 2000, 2500):
    col = [C[(kind('all offsets'), n)], C.get((kind('random'), n)), C[(kind('matched'), n)], C[(kind('best schedule'), n)], C[(kind('worst schedule'), n)]]; table('70', '| Labels |', f'{n:,}', col if n > 500 else [col[0], *col[2:]])
W = read('70/70A_single_purchase.csv').set_index('window')['median']; m = re.search(r'^\| Window \|(.*)\|$\n.*\n\| Reduction \|(.*)\|$', text('70'), re.M); w, v = [x.split('|') for x in m.groups()]
for a, b in zip(w[1:], v[1:]): note(f'70, one purchase in window {a.strip()}', re.search(N, b).group(1), 100 * W[int(a)])
note('70, one purchase, windows 0 to 8, lowest', re.findall(N, v[0])[0], 100 * W[0:8].min()); note('70, one purchase, windows 0 to 8, highest', re.findall(N, v[0])[1], 100 * W[0:8].max())
X = read('70/70B_tests.csv').set_index('test'); K = read('70/70B_detection.csv'); K = K[K.event != 'all']
for p in ('gradual', 'recurring'):
    s = X[(X.pattern == p) & (X.index == 'T1')].iloc[0]; v = s[DS].astype(float); table('70', '| Pattern |', p.capitalize(), [100 * s.median_relative_reduction, (v > 1e-12).sum(), (v.abs() <= 1e-12).sum(), (v < -1e-12).sum(), s.p, s.p_holm])
    for c, lab in (('T1', 'T1'), ('C2ST_R1', 'C2ST R1')):
        k = K[(K.pattern == p) & (K.trigger == c)][['events', 'both', 'real only', 'control only', 'neither']].sum(); table('70', '| Trigger, pattern |', f'{lab}, {p}', list(k))
Z = read('70/70C_returns.csv'); per = [p for p in Z.period.unique()]; med = Z.groupby('period')[['recall everything', 'recall newest', 'recall frozen', 'error everything', 'error newest']].median(); U = read('70/70C_returns_counts.csv').set_index('period')
if len(per) != 5: bad.append(f'70C: {per}')
for lab in re.findall(r'^\| ((?:A|B) returns, [^|]+|Whole stream) \|', text('70'), re.M):
    k = [p for p in per if (p[0] == lab[0] and p[0] != 'w' and ('before' in p) == ('before' in lab) and 'whole' not in p.lower()) or ('whole' in p.lower() and lab[0] == 'W')]
    if len(k) != 1: bad.append(f'70C, {lab}: {k} in {per}'); continue
    table('70', '| Period |', lab, [*med.loc[k[0]], U.datasets_recall_higher[k[0]]])
s = read('70/70C_sudden_test.csv').iloc[0]; prose('70', f'newest labels only minus all labels: median {N} \\({N}%\\), two-sided p = {N}, 8 nonzero datasets, interval {N} to {N}\\.', s['median'], 100 * s.median_relative_reduction, s.p_two_sided, s.ci_low, s.ci_high)
print(f'{good} printed numbers agree with the saved files, {len(bad)} do not'); print(*bad, sep='\n', end='\n' if bad else ''); sys.exit(bool(bad))
