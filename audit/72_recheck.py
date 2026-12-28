"""Independent recomputation of notebook 72. Does not import src/paper2.

Part 1 needs only this repository: every total, difference and p-value again from the counts per window.
Part 2 needs the private files (predictions, marks and stream tables): the counts per window again from the single predictions.

Usage: python audit/72_recheck.py [<folder with the checkpoints of notebook 72> <folder with the stream tables of notebook 42>]
"""
import ast, itertools, json, pickle, sys
from fractions import Fraction as Fr
from pathlib import Path
from statistics import median
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; R = ROOT / 'results'; rd = lambda n: pd.read_csv(R / '72' / n)
CIC, ORDER = ['cicids2017', 'cse_cic_ids2018'], ['unsw_nb15_full', 'ton_iot_full', 'cicids2017', 'cse_cic_ids2018', 'ctu_13', '5g_nidd', 'kitsune', 'n_baiot']
O, S_, N = 'original labels', 'new scoring only', 'new labels'; POL = ['frozen', 'triggered', 'periodic', 'periodic_fixed']; C = ['tp', 'fp', 'fn', 'tn']
bad = []
def check(name, ok):
    print(('pass  ' if ok else 'FAIL  ') + name, flush=True); bad.extend([] if ok else [name])

W, P, D, E, B, A, H = (rd(f'72_{n}.csv') for n in ('windows', 'parts', 'pairs', 'datasets', 'purchases', 'alarms', 'h1_descriptive'))
meta, S45 = json.loads((R / '72' / '72_meta.json').read_text()), pd.read_csv(R / '45' / '45_per_stream_policy.csv')
seg = pd.read_csv(R / '71' / 'attempted' / '71_attempted_segment.csv'); buy = pd.read_csv(R / '71' / 'attempted' / '71_attempted_purchased.csv')

print('Part 1: from the counts per window')
check('10 streams x 3 versions x 4 policies x 30 windows, each once', len(W) == 3600 and not W.duplicated(['dataset', 'stream', 'version', 'policy', 'window']).any())
check('2,000 rows per window, attack rows = TP + FN, error total = 10 FN + FP', (W[C].sum(axis=1) == 2000).all() and (W.attack_rows == W.tp + W.fn).all() and (W.error_total == 10 * W.fn + W.fp).all())
check('attack rows: 100 with the original labels, 100 minus the marked rows with the new ones', (W.attack_rows == 100 - np.where(W.version == O, 0, W.marked_rows)).all())
m = W[(W.version == N) & (W.policy == 'frozen')].assign(part=lambda x: 'windows ' + (x.window // 10 * 10).astype(str) + '-' + (x.window // 10 * 10 + 9).astype(str)).groupby(['dataset', 'stream', 'part']).marked_rows.sum()
s = seg[seg.part != 'warm-up'].groupby(['dataset', 'stream', 'part']).attempted.sum(); check('marked rows per part as counted after notebook 71', m.sort_index().equals(s.sort_index()) or (m.sort_index() == s.sort_index()).all())
k = ['dataset', 'stream', 'policy', 'window']; o, x, n = (W[W.version == v].set_index(k).sort_index() for v in (O, S_, N))
check('scoring only: FP + A, FN - (M - A), total + 11 A - 10 M in all 1,200 windows', len(o) == 1200 and (x.fp - o.fp == o.marked_alerted).all() and (o.fn - x.fn == o.marked_rows - o.marked_alerted).all() and (x.error_total - o.error_total == 11 * o.marked_alerted - 10 * o.marked_rows).all())
t45 = S45.assign(policy=S45.policy.str[3:])[S45.policy.isin([f'T1:{p}' for p in POL]) & S45.dataset.isin(CIC)].set_index(['dataset', 'stream', 'policy'])
g = o.groupby(level=[0, 1, 2]).error_total.sum(); check('original labels: 40 error totals equal to notebook 45', len(g) == 40 and all(g[i] == t45.all_num[i] for i in g.index))
b0 = B[B.version == O].set_index(['dataset', 'stream', 'policy']); check('original labels: 40 purchase plans equal to notebook 45', len(b0) == 40 and all(b0.windows[i] == t45.retrain_windows[i] for i in b0.index))
q = buy[buy.policy.str.startswith('T1:')].assign(policy=lambda z: z.policy.str[3:]).set_index(['dataset', 'stream', 'policy'])
check('purchased attack labels and marked rows as counted after notebook 71', all(b0.attack_labels_original[i] == q.attack_labels[i] and b0.marked[i] == q.attempted[i] and b0.labels[i] == q.labels[i] for i in b0.index))
z = B.pivot(index=['dataset', 'stream', 'version'], columns='policy', values='labels'); check('T1 and the matched schedule bought equally many labels in every stream and version', (z.triggered == z.periodic).all())
w = A.pivot(index=['dataset', 'stream'], columns='version', values='purchases'); check('no purchase window moved', (w[O] == w[N]).all() and meta['streams_with_moved_purchases'] == [])

T = W.groupby(['dataset', 'stream', 'version', 'policy'])[C + ['error_total', 'attack_rows']].sum()
def part_ok():
    for r in P.itertuples():
        sel = range(30) if r.part == 'all' else range(int(r.part.split()[1].split('-')[0]), int(r.part.split('-')[1]) + 1)
        y = W[(W.dataset == r.dataset) & (W.stream == r.stream) & (W.version == r.version) & (W.policy == r.policy) & W.window.isin(sel)]
        if [y[c].sum() for c in C] != [r.tp, r.fp, r.fn, r.tn] or abs(y.tp.sum() / y.attack_rows.sum() - r.recall) > 1e-12 or y.error_total.sum() != r.error_total: return False
    return len(P) == 480
check('480 rows of the table by part: counts, recall and error', part_ok())
pair = {(d, s, v): (int(T.error_total[d, s, v, 'periodic']), int(T.error_total[d, s, v, 'triggered'])) for d in CIC for s in range(5) for v in (O, S_, N)}
check('30 differences per stream', all((r.periodic_total, r.triggered_total) == pair[r.dataset, r.stream, r.version] and r.difference_total == r.periodic_total - r.triggered_total and abs(r.difference - r.difference_total / 60000) < 1e-12 for r in D.itertuples()) and len(D) == 30)
tot = {(d, v): [sum(pair[d, s, v][j] for s in range(5)) for j in (0, 1)] for d in CIC for v in (O, S_, N)}
check('6 differences per dataset', len(E) == 6 and all([r.periodic_total, r.triggered_total] == tot[r.dataset, r.version] and abs(r.difference - (r.periodic_total - r.triggered_total) / 300000) < 1e-12 for r in E.itertuples()))

def h1(version):
    d, rel = {}, {}
    for ds in ORDER:
        if ds in CIC: p, t = tot[ds, version]
        else:
            y = S45[S45.dataset == ds]; p, t = (int(y[y.policy == f'T1:{c}'].all_num.sum()) for c in ('periodic', 'triggered'))
        d[ds], rel[ds] = Fr(p - t, 300000), Fr(p - t, p)
    v = list(d.values()); nz = [a for a in v if a]; mag = [abs(a) for a in nz]; rank = [Fr(2 * sum(b < a for b in mag) + mag.count(a) + 1, 2) for a in mag]; obs = sum(r for r, a in zip(rank, nz) if a > 0)
    sums = [sum(r for r, e in zip(rank, signs) if e) for signs in itertools.product((0, 1), repeat=len(nz))]; up, low = Fr(sum(a >= obs for a in sums), len(sums)), Fr(sum(a <= obs for a in sums), len(sums))
    walsh = sorted((a + b) / 2 for a, b in itertools.combinations_with_replacement(v, 2))           # eight values: the interval ends at the 4th smallest and 4th largest of 36
    return d, dict(median=median(v), p_one_sided_benefit=up, p_two_sided=min(Fr(1), 2 * min(up, low)), hodges_lehmann=median(walsh), ci_low=walsh[3], ci_high=walsh[-4], median_relative_reduction_percent=100 * median(rel.values()))
for v in (O, N):
    d, e = h1(v); r = H[H.version == v].iloc[0]; check(f'H1 with {v}: median, both p-values, Hodges-Lehmann, interval, relative reduction', all(abs(float(e[c]) - r[c]) < 1e-9 for c in e) and [r.trigger_better, r.equal, r.trigger_worse] == [sum(a > 0 for a in d.values()), sum(a == 0 for a in d.values()), sum(a < 0 for a in d.values())])
check('all checks and the reproduction in the run itself', all(meta['checks'].values()) and meta['reproduction'] == {'exactly equal': 70} and rd('72_must_stay.csv').ok.all())

if len(sys.argv) == 3:
    print('\nPart 2: from the single predictions (private files)'); CK, ST = map(Path, sys.argv[1:]); total = wrong = purch = 0; same_rows = True
    for ds in CIC:
        S = pd.read_parquet(ST / f'{ds}.parquet'); mark = pickle.loads((CK / f'marks_{ds}.pkl').read_bytes())['record']['mark']
        for s in range(5):
            a, b = (pickle.loads((CK / f'{p}_{ds}_{s}.pkl').read_bytes())['record'] for p in ('original', 'new')); X = S[S.stream == s]; win = [X[X.window == t] for t in range(30)]
            att = [y.family.ne('benign').to_numpy() for y in win]; mk = [mark[y.row.to_numpy()] for y in win]
            for v, run, lab in ((O, a, lambda t: att[t]), (S_, a, lambda t: att[t] & ~mk[t]), (N, b, lambda t: att[t] & ~mk[t])):
                for p in POL:
                    tab = W[(W.dataset == ds) & (W.stream == s) & (W.version == v) & (W.policy == p)].sort_values('window')[C + ['marked_rows', 'marked_alerted']].to_numpy()
                    for t in range(30):
                        q_, y = run['run']['runs'][p]['pred'][t], lab(t); total += 1
                        wrong += [(q_ & y).sum(), (q_ & ~y).sum(), (~q_ & y).sum(), (~q_ & ~y).sum(), mk[t].sum(), (q_ & mk[t]).sum()] != tab[t].tolist()
            for v, run in ((O, a), (N, b)):
                for p in POL:
                    rng = np.random.default_rng(4500 + 10 * ORDER.index(ds) + s); r = B[(B.dataset == ds) & (B.stream == s) & (B.version == v) & (B.policy == p)].iloc[0]; na = nm = 0
                    for t in ast.literal_eval(r.windows):
                        i = rng.choice(2000, 500, replace=False); na += int(att[t][i].sum()); nm += int(mk[t][i].sum())
                    purch += (na, nm, na - nm) != (r.attack_labels_original, r.marked, r.attack_labels_new)
            same_rows &= all(a['run']['runs'][p]['trained_on'] == b['run']['runs'][p]['trained_on'] for p in POL)
    check(f'{total} windows: counts from the predictions, marks and stream tables', total == 3600 and wrong == 0); check('80 purchases drawn again', purch == 0)
    check('both label versions trained on the same rows in every model', same_rows)
print('\nALL PASSED' if not bad else f'\nFAILED: {bad}'); sys.exit(bool(bad))
