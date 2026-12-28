"""How far can the "Attempted" flows of CICIDS2017 and CSE-CIC-IDS2018 move the saved tests? No training, saved results only.

For every test over the eight datasets, in its planned direction:
  saved      the saved p, recomputed here and compared;
  any value  lowest and highest exact p when the difference of CICIDS2017 may take ANY value (and of both CIC datasets);
  without    exact p without CICIDS2017, and without both CIC datasets;
  3 streams  p when CICIDS2017 is the mean of its streams 0, 1 and 4 (tests with saved errors per stream).
The bounds need no assumption about what a new label would do. They say nothing about the size of an effect.
Holm uses the lowest p of every test of a family at the same time, which is the most favourable case.

Usage: python audit/71_attempted_bounds.py [output folder]
"""
import sys
from itertools import product
from pathlib import Path
from statistics import median
import numpy as np, pandas as pd

RES = Path(__file__).resolve().parents[1] / 'results'
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else RES / '71' / 'attempted'
DS = ['unsw_nb15_full', 'ton_iot_full', 'cicids2017', 'cse_cic_ids2018', 'ctu_13', '5g_nidd', 'kitsune', 'n_baiot']
CIC, CSE, KEPT = 'cicids2017', 'cse_cic_ids2018', (0, 1, 4)
read = lambda f: pd.read_csv(RES / f)


def exact_p(d, side):
    """Planned p and two-sided p. side 'greater': small when the positive differences dominate (upper tail)."""
    d = [x for x in (round(float(x), 12) for x in d) if x]
    if not d:
        return 1.0, 1.0
    a = [abs(x) for x in d]
    r = [2 * sum(y < x for y in a) + sum(y == x for y in a) + 1 for x in a]           # twice the average rank
    w, s = sum(k for k, x in zip(r, d) if x > 0), np.array([0])
    for k in r:
        s = np.concatenate([s, s + k])
    up, down = float((s >= w).mean()), float((s <= w).mean())
    two = min(1.0, 2 * min(up, down))
    return (up if side == 'greater' else two), two


def holm(p):
    out, run = [0.0] * len(p), 0.0
    for k, i in enumerate(sorted(range(len(p)), key=lambda i: p[i])):
        run = max(run, min(1.0, (len(p) - k) * p[i])); out[i] = run
    return out


def any_value(rest, side, free):
    """Lowest and highest planned p when `free` further differences may take any value: one value for every place in the ranking."""
    mags = sorted({abs(round(float(x), 12)) for x in rest} - {0.0}) or [1.0]
    places = [0.0, mags[0] / 3, mags[0] / 2, *mags, *((a * (3 - i) + b * i) / 3 for a, b in zip(mags, mags[1:]) for i in (1, 2)), 2 * mags[-1], 3 * mags[-1]]
    grid = sorted({s * m for m in places for s in (1, -1)})
    p = [exact_p([*rest, *x], side)[0] for x in product(grid, repeat=free)]
    return min(p), max(p)


# ------------------------------------------------------------ differences per dataset, and per stream where saved
P45 = read('45/45_per_stream_policy.csv').set_index(['dataset', 'stream', 'policy'])
P48 = read('48/48B_policies.csv').drop_duplicates(['dataset', 'stream', 'policy']).set_index(['dataset', 'stream', 'policy'])
P49 = read('49/49_policies.csv').query('classifier == "gradient boosting"').set_index(['dataset', 'stream', 'policy'])
gap = lambda P, a, b, c='all_cost', shift=0.0: {(d, s): P[c][d, s, a] - P[c][d, s, b] + shift for d in DS for s in range(5)}
CF = [f'{d}_{r}' for d in ('KS', 'MMD', 'C2ST') for r in ('R0', 'R1')]
T45 = read('45/45_tests.csv').set_index('test')
TESTS = []                                       # notebook, test, family for Holm, side, saved p, dataset values, stream values
for start, args in (('H1', ('T1:periodic', 'T1:triggered')), ('S1', ('T1:triggered', 'T1:full_cumulative', 'all_bal_acc', .01)),
                    ('S2', ('T1:periodic_fixed', 'T1:triggered')), ('S3', ('T1:random_time', 'T1:triggered')),
                    ('S4', ('T1:triggered_replace', 'T1:triggered')), ('S5', ('T2:periodic', 'T2:triggered'))):
    name = next(t for t in T45.index if t.startswith(start)); g = gap(P45, *args)
    TESTS.append((45, name, 'S1 to S5' if start != 'H1' else '', T45.alternative[name], T45.p[name], {d: np.mean([g[d, s] for s in range(5)]) for d in DS}, g))
def table(nb, f, family, label, streams=None):
    for x in read(f).to_dict('records'):
        fam = family(x) if callable(family) else family
        TESTS.append((nb, label(x), fam, x['alternative'], x['p'], {d: x[d] for d in DS}, streams(x['test']) if streams else None))
table(48, '48/48A_lead_tests.csv', '48A', lambda x: '48A ' + x['test'])
table(48, '48/48B_lead_tests.csv', '48B', lambda x: '48B ' + x['test'], lambda t: gap(P48, f'{t}:periodic', f'{t}:triggered'))
table(49, '49/49_T1_test.csv', '', lambda x: '49 T1', lambda t: gap(P49, 'T1:periodic', 'T1:triggered'))
table(49, '49/49_secondary_tests.csv', '49', lambda x: '49 ' + x['test'], lambda t: gap(P49, f'{t}:periodic', f'{t}:triggered'))
table(70, '70/70A_offset_tests.csv', lambda x: '' if x['test'] == 'T1' else '70A', lambda x: '70A ' + x['test'])
table(70, '70/70B_tests.csv', lambda x: x['family'] if x['test'] == 'T1' else f"{x['family']} {x['pattern']}", lambda x: f"70B {x['pattern']} {x['test']}")
table(70, '70/70C_sudden_test.csv', '', lambda x: '70C ' + x['test'])

rows = []
for nb, name, fam, side, saved, v, g in TESTS:
    assert abs(exact_p(v.values(), side)[0] - saved) < 1e-12, f'{name}: the saved p is not reproduced'
    no1, no2 = [v[d] for d in DS if d != CIC], [v[d] for d in DS if d not in (CIC, CSE)]
    (lo, hi), (lo2, hi2) = any_value(no1, side, 1), any_value(no2, side, 2)
    x = dict(notebook=nb, test=name, family=fam, direction=side, cicids2017=v[CIC], median=median(v.values()), p=saved, p_any_low=lo, p_any_high=hi,
             p_both_any_low=lo2, p_both_any_high=hi2, p_without=exact_p(no1, side)[0], median_without=median(no1),
             p_without_both=exact_p(no2, side)[0], median_without_both=median(no2))
    if g is not None:
        assert all(abs(np.mean([g[d, s] for s in range(5)]) - v[d]) < 1e-9 for d in DS), f'{name}: the streams do not give the dataset values'
        w = dict(v); w[CIC] = np.mean([g[CIC, s] for s in KEPT])
        x.update(cicids2017_3_streams=w[CIC], p_3_streams=exact_p(w.values(), side)[0], median_3_streams=median(w.values()))
    rows.append(x)
T = pd.DataFrame(rows)
for f, g in T[T.family != ''].groupby('family'):
    for a, b in (('p', 'holm'), ('p_any_low', 'holm_any_low'), ('p_both_any_low', 'holm_both_any_low'), ('p_without', 'holm_without')):
        T.loc[g.index, b] = holm(g[a].tolist())
OUT.mkdir(parents=True, exist_ok=True); T.to_csv(OUT / '71_attempted_bounds.csv', index=False)
pd.set_option('display.width', 260); pd.set_option('display.max_rows', 100); pd.set_option('display.max_columns', 40)
print(T.drop(columns=['notebook', 'family', 'direction']).round(4).to_string(index=False))
single = T[T.family == '']; fam = T[T.family != '']
print(f'\n{len(T)} tests, every saved p reproduced.')
print(f'Lowest possible p with any CICIDS2017 value: single tests {single.p_any_low.min():.4f}, after Holm {fam.holm_any_low.min():.4f}')
print(f'Lowest possible p with any value of both CIC datasets: single tests {single.p_both_any_low.min():.4f}, after Holm {fam.holm_both_any_low.min():.4f}')
