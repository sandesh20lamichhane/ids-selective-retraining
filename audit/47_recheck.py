"""Independent recheck of notebook 47: recomputes its tables from the per-window and per-replay files.

Run from the repository root: python audit/47_recheck.py [checkpoint_folder]
It imports nothing from src. With the checkpoint folder it also recomputes the tables that need per-feature KS values
(single-feature signals and feature dilution) and replays the scores against the saved windows.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path('results/47')
rd = lambda n: pd.read_csv(R / f'47_{n}.csv')
W, EV, IN, P, PT, EP, ES, D, L, C = [rd(n) for n in ('windows', 'events', 'inactive_streams', 'replay_events',
    'persistence_threshold', 'episodes', 'episodes_by_stream', 'dilution', 'prevalence', 'prevalence_change')]
KEY = ['dataset', 'stream']
SPAN = {'A': range(10, 20), 'B': range(20, 30)}
checks = []


def check(name, ok, detail=''):
    checks.append(bool(ok)); print(('ok    ' if ok else 'FAIL  ') + name + (f'  {detail}' if detail else ''))


def pair(flags):
    return any(flags[i] and flags[i + 1] for i in range(len(flags) - 1))


# completeness
check('40 streams x 30 windows', len(W) == 1200 and W.groupby(KEY).window.nunique().eq(30).all())
check('no missing values', not W.isna().any().any())
check('80 events, 960 replay rows, 111 prevalence rows', (len(EV), len(P), len(L)) == (80, 960, 111))

# against notebook 45: who bought labels, and what
P45 = pd.read_csv('results/45/45_per_stream_policy.csv')
t1 = P45[P45.policy == 'T1:triggered'].set_index(KEY)
bought45 = {k for k, r in t1.iterrows() if r.labels > 0}
check('inactive streams = notebook 45 streams without a purchase', set(map(tuple, IN[KEY].values)) == set(t1.index) - bought45, f'{len(IN)}')

# T1's own rule replayed from the saved scores: every fire is two exceedances in a row on score_used_by_t1
fires = {}
for k, g in W.groupby(KEY):
    streak, f = 0, []
    for t, s, tau in zip(g.window, g.score_used_by_t1, g.tau):
        streak = streak + 1 if s > tau else 0
        if streak == 2:
            f.append(int(t)); streak = 0
    fires[k] = f
check('fires match notebook 45', all(fires[k] == json.loads(t1.fires[k]) if isinstance(t1.fires[k], str) else len(fires[k]) == t1.fires[k] for k in fires))
buys = {k: [t for t in f if t <= 28][:5] for k, f in fires.items()}
check('purchases match notebook 45', all(500 * len(buys[k]) == t1.labels[k] and buys[k] == json.loads(t1.retrain_windows[k]) for k in buys))

# Q1 and Q3: categories, ratios, exceedances
rows = []
for k, g in W.groupby(KEY):
    if buys[k]:
        continue
    tau = g.tau.iloc[0]; r = {}
    for col in ('score_real', 'score_control'):
        s = g[col].to_numpy(); q = s[:10].max()
        r[col] = ('late' if fires[k] and col == 'score_real' else 'persistence' if (s[10:] > tau).any()
                  else 'threshold' if any(pair(list(s[list(w)] > q)) for w in SPAN.values()) else 'score')
    s = g.score_real.to_numpy()
    rows.append((*k, r['score_real'], r['score_control'], s[10:].max() / tau, (s[:10] > tau).sum(), (s[10:] > tau).sum()))
Q = pd.DataFrame(rows, columns=[*KEY, 'cat', 'ctrl', 'ratio', 'nq', 'nd']).merge(IN, on=KEY)
check('categories', (Q.cat == Q.category).all(), str(Q.cat.value_counts().to_dict()))
late = Q.cat == 'late'; late_streams = set(map(tuple, Q[late][KEY].values))
# (a control that fired late looks like 'persistence' from fixed-reference scores alone)
check('control categories', (Q.ctrl == Q.control_category)[~late].all(), 'late stream left out: its control fires are only in the raw checkpoint')
check('ratios and exceedance counts', np.allclose(Q.ratio, Q.max_ratio) and (Q.nq == Q.quiet_windows_exceeding).all() and (Q.nd == Q.windows_exceeding).all(),
      f'median {Q.ratio.median():.3f}, range {Q.ratio.min():.3f} to {Q.ratio.max():.3f}')

# Q3 continued: out of reach
check('bound holds in every window', (W.score_real <= W.score_control + W.ceiling + 1e-9).all())
rows = []
for k, g in W.groupby(KEY):
    for n, w in SPAN.items():
        e = g[g.window.isin(w)]; gap = e.tau - e.score_control
        rows.append((*k, n, int((e.ceiling < gap).sum()), int((e.frozen_recall < .8).sum())))
E = pd.DataFrame(rows, columns=[*KEY, 'event', 'far', 'deg']).merge(EV, on=[*KEY, 'event'])
i = E.inactive
check('out of reach', (E.far == E.windows_out_of_reach).all() and ((E.far >= 9) == E.out_of_reach).all(), f'{(E.far[i] >= 9).sum()} of {i.sum()} inactive events')
print('      not out of reach:', E[i & (E.far < 9)][[*KEY, 'event', 'far']].values.tolist())
check('degraded events', (E.deg == E.degraded_windows).all(), f'{(E.deg >= 5).sum()} of 80; inactive {(E.deg[i] >= 5).sum()} of {i.sum()}')

# Q4: persistence and thresholds
rows = []
for (m, k), g in P.groupby(['multiplier', 'persistence']):
    rows.append((m, k, g.real.sum(), g.control.sum(), (g.real & ~g.control).sum(), (~g.real & g.control).sum(), g.quiet_fires.sum(), g.alarm_in_degraded.sum()))
T = pd.DataFrame(rows, columns=['multiplier', 'persistence', 'r', 'c', 'ro', 'co', 'q', 'a']).merge(PT, on=['multiplier', 'persistence'])
check('persistence and threshold table', len(T) == 12 and (T.r == T.real).all() and (T.c == T.control).all() and (T.ro == T.real_only).all()
      and (T.co == T.control_only).all() and (T.q == T.quiet_fires).all() and (T.a == T.alarm_in_degraded).all() and (80 - T.r == T.missed).all())
own = P[(P.multiplier == 1) & (P.persistence == 2)]
check("replay at T1's own setting = T1's fires", all(bool(x.real) == any(t in SPAN[x.event] for t in fires[(x.dataset, x.stream)]) for x in own.itertuples()))
for (m, g) in P.groupby('multiplier'):
    a = g.pivot_table(index=['persistence'], columns='dataset', values='real', aggfunc='sum')
    if m in (1.0, 0.5):
        print(f'      real events by dataset at {m}:', {int(k): v.to_dict() for k, v in a.iterrows()})

# Q6: degraded episodes
rows = []
for k, g in W.groupby(KEY):
    bad = [t for t, r in zip(g.window, g.frozen_recall) if r < .8]
    starts = [t for t in bad if t - 1 not in bad]
    for a in starts:
        b = a
        while b + 1 in bad:
            b += 1
        rows.append((*k, a, b, any(t >= a for t in buys[k]), sum(not any(t >= d for t in buys[k]) for d in range(a, b + 1))))
X = pd.DataFrame(rows, columns=[*KEY, 'first', 'last', 'ans', 'un'])
M = X.merge(EP, on=[*KEY, 'first', 'last'])
check('degraded episodes', len(M) == len(X) == len(EP) and (M.ans == M.answered).all(),
      f'{len(X)}; unanswered {(~X.ans).sum()}, in {X[~X.ans][KEY].drop_duplicates().shape[0]} streams')
n = (X['last'] - X['first'] + 1).sum()
check('degraded windows with no later purchase', X.un.sum() == ES.degraded_without_later_purchase.sum(), f'{X.un.sum()} of {n}')
inact = X[[not buys[(r.dataset, r.stream)] for r in X.itertuples()]]
print('      inactive streams:', len(inact), 'episodes in', inact[KEY].drop_duplicates().shape[0], 'of 28 streams;', int((inact['last'] - inact['first'] + 1).sum()), 'windows')
print('      degraded windows before window 10:', int(((W.window < 10) & (W.frozen_recall < .8)).sum()))

# Q2: prevalence
V = L.pivot(index=KEY, columns='level', values=['tau', 'drift_median', 'max_ratio'])
c = pd.DataFrame(dict(t=V['tau'][0.1] - V['tau'][0.02], d=V['drift_median'][0.1] - V['drift_median'][0.02])).reset_index().merge(C, on=KEY)
check('prevalence changes and readings', np.allclose(c.t, c.tau_change) and np.allclose(c.d, c.drift_median_change)
      and ((c.t >= c.d) == (c.reading == 'threshold kept pace')).all(), str(C[C.always_inactive].reading.value_counts().to_dict()))
z = L[L.always_inactive].groupby('level').max_ratio
print('      always inactive, highest drift score / tau:', z.median().round(3).to_dict(), 'streams above 1:', (L[L.always_inactive & (L.max_ratio > 1)].groupby('level').size()).to_dict())
b46 = L.groupby('level').bought.sum().to_dict()
print('      streams that bought:', b46)
f5 = W.groupby(KEY).apply(lambda g: g.score_real.to_numpy()[10:].max(), include_groups=False).rename('m').reset_index().merge(L[L.level == 0.05], on=KEY)
check('5% level = the 5% window file', np.allclose(f5.m, f5.drift_max), f'{len(f5)} streams')

# Q7: dilution counts, and by dataset
def dil(d):
    return {s: (int((g.real & ~g.control).sum()), int((~g.real & g.control).sum()), int((g.real & g.control).sum())) for s, g in d.groupby('summary')}
print('      dilution, inactive (real only, control only, both):', dil(D[D.inactive])); print('      dilution, all:', dil(D))
print('      real-only maximum events:', D[D.inactive & (D.summary == 'max') & D.real & ~D.control][[*KEY, 'event']].values.tolist())
print('      control-only maximum events:', D[D.inactive & (D.summary == 'max') & ~D.real & D.control][[*KEY, 'event']].values.tolist())
m = [pair(list(g[g.window.isin(SPAN[e])].score_real > g.score_real[g.window < 10].max())) for (k, g) in W.groupby(KEY) for e in SPAN]
dm = D[D.summary == 'mean'].sort_values([*KEY, 'event'])
check('mean summary = the window file', list(dm.real) == m)

if len(sys.argv) > 1:
    class Plain(pickle.Unpickler):
        def find_class(self, module, name):
            if module.split('.')[0] == 'numpy':
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f'{module}.{name} not allowed')
    done, bad = 0, []
    for f in sorted(Path(sys.argv[1]).glob('*_[0-4].pkl')):  # the folder also holds small files per prevalence, *_p02.pkl and *_p10.pkl
        ds, s = f.stem.rsplit('_', 1); s = int(s)
        r = Plain(open(f, 'rb')).load(); done += 1
        kr, kc = r['ks_real'], r['ks_control']; g = W[(W.dataset == ds) & (W.stream == s)]
        ok = np.allclose(kr.mean(1), g.score_real) and np.allclose(kc.mean(1), g.score_control) and np.allclose(r['shift'].mean(1), g.ceiling)
        ok &= list(r['fires']) == fires[(ds, s)] and r['max_score_error'] < 1e-9
        for x in r['replays']:
            sub = P[(P.dataset == ds) & (P.stream == s) & (P.multiplier == x['multiplier']) & (P.persistence == x['persistence'])].set_index('event')
            ok &= all(any(t in SPAN[n] for t in x[side]) == sub[side][n] for n in SPAN for side in ('real', 'control'))
            ok &= sum(t < 10 for t in x['real']) == sub.quiet_fires.sum()
        if (ds, s) in late_streams:   # control of the stream that fired too late to buy
            ok &= bool(r['control_fires']) and min(r['control_fires']) > 28
        p = kr.shape[1]; k = max(3, int(np.ceil(0.1 * p)))
        red = dict(mean=lambda a: a.mean(1), topk=lambda a: -np.sort(-a, 1)[:, :k].mean(1), max=lambda a: a.max(1))
        for n, w in SPAN.items():
            w = list(w); q = kr[:10].max(0); up = kr[w] > q; uc = kc[w] > q
            cnt = lambda a, b: sum(any(a[i, j] and a[i + 1, j] and not b[i, j] and not b[i + 1, j] for i in range(9)) for j in range(p))
            e = EV[(EV.dataset == ds) & (EV.stream == s) & (EV.event == n)].iloc[0]
            ok &= cnt(up, uc) == e.signal_features and cnt(uc, up) == e.swapped_features
            for name, fn in red.items():
                d = D[(D.dataset == ds) & (D.stream == s) & (D.event == n) & (D.summary == name)].iloc[0]
                top = fn(kr)[:10].max()
                ok &= pair(list(fn(kr)[w] > top)) == d.real and pair(list(fn(kc)[w] > top)) == d.control
        if not ok:
            bad.append(f.stem)
    check('per-feature tables from the raw checkpoints', done == 40 and not bad, f'{done} streams, mismatches {bad}')
print(f'{sum(checks)} of {len(checks)} checks passed')
