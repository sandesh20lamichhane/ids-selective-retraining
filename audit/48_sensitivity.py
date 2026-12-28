"""Exploratory checks added after notebook 48 was reviewed (2026-12-28). Reads only the committed CSV files.

Usage (repository root): python audit/48_sensitivity.py
Writes results/48/48_exploratory_{thresholds,leave_out,schedules,five_purchases}.csv
"""
from ast import literal_eval
import numpy as np
import pandas as pd

R = 'results/48/'
KEY = ['dataset', 'stream']
LAB = {'unsw_nb15_full': 'UNSW Canberra', 'ton_iot_full': 'UNSW Canberra', 'cicids2017': 'CIC', 'cse_cic_ids2018': 'CIC',
       'ctu_13': 'CTU', '5g_nidd': 'Oulu', 'kitsune': 'Ben-Gurion', 'n_baiot': 'Ben-Gurion'}
CONFIGS = [f'{d}_{r}' for d in ('KS', 'MMD', 'C2ST') for r in ('R0', 'R1')]
EPS = 1e-12

# 1. Thresholds close to the maximum of the score. A score has to be strictly above the threshold.
W = pd.read_csv(R + '48A_window_scores.csv')
scores = ['fixed_real', 'fixed_control', 'operational_real', 'operational_control']
assert (W.groupby(KEY + ['config']).tau.nunique() == 1).all()
rows = []
for c in ('C2ST_R0', 'C2ST_R1'):
    w = W[W.config == c]; t = w.groupby(KEY).tau.first(); one = t[t == 1].index
    s = w.set_index(KEY)
    rows.append(dict(config=c, streams=len(t), tau_at_least_099=int((t >= 0.99).sum()), tau_exactly_1=int((t == 1).sum()),
                     tau_median=t.median(), tau_max=t.max(), highest_score=w[scores].max().max(),
                     exceedances_where_tau_is_1=int((s.loc[s.index.isin(one), scores].to_numpy() > 1).sum()),
                     datasets_where_tau_is_1=str(one.to_frame().groupby(level=0).size().to_dict()),
                     datasets_where_tau_at_least_099=str((t >= 0.99).groupby(level=0).sum().to_dict())))
pd.DataFrame(rows).to_csv(R + '48_exploratory_thresholds.csv', index=False)
print(pd.DataFrame(rows).T.to_string())

# 2. Fixed reference, KS and MMD: events with all 10 windows below the gap, and with 9 of 10.
E = pd.read_csv(R + '48A_events.csv')
for c in CONFIGS[:4]:
    e = E[E.config == c]; b = e['windows below the gap']
    print(c, '10 of 10:', (b == 10).sum(), '| 9 of 10:', (b == 9).sum(), '| the other window, control over the threshold:',
          int(e.loc[b == 9, 'windows control over the threshold'].sum()), 'inconclusive:', int(e.loc[b == 9, 'windows inconclusive'].sum()))
e = E[E.config == 'C2ST_R1']
print('C2ST_R1 pairs real above control', round(10 * e.higher.sum(), 6), 'of 800; grouped', (e.grouped_higher * e.grouped_pairs).sum(), 'of', e.grouped_pairs.sum(),
      '| mean over events', e.grouped_higher.mean())

# 3. Relative error reduction against the matched schedule, leaving out datasets.
P = pd.read_csv(R + '48B_policies.csv')
C = P.pivot(index=KEY, columns='policy', values='all_cost').groupby('dataset').mean()
rows = []
for c in ['T1', *CONFIGS]:
    a = C[f'{c}:periodic']; rel = (a - C[f'{c}:triggered']) / a
    row = dict(config=c, all_datasets=rel.median())
    row.update({f'without {d}': rel.drop(d).median() for d in rel.index})
    row.update({f'without lab {l}': rel[[LAB[d] != l for d in rel.index]].median() for l in dict.fromkeys(LAB.values())})
    rows.append(row)
L = pd.DataFrame(rows); L.to_csv(R + '48_exploratory_leave_out.csv', index=False)
print((100 * L.set_index('config').T).round(2).to_string())

# 4. Two purchases: the matched schedule buys at windows 9 and 19, one window before the arrivals at 10 and 20.
old = pd.read_csv('results/45/45_per_stream_policy.csv').rename(columns={'retrain_windows': 'purchase_windows'})
old = old[old.policy.str[:3].isin(['T0:', 'T2:'])]
A = pd.concat([P, old])[KEY + ['policy', 'all_cost', 'purchase_windows']]
A['w'] = A.purchase_windows.map(lambda x: tuple(literal_eval(x)))
rows = []
for c in ['T1', 'T2', 'T0', *CONFIGS]:
    t, p = (A[A.policy == f'{c}:{x}'].set_index(KEY) for x in ('triggered', 'periodic'))
    two = p.w == (9, 19); d = p.all_cost - t.all_cost
    zero = d.where(~two, 0).groupby('dataset').mean()
    rows.append(dict(config=c, streams=int(two.sum()), triggered_lower=int((d[two] > EPS).sum()), equal=int((d[two].abs() <= EPS).sum()),
                     triggered_higher=int((d[two] < -EPS).sum()), by_dataset=str(two[two].groupby('dataset').size().to_dict()),
                     median_all=d.groupby('dataset').mean().median(), mean_all=d.groupby('dataset').mean().mean(),
                     median_these_set_to_0=zero.median(), mean_these_set_to_0=zero.mean()))
S = pd.DataFrame(rows); S.to_csv(R + '48_exploratory_schedules.csv', index=False); print(S.round(4).to_string())
k = A[(A.policy.isin(['C2ST_R1:triggered', 'C2ST_R1:periodic'])) & (A.dataset == 'kitsune')]
print(k.pivot(index='stream', columns='policy', values=['w', 'all_cost']).to_string())

# 5. Five purchases: matched schedule against the fixed schedule, the same 2,500 labels.
m = A[A.w == (4, 9, 14, 19, 24)].drop_duplicates(KEY).set_index(KEY).all_cost.rename('matched_4_9_14_19_24')
f = A[A.policy == 'T1:periodic_fixed'].set_index(KEY).all_cost.rename('fixed_4_10_16_22_28')
F = pd.concat([m, f], axis=1, join='inner'); F.to_csv(R + '48_exploratory_five_purchases.csv'); print(F.round(4).to_string())
