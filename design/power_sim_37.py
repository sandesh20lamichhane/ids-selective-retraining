"""Power simulation for notebook 37's single primary test.

Primary (Sandesh, 2026-12-27): triggered vs periodic retraining at an equal label budget and memory policy,
cost-weighted error, dataset = unit (8 primary datasets, 5 disjoint streams each), one-sided exact Wilcoxon
signed-rank on dataset means at alpha 0.05 (one primary test, so no Holm step). Smallest attainable p = 1/256.

Effect model per stream: d_ij = dz + u_i + e_ij, u_i ~ N(0, rho), e_ij ~ N(0, 1 - rho), so dz is the mean paired
difference in units of the stream-level SD. A share of streams has exactly zero difference (ties: both policies
retrain at the same windows). Also reported: the leave-one-dataset-out (LODO) and leave-one-lab-out (LOLO)
direction checks (all leave-out medians > 0), as an extra requirement.
Labs for LOLO: UNSW (UNSW-NB15, TON_IoT), CIC (CICIDS2017, CSE-CIC-IDS2018), HIKARI, CIDDS, CTU, Edge -> 6 labs.
Usage: python power_sim_37.py out.csv
"""
import sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

rng = np.random.default_rng(3701)
N_SIM, ALPHA = 2000, 0.05
LABS = np.array([0, 0, 1, 1, 2, 3, 4, 5])          # 8 datasets -> 6 labs

def one(dz, k, m, rho, tie, lab_rho):
    labs = LABS if k == 8 else np.arange(k)
    lab_eff = rng.normal(0, np.sqrt(lab_rho), labs.max() + 1)[labs]   # extra shared effect within a lab
    u = rng.normal(0, np.sqrt(max(rho - lab_rho, 0)), k) + lab_eff
    d = dz + u[:, None] + rng.normal(0, np.sqrt(1 - rho), (k, m))
    d[rng.random((k, m)) < tie] = 0.0
    dm = d.mean(1)
    p = wilcoxon(dm, alternative='greater', method='exact').pvalue if np.any(dm) else 1.0
    lodo = all(np.median(np.delete(dm, j)) > 0 for j in range(k))
    lolo = all(np.median(dm[labs != L]) > 0 for L in np.unique(labs))
    return p < ALPHA, p < ALPHA and lodo, p < ALPHA and lodo and lolo

rows = []
for k in (8, 9, 10, 12):
    for m in (5, 8):
        for dz in (0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
            for rho in (0.3, 0.5):
                for tie in (0.0, 0.2):
                    r = np.array([one(dz, k, m, rho, tie, 0.1 if k == 8 else 0.0) for _ in range(N_SIM)])
                    dm_sd = np.sqrt(rho + (1 - rho) / m)
                    rows.append(dict(n_datasets=k, streams=m, dz_stream=dz, dz_dataset=round(dz / dm_sd, 2), rho=rho,
                                     ties=tie, power_wilcoxon=r[:, 0].mean(), power_with_lodo=r[:, 1].mean(),
                                     power_with_lodo_lolo=r[:, 2].mean()))
df = pd.DataFrame(rows); df.to_csv(sys.argv[1], index=False)
s = df[(df.n_datasets == 8) & (df.streams == 5) & (df.ties == 0.2)]
print('8 datasets, 5 streams, 20% ties')
print(s[['rho', 'dz_stream', 'dz_dataset', 'power_wilcoxon', 'power_with_lodo', 'power_with_lodo_lolo']].round(2).to_string(index=False))
t = df[(df.streams == 5) & (df.ties == 0.2) & (df.rho == 0.5)]
print('\nrho 0.5, 5 streams, 20% ties: Wilcoxon + LODO power by number of datasets')
print(t.pivot(index='dz_stream', columns='n_datasets', values='power_with_lodo').round(2))
