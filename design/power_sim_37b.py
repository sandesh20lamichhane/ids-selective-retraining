"""Power for notebook 37's single primary test with the final dataset sets (Sandesh's 36C audit, 2026-12-27).

Same model and test as power_sim_37.py (one-sided exact Wilcoxon signed-rank on dataset means, alpha 0.05,
LODO and LOLO direction checks), and the two-sided exact test for comparison, with the actual lab structure:
  9 primary datasets, 7 labs: UNSW Canberra (UNSW-NB15, TON_IoT), CIC (CICIDS2017, CSE-CIC-IDS2018), HIKARI,
  CIDDS, CTU, LITNET, 5G-NIDD.  10 datasets adds Edge-IIoTset as an eighth lab (for comparison only).
The between-dataset share of the variance (rho) is unknown and one pilot dataset cannot estimate it, so power is
reported over rho = 0.1 to 0.7, plus an extra shared lab effect (lab_rho 0.1) inside rho.
Output: one row per setting, and the smallest dataset-level effect with at least 80% / 90% power.
Usage: python power_sim_37b.py out.csv
"""
import sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

rng = np.random.default_rng(3702)
N_SIM, ALPHA, M, TIE, LAB_RHO = 2000, 0.05, 5, 0.2, 0.1
LABS = {9: np.array([0, 0, 1, 1, 2, 3, 4, 5, 6]), 10: np.array([0, 0, 1, 1, 2, 3, 4, 5, 6, 7])}

def one(dz, k, rho):
    labs = LABS[k]
    lab_eff = rng.normal(0, np.sqrt(LAB_RHO), labs.max() + 1)[labs]
    u = rng.normal(0, np.sqrt(rho - LAB_RHO), k) + lab_eff
    d = dz + u[:, None] + rng.normal(0, np.sqrt(1 - rho), (k, M))
    d[rng.random((k, M)) < TIE] = 0.0
    dm = d.mean(1)
    p = wilcoxon(dm, alternative='greater', method='exact').pvalue if np.any(dm) else 1.0
    lodo = all(np.median(np.delete(dm, j)) > 0 for j in range(k))
    lolo = all(np.median(dm[labs != L]) > 0 for L in np.unique(labs))
    p2 = wilcoxon(dm, alternative='two-sided', method='exact').pvalue if np.any(dm) else 1.0
    return p < ALPHA, p < ALPHA and lodo and lolo, (p2 < ALPHA) and dm.mean() > 0

rows = []
for k in (9, 10):
    for rho in (0.15, 0.3, 0.5, 0.7):
        sd_dm = np.sqrt(rho + (1 - rho) / M)          # SD of a dataset mean, in stream-SD units
        for dzd in np.round(np.arange(0.3, 1.81, 0.1), 2):   # effect in dataset-level SD units
            r = np.array([one(dzd * sd_dm, k, rho) for _ in range(N_SIM)])
            rows.append(dict(n_datasets=k, rho=rho, dz_dataset=dzd, dz_stream=round(dzd * sd_dm, 3),
                             power=r[:, 0].mean(), power_with_lodo_lolo=r[:, 1].mean(), power_two_sided=r[:, 2].mean()))
df = pd.DataFrame(rows); df.to_csv(sys.argv[1], index=False)
print(df.pivot_table(index='dz_dataset', columns=['n_datasets', 'rho'], values='power').round(2).to_string())
print(df.pivot_table(index='dz_dataset', columns=['n_datasets', 'rho'], values='power_two_sided').round(2).to_string())
for col in ('power', 'power_with_lodo_lolo', 'power_two_sided'):
    for target in (0.8, 0.9):
        mde = df[df[col] >= target].groupby(['n_datasets', 'rho']).dz_dataset.min()
        print(f'\nsmallest dataset-level dz with {col} >= {target}:'); print(mde.unstack().to_string())
