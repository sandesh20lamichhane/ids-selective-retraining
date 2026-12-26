"""Power simulation for the notebook 36+ design (Paper 2).

Unit of analysis = an independent stream. Streams are nested in datasets, so
paired differences share a dataset effect (intra-dataset correlation rho).
Primary analysis: one-sided Wilcoxon signed-rank on the per-stream paired
difference, Holm over 3 primary hypotheses at alpha = 0.05. Each hypothesis is
also required to keep its sign in leave-one-dataset-out (LODO) refits.
Effect size dz = mean difference / SD of the difference (total SD).

Usage: python power_sim_36.py out.csv
"""
import sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

rng = np.random.default_rng(36)
ALPHA, N_SIM = 0.05, 2000
HOLM_WORST = ALPHA / 3          # a hypothesis must pass at alpha/3 in the worst Holm position

def one(dz, n_ds, per_ds, rho, tie_frac):
    ds = rng.normal(0, np.sqrt(rho), n_ds).repeat(per_ds)
    e = rng.normal(0, np.sqrt(1 - rho), n_ds * per_ds)
    d = dz + ds + e
    d[rng.random(d.size) < tie_frac] = 0.0          # streams where both policies behave identically
    if np.all(d == 0):
        return False, False
    p = wilcoxon(d, alternative='greater', zero_method='wilcox').pvalue
    lodo = all(np.median(np.delete(d, slice(k * per_ds, (k + 1) * per_ds))) > 0 for k in range(n_ds))
    return p < HOLM_WORST, (p < HOLM_WORST) and lodo

rows = []
for n_ds in (3, 4, 5):
    for per_ds in (4, 6, 8, 10):
        for dz in (0.3, 0.5, 0.7, 1.0):
            for rho in (0.0, 0.3, 0.5):
                for tie in (0.0, 0.2):
                    r = np.array([one(dz, n_ds, per_ds, rho, tie) for _ in range(N_SIM)])
                    rows.append(dict(n_datasets=n_ds, streams_per_dataset=per_ds, n_streams=n_ds * per_ds,
                                     dz=dz, rho=rho, tie_frac=tie, power=r[:, 0].mean(), power_with_lodo=r[:, 1].mean()))
df = pd.DataFrame(rows); df.to_csv(sys.argv[1], index=False)
for dz in (0.5, 0.7):
    s = df[(df.dz == dz) & (df.rho == 0.3) & (df.tie_frac == 0.2)]
    print(f"dz {dz}, rho 0.3, 20% ties:\n", s.pivot_table(index='streams_per_dataset', columns='n_datasets', values='power_with_lodo').round(2))
