"""Power simulation, part B: more datasets, and a dataset-level test.

Part A (power_sim_36.py) showed that a stream-level Wilcoxon with 3-5 datasets
stays under 80% power once streams in one dataset share an effect (rho 0.3)
and the leave-one-dataset-out sign check is required. Part B asks how many
datasets and streams reach 80-90% power, comparing:
  stream  - one-sided Wilcoxon over all streams (ignores clustering)
  dataset - one-sided Wilcoxon over dataset means (dataset = unit)
Both at the worst Holm level alpha/3 and with the LODO sign check.
Usage: python power_sim_36b.py out.csv
"""
import sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

rng = np.random.default_rng(3602)
A, N_SIM = 0.05 / 3, 1000

def sim(dz, k, m, rho, tie):
    ds = rng.normal(0, np.sqrt(rho), k)
    d = (dz + ds[:, None] + rng.normal(0, np.sqrt(1 - rho), (k, m)))
    d[rng.random((k, m)) < tie] = 0.0
    lodo = all(np.median(np.delete(d, j, axis=0)) > 0 for j in range(k))
    flat = d.ravel()
    ps = wilcoxon(flat, alternative='greater').pvalue if np.any(flat) else 1.0
    pd_ = wilcoxon(d.mean(1), alternative='greater').pvalue
    return ps < A and lodo, pd_ < A and lodo

rows = []
for k in (5, 6, 8, 10):
    for m in (4, 6, 8):
        for dz in (0.5, 0.7, 1.0):
            for rho in (0.1, 0.3, 0.5):
                r = np.array([sim(dz, k, m, rho, 0.2) for _ in range(N_SIM)])
                rows.append(dict(n_datasets=k, streams_per_dataset=m, dz=dz, rho=rho,
                                 power_stream=r[:, 0].mean(), power_dataset=r[:, 1].mean()))
df = pd.DataFrame(rows); df.to_csv(sys.argv[1], index=False)
for dz in (0.5, 0.7, 1.0):
    s = df[(df.dz == dz) & (df.rho == 0.3)]
    print(f'dz {dz}, rho 0.3, 20% ties  (stream / dataset test)')
    print(s.assign(p=s.power_stream.round(2).astype(str) + ' / ' + s.power_dataset.round(2).astype(str))
          .pivot(index='streams_per_dataset', columns='n_datasets', values='p'))
