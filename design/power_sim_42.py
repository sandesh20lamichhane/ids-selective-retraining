"""Null and power simulation for the final design (8 primary datasets, 5 labs), 100,000 repetitions per setting.

Corrects two points Sandesh found (2026-12-27):
- the two-sided false-positive rate must count rejections in EITHER direction (notebook 42 counted only rejections
  with a positive mean, which measures directional success, not the two-sided error rate);
- repetitions: 100,000 per setting (notebook 42 used 2,000).
Model (as before): stream difference = effect + lab effect (lab_rho 0.1) + dataset effect + noise, 5 streams per
dataset, 20% exact ties, dataset means, exact Wilcoxon signed-rank (zeros dropped, as scipy's default), alpha 0.05.
Labs: UNSW-NB15 + TON_IoT | CICIDS2017 + CSE-CIC-IDS2018 | CTU-13 | 5G-NIDD | Kitsune + N-BaIoT.
The exact test is computed from enumerated null distributions (checked against scipy below), so 100,000 runs are fast.
Usage: python power_sim_42.py out.csv
"""
import sys, itertools
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

LABS = np.array([0, 0, 1, 1, 2, 3, 4, 4])
K, M, TIE, LAB_RHO, ALPHA = len(LABS), 5, 0.2, 0.1, 0.05
N_NULL, N_POWER = 100_000, 20_000
rng = np.random.default_rng(4201)

# exact null distribution of W+ for n = 1..K (ranks 1..n, no ties among |d|)
TAIL_GE, TAIL_LE = {}, {}
for n in range(1, K + 1):
    sums = np.array([sum(r for r, s in zip(range(1, n + 1), signs) if s) for signs in itertools.product((0, 1), repeat=n)])
    maxw = n * (n + 1) // 2
    pmf = np.bincount(sums, minlength=maxw + 1) / 2 ** n
    TAIL_GE[n] = np.cumsum(pmf[::-1])[::-1]          # P(W+ >= w)
    TAIL_LE[n] = np.cumsum(pmf)                      # P(W+ <= w)

def exact_p(dm):
    """dm: (sims, K). Returns one-sided (greater) and two-sided exact p-values, zeros dropped."""
    p1 = np.ones(len(dm)); p2 = np.ones(len(dm))
    nz = dm != 0
    n = nz.sum(1)
    absd = np.where(nz, np.abs(dm), np.inf)
    ranks = absd.argsort(1).argsort(1) + 1           # zeros (inf) get the top ranks and are ignored below
    wplus = np.where(nz & (dm > 0), ranks, 0).sum(1)
    for k in range(1, K + 1):
        sel = n == k
        if sel.any():
            w = wplus[sel]
            ge, le = TAIL_GE[k][w], TAIL_LE[k][w]
            p1[sel] = ge; p2[sel] = np.minimum(1.0, 2 * np.minimum(ge, le))
    return p1, p2

# check against scipy on random data
chk = rng.normal(0.3, 1, (300, K)); chk[rng.random(chk.shape) < 0.05] = 0
a1, a2 = exact_p(chk)
b1 = np.array([wilcoxon(r, alternative='greater', method='exact').pvalue if np.any(r) else 1 for r in chk])
b2 = np.array([wilcoxon(r, alternative='two-sided', method='exact').pvalue if np.any(r) else 1 for r in chk])
assert np.allclose(a1, b1) and np.allclose(a2, b2), 'exact p-values differ from scipy'

def simulate(dz_dataset, rho, n_sim):
    sd_dm = np.sqrt(rho + (1 - rho) / M); dz = dz_dataset * sd_dm
    lab = rng.normal(0, np.sqrt(LAB_RHO), (n_sim, LABS.max() + 1))[:, LABS]
    u = rng.normal(0, np.sqrt(rho - LAB_RHO), (n_sim, K)) + lab
    d = dz + u[:, :, None] + rng.normal(0, np.sqrt(1 - rho), (n_sim, K, M))
    d[rng.random(d.shape) < TIE] = 0.0
    dm = d.mean(2)
    p1, p2 = exact_p(dm)
    lodo = np.all([np.median(np.delete(dm, j, 1), 1) > 0 for j in range(K)], 0)
    lolo = np.all([np.median(dm[:, LABS != L], 1) > 0 for L in np.unique(LABS)], 0)
    return dict(one_sided=(p1 < ALPHA).mean(), one_sided_lodo_lolo=((p1 < ALPHA) & lodo & lolo).mean(),
                two_sided_any=(p2 < ALPHA).mean(), two_sided_positive=((p2 < ALPHA) & (dm.mean(1) > 0)).mean(),
                two_sided_negative=((p2 < ALPHA) & (dm.mean(1) < 0)).mean(), sd_dataset_mean=sd_dm)

rows = []
for rho in (0.15, 0.3, 0.5, 0.7):
    for dzd in np.round(np.r_[0.0, np.arange(0.3, 1.81, 0.1)], 2):
        r = simulate(dzd, rho, N_NULL if dzd == 0 else N_POWER)
        rows.append(dict(n_datasets=K, n_labs=int(LABS.max() + 1), rho=rho, dz_dataset=dzd,
                         n_sim=N_NULL if dzd == 0 else N_POWER, **r))
df = pd.DataFrame(rows); df.to_csv(sys.argv[1], index=False)
print('False-positive rates (dz = 0, 100,000 runs):')
print(df[df.dz_dataset == 0][['rho', 'one_sided', 'two_sided_any', 'two_sided_positive', 'two_sided_negative']].round(4).to_string(index=False))
print('\nPower (20,000 runs):')
print(df[df.dz_dataset > 0].pivot_table(index='dz_dataset', columns='rho', values=['one_sided', 'two_sided_positive']).round(3).to_string())
