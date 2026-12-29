"""Power check for the follow-up phase (design/PLAN_73_77.md). Random numbers only: no detector, no dataset rows.

What differs from power_sim_42.py: a trigger that buys nothing in a stream gives an exact tie there. Ties are not scattered at
random. They cluster by dataset and by laboratory, so that whole datasets can be zero, as CSE-CIC-IDS2018 in notebook 45.
Model for one trigger, 8 datasets from 5 laboratories, 5 streams each:
  buys in a stream  : laboratory + dataset + stream part of a normal variable (shares 0.2, 0.3, 0.5) above a cut that gives the
                      wanted share of inactive streams (0, 20, 50, 70%); 'observed' = the active streams of T1 in notebook 45
  difference there  : effect + laboratory + dataset + stream noise, total SD 1; laboratory share 0.1 or 0.3, dataset share 0.2;
                      0 if inactive. What averaging over replicates leaves of the stream noise is `stream_part` (1 = one run)
Test: exact one-sided signed-rank test on 8 dataset means, zeros dropped, as in notebook 45. Levels: 0.05 (last Holm step or a
single test) and 0.05/3 (first Holm step of three). Effects in SD of one active stream.
`observed_drop_two` adds the case of the original run: one more active stream with exactly equal cost. 40,000 runs per row:
the largest Monte Carlo standard error of a power is 0.25 percentage points.
Usage: python power_73_77.py out.csv
"""
import itertools, sys
import numpy as np, pandas as pd
from statistics import NormalDist
LABS = np.array([0, 0, 1, 1, 2, 3, 4, 4]); K, M, N = 8, 5, 40_000
OBSERVED = np.array([2, 1, 4, 0, 2, 1, 1, 1])                 # UNSW, TON, CICIDS, CSE, CTU, 5G, Kitsune, N-BaIoT
NOBS2 = np.array([2, 1, 4, 0, 2, 1, 1, 0])
TAIL = {n: np.cumsum((np.bincount([sum(r for r, s in zip(range(1, n + 1), g) if s) for g in itertools.product((0, 1), repeat=n)],
        minlength=n * (n + 1) // 2 + 1) / 2 ** n)[::-1])[::-1] for n in range(1, K + 1)}

def p_one_sided(d):
    nz = d != 0; n = nz.sum(1); r = np.where(nz, np.abs(d), np.inf).argsort(1).argsort(1) + 1
    w = np.where(d > 0, r, 0).sum(1); p = np.ones(len(d))
    for k in range(1, K + 1):
        s = n == k; p[s] = TAIL[k][w[s]]
    return p

def nested(rng, lab, data, stream):
    return (rng.normal(0, np.sqrt(lab), (N, 5))[:, LABS] + rng.normal(0, np.sqrt(data), (N, K)))[:, :, None] + rng.normal(0, np.sqrt(stream), (N, K, M))

def active_streams(rng, name):
    if isinstance(name, str):
        return np.broadcast_to(np.arange(M) < (OBSERVED if name == 'observed' else NOBS2)[:, None], (N, K, M))
    return np.ones((N, K, M), bool) if name == 0 else nested(rng, .2, .3, .5) > NormalDist().inv_cdf(name)

rows, rng = [], np.random.default_rng(7377)
for lab in (0.1, 0.3):
    for name in (0.0, 0.2, 0.5, 0.7, 'observed', 'observed_drop_two'):
        for part in (1.0, 0.5):
            for e in (0.0, 0.3, 0.4, 0.5, 0.8, 1.0, 1.3, 1.5, 2.0):
                a = active_streams(rng, name); x = np.where(a, e + nested(rng, lab, .2, (.8 - lab) * part), 0).mean(2); p = p_one_sided(x)
                rows.append(dict(lab_share=lab, inactive=name, stream_part=part, effect=e, mean_effect_all_streams=e * a.mean(),
                                 power_005=(p < .05).mean(), power_first_holm_step=(p < .05 / 3).mean(), nonzero_datasets=(x != 0).sum(1).mean()))
D = pd.DataFrame(rows); D.to_csv(sys.argv[1], index=False)
for c in ('power_005', 'power_first_holm_step'):
    print(c); print(D.pivot_table(index=['lab_share', 'inactive', 'stream_part'], columns='effect', values=c, sort=False).round(2).to_string())
print(D[D.lab_share == .1].groupby('inactive', sort=False).nonzero_datasets.mean().round(2))
