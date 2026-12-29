"""Power check for the follow-up phase (design/PLAN_73_77.md). Calculation only: no detector, no dataset rows.

What is different from power_sim_42.py: ties are not scattered at random over streams. A trigger that buys nothing in a
stream gives an exact tie there, and a dataset where it never buys gives a zero for the whole dataset.
Model for one trigger: dataset k has activity a_k ~ Beta(mean m, concentration 2), its 5 streams are active with
probability a_k. An active stream has difference effect + lab + dataset + stream noise (total SD 1); an inactive one 0.
Dataset values are means over streams, tested with the exact one-sided signed-rank test (zeros dropped), as in notebook 45.
effect is in SD of ONE ACTIVE STREAM. Averaging over replicates (random seeds, arrival layouts) can only shrink the stream
part of the noise; 'stream_part' is what is left of it. Levels: 0.05 (one test), 0.05/3 (first Holm step of three).
'observed' uses the numbers of active streams of T1 in notebook 45.
Usage: python power_73_77.py out.csv
"""
import itertools, sys
import numpy as np, pandas as pd
LABS = np.array([0, 0, 1, 1, 2, 3, 4, 4]); K, M = 8, 5
OBSERVED = np.array([2, 1, 4, 0, 2, 1, 1, 1])                 # UNSW, TON, CICIDS, CSE, CTU, 5G, Kitsune, N-BaIoT
N = 40_000
TAIL = {n: np.cumsum((np.bincount([sum(r for r, s in zip(range(1, n + 1), g) if s) for g in itertools.product((0, 1), repeat=n)],
        minlength=n * (n + 1) // 2 + 1) / 2 ** n)[::-1])[::-1] for n in range(1, K + 1)}

def p_one_sided(d):
    nz = d != 0; n = nz.sum(1); r = np.where(nz, np.abs(d), np.inf).argsort(1).argsort(1) + 1
    w = np.where(d > 0, r, 0).sum(1); p = np.ones(len(d))
    for k in range(1, K + 1):
        s = n == k; p[s] = TAIL[k][w[s]]
    return p

def simulate(rng, active, effect, stream_part, lab=0.1, data=0.2):
    n = len(active)
    u = rng.normal(0, np.sqrt(lab), (n, 5))[:, LABS] + rng.normal(0, np.sqrt(data), (n, K))
    d = effect + u[:, :, None] + rng.normal(0, np.sqrt((1 - lab - data) * stream_part), (n, K, M))
    x = np.where(active, d, 0).mean(2); p = p_one_sided(x)
    return dict(power_one_test=(p < .05).mean(), power_first_holm_step=(p < .05 / 3).mean(), nonzero_datasets=(x != 0).sum(1).mean())

rows, rng = [], np.random.default_rng(7377)
for name in ('observed', 0.3, 0.5, 0.8, 1.0):
    for part in (1.0, 0.5, 0.0):
        for e in (0.0, 0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0):
            if name == 'observed':
                a = np.broadcast_to(np.arange(M) < OBSERVED[:, None], (N, K, M))
            elif name == 1.0:
                a = np.ones((N, K, M), bool)
            else:
                a = rng.random((N, K, M)) < rng.beta(2 * name, 2 * (1 - name), (N, K))[:, :, None]
            rows.append(dict(active_streams=name, stream_part=part, effect_active_stream_sd=e, **simulate(rng, a, e, part)))
D = pd.DataFrame(rows); D.to_csv(sys.argv[1], index=False)
if __name__ == '__main__':
    print(D.pivot_table(index=['active_streams', 'stream_part'], columns='effect_active_stream_sd', values='power_one_test', sort=False).round(2).to_string())
    print(D.pivot_table(index=['active_streams', 'stream_part'], columns='effect_active_stream_sd', values='power_first_holm_step', sort=False).round(2).to_string())
    print(D.groupby('active_streams', sort=False).nonzero_datasets.mean().round(2))
