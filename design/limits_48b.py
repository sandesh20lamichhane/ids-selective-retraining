"""Second design simulation for notebook 48, for revision 1 of PLAN_48 (SYNTHETIC DATA ONLY).

Checks the revised design: R0 and R1 have the same size and differ only in their last 5% of rows (benign or known
attacks); both use the same calibration windows; no known-attack row is in both a reference and a calibration window.
Compares reference sizes 2,000 and 8,000 for KS and MMD, and what happens to a threshold once an alarm has replaced the
reference by one 2,000-row window. The replacement is forced (first quiet window), not caused by an alarm, so
limits_48b_update.csv holds single-window threshold exceedances and not operational false-alarm rates.
The oracle follows PLAN_48 section 5: one threshold per model, computed from that model's scores of the full calibration
set (corrected 2026-12-28; the first version alternated the two models over the calibration windows and used one shared
threshold), and benign negatives outside every reference. Smaller than the planned experiment: 60 random calibration
windows and 600 known calibration rows, against 200 and 900.
Run: python design/limits_48b.py [--oracle] -> design/limits_48b.csv, design/limits_48b_update.csv
(--oracle recomputes only the oracle rows of limits_48b.csv, on the same synthetic streams)
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from limits_48 import FAMILIES, KS, WIN, auc_ks, benign, family, hgb, ranks, sqd   # noqa: E402

N_RANDOM, STREAMS, NA, NB = 60, 8, 100, 1_900


class MMD:
    """Biased MMD; ranks and bandwidths fixed from the warm-up benign rows, whatever the reference is."""

    def __init__(self, warm):
        self.s = np.sort(warm, 0); a = self.rank(warm[:2000]); d = sqd(a[:1000], a[1000:])
        self.h = [np.median(d) * m ** 2 for m in (0.5, 1, 2)]

    def rank(self, X): return ranks(self.s, X).astype(np.float32)

    def k(self, a, b):
        d = sqd(a, b); return float(np.mean([np.exp(-d / (2 * h)).mean() for h in self.h]))

    def fit(self, ref): r = self.rank(ref); return r, self.k(r, r)

    def score(self, fitted, w):
        (r, rr), W = fitted, self.rank(w); return float(np.sqrt(max(0, self.k(W, W) - 2 * self.k(W, r) + rr)))


def c2st(ref, W, folds):
    out = []
    for f in (0, 1):
        a, b = folds != f, folds == f
        c = hgb(np.vstack([ref[a], W[a]]), np.r_[np.zeros(a.sum()), np.ones(a.sum())], None)
        out.append(auc_ks(c.predict_proba(ref[b])[:, 1], c.predict_proba(W[b])[:, 1])[0])
    return float(np.mean(out))


def pair2(v, tau):
    e = np.asarray(v) > tau; return bool((e[1:] & e[:-1]).any())


def one(args):
    variation, s, oracle_only = args
    rng = np.random.default_rng([4801, int(100 * variation), s])
    warm = np.vstack([benign(rng, 2_000, variation) for _ in range(5)])
    pool = np.vstack([benign(rng, 2_000, variation) for _ in range(6)])
    known = family(rng, 1_000, 'seen'); order = rng.permutation(10_000)
    cal_known = known[400:]                                           # never in a reference
    dis = rng.permutation(600)
    cal = [np.vstack([pool[i * NB:(i + 1) * NB], cal_known[dis[i * NA:(i + 1) * NA]]]) for i in range(6)]
    rnd = [np.vstack([pool[rng.choice(12_000, NB, False)], cal_known[rng.choice(600, NA, False)]]) for _ in range(N_RANDOM)]
    quiet = [np.vstack([benign(rng, NB, variation), family(rng, NA, 'seen')]) for _ in range(10)]
    B = [benign(rng, NB, variation) for _ in range(10)]
    ctrl = [np.vstack([b, family(rng, NA, 'seen')]) for b in B]
    nov = {k: [family(rng, NA, k) for _ in range(10)] for k in FAMILIES}
    real = {k: [np.vstack([b, n]) for b, n in zip(B, nov[k])] for k in FAMILIES}
    folds = np.random.default_rng(1).permutation(np.arange(WIN) % 2)
    mm, rows, upd = MMD(warm), [], []
    for size in () if oracle_only else (2_000, 8_000):
        n_known = size // 20; common = warm[order[:size - n_known]]
        refs = {'R0': np.vstack([common, warm[order[size - n_known:size]]]), 'R1': np.vstack([common, known[:n_known]])}
        for rname, ref in refs.items():
            ks, fit = KS(ref), mm.fit(ref)
            score = {'ks': lambda W: float(ks.per_feature(W).mean()), 'mmd': lambda W: mm.score(fit, W)}
            if size == WIN:
                score['c2st'] = lambda W: c2st(ref, W, folds)
            for d, fn in score.items():
                tau = max(max(map(fn, cal)), float(np.quantile([fn(w) for w in rnd], 0.999)))
                q, c = [fn(w) for w in quiet], [fn(w) for w in ctrl]
                for k in FAMILIES:
                    r = [fn(w) for w in real[k]]
                    rows.append(dict(variation=variation, stream=s, size=size, reference=rname, detector=d, family=k,
                                     real=pair2(r, tau), control=pair2(c, tau), quiet_exceed=np.mean(np.array(q) > tau),
                                     control_exceed=np.mean(np.array(c) > tau), paired_higher=np.mean((np.array(r) > np.array(c)) + 0.5 * (np.array(r) == np.array(c))),
                                     rise=np.median(np.array(r) - c), gap=np.median(tau - np.array(c))))
                if d != 'c2st':                                      # after an alarm the reference is one 2,000-row window
                    if d == 'ks':
                        k2 = KS(quiet[0]); after = [float(k2.per_feature(w).mean()) for w in quiet[1:]]
                    else:
                        f2 = mm.fit(quiet[0]); after = [mm.score(f2, w) for w in quiet[1:]]
                    upd.append(dict(variation=variation, stream=s, size=size, reference=rname, detector=d,
                                    before=np.mean(np.array(q[1:]) > tau), after=np.mean(np.array(after) > tau),
                                    score_before=np.median(q[1:]), score_after=np.median(after), tau=tau))
    free = order[2_000:]                                              # benign rows outside the 2,000-row references
    base = np.vstack([warm[free[:4_000]], family(rng, 500, 'seen')])  # known rows used nowhere else
    for k in FAMILIES:
        fl = {}
        for f in (0, 1):                                              # model f scores windows of parity f only
            m = hgb(np.vstack([base] + [nov[k][t] for t in range(10) if t % 2 != f]), np.r_[np.zeros(4_500), np.ones(500)], None)
            share = lambda L: np.array([(m.predict_proba(w)[:, 1] >= 0.5).mean() for w in L])
            fl[f] = {n: share(L) for n, L in dict(cal=cal, rnd=rnd, real=real[k], ctrl=ctrl, quiet=quiet).items()}
        taus = np.array([max(0.005, fl[f]['cal'].max(), np.quantile(fl[f]['rnd'], 0.999)) for f in (0, 1)])
        par = np.arange(10) % 2; pick = lambda n: np.where(par == 0, fl[0][n], fl[1][n]); tau = taus[par]
        r, c, q = pick('real'), pick('ctrl'), pick('quiet')
        rows.append(dict(variation=variation, stream=s, size=0, reference='-', detector='oracle', family=k, real=pair2(r, tau),
                         control=pair2(c, tau), quiet_exceed=(q > tau).mean(), control_exceed=(c > tau).mean(),
                         paired_higher=((r > c) + 0.5 * (r == c)).mean(), rise=np.median(r - c), gap=np.median(tau - c)))
    return rows, upd


if __name__ == '__main__':
    with Pool(4) as p:
        res = p.map(one, [(v, s, '--oracle' in sys.argv) for s in range(STREAMS) for v in (0.0, 0.15)], chunksize=1)
    D = pd.DataFrame([r for a, _ in res for r in a]); U = pd.DataFrame([r for _, b in res for r in b])
    G = D.groupby(['variation', 'detector', 'size', 'reference', 'family'], sort=False).agg(
        events=('real', 'size'), real=('real', 'sum'), control=('control', 'sum'), quiet_exceed=('quiet_exceed', 'mean'),
        control_exceed=('control_exceed', 'mean'), paired_higher=('paired_higher', 'mean'), rise=('rise', 'median'),
        gap=('gap', 'median')).reset_index()
    if '--oracle' in sys.argv:
        old = pd.read_csv('design/limits_48b.csv'); G = pd.concat([old[old.detector != 'oracle'], G])
        G.sort_values('variation', kind='stable').to_csv('design/limits_48b.csv', index=False, float_format='%.5f')
        print(G[G.detector == 'oracle'].to_string()); sys.exit()
    H = U.groupby(['variation', 'detector', 'size', 'reference'], sort=False)[['before', 'after', 'score_before', 'score_after', 'tau']].mean().reset_index()
    G.to_csv('design/limits_48b.csv', index=False, float_format='%.5f'); H.to_csv('design/limits_48b_update.csv', index=False, float_format='%.5f')
    print(G.to_string()); print(H.to_string())
