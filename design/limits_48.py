"""Design simulation for notebook 48 (SYNTHETIC DATA ONLY; no dataset of the paper is read).

Questions: (1) do the "family share" limits stated in PLAN_48 hold numerically for KS, MMD and a classifier-based test?
(2) which score of the classifier-based test, and which reference, can show a new family that is 5% of a window when
benign traffic itself varies between windows? Settings are fixed from this file, before any real window is scored.

Synthetic streams: 40 features driven by 8 common factors. Benign blocks differ by a random shift of the factor means
(sd = variation). Seen family: 6 features shifted. New families: `separate` = 6 other features shifted; `joint` =
benign-like single features whose dependence is broken; `near` = seen family plus a small extra shift.
Run: python design/limits_48.py  -> design/limits_48.csv, design/limits_48_bounds.csv
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
from itertools import product
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

P, F, WIN, N_RANDOM, STREAMS = 40, 8, 2_000, 60, 6
A = np.random.default_rng(7).normal(size=(F, P)) * 0.6
FAMILIES = ('separate', 'joint', 'near')


def benign(rng, n, variation):
    return (rng.normal(size=(n, F)) + variation * rng.normal(size=F)) @ A + 0.6 * rng.normal(size=(n, P))


def family(rng, n, kind):
    if kind == 'joint':
        return rng.normal(size=(n, P)) * np.sqrt((A ** 2).sum(0) + 0.36)
    x = benign(rng, n, 0)
    x[:, 6:12] += 0 if kind == 'separate' else 4
    if kind == 'separate':
        x[:, 20:26] += 4
    if kind == 'near':
        x[:, 30:33] += 1
    return x


# ------------------------------------------------------------------ scores (all on ranks against the reference)
class KS:
    def __init__(self, ref): self.r = np.sort(ref, 0)

    def per_feature(self, W):
        W = np.sort(W, 0); out = []
        for j in range(W.shape[1]):
            v = np.concatenate([self.r[:, j], W[:, j]])
            out.append(np.abs(np.searchsorted(self.r[:, j], v, 'right') / len(self.r)
                              - np.searchsorted(W[:, j], v, 'right') / len(W)).max())
        return np.array(out)


def ranks(ref_sorted, X):
    n = len(ref_sorted)
    return np.column_stack([(np.searchsorted(ref_sorted[:, j], X[:, j], 'left')
                             + np.searchsorted(ref_sorted[:, j], X[:, j], 'right')) / (2 * n) for j in range(X.shape[1])])


def sqd(a, b):
    return np.maximum((a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T, 0)


class MMD:
    """Biased (V-statistic) MMD, square root; mean of Gaussian kernels at 0.5, 1 and 2 times the median distance. Uses
    4,000 reference rows here to save time."""

    def __init__(self, ref):
        self.s = np.sort(ref, 0); self.R = ranks(self.s, ref).astype(np.float32)
        d = sqd(self.R[:1000], self.R[1000:2000]); self.h = [np.median(d) * m ** 2 for m in (0.5, 1, 2)]
        self.rr = np.mean([self.k(self.R[i:i + 2000], self.R).mean() for i in range(0, len(self.R) // 2000 * 2000, 2000)])

    def k(self, a, b):
        d = sqd(a, b); return sum(np.exp(-d / (2 * h)) for h in self.h) / len(self.h)

    def score(self, W):
        w = ranks(self.s, W).astype(np.float32)
        return float(np.sqrt(max(0, self.k(w, w).mean() - 2 * self.k(w, self.R).mean() + self.rr)))

    def between(self, U, V):
        u, v = (ranks(self.s, x).astype(np.float32) for x in (U, V))
        return float(np.sqrt(max(0, self.k(u, u).mean() - 2 * self.k(u, v).mean() + self.k(v, v).mean())))


def hgb(X, y, w):
    return HistGradientBoostingClassifier(max_iter=50, max_leaf_nodes=15, min_samples_leaf=20, early_stopping=False,
                                          random_state=0).fit(X, y, sample_weight=w)


def auc_ks(sr, sw):
    r = np.sort(sr); lo, hi = np.searchsorted(r, sw, 'left'), np.searchsorted(r, sw, 'right')
    v = np.concatenate([sr, sw]); s = np.sort(sw)
    ks = np.abs(np.searchsorted(r, v, 'right') / len(r) - np.searchsorted(s, v, 'right') / len(s)).max()
    return float((lo + hi).mean() / (2 * len(r))), float(ks)


class C2ST:
    """Two-fold cross-fitted classifier, window against 4,000 fixed reference rows. Returns held-out AUC and the KS
    distance between held-out scores of the reference and of the window, each averaged over the folds."""

    def __init__(self, ref, rng): self.R = ref[rng.permutation(len(ref))[:4000]]

    def score(self, W, also=None):
        n, m = len(self.R), len(W); fr, fw = np.arange(n) % 2, np.arange(m) % 2; out, alt = [], []
        for f in (0, 1):
            Xt = np.vstack([self.R[fr != f], W[fw != f]]); y = np.r_[np.zeros((fr != f).sum()), np.ones((fw != f).sum())]
            c = hgb(Xt, y, np.where(y == 1, (y == 0).sum() / (y == 1).sum(), 1.0))
            pr = c.predict_proba(self.R[fr == f])[:, 1]
            out.append(auc_ks(pr, c.predict_proba(W[fw == f])[:, 1]))
            if also is not None:
                alt.append(auc_ks(pr, c.predict_proba(also[fw == f])[:, 1]))
        return np.mean(out, 0) if also is None else (np.mean(out, 0), np.mean(alt, 0))


# ------------------------------------------------------------------ one synthetic stream
def one(args):
    variation, share, s = args
    rng = np.random.default_rng([48, int(100 * variation), int(100 * share), s])
    na = int(share * WIN); nb = WIN - na
    warm = np.vstack([benign(rng, 2_000, variation) for _ in range(5)])
    pool = np.vstack([benign(rng, 2_000, variation) for _ in range(6)])
    seen_ref, seen_cal = family(rng, int(share / (1 - share) * 10_000), 'seen'), family(rng, 2 * na, 'seen')
    mix = lambda b, a: np.vstack([b, a])[np.random.default_rng(1).permutation(WIN)]
    cal = [mix(pool[i * nb:(i + 1) * nb], seen_cal[rng.permutation(len(seen_cal))[:na]]) for i in range(len(pool) // nb)]
    rnd = [mix(pool[rng.choice(len(pool), nb, False)], seen_cal[rng.choice(len(seen_cal), na, False)]) for _ in range(N_RANDOM)]
    quiet = [mix(benign(rng, nb, variation), family(rng, na, 'seen')) for _ in range(10)]
    B = [benign(rng, nb, variation) for _ in range(10)]
    S_ = [family(rng, na, 'seen') for _ in range(10)]; N_ = {k: [family(rng, na, k) for _ in range(10)] for k in FAMILIES}
    ctrl = [mix(b, a) for b, a in zip(B, S_)]; real = {k: [mix(b, a) for b, a in zip(B, N_[k])] for k in FAMILIES}
    rows, bounds = [], []
    for rname, ref in (('benign', warm), ('benign + seen', np.vstack([warm, seen_ref]))):
        ref = ref[rng.permutation(len(ref))]; ks, mm, c2 = KS(ref), MMD(ref[:4000]), C2ST(ref, rng)

        def score(W):
            f = ks.per_feature(W); a, k = c2.score(W)
            return dict(ks_mean=f.mean(), ks_max=f.max(), mmd=mm.score(W), c2st_auc=a, c2st_ks=k)
        T = lambda L: pd.DataFrame([score(w) for w in L])
        c, r, q, ct = T(cal), T(rnd), T(quiet), T(ctrl)
        tau = np.maximum(c.max(), r.quantile(0.999))
        for k in FAMILIES:
            re = T(real[k])
            hit = lambda D: ((D > tau) & (D.shift() > tau)).any()
            for d in tau.index:
                rows.append(dict(variation=variation, share=share, stream=s, reference=rname, family=k, detector=d,
                                 real=bool(hit(re)[d]), control=bool(hit(ct)[d]), quiet=bool(hit(q)[d]),
                                 rise=float((re[d] - ct[d]).median()), gap=float((tau[d] - ct[d]).median()),
                                 noise=float(q[d].std())))
            for t in range(3):
                W, C = real[k][t], ctrl[t]
                (a1, k1), (a0, k0) = c2.score(W, also=C)
                bounds.append(dict(share=share, family=k, reference=rname,
                                   mmd_slack=mm.score(C) + mm.between(W, C) - mm.score(W), mmd_ceiling=mm.between(W, C),
                                   ks_slack=ks.per_feature(C).mean() + KS(C).per_feature(W).mean() - ks.per_feature(W).mean(),
                                   auc_family_part=a1 - a0, ks_family_part=k1 - k0))
    # oracle: knows the new family; trained on even windows' rows for odd windows and the other way round
    for k in FAMILIES:
        base = np.vstack([warm[:4000], seen_ref[:500]]); sc = {}
        m = {}
        for f in (0, 1):
            nov = np.vstack([N_[k][t] for t in range(10) if t % 2 != f])
            y = np.r_[np.zeros(len(base)), np.ones(len(nov))]
            m[f] = hgb(np.vstack([base, nov]), y, np.ones(len(y)))
        flag = lambda L: np.array([(m[t % 2].predict_proba(w)[:, 1] > 0.5).mean() for t, w in enumerate(L)])
        tau = max(flag(cal).max(), np.quantile(flag(rnd), 0.999)); hit = lambda v: bool(((v[1:] > tau) & (v[:-1] > tau)).any())
        r_, c_, q_ = flag(real[k]), flag(ctrl), flag(quiet)
        rows.append(dict(variation=variation, share=share, stream=s, reference='knows the family', family=k, detector='oracle',
                         real=hit(r_), control=hit(c_), quiet=hit(q_), rise=float(np.median(r_ - c_)),
                         gap=float(np.median(tau - c_)), noise=float(q_.std())))
    return rows, bounds


if __name__ == '__main__':
    jobs = [(v, p, s) for (v, p), s in product(((0.0, 0.05), (0.15, 0.05), (0.15, 0.20)), range(STREAMS))]
    with Pool(4) as p:
        res = p.map(one, jobs, chunksize=1)
    D = pd.DataFrame([r for a, _ in res for r in a]); B = pd.DataFrame([r for _, b in res for r in b])
    G = D.groupby(['variation', 'share', 'reference', 'detector', 'family'], sort=False).agg(
        events=('real', 'size'), real=('real', 'sum'), control=('control', 'sum'), quiet=('quiet', 'sum'), rise=('rise', 'median'),
        gap=('gap', 'median'), noise=('noise', 'median')).reset_index()
    G.to_csv('design/limits_48.csv', index=False, float_format='%.5f')
    H = B.groupby(['share', 'reference', 'family']).agg(['min', 'max']); H.columns = ['_'.join(c) for c in H.columns]
    H.reset_index().to_csv('design/limits_48_bounds.csv', index=False, float_format='%.5f')
    print(H.T.to_string()); print(G.to_string())
