"""Synthetic data in notebook 42's stream-index format, for code tests only (never for results)."""
import numpy as np, pandas as pd


def make(seed=0, p=12, short_b3=None, extra_benign=2_000, strength=2.5):
    """5 streams; stream s: seen 'seen', novel A 'a{s}', novel B 'b{s}' (2,500 rows each unless short_b3)."""
    rng = np.random.default_rng(seed)
    L = 67_000 + extra_benign
    fams = {'benign': 5 * L + 12_000, 'seen': 5 * 2_000 + 11_000}
    for s in range(5):
        fams[f'a{s}'] = 2_500; fams[f'b{s}'] = short_b3 if (s == 3 and short_b3) else 2_500
    X, F = [], []
    for i, (f, n) in enumerate(fams.items()):
        mu = np.zeros(p)
        if f == 'seen':
            mu[0] = 1.5                                   # seen family: one feature
        elif f != 'benign':
            mu[:] = strength if f.startswith('a') else -strength    # novel families: every feature, so T1 can fire
        X.append(rng.normal(mu, 1, (n, p)).astype(np.float32)); F += [f] * n
    X = np.vstack(X); F = np.array(F)
    X[rng.random(X.shape) < 1e-4] = np.nan
    ben = np.flatnonzero(F == 'benign'); cal = ben[-12_000:]; rest = ben[:-12_000]; Ls = len(rest) // 5
    pools = {f: list(rng.permutation(np.flatnonzero(F == f))) for f in fams if f != 'benign'}
    ptr = {f: 0 for f in pools}
    def take(f, n):
        out = pools[f][ptr[f]:ptr[f] + n]; ptr[f] += n; return np.array(out)
    recs = [pd.DataFrame(dict(stream=-1, segment='calibration', window=-1, row=cal, family='benign'))]
    for s in range(5):
        seen, a, b = 'seen', f'a{s}', f'b{s}'
        bb = rest[s * Ls: s * Ls + 67_000]; sr = take(seen, 2_000); ar = take(a, 1_000); br = take(b, 1_000)
        recs.append(pd.DataFrame(dict(stream=s, segment='warmup', window=-1, row=np.r_[bb[:10_000], sr[:1_000]],
                                      family=['benign'] * 10_000 + [seen] * 1_000)))
        bw = bb[10_000:].reshape(30, 1_900)
        for w in range(30):
            if w < 10:
                seg, af, ar_ = 'quiet', seen, sr[1_000 + w * 100: 1_100 + w * 100]
            else:
                d = w - 10; seg = 'drift'; af, src = (a, ar) if d < 10 else (b, br); j = d % 10
                ar_ = src[j * 100:(j + 1) * 100]
            recs.append(pd.DataFrame(dict(stream=s, segment=seg, window=w, row=np.r_[bw[w], ar_],
                                          family=['benign'] * 1_900 + [af] * 100)).sample(frac=1, random_state=w))
    S = pd.concat(recs, ignore_index=True); S['attack'] = S.family != 'benign'
    return X, F, S
