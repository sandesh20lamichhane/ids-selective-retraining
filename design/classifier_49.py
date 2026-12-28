"""Synthetic check for PLAN_49: can gradient boosting learn a new family from the few attack rows of a purchase?

A 500-label purchase at 5% attacks holds about 25 attack rows. Gradient boosting needs 20 rows per leaf by default, the
random forest needs 1. No real data are used. Run from the repository root: python design/classifier_49.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

P, INFORMATIVE = 60, 5


def models(leaf):
    if leaf == 'RF':
        return RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
    return HistGradientBoostingClassifier(max_iter=100, min_samples_leaf=leaf, early_stopping=False, random_state=42)


def draw(rng, n, kind, shift):
    X = rng.normal(size=(n, P))
    X[:, 0] = np.exp(X[:, 0])
    if kind == 'known':
        X[:, 1:1 + INFORMATIVE] += 3.0
    if kind == 'new':
        X[:, 10:10 + INFORMATIVE] += shift
    return X


rows = []
for shift in (1.5, 2.0, 3.0):
    for rep in range(8):
        rng = np.random.default_rng(1000 * rep + int(10 * shift))
        X = np.r_[draw(rng, 10_000, 'benign', 0), draw(rng, 1_000, 'known', 0)]
        y = np.r_[np.zeros(10_000), np.ones(1_000)]
        test = np.r_[draw(rng, 19_000, 'benign', 0), draw(rng, 1_000, 'new', shift)]
        for purchases in (0, 1, 2, 5):
            Xt, yt = X, y
            for _ in range(purchases):
                k = rng.binomial(500, 0.05)
                Xt = np.r_[Xt, draw(rng, 500 - k, 'benign', 0), draw(rng, k, 'new', shift)]
                yt = np.r_[yt, np.zeros(500 - k), np.ones(k)]
            for leaf in ('RF', 20, 5):
                p = models(leaf).fit(Xt, yt).predict(test)
                rows.append(dict(shift=shift, purchases=purchases, model='RF' if leaf == 'RF' else f'HGB leaf {leaf}',
                                 recall_new=p[19_000:].mean(), false_per_10k=1e4 * p[:19_000].mean(),
                                 error=(10 * (1 - p[19_000:]).sum() + p[:19_000].sum()) / 20_000))
t = pd.DataFrame(rows).groupby(['shift', 'purchases', 'model']).mean().round(4).reset_index()
t.to_csv('design/classifier_49.csv', index=False)
print(t.pivot_table(index=['shift', 'purchases'], columns='model', values=['recall_new', 'error']).to_string())
