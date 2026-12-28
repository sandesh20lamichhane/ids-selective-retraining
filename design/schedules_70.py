"""Schedules for PLAN_70, part 70A. No data are used. Run from the repository root: python design/schedules_70.py

Offsets: the matched schedule for n purchases, moved as a whole to every position at which all purchases are in windows 0 to 28.
Random: for each stream, 20 different schedules of n distinct windows from 0 to 28 (n = 2 to 5), seed 7000 + 10 * dataset + stream.
Coverage: attack rows of the new families, in windows after a purchase whose window contained the same family. The sudden
streams have 1,000 rows of A (windows 10-19) and 1,000 of B (20-29).
"""
import numpy as np
import pandas as pd

DATASETS = ('unsw_nb15_full', 'ton_iot_full', 'cicids2017', 'cse_cic_ids2018', 'ctu_13', '5g_nidd', 'kitsune', 'n_baiot')
FIXED, N_RANDOM = (4, 10, 16, 22, 28), 20


def matched(n):
    return tuple(int(round((j + 1) * 30 / (n + 1))) - 1 for j in range(n))


def offsets(w):
    return [tuple(v + s for v in w) for s in range(-w[0], 28 - w[-1] + 1)]


def random_schedules(dataset, stream):
    rng = np.random.default_rng(7000 + 10 * dataset + stream); out = {}
    for n in range(2, 6):
        got = []
        while len(got) < N_RANDOM:
            w = tuple(sorted(int(v) for v in rng.choice(29, size=n, replace=False)))
            if w not in got:
                got.append(w)
        out[n] = got
    return out


def coverage(w, sudden=((10, 20), (20, 30))):
    """New-family rows (100 per window) that come after a purchase containing their family."""
    total = 0
    for a, b in sudden:
        first = [v for v in w if a <= v < b]
        total += 100 * (b - 1 - first[0]) if first else 0
    return total


if __name__ == '__main__':
    rows = []
    for n in range(1, 6):
        for w in offsets(matched(n)):
            rows.append(dict(kind='offset', dataset='all', stream='all', purchases=n, windows=str(list(w)), shift=w[0] - matched(n)[0], coverage=coverage(w)))
    for w in offsets(FIXED):
        rows.append(dict(kind='fixed schedule, shifted', dataset='all', stream='all', purchases=5, windows=str(list(w)), shift=w[0] - 4, coverage=coverage(w)))
    models = []
    for i, ds in enumerate(DATASETS):
        for s in range(5):
            r = random_schedules(i, s); every = [w for n in range(1, 6) for w in offsets(matched(n))] + offsets(FIXED) + [w for v in r.values() for w in v]
            models.append(len({w[:k] for w in every for k in range(len(w) + 1)}))
            rows += [dict(kind='random', dataset=ds, stream=s, purchases=n, windows=str(list(w)), shift='', coverage=coverage(w)) for n, v in r.items() for w in v]
    T = pd.DataFrame(rows); T.to_csv('design/schedules_70.csv', index=False)
    print(T.groupby(['kind', 'purchases']).coverage.agg(['size', 'min', 'median', 'mean', 'max']).round(0))
    print('matched schedules:', {str(matched(n)): coverage(matched(n)) for n in range(1, 6)}, '| fixed', coverage(FIXED))
    for n in range(1, 6):
        c = [coverage(w) for w in offsets(matched(n))]; print(n, 'offsets with less coverage than the matched schedule:', sum(x < coverage(matched(n)) for x in c), 'of', len(c))
    print('models per stream', min(models), 'to', max(models), '| all streams', sum(models))
