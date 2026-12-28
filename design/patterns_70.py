"""Row selection for the gradual and recurring streams of PLAN_70, and what each purchase contains. No data are used.
Run from the repository root: python design/patterns_70.py

Every monitored window has 1,900 benign rows and 100 attack slots. Slot j is the j-th attack row of the window in the stored
order of notebook 42 (results/42/streams). Slots 0-99 keep their positions in the window, and benign rows are never touched.
Sources of a slot, always the same slot j of a source window:
  own      the row that the original (sudden) stream has in that window
  control  the known-family row that the matched control of notebook 45 has in that window
The rule is deterministic. No random number is drawn for the construction.
"""
import numpy as np
import pandas as pd

from schedules_70 import DATASETS, FIXED, matched, offsets, random_schedules

PATTERNS, SLOTS, WIN, LABELS = ('sudden', 'gradual', 'recurring'), 100, 2_000, 500
SEED_42 = 37                                           # window shuffle of notebook 42: seed 37 + 1000 * stream + window


def sources(pattern):
    """{window: [(first slot, one past the last slot, family, 'own' or 'control', source window)]} for windows 10-29."""
    out = {}
    for j in range(10):
        a, b, n = 10 + j, 20 + j, 10 * (j + 1)
        if pattern == 'sudden':
            out[a], out[b] = [(0, 100, 'A', 'own', a)], [(0, 100, 'B', 'own', b)]
        elif pattern == 'gradual':                     # the A rows left over in window 10+j are the A rows of window 20+j
            out[a] = [(0, n, 'A', 'own', a), (n, 100, 'known', 'control', a)]
            out[b] = [(0, n, 'B', 'own', b), (n, 100, 'A', 'own', a)]
        else:                                          # the attack rows of windows 15-19 and 20-24 change places
            out[a] = [(0, 100, 'A', 'own', a) if j < 5 else (0, 100, 'B', 'own', a + 5)]
            out[b] = [(0, 100, 'A', 'own', b - 5) if j < 5 else (0, 100, 'B', 'own', b)]
    return {t: [x for x in out[t] if x[1] > x[0]] for t in sorted(out)}


def build(pattern, own, control):
    """own, control: {window: 100 row numbers in slot order}, windows 10-29. Returns the same for the pattern, and the families."""
    rows, fam = {}, {}
    for t, parts in sources(pattern).items():
        rows[t] = np.concatenate([(own if src == 'own' else control)[w][i:k] for i, k, _, src, w in parts])
        fam[t] = np.concatenate([np.full(k - i, f, dtype=object) for i, k, f, _, _ in parts])
        assert len(rows[t]) == SLOTS
    return rows, fam


def attack_positions(stream, window):
    """Positions of slots 0-99 in the shuffled window, as notebook 42 stored it (benign rows first, then attacks, shuffled)."""
    order = pd.DataFrame({'r': np.arange(WIN)}).sample(frac=1.0, random_state=SEED_42 + 1000 * stream + window).r.to_numpy()
    return np.flatnonzero(order >= WIN - SLOTS)


def composition(pattern, schedule, dataset, stream, fam, pos):
    """Purchased rows by class for every purchase, with the row draw of notebook 45 (seed 4500 + 10 * dataset + stream)."""
    rng = np.random.default_rng(4500 + 10 * dataset + stream); out = []
    for k, t in enumerate(schedule):
        bought = np.isin(pos[stream, t], rng.choice(WIN, size=LABELS, replace=False)); f = fam[pattern].get(t, np.full(SLOTS, 'known', dtype=object))[bought]
        n = {c: int((f == c).sum()) for c in ('known', 'A', 'B')}
        new = 'none' if t < 10 else 'A' if (t < 20 if pattern != 'recurring' else t // 5 % 2 == 0) else 'B'
        out.append(dict(pattern=pattern, dataset=DATASETS[dataset], stream=stream, schedule=str(list(schedule)), purchase=k + 1, window=t, arriving=new,
                        benign=LABELS - int(bought.sum()), **n, arriving_rows=n.get(new, np.nan)))
    return out


if __name__ == '__main__':
    rows = [dict(pattern=p, window=t, first_slot=i, last_slot=k - 1, rows=k - i, family=f, source=s, source_window=w)
            for p in PATTERNS for t, parts in sources(p).items() for i, k, f, s, w in parts]
    T = pd.DataFrame(rows); T.to_csv('design/patterns_70.csv', index=False)
    print(T.groupby(['pattern', 'family']).rows.sum().unstack(fill_value=0))
    # symbolic rows: every own and control row has its own number, so reuse would be seen
    own, control = {t: np.arange(100) + 100 * t for t in range(10, 30)}, {t: np.arange(100) + 100 * t + 10_000 for t in range(10, 30)}
    fam = {}
    for p in PATTERNS:
        r, fam[p] = build(p, own, control); allr = np.concatenate(list(r.values())); assert len(np.unique(allr)) == 2_000, p
        for t in r:                                    # the family follows from the row number
            assert all((f == 'known') if x >= 10_000 else (f == ('A' if x < 2_000 else 'B')) for x, f in zip(r[t], fam[p][t]))
    assert all((build('sudden', own, control)[0][t] == own[t]).all() for t in own)
    pos = {(s, t): attack_positions(s, t) for s in range(5) for t in range(30)}
    C = []
    for i in range(len(DATASETS)):
        for s in range(5):
            R = random_schedules(i, s); every = sorted({w for n in range(1, 6) for w in offsets(matched(n)) + R.get(n, [])} | set(offsets(FIXED)))
            C += [x for p in PATTERNS for w in every for x in composition(p, w, i, s, fam, pos)]
    C = pd.DataFrame(C); C['attacks'] = C[['known', 'A', 'B']].sum(axis=1)
    print('\nattack rows in one purchase, all schedules:', C.attacks.describe()[['min', 'mean', 'max']].round(1).to_dict())
    F = C[C.schedule == str(list(FIXED))]
    print('\nfixed schedule, 40 streams, mean rows bought'); print(F.groupby(['pattern', 'purchase', 'window', 'arriving'])[['benign', 'known', 'A', 'B']].mean().round(1))
    G = C[C.arriving != 'none']; G = G.assign(absent=G.arriving_rows == 0)
    print('\npurchases without a single row of the arriving family'); print(G.groupby(['pattern', 'window']).absent.agg(['size', 'sum', 'mean']).query('sum > 0').round(3))
    A = F[(F.pattern == 'gradual') & F.window.isin([10, 22])]; print(A.groupby('window').arriving_rows.agg(['min', 'mean', 'max', lambda v: (v == 0).sum()]))
