"""Arrival layouts of notebook 75 (design/PLAN_73_77.md). Counts only.

A stream has 30 windows: 10 with the known family (K), 10 with A, 10 with B. A layout (q, g) is q K-windows, A, g K-windows, B,
10 - q - g K-windows. (10, 0) is the original stream. q = 2..10. Twenty layouts per stream are drawn without repeats and without the
original, 1 to 10 for the run and 11 to 20 for the one possible extension (section 3 of the plan): q uniform on 2..10, then g uniform on 0..10 - q, again if already drawn. Generator: default_rng(75000 + 10 i + s).
Usage: python layouts_75.py out.csv
"""
import sys
import numpy as np, pandas as pd
ALL = [(q, g) for q in range(2, 11) for g in range(11 - q)]

def windows(q, g):
    return ['K'] * q + ['A'] * 10 + ['K'] * g + ['B'] * 10 + ['K'] * (10 - q - g)

def draw(i, s, n=20):
    rng, out = np.random.default_rng(75_000 + 10 * i + s), []
    while len(out) < n:
        q = int(rng.integers(2, 11)); g = int(rng.integers(0, 11 - q))
        if (q, g) != (10, 0) and (q, g) not in out:
            out.append((q, g))
    return out

if __name__ == '__main__':
    assert len(ALL) == 45 and all(len(windows(*x)) == 30 and windows(*x).count('A') == windows(*x).count('B') == 10 for x in ALL)
    D = pd.DataFrame([dict(dataset_index=i, stream=s, replicate=r, first_window_A=q, first_window_B=q + 10 + g, known_after_B=10 - q - g)
                      for i in range(8) for s in range(5) for r, (q, g) in enumerate(draw(i, s), 1)])
    D.insert(3, 'use', np.where(D.replicate <= 10, 'run', 'extension'))
    D.to_csv(sys.argv[1], index=False)
    print(len(ALL), 'layouts;', len(D), 'drawn;'); print(D[['first_window_A', 'first_window_B', 'known_after_B']].describe().round(1).to_string())
    for t in ('A', 'B'):
        print(t, D['first_window_' + t].value_counts().sort_index().to_dict())
