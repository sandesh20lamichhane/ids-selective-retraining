import sys, pickle, json; sys.path[:0] = ['/tmp/ids-selective-retraining', '/tmp/ids-selective-retraining/design']
from pathlib import Path
import numpy as np, pandas as pd
P = 'MyDrive/PhD_IDS_research/paper2_selective_retraining/results/70'; a, b = Path('/tmp/t70/base') / P, Path('/tmp/t70/intr') / P
def eq(x, y):
    if isinstance(x, dict): return isinstance(y, dict) and list(x) == list(y) and all(k.startswith('seconds') or eq(x[k], y[k]) for k in map(str, x) if k in x) and all(eq(x[k], y[k]) for k in x if not isinstance(k, str))
    if isinstance(x, (list, tuple)): return len(x) == len(y) and all(eq(p, q) for p, q in zip(x, y))
    if isinstance(x, np.ndarray): return np.array_equal(x, y)
    return x == y or (x != x and y != y)
names = sorted(f.name for f in (a / 'checkpoints').glob('*.pkl')); assert len(names) == 120 and names == sorted(f.name for f in (b / 'checkpoints').glob('*.pkl')); bad = []
again = [n for n in names if (a / 'checkpoints' / n).stat().st_ino != (b / 'checkpoints' / n).stat().st_ino]
for f in names:
    x, y = [pickle.loads((r / 'checkpoints' / f).read_bytes()) for r in (a, b)]
    if not (all(x[k] == y[k] for k in ('code', 'plan', 'sklearn')) and eq(x['record'], y['record'])): bad.append(f)
print('records computed again in the interrupted run:', len(again), '| identical records:', 120 - len(bad), '| different:', bad)
fs = sorted(p.name for p in a.glob('*.csv*')); same = [f for f in fs if pd.read_csv(a / f).equals(pd.read_csv(b / f))]; print('identical result files:', len(same), 'of', len(fs), set(fs) - set(same))
m = [{k: v for k, v in json.loads((r / '70_meta.json').read_text()).items() if k != 'seconds'} for r in (a, b)]; print('metadata identical:', m[0] == m[1], '| leftover .tmp:', list((b / 'checkpoints').glob('*.tmp')))
