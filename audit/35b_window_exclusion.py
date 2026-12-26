"""35B: checks on notebook 35's per-window output.

Counts budgeted-policy wins over sliding retraining when the first k drift
windows are excluded (k = 0, 1, 2), recall and FPR by breadth with and without
the first drift window, sliding versus frozen without the first drift window,
attack prevalence and number of drift windows per breadth.

Usage: python 35b_window_exclusion.py results/35 audit/35b_window_exclusion.txt
"""
import sys
from pathlib import Path
import pandas as pd

d = Path(sys.argv[1])
W = pd.read_csv(d / '35_per_window.csv'); C = pd.read_json(d / '35_cells.json')
D = W[W.drift].merge(C[['seed', 'breadth', 'onset', 'n_drift']], on=['seed', 'breadth'])
rec = lambda g: g.tp.sum() / (g.tp.sum() + g.fn.sum())
fpr = lambda g: g.fp.sum() / (g.fp.sum() + g.tn.sum())
lines = []
for k in (0, 1, 2):
    r = D[D.window >= D.onset + k].groupby(['seed', 'breadth', 'policy']).apply(rec).unstack()
    lines.append(f"exclude first {k} drift windows: trig250 > sliding {int((r.trig250 > r.sliding).sum())}/12, "
                 f"trig2500 > sliding {int((r.trig2500 > r.sliding).sum())}/12, sliding > frozen {int((r.sliding > r.frozen).sum())}/12")
o = D[D.window == D.onset].groupby('policy').apply(rec)
lines.append('recall on the first drift window: ' + ', '.join(f'{p} {v:.3f}' for p, v in o.items()))
fr = D[D.policy == 'frozen'].groupby('breadth').apply(lambda g: g.n_attack.sum() / g.n.sum())
lines.append('attack prevalence in drift windows by breadth: ' + ', '.join(f'{b}: {v:.3f}' for b, v in fr.items()))
lines.append('drift windows by breadth: ' + ', '.join(f'{b}: {v}' for b, v in C.groupby('breadth').n_drift.first().items()))
for name, sub in (('all drift windows', D), ('without the first drift window', D[D.window > D.onset])):
    t = sub.groupby(['breadth', 'policy']).apply(lambda g: pd.Series(dict(recall=rec(g), fpr=fpr(g)))).unstack().round(3)
    lines.append(f'\nrecall and FPR, {name} (pooled over seeds):\n{t.to_string()}')
Path(sys.argv[2]).write_text('\n'.join(lines) + '\n'); print('\n'.join(lines))
