"""Can a delayed-error trigger work at 5% attacks? (design/PLAN_73_77.md, notebook 74). Synthetic errors only.

Each window delivers m monitored labels. A miss costs 1 and a false alarm 0.1 (10:1, scaled to [0, 1] as ADWIN needs).
Before arrival: misses 1% of attacks. After arrival at window 10 the share of missed attacks is `missed`. False alarms:
`fa` of benign rows all the time. ADWIN of the river package, clock=1. A 'detection' is an alarm in windows 10-19.
Usage: python adwin_74.py out.csv
"""
import itertools, sys
import numpy as np, pandas as pd
from river.drift import ADWIN

def stream(rng, m, missed, fa, delta, prevalence=0.05, quiet=10, drift=10):
    det, alarms = ADWIN(delta=delta, clock=1), []
    for w in range(quiet + drift):
        att = rng.random(m) < prevalence; miss = rng.random(m) < (missed if w >= quiet else 0.01); wrong = rng.random(m) < fa
        for x in np.where(att, miss * 1.0, wrong * 0.1):
            before = det.estimation; det.update(float(x))
            if det.drift_detected and det.estimation > before:     # only a rise of the error counts
                alarms.append(w); break
    return alarms
rows, rng = [], np.random.default_rng(74)
for m, missed, fa, delta in itertools.product((25, 34, 50, 75, 100), (0.01, 0.4, 0.8), (0.0, 0.02), (0.002, 0.05, 0.2)):
    a = [stream(rng, m, missed, fa, delta) for _ in range(400)]
    first = [min([w for w in x if w >= 10], default=None) for x in a]; hit = [f - 10 for f in first if f is not None]
    rows.append(dict(labels_per_window=m, labels_in_30_windows=30 * m, missed_after_arrival=missed, false_alarm_rate=fa, delta=delta,
                     alarm_in_quiet=np.mean([any(w < 10 for w in x) for x in a]), detected=len(hit) / 400, median_delay=np.median(hit) if hit else np.nan))
D = pd.DataFrame(rows); D.to_csv(sys.argv[1], index=False)
print(D[D.false_alarm_rate == 0.0].round(2).to_string(index=False)); print(D[(D.false_alarm_rate > 0) & (D.missed_after_arrival == 0.8)].round(2).to_string(index=False))
