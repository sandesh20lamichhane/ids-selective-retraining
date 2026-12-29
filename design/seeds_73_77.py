"""Seed list of notebooks 73 to 76 (design/PLAN_73_77.md, section 3). Writes one line per seed; nothing is drawn or trained.

i = dataset (0 unsw_nb15_full, 1 ton_iot_full, 2 cicids2017, 3 cse_cic_ids2018, 4 ctu_13, 5 5g_nidd, 6 kitsune, 7 n_baiot), s = stream 0-4,
r = replicate. Stream seeds are base + 1000 r + 10 i + s, forest seeds base + r (one per replicate, as 42 was one for all streams).
Replicate 0 is the original run (4500 + 10 i + s and forest 42) and keeps its place. Notebook 73 uses replicates 0-9, notebook 75 uses
1-10, and 11-20 are the single possible extension of notebook 75.
Usage: python seeds_73_77.py out.csv
"""
import sys
import pandas as pd
STREAM = {  # name: (notebook, base, first replicate, original seed in replicate 0)
    'labels_73': (73, 7_300_000, 0, True), 'T1_calibration_73': (73, 7_330_000, 0, True),
    'labels_75': (75, 7_500_000, 1, False), 'T1_calibration_75': (75, 7_530_000, 1, False), 'T3_calibration_75': (75, 7_560_000, 1, False),
    'monitoring_75': (75, 7_590_000, 1, False), 'T4_threshold_75': (75, 7_620_000, 1, False),
    'T3_calibration_74': (74, 7_400_000, 0, False), 'monitoring_74': (74, 7_430_000, 0, False), 'T4_threshold_74': (74, 7_460_000, 0, False)}
FOREST = {'forest_73': (73, 7_390_000, 0), 'forest_75': (75, 7_690_000, 1)}
rows = []
for name, (nb, base, first, orig) in STREAM.items():
    for r in ([0] if nb == 74 else range(first, first + (10 if nb == 73 else 20))):
        for i in range(8):
            for s in range(5):
                seed = 4500 + 10 * i + s if orig and r == 0 else base + 1000 * r + 10 * i + s
                rows.append((nb, name, r, 'run' if r < first + 10 else 'extension', i, s, seed))
for name, (nb, base, first) in FOREST.items():
    for r in range(first, first + (10 if nb == 73 else 20)):
        rows.append((nb, name, r, 'run' if r < first + 10 else 'extension', '', '', 42 if nb == 73 and r == 0 else base + r))
for t in range(1, 11):
    rows += [(76, n, t, 'run', '', '', b + t) for n, b in (('labels_76', 7_700_000), ('forest_76', 7_710_000), ('calibration_76', 7_720_000), ('monitoring_76', 7_730_000))]
D = pd.DataFrame(rows, columns='notebook series replicate use dataset_index stream seed'.split())
new = D[D.seed > 5000]
assert new.seed.is_unique and (D[(D.series == 'labels_73') & (D.replicate == 0)].seed == [4500 + 10 * i + s for i in range(8) for s in range(5)]).all()
D.to_csv(sys.argv[1], index=False); print(len(D), 'seeds'); print(D.groupby(['series', 'use']).seed.agg(['size', 'min', 'max']).to_string())
