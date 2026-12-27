"""Builds notebooks/43_pilot.ipynb (Paper 2, notebook 43): feasibility pilot on the CIC-IoT-2023 flood subset.

Usage: python build_nb43.py out.ipynb <code commit>
"""
import json, sys
CODE_COMMIT = sys.argv[2]
assert len(CODE_COMMIT) == 40

cells = []
md = lambda s: cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
code = lambda s: cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r'''
# Notebook 43: feasibility pilot (CIC-IoT-2023 flood subset, a robustness dataset)

This pilot runs the full policy code (`src/paper2/runner.py`, pinned to commit `''' + CODE_COMMIT[:7] + r'''`) on the
5 streams that notebook 42 built for the CIC-IoT-2023 flood subset. That dataset is **not** a primary dataset.
**This is a feasibility check only.** One dataset cannot estimate the spread between datasets, so its result
does not set the sample size or change the design (DESIGN_42.md, section 7).

It checks that:
1. every policy runs end to end on real streams;
2. the trigger fires at least once, and how often it fires falsely in the quiet stretch;
3. triggered, budget-matched periodic and random-time runs spend **exactly** the same labels (asserted), and the
   fixed-schedule periodic baseline (every 6th window, defined in advance) stays within the 2,500 budget;
4. all outcomes in DESIGN_42.md section 4, the unused budget, and the unseen-vector outcomes (rows whose exact
   feature vector is not in the stream's warm-up) can be computed;
5. the runtime fits Colab, with an estimate for the main experiment (notebook 44: 8 datasets x 5 streams);
6. delayed labels (1 window) work (stream 0 only).

Output: `paper2_selective_retraining/results/43/` (`43_per_stream.csv`, `43_per_window.csv`, `43_feasibility.json`).
Runtime: about 15-30 minutes.
''')

code(r'''
import os, sys, json, time, subprocess
from pathlib import Path
import numpy as np, pandas as pd
try:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
except Exception:
    pass
# ---- Drive paths: the only place to change them. ----
MYDRIVE = Path('/content/drive/MyDrive')
THESIS_ROOT = MYDRIVE / 'PhD_IDS_research' / 'shared'
P2 = MYDRIVE / 'PhD_IDS_research' / 'paper2_selective_retraining'
CLEAN = THESIS_ROOT / 'data' / 'clean'
STREAMS = P2 / 'results' / '42' / 'streams'
OUT = P2 / 'results' / '43'; OUT.mkdir(parents=True, exist_ok=True)
CODE_COMMIT = "''' + CODE_COMMIT + r'''"
REPO = Path('/content/ids-selective-retraining') if Path('/content').exists() else Path('/tmp/ids-selective-retraining')
if not REPO.exists():
    subprocess.run(['git', 'clone', '-q', 'https://github.com/sandesh20lamichhane/ids-selective-retraining', str(REPO)], check=True)
subprocess.run(['git', '-C', str(REPO), 'fetch', '-q', 'origin'], check=True)
subprocess.run(['git', '-C', str(REPO), 'checkout', '-q', CODE_COMMIT], check=True)
sys.path.insert(0, str(REPO))
from src.paper2.runner import assemble, run_stream, summarize, run_policy, Detector, calibrate_tau
print('code at', subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip())
SEED, PER_RETRAIN, BUDGET = 43, 500, 2_500
''')

code(r'''
# Same loading as notebook 42 (row positions in the stream index refer to this frame)
key = lambda c: ''.join(ch for ch in str(c).lower() if ch.isalnum())
df = pd.read_parquet(CLEAN / 'cic_iot_2023.parquet')
df = df[df['family'].eq('benign') | df['family'].str.startswith(('ddos', 'dos', 'mirai'))].reset_index(drop=True)
fam = df.pop('family').astype(str).to_numpy()
if 'time' in df:
    df.pop('time')
df = df.drop(columns=[c for c in df.columns if key(c) in {'number', 'weight'}])
assert not any(key(c) in {'number', 'weight'} for c in df.columns)
Xdf = df.apply(pd.to_numeric, errors='coerce').astype('float32').replace([np.inf, -np.inf], np.nan)
H = pd.util.hash_pandas_object(Xdf, index=False).to_numpy()   # same row hash as notebook 42
X = Xdf.to_numpy(); del Xdf
S = pd.read_parquet(STREAMS / 'cic_iot_2023_flood_only.parquet')
assert (fam[S.row.to_numpy()] == S.family.to_numpy()).all(), 'stream index does not match the data'
print(X.shape, 'features; missing values (from inf):', int(np.isnan(X).sum()), '| streams:', sorted(S.stream.unique()))
''')

code(r'''
per_stream, per_window, feas = [], [], dict(streams={})
for s in range(5):
    A = assemble(S, X, fam, s, row_hash=H)
    runs, cal, sec = run_stream(A, seed=SEED + s, per_retrain=PER_RETRAIN, budget=BUDGET)
    feas['streams'][s] = dict(seconds=round(sec, 1), tau=cal['tau_eff'], tau_disjoint=cal['tau_disjoint'],
                              tau_perm=cal['tau_perm'], fires=runs['triggered']['fires'],
                              retrains=runs['triggered']['retrain_windows'],
                              unseen_share=round(float(np.mean(np.concatenate(A['unseen']))), 3))
    for p, r in runs.items():
        row = dict(stream=s, policy=p, retrain_windows=str(r['retrain_windows']), **summarize(r)); per_stream.append(row)
        for w in r['per_window']:
            per_window.append(dict(stream=s, policy=p, **w))
    print(f'stream {s}: {sec:.0f}s | fires {runs["triggered"]["fires"]} | periodic at {runs["periodic"]["retrain_windows"]} '
          f'| labels triggered/periodic/random/fixed {runs["triggered"]["labels"]}/{runs["periodic"]["labels"]}/{runs["random_time"]["labels"]}/{runs["periodic_fixed"]["labels"]}'
          f' | unseen share {feas["streams"][s]["unseen_share"]}')
PS = pd.DataFrame(per_stream); PWn = pd.DataFrame(per_window)
PS.to_csv(OUT / '43_per_stream.csv', index=False); PWn.to_csv(OUT / '43_per_window.csv', index=False)
''')

code(r'''
# Delayed labels (1 window), stream 0 only: the code path works and spends the same labels
A = assemble(S, X, fam, 0, row_hash=H)
runs_d, _, sec_d = run_stream(A, seed=SEED, per_retrain=PER_RETRAIN, budget=BUDGET, delay=1,
                              policies=['triggered', 'periodic'])
print('delay 1, stream 0: triggered retrains at', runs_d['triggered']['retrain_windows'], '| fires', runs_d['triggered']['fires'],
      '| periodic at', runs_d['periodic']['retrain_windows'])
feas['delay_1_stream_0'] = dict(triggered_retrains=runs_d['triggered']['retrain_windows'], seconds=round(sec_d, 1))
''')

code(r'''
# Feasibility verdicts
cols = [c for c in PS.columns if c.startswith(('all_', 'drift_', 'noonset_'))]
ucols = [c for c in PS.columns if c.startswith('unseen_')]
checks = {
    'all policies ran on 5 streams': PS.groupby('policy').size().eq(5).all(),
    'trigger fired in at least one stream': int(PS.loc[PS.policy == 'triggered', 'fires'].sum()) > 0,
    'labels equal: triggered = periodic = random_time (every stream)': all(
        PS[(PS.stream == s) & PS.policy.isin(['triggered', 'periodic', 'random_time'])].labels.nunique() == 1 for s in range(5)),
    'fixed schedule retrains at windows 5, 11, 17, 23, 29 with 2,500 labels': all(
        r == '[5, 11, 17, 23, 29]' for r in PS.loc[PS.policy == 'periodic_fixed', 'retrain_windows']),
    'budgeted policies stay within 2,500 labels; unused budget = 2,500 - labels': bool(
        PS[PS.policy != 'full_cumulative'].pipe(lambda d: ((d.labels <= BUDGET) & (d.unused_budget == BUDGET - d.labels)).all())),
    'no missing outcome values': not PS[cols].isna().any().any(),
    'unseen-vector outcomes computed (missing only if a stream has no unseen rows)': bool(PS[ucols].notna().any().all()),
}
mean_sec = np.mean([v['seconds'] for v in feas['streams'].values()])
feas.update(checks={k: bool(v) for k, v in checks.items()}, quiet_false_fires=int(PS.loc[PS.policy == 'triggered', 'quiet_false_fires'].sum()),
            mean_seconds_per_stream=round(mean_sec, 1), features=int(X.shape[1]),
            main_experiment_estimate_hours=round(mean_sec * 40 * 2.5 / 3600, 1),
            note='feasibility only; not used for sample size; estimate assumes up to 2.5x this per-stream time (more features)')
for k, v in checks.items():
    print(('PASS ' if v else 'FAIL ') + k)
print(f'quiet-period false fires (all streams): {feas["quiet_false_fires"]}')
print(f'mean {mean_sec:.0f}s per stream with {X.shape[1]} features; main experiment roughly {feas["main_experiment_estimate_hours"]} h')
show = ['all_cost', 'unseen_cost', 'all_bal_acc', 'drift_recall', 'all_fa_per_10k_benign', 'all_miss_per_1k_attack', 'recovery_delay_A',
        'recovery_delay_B', 'labels', 'unused_budget', 'retrains', 'fit_s']
print('\nDescriptive only (feasibility, one robustness dataset):')
print(PS.groupby('policy')[show].mean().round(4).to_string())
(OUT / '43_feasibility.json').write_text(json.dumps(feas, indent=1, default=float))
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3'),
          language_info=dict(name='python'), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
open(sys.argv[1], 'w').write(json.dumps(nb, indent=1))
