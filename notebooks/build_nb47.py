"""Builds notebooks/47_trigger_failure_analysis.ipynb (Paper 2, notebook 47; exploratory, no model training).

Usage: python build_nb47.py out.ipynb <code commit>
"""
import json, sys
CODE_COMMIT = sys.argv[2]
assert len(CODE_COMMIT) == 40
PREREG_COMMIT = 'd4d05f2d37a949fb6007e3377489e407a69835e6'
NB45_CODE = 'bd38e6d18089a5778fe470d83dd2418744413220'
NB46_CODE = 'f961fca5d3e2c5a299d6a2d963f2c7d2127a6109'

cells = []
md = lambda s: cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
code = lambda s: cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r'''
# Notebook 47: why the trigger stayed inactive (exploratory)

**Exploratory and diagnostic. Designed after the results of notebooks 45 and 46 were seen.** Not part of the
pre-registration (`''' + PREREG_COMMIT[:7] + r'''`). It changes no earlier verdict, tests no hypothesis, trains no model, and selects no
threshold or trigger. Measures and readings are fixed in `design/PLAN_47.md`, committed before this run. Code: commit
`''' + CODE_COMMIT[:7] + r'''`.

| | Question |
|---|---|
| Q1, Q3 | Was the threshold too high, or the score too low? Could the new family have moved the score enough? |
| Q2 | Why are the same 25 streams inactive at 2%, 5% and 10% prevalence? |
| Q4 | What did the two-window rule block, and what did it prevent? |
| Q5 | Did the classifier degrade without detectable marginal drift? |
| Q6 | How long did degradation go unanswered? |
| Q7 | Does averaging over all features hide the change? |

Before any number is used, every stream's threshold, scores, fires and purchases are recomputed and must match notebooks
45 and 46; the notebook stops otherwise.

**Resumable.** Each finished stream is saved in `results/47/checkpoints/`. After a disconnect, choose Run all again.
CPU runtime, High-RAM recommended. Output: `paper2_selective_retraining/results/47/`.
''')

code(r'''
import os, sys, json, time, pickle, hashlib, subprocess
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
META42 = P2 / 'results' / '42' / '42_meta.json'
CK45 = P2 / 'results' / '45' / 'checkpoints'
CK46 = P2 / 'results' / '46' / 'checkpoints'
META46 = P2 / 'results' / '46' / '46_meta.json'
OUT = P2 / 'results' / '47'; CK = OUT / 'checkpoints'; CK.mkdir(parents=True, exist_ok=True)
CODE_COMMIT = "''' + CODE_COMMIT + r'''"
PREREG_COMMIT = "''' + PREREG_COMMIT + r'''"
NB45_CODE = "''' + NB45_CODE + r'''"
NB46_CODE = "''' + NB46_CODE + r'''"
REPO = Path('/content/ids-selective-retraining') if Path('/content').exists() else Path('/tmp/ids-selective-retraining')
if not REPO.exists():
    subprocess.run(['git', 'clone', '-q', 'https://github.com/sandesh20lamichhane/ids-selective-retraining', str(REPO)], check=True)
subprocess.run(['git', '-C', str(REPO), 'fetch', '-q', 'origin'], check=True)
subprocess.run(['git', '-C', str(REPO), 'checkout', '-q', CODE_COMMIT], check=True)
def unchanged(since, files):
    d = subprocess.run(['git', '-C', str(REPO), 'diff', '--stat', since, CODE_COMMIT, '--'] + files,
                       capture_output=True, text=True, check=True).stdout
    assert d.strip() == '', f'files changed since {since[:7]}:\n' + d
unchanged(PREREG_COMMIT, ['preregistration/PREREG_45.md', 'src/paper2/runner.py', 'src/paper2/triggers.py', 'src/paper2/stats.py'])
unchanged(NB45_CODE, ['src/paper2/main45.py']); unchanged(NB46_CODE, ['src/paper2/main46.py'])
t = subprocess.run([sys.executable, str(REPO / 'tests' / 'test_main47.py')], capture_output=True, text=True)
print(t.stdout); assert t.returncode == 0, t.stderr
sys.path.insert(0, str(REPO))
from src.paper2 import main45 as M, main46 as R46, main47 as Q
print('code at', CODE_COMMIT[:7], '| frozen code unchanged | tests passed')
SEED_BASE = 4500                      # calibration seeds of notebooks 45 and 46
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
''')

md('## 1. Inputs: stream files, and the saved records of notebooks 45 and 46')

code(r'''
m42 = json.loads(META42.read_text()); m46 = json.loads(META46.read_text())
KEPT = {d: list(v) for d, v in m46['kept_streams'].items()}
LEVELS = {0.02: 'R7_prev02', 0.10: 'R7_prev10'}
R45, R7 = {}, {}
for ds, file, lab, extra in M.PRIMARY:
    sf = STREAMS / f'{ds}.parquet'
    assert hashlib.sha256(sf.read_bytes()).hexdigest().startswith(m42['files'][sf.name]), f'{ds}: stream file changed'
    R45[ds] = [pickle.loads((CK45 / f'{ds}_{s}.pkl').read_bytes()) for s in range(M.N_STREAMS)]
    R7[ds] = {s: {p: pickle.loads((CK46 / n / f'{ds}_{s}.pkl').read_bytes())['trig'] for p, n in LEVELS.items()} for s in KEPT[ds]}
inactive = {(d, r['stream']) for d in R45 for r in R45[d] if not r['trig']['T1']['purchases']}
ALWAYS = {(d, s) for d in R7 for s in R7[d] if (d, s) in inactive and not any(R7[d][s][p]['purchases'] for p in LEVELS)}
print(f'inactive at 5%: {len(inactive)} of 40 | matched streams {sum(map(len, KEPT.values()))} | inactive at 2%, 5% and 10%: {len(ALWAYS)}')
assert (len(inactive), len(ALWAYS)) == (28, 25), 'counts differ from notebooks 45 and 46'
''')

md('## 2. Recompute KS values and replay the trigger (no model; checked against the saved records; checkpointed)')

code(r'''
R, L = {}, {}
t_all = time.time()
for i, (ds, file, lab, extra) in enumerate(M.PRIMARY):
    f5 = [CK / f'{ds}_{s}.pkl' for s in range(M.N_STREAMS)]
    fl = {(s, p): CK / f'{ds}_{s}_p{int(100 * p):02d}.pkl' for s in KEPT[ds] for p in LEVELS}
    if not all(f.exists() for f in [*f5, *fl.values()]):
        t0 = time.time()
        S = pd.read_parquet(STREAMS / f'{ds}.parquet')
        X, fam, H = M.load_dataset(CLEAN, file, extra); del H
        assert (fam[S.row.to_numpy()] == S.family.to_numpy()).all(), f'{ds}: stream index does not match the data'
        plan, skipped, _ = M.control_plan(S, fam); assert not skipped, f'{ds}: controls skipped {skipped}'
        ex, _, kept = R46.prevalence_plan(S, fam); assert kept == KEPT[ds], f'{ds}: matched streams differ from notebook 46'
        print(f'{ds:18s} loaded {X.shape} in {time.time() - t0:.0f}s')
        for s in range(M.N_STREAMS):
            seed = SEED_BASE + 10 * i + s
            if not f5[s].exists():
                r = Q.analyse_stream(S, X, s, plan[s], R45[ds][s], seed=seed); f5[s].write_bytes(pickle.dumps(r))
                print(f'   s{s} 5%: {r["seconds"]:.0f}s | notebook 45 reproduced (largest score difference {r["max_score_error"]:.1e}) '
                      f'| fires {r["fires"]} | control {r["control_fires"]}')
            if s in KEPT[ds]:
                spare = R46.benign_slice(S, fam, s)[1]
                for p in LEVELS:
                    if not fl[(s, p)].exists():
                        A, _ = R46.stream_at(S, X, fam, s, p, ex, spare)
                        r = Q.analyse_level(A, R7[ds][s][p], prevalence=p, seed=seed); fl[(s, p)].write_bytes(pickle.dumps(r)); del A
                        print(f'   s{s} {p:.0%}: {r["seconds"]:.0f}s | notebook 46 reproduced | fires {r["fires"]}')
        del X, fam, S
    R[ds] = [pickle.loads(f.read_bytes()) for f in f5]
    for s in KEPT[ds]:
        L[(ds, s)] = {p: pickle.loads(fl[(s, p)].read_bytes()) for p in LEVELS}
        r = R[ds][s]; L[(ds, s)][0.05] = dict(tau=r['tau'], fixed_scores=r['ks_real'].mean(1).tolist(), purchases=r['purchases'])
    print(f'{ds:18s} done')
assert sum(map(len, R.values())) == 40 and len(L) == sum(map(len, KEPT.values())) and all(len(v) == 3 for v in L.values())
print(f'complete: 40 streams at 5%, {len(L)} matched streams at three levels; this session {time.time() - t_all:.0f}s')
''')

md('## 3. Q1 and Q3: threshold too high, or score too low? (inactive streams)')

code(r'''
T = Q.stream_tables(R, ALWAYS)
for k, f in (('streams', '47_inactive_streams'), ('events', '47_events'), ('windows', '47_windows'), ('active', '47_active_streams')):
    T[k].to_csv(OUT / f'{f}.csv', index=False)
I = T['streams']
print(I.drop(columns=['control_windows_exceeding']).round(4).to_string(index=False))
print('\nCategory, real stream against its matched control:'); print(pd.crosstab(I.category, I.control_category).to_string())
print('\nCategory by dataset:'); print(pd.crosstab(I.dataset, I.category).to_string())
print('\nAlways-inactive streams only:'); print(I[I.always_inactive].category.value_counts().to_string())
print(f'\nHighest drift score / threshold: median {I.max_ratio.median():.3f}, range {I.max_ratio.min():.3f}-{I.max_ratio.max():.3f}')
E = T['events']; EI = E[E.inactive]
print(f'\nCould the new family have moved the score to the threshold? Events of inactive streams: {len(EI)}')
print(f'   out of reach (at least 9 of 10 windows): {int(EI.out_of_reach.sum())} of {len(EI)}')
print(EI.groupby('dataset').agg(events=('event', 'size'), out_of_reach=('out_of_reach', 'sum'), median_gap=('median_gap', 'median'),
      median_ceiling=('median_ceiling', 'median'), median_change=('median_change', 'median')).round(5).to_string())
print('gap = threshold - control score; ceiling = largest rise the family swap can cause; change = real - control score')
''')

md('## 4. Q2: the same 37 streams at 2%, 5% and 10% prevalence')

code(r'''
PV, PC = Q.prevalence_table(L, ALWAYS)
PV.to_csv(OUT / '47_prevalence.csv', index=False); PC.to_csv(OUT / '47_prevalence_change.csv', index=False)
print(PV.groupby(['always_inactive', 'level'])[['tau', 'quiet_median', 'drift_median', 'drift_max', 'max_ratio', 'headroom',
      'windows_exceeding']].median().round(5).to_string())
print('\nFrom 2% to 10%:'); print(pd.crosstab(PC.reading, PC.always_inactive).to_string())
print(PC.groupby('always_inactive')[['tau_change', 'drift_median_change']].median().round(5).to_string())
print('More prevalence was not enough under this calibration; this does not establish the cause.')
''')

md('## 5. Q4: what the two-window rule blocked and prevented (full replays; no setting is selected)')

code(r'''
P = T['replays']; PT = Q.persistence_table(P); PT.to_csv(OUT / '47_persistence_threshold.csv', index=False)
P.to_csv(OUT / '47_replay_events.csv', index=False)
print(PT.round(2).to_string(index=False))
G = Q.persistence_gain(P); print('\nOne-window rule against two-window rule at T1\'s own threshold:'); print(json.dumps(G, indent=1))
print('The threshold was calibrated on single windows, so the two rules do not have matched false-alarm rates.')
print('alarm_in_degraded: the first alarm of the event came in a window with frozen recall < 0.8. It is only potentially useful.')
''')

md('## 6. Q5: degradation without detectable marginal drift?')

code(r'''
print('80 events:'); print(E.groupby(['degraded', 'detected', 'marginal_signal']).size().rename('events').to_string())
print(f'\nInactive streams, degraded events: {int(EI.degraded.sum())} of {len(EI)}')
print(EI[EI.degraded].groupby(['dataset', 'marginal_signal']).size().unstack(fill_value=0).to_string())
print('\nFeatures that signal (two windows in a row above their own quiet maximum), median per event:')
print(E.groupby(['inactive', 'degraded'])[['signal_features', 'swapped_features', 'max_feature_shift']].median().round(4).to_string())
''')

md('## 7. Q6: missed adaptation')

code(r'''
EP, ES = Q.episode_table(R); EP.to_csv(OUT / '47_episodes.csv', index=False); ES.to_csv(OUT / '47_episodes_by_stream.csv', index=False)
print(EP.groupby(['inactive', 'answered']).agg(episodes=('windows', 'size'), windows=('windows', 'sum'), median_length=('windows', 'median'),
      longest=('windows', 'max'), median_delay=('delay', 'median')).to_string())
print('\nBy dataset:'); print(ES.groupby('dataset')[['episodes', 'degraded_windows', 'degraded_without_later_purchase']].sum().to_string())
d, u = int(ES.degraded_windows.sum()), int(ES.degraded_without_later_purchase.sum())
print(f'\nDegraded windows with no purchase at or after them: {u} of {d}')
''')

md('## 8. Q7: feature dilution (mean, top-k and maximum KS, each against its own quiet maximum)')

code(r'''
D = Q.dilution_table(R); D.to_csv(OUT / '47_dilution.csv', index=False)
DR = {}
for name, d in (('inactive streams', D[D.inactive]), ('all 40 streams', D)):
    t_, DR[name] = Q.dilution_summary(d); print(f'{name}: {DR[name]}'); print(t_.round(4).to_string(), '\n')
print('Not deployable triggers: each uses the stream\'s own quiet windows, which T1 does not know.')
''')

md('## 9. Active streams, for comparison; metadata')

code(r'''
print(T['active'].round(4).to_string(index=False))
print('control_share near 1: the matched control, without a new family, shows the same rise')
meta = dict(code_commit=CODE_COMMIT, prereg_commit=PREREG_COMMIT, plan='design/PLAN_47.md', status='exploratory, designed after notebooks 45 and 46',
            inactive=len(inactive), always_inactive=sorted([d, int(s)] for d, s in ALWAYS), persistence=G, dilution=DR,
            max_score_error=max(r['max_score_error'] for v in R.values() for r in v),
            seconds={d: [round(r['seconds'], 1) for r in v] for d, v in R.items()})
(OUT / '47_meta.json').write_text(json.dumps(meta, indent=1, default=str))
print('written to', OUT)
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3'),
          language_info=dict(name='python'), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
open(sys.argv[1], 'w').write(json.dumps(nb, indent=1))
