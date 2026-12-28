"""Builds notebooks/49_second_classifier.ipynb (Paper 2, notebook 49; exploratory; gradient boosting on the saved schedules).

Usage: python build_nb49.py out.ipynb <code commit> [<commit that records the approval of PLAN_49.md>]
Without the approval commit the notebook stops in its first cell.
"""
import json, sys
CODE_COMMIT = sys.argv[2]
APPROVAL_COMMIT = sys.argv[3] if len(sys.argv) > 3 else ''
assert len(CODE_COMMIT) == 40 and len(APPROVAL_COMMIT) in (0, 40)
DESIGN_COMMIT = 'a0c9ce8f7c4e744487409a3cd3d3bb1a25447e2c'      # the final version Sandesh reviewed and approved
PREREG_COMMIT = 'd4d05f2d37a949fb6007e3377489e407a69835e6'
NB45_CODE = 'bd38e6d18089a5778fe470d83dd2418744413220'
NB48_CODE = '0f79d1e166b92047f80a52bf94b38f49d318e91f'
STATUS = f'approved at `{DESIGN_COMMIT[:7]}`, approval recorded in commit `{APPROVAL_COMMIT[:7]}`' if APPROVAL_COMMIT else '**not approved yet: this notebook stops in its first cell**'

cells = []
md = lambda s: cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
code = lambda s: cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r'''
# Notebook 49: the retraining comparison with a second classifier

**Exploratory. Designed after the results of notebooks 45 to 48 were seen.** Plan: `design/PLAN_49.md`, ''' + STATUS + r'''.
Code: commit `''' + CODE_COMMIT[:7] + r'''`. Notebook 45 stays the primary analysis, with its random forest, and is not changed.

**Question.** With histogram gradient boosting in place of the random forest, does retraining at the alarm times give lower error than the same number of purchases on a periodic schedule?

* No detector is run. The purchase windows are the saved ones: T1 (primary) and all six configurations of notebook 48 (planned secondary).
* The random forest is replayed on every schedule as a consistency check. The random forest results shown are always the saved ones.
* The classifier settings were fixed before this run and nothing is tuned.

**Resumable.** You can stop at any time. Every finished stream is saved in `results/49/checkpoints/`. To continue, after a stop or a disconnect, choose Runtime, Run all:
finished streams are loaded and only the stream that was in progress starts again. CPU runtime, High-RAM recommended. More CPU cores make it faster. Output: `paper2_selective_retraining/results/49/`.
''')

code(r'''
import os, sys, json, time, pickle, hashlib, platform, subprocess
from pathlib import Path
import numpy as np, pandas as pd, sklearn, scipy, joblib
CODE_COMMIT = "''' + CODE_COMMIT + r'''"
APPROVAL_COMMIT = "''' + APPROVAL_COMMIT + r'''"
DESIGN_COMMIT = "''' + DESIGN_COMMIT + r'''"
assert APPROVAL_COMMIT, 'PLAN_49.md is not approved yet. Do not run this notebook on real data.'
try:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
except ImportError:
    pass
# ---- Drive paths: the only place to change them. ----
MYDRIVE = Path('/content/drive/MyDrive')
THESIS_ROOT = MYDRIVE / 'PhD_IDS_research' / 'shared'
P2 = MYDRIVE / 'PhD_IDS_research' / 'paper2_selective_retraining'
CLEAN = THESIS_ROOT / 'data' / 'clean'
STREAMS = P2 / 'results' / '42' / 'streams'
META42 = P2 / 'results' / '42' / '42_meta.json'
CK45 = P2 / 'results' / '45' / 'checkpoints'
CK48 = P2 / 'results' / '48' / 'checkpoints'
OUT = P2 / 'results' / '49'; CK = OUT / 'checkpoints'; CK.mkdir(parents=True, exist_ok=True)
PREREG_COMMIT = "''' + PREREG_COMMIT + r'''"
NB45_CODE = "''' + NB45_CODE + r'''"
NB48_CODE = "''' + NB48_CODE + r'''"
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
unchanged(NB45_CODE, ['src/paper2/main45.py']); unchanged(NB48_CODE, ['src/paper2/main48.py', 'design/PLAN_48.md']); unchanged(APPROVAL_COMMIT, ['design/PLAN_49.md'])
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
PLAN_SHA, PLAN48_SHA = sha(REPO / 'design' / 'PLAN_49.md'), sha(REPO / 'design' / 'PLAN_48.md')
KEY = dict(code=CODE_COMMIT, plan=PLAN_SHA, sklearn=sklearn.__version__)
passed = CK / f'tests_{CODE_COMMIT[:12]}_{sklearn.__version__}.txt'
if not passed.exists():
    print('running the tests on synthetic data (a few minutes, once) ...')
    t = subprocess.run([sys.executable, '-W', 'ignore', str(REPO / 'tests' / 'test_main49.py')], capture_output=True, text=True)
    print(t.stdout); assert t.returncode == 0, t.stdout + t.stderr
    passed.write_text(t.stdout)
sys.path.insert(0, str(REPO))
from src.paper2 import main45 as M, main49 as N
from src.paper2.runner import RF_KW, assemble
print('code at', CODE_COMMIT[:7], '| plan and frozen code unchanged | tests passed |', N.JOBS, 'processes | scikit-learn', sklearn.__version__)
print('gradient boosting:', N.HGB_KW)
SEED_BASE = 4500                      # stream seeds of notebook 45
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_colwidth', 90)
def save(name, r):
    f = CK / name; tmp = f.with_suffix('.tmp')
    with open(tmp, 'wb') as h:                 # complete on disk first, then renamed: a stop never leaves half a checkpoint
        h.write(pickle.dumps(dict(KEY, record=r))); h.flush(); os.fsync(h.fileno())
    tmp.replace(f)
def load(name):
    f = CK / name
    if not f.exists():
        return None
    d = pickle.loads(f.read_bytes())
    assert {k: d[k] for k in KEY} == KEY, f'{name} was made by other code, another plan or another scikit-learn version; move the old checkpoints away'
    return d['record']
''')

md('## 1. Inputs: stream files and the saved records of notebooks 45 and 48')

code(r'''
m42 = json.loads(META42.read_text()); LABS = {d: lab for d, _, lab, _ in M.PRIMARY}
R45, R48, INPUTS = {}, {}, {}
def read(f):
    INPUTS[f'{f.parent.parent.name}/{f.name}'] = sha(f); return pickle.loads(f.read_bytes())
for ds, *_ in M.PRIMARY:
    sf = STREAMS / f'{ds}.parquet'; assert sha(sf).startswith(m42['files'][sf.name]), f'{ds}: stream file changed'
    R45[ds] = [read(CK45 / f'{ds}_{s}.pkl') for s in range(M.N_STREAMS)]; b = [read(CK48 / f'B_{ds}_{s}.pkl') for s in range(M.N_STREAMS)]
    assert all((x['code'], x['plan']) == (NB48_CODE, PLAN48_SHA) for x in b), f'{ds}: a notebook 48 record was made by other code or another plan'
    R48[ds] = [x['record'] for x in b]
plans = {(ds, s): N.schedules(R45[ds][s], R48[ds][s]) for ds in LABS for s in range(M.N_STREAMS)}
n = sum(len(set(p.values())) for p in plans.values()); active = sum(bool(p['T1:triggered']) for p in plans.values())
print(f'{len(plans)} streams | {n} distinct schedules | T1 bought labels in {active} streams')
assert (len(plans), n, active) == (40, 172, 12), 'schedules differ from those in PLAN_49'
def data(ds, file, extra):
    t0 = time.time(); S = pd.read_parquet(STREAMS / f'{ds}.parquet'); X, fam, H = M.load_dataset(CLEAN, file, extra); del H
    assert (fam[S.row.to_numpy()] == S.family.to_numpy()).all(), f'{ds}: stream index does not match the data'
    print(f'{ds:18s} loaded {X.shape} in {time.time() - t0:.0f}s'); return S, X, fam
''')

md('''## 2. Both classifiers on every schedule, 40 streams (checkpointed)

In every stream the random forest is replayed first. Each saved number of misses and false alarms must lie in the range that rounding at a probability of 0.5 allows, separately for the quiet, arrival and other drift windows. Otherwise the run stops.
This is a consistency check: totals cannot show which single predictions changed.''')

code(r'''
R = {}; t_all = time.time(); times = []
left = sum(not (CK / f'{ds}_{s}.pkl').exists() for ds in LABS for s in range(M.N_STREAMS)); print(f'{40 - left} streams already finished, {left} to do')
for i, (ds, file, lab, extra) in enumerate(M.PRIMARY):
    have = [load(f'{ds}_{s}.pkl') for s in range(M.N_STREAMS)]
    if any(r is None for r in have):
        S, X, fam = data(ds, file, extra)
        for s in range(M.N_STREAMS):
            if have[s] is None:
                have[s] = r = N.run_stream(assemble(S, X, fam, s), R45[ds][s], R48[ds][s], seed=SEED_BASE + 10 * i + s); save(f'{ds}_{s}.pkl', r)
                left -= 1; times.append(r['seconds'] / r['models']); more = np.mean(times) * sum(N.n_models(plans[d, k]) for d in LABS for k in range(M.N_STREAMS) if not (CK / f'{d}_{k}.pkl').exists())
                print(f'   s{s}: {r["seconds"]:.0f}s | {r["models"]} models per classifier | random forest consistent, {len(r["forest_differences"])} differences | about {more / 60:.0f} min left')
        del S, X, fam
    R[ds] = have; print(f'{ds:18s} done')
assert sum(map(len, R.values())) == 40
print(f'complete: 40 streams; this session {time.time() - t_all:.0f}s')
D = N.difference_rows(R); D.to_csv(OUT / '49_forest_check.csv', index=False)
print(f'\nRandom forest replay: every saved total is inside its feasible range. Totals that differ from the saved ones: {len(D)}')
if len(D): print(D.to_string(index=False))
''')

md('''## 3. T1 (primary) and the six configurations (planned secondary, Holm over six)

Lead measure: weighted error of the periodic schedule with the same number of purchases, minus the triggered error. Above 0, triggered is better.''')

code(r'''
P = N.primary_test(R, LABS); P.to_csv(OUT / '49_T1_test.csv', index=False)
print('T1 with gradient boosting'); print(P[[*LABS, 'median', 'median_relative_reduction', 'meets_10_percent', 'streams_without_purchase']].round(4).to_string(index=False))
print(P[['test', 'n', 'm', 'zeros', 'p', 'p_two_sided', 'p_floor', 'hl', 'ci_low', 'ci_high', 'harm']].round(4).to_string(index=False))
T = N.secondary_tests(R, LABS); T.to_csv(OUT / '49_secondary_tests.csv', index=False)
print('\nSix configurations of notebook 48'); print(T[['test', *LABS, 'median', 'median_relative_reduction', 'meets_10_percent', 'harm', 'streams_without_purchase']].round(4).to_string(index=False))
print(T[['test', 'n', 'm', 'p', 'p_two_sided', 'p_floor', 'holm_rank', 'multiplier', 'p_holm', 'wording']].round(4).to_string(index=False)); print('p_holm is the final adjusted p-value and the only one to interpret.')
''')

md('''## 4. Both classifiers side by side (descriptive, no test)

A significant result with one classifier and not with the other is not evidence of a difference between the classifiers.''')

code(r'''
C = N.classifier_table(R); C.to_csv(OUT / '49_classifiers.csv', index=False)
for scale in ('absolute', 'relative'):
    print(f'\nTiming advantage, {scale}' + (' (weighted error)' if scale == 'absolute' else ' (share of the matched schedule\'s error)') + '; difference = gradient boosting minus random forest')
    print(C[C.scale == scale].drop(columns='scale').round(4).to_string(index=False))
EV = N.event_table(R); EV.to_csv(OUT / '49_events.csv', index=False)
print(f'\nDegraded events of {len(EV)}: random forest {EV.RF.sum()}, gradient boosting {EV.HGB.sum()}, both {(EV.RF & EV.HGB).sum()}'); assert EV.RF.sum() == 52
print(EV.groupby('dataset', sort=False)[['RF', 'HGB']].sum().T.to_string())
''')

md('## 5. Sensitivity (descriptive)')

code(r'''
L = N.leave_out_table(R, LABS); L.to_csv(OUT / '49_leave_out.csv', index=False)
print('Median timing advantage with each dataset and each lab left out. Read all of them together.'); print(L.set_index(['trigger', 'scale']).T.round(4).to_string())
Z = N.schedule_sensitivity(R); Z.to_csv(OUT / '49_schedule_sensitivity.csv', index=False)
print('\nDifferences set to 0 where the matched schedule is (9, 19). All streams and datasets stay in. No p-value: the last columns show how little could be reached.')
print(Z[[c for c in Z if c not in LABS]].round(4).to_string(index=False)); print('Setting differences to zero does not estimate what other schedules would have given. Notebook 70 investigates that.')
''')

md('## 6. Against frozen and the fixed schedule, with labels, and the facts for the readings')

code(r'''
A = N.against_table(R); A.to_csv(OUT / '49_against.csv', index=False)
print('A gain with more labels does not show better timing.'); print(A.round(4).to_string(index=False))
PR = N.policy_rows(R); PR.to_csv(OUT / '49_policies.csv', index=False)
print('\nMeans over the 40 streams:'); print(PR.groupby(['classifier', 'policy'], sort=False)[[c for c in PR if c not in ('classifier', 'dataset', 'stream', 'policy', 'purchase_windows')]].mean().round(4).to_string())
F = N.readings(P, T, A); print('\nFacts for the readings in section 6 of the plan:')
for k, v in F.items(): print(f'  {k}: {v}')
''')

md('## 7. Files and metadata')

code(r'''
N.window_rows(R).to_csv(OUT / '49_window_counts.csv', index=False)
meta = dict(code_commit=CODE_COMMIT, design_commit=DESIGN_COMMIT, approval_commit=APPROVAL_COMMIT, plan='design/PLAN_49.md', plan_sha256=PLAN_SHA, prereg_commit=PREREG_COMMIT, nb48_code=NB48_CODE,
            status='exploratory, designed after notebooks 45 to 48', seeds=dict(base=SEED_BASE, rule='base + 10 * dataset number + stream'), gradient_boosting=N.HGB_KW, random_forest=RF_KW,
            facts=F, forest_differences=len(D), distinct_schedules=n, models_per_classifier=sum(r['models'] for v in R.values() for r in v), input_sha256=INPUTS, processes=N.JOBS,
            seconds={ds: [round(r['seconds']) for r in v] for ds, v in R.items()},
            environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, scipy=scipy.__version__, joblib=joblib.__version__))
(OUT / '49_meta.json').write_text(json.dumps(meta, indent=1, default=str)); print('written to', OUT)
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3'),
          language_info=dict(name='python'), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
open(sys.argv[1], 'w').write(json.dumps(nb, indent=1))
