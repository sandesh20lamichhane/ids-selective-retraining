"""Builds notebooks/48_other_detectors.ipynb (Paper 2, notebook 48; exploratory; 48A detectors, 48B retraining).

Usage: python build_nb48.py out.ipynb <code commit> [<commit that records the approval of PLAN_48.md>]
Without the approval commit the notebook stops in its first cell.
"""
import json, sys
CODE_COMMIT = sys.argv[2]
APPROVAL_COMMIT = sys.argv[3] if len(sys.argv) > 3 else ''
assert len(CODE_COMMIT) == 40 and len(APPROVAL_COMMIT) in (0, 40)
DESIGN_COMMIT = '4a35298d6b412f3447c27addaff6ea00125d46a0'      # revision 2, the design Sandesh reviewed and approved
PREREG_COMMIT = 'd4d05f2d37a949fb6007e3377489e407a69835e6'
NB45_CODE = 'bd38e6d18089a5778fe470d83dd2418744413220'
STATUS = f'revision 2 (`{DESIGN_COMMIT[:7]}`), approval recorded in commit `{APPROVAL_COMMIT[:7]}`' if APPROVAL_COMMIT else '**not approved yet: this notebook stops in its first cell**'

cells = []
md = lambda s: cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
code = lambda s: cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r'''
# Notebook 48: other drift detectors, alone (48A) and as retraining triggers (48B)

**Exploratory. Designed after the results of notebooks 45, 46 and 47 were seen.** Plan: `design/PLAN_48.md`, ''' + STATUS + r'''.
Code: commit `''' + CODE_COMMIT[:7] + r'''`. Notebook 45 and its trigger T1 are not changed; no detector, reference or threshold is selected here.

| Part | Question |
|---|---|
| 48A | Do KS, MMD and a classifier two-sample test (C2ST), each with a benign-only (R0) and a mixed (R1) reference, raise alarms for a new attack family that their matched controls do not? |
| 48B | Do the alarms of all six configurations time retraining better than a periodic schedule with the same number of purchases? |

**Resumable.** You can stop at any time. Every finished stream is saved in `results/48/checkpoints/` (48A and 48B separately). To continue, after a
stop or a disconnect, choose Runtime, Run all: finished streams are loaded and only the stream that was in progress starts again.
CPU runtime, High-RAM recommended. More CPU cores make it faster. Output: `paper2_selective_retraining/results/48/`.
''')

code(r'''
import os, sys, json, time, pickle, hashlib, platform, subprocess
from pathlib import Path
import numpy as np, pandas as pd
CODE_COMMIT = "''' + CODE_COMMIT + r'''"
APPROVAL_COMMIT = "''' + APPROVAL_COMMIT + r'''"
DESIGN_COMMIT = "''' + DESIGN_COMMIT + r'''"
assert APPROVAL_COMMIT, 'PLAN_48.md is not approved yet. Do not run this notebook on real data.'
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
OUT = P2 / 'results' / '48'; CK = OUT / 'checkpoints'; CK.mkdir(parents=True, exist_ok=True)
PREREG_COMMIT = "''' + PREREG_COMMIT + r'''"
NB45_CODE = "''' + NB45_CODE + r'''"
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
unchanged(NB45_CODE, ['src/paper2/main45.py']); unchanged(APPROVAL_COMMIT, ['design/PLAN_48.md'])
PLAN_SHA = hashlib.sha256((REPO / 'design' / 'PLAN_48.md').read_bytes()).hexdigest()
passed = CK / f'tests_{CODE_COMMIT[:12]}.txt'
if not passed.exists():
    print('running the tests on synthetic data (a few minutes, once) ...')
    t = subprocess.run([sys.executable, '-W', 'ignore', str(REPO / 'tests' / 'test_main48.py')], capture_output=True, text=True)
    print(t.stdout); assert t.returncode == 0, t.stderr
    passed.write_text(t.stdout)
sys.path.insert(0, str(REPO))
from src.paper2 import main45 as M, main48 as Q
from src.paper2.runner import assemble
print('code at', CODE_COMMIT[:7], '| plan and frozen code unchanged | tests passed |', Q.JOBS, 'processes')
SEED_BASE = 4500                      # stream seeds of notebook 45
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_colwidth', 90)
def save(name, r):
    f = CK / name; tmp = f.with_suffix('.tmp')
    with open(tmp, 'wb') as h:                 # complete on disk first, then renamed: a stop never leaves half a checkpoint
        h.write(pickle.dumps(dict(code=CODE_COMMIT, plan=PLAN_SHA, record=r))); h.flush(); os.fsync(h.fileno())
    tmp.replace(f)
def load(name):
    f = CK / name
    if not f.exists():
        return None
    d = pickle.loads(f.read_bytes())
    assert (d['code'], d['plan']) == (CODE_COMMIT, PLAN_SHA), f'{name} was made by other code or another plan; move the old checkpoints away'
    return d['record']
''')

md('## 1. Inputs: stream files and the saved records of notebook 45')

code(r'''
m42 = json.loads(META42.read_text()); LABS = {d: lab for d, _, lab, _ in M.PRIMARY}
R45 = {}
def check_streams(ds):
    sf = STREAMS / f'{ds}.parquet'
    assert hashlib.sha256(sf.read_bytes()).hexdigest().startswith(m42['files'][sf.name]), f'{ds}: stream file changed'
for ds, *_ in M.PRIMARY:
    check_streams(ds)
    R45[ds] = [pickle.loads((CK45 / f'{ds}_{s}.pkl').read_bytes()) for s in range(M.N_STREAMS)]
pairs = pd.Series([Q.pair_name(*(Q.first_in(f, w) is not None for f in (r['trig']['T1']['fires'], r['control']['T1']['fires'])))
                   for v in R45.values() for r in v for w in Q.EVENTS.values()]).value_counts().to_dict()
print('T1 in notebook 45, real against control:', pairs)
assert pairs == {'neither': 64, 'both': 15, 'real only': 1}, 'paired counts differ from notebook 45'
def data(ds, file, extra):
    t0 = time.time(); S = pd.read_parquet(STREAMS / f'{ds}.parquet'); X, fam, H = M.load_dataset(CLEAN, file, extra); del H
    assert (fam[S.row.to_numpy()] == S.family.to_numpy()).all(), f'{ds}: stream index does not match the data'
    print(f'{ds:18s} loaded {X.shape} in {time.time() - t0:.0f}s'); return S, X, fam
''')

md('''## 2. 48A: scores, thresholds, alarms, bounds and oracle for 40 streams (checkpointed)

T1 is recomputed first in every stream and must match notebook 45. Any failed check stops the run.''')

code(r'''
R = {}; t_all = time.time()
for i, (ds, file, lab, extra) in enumerate(M.PRIMARY):
    have = [load(f'A_{ds}_{s}.pkl') for s in range(M.N_STREAMS)]
    if any(r is None for r in have):
        S, X, fam = data(ds, file, extra)
        plan, skipped, _ = M.control_plan(S, fam); assert not skipped, f'{ds}: controls skipped {skipped}'
        for s in range(M.N_STREAMS):
            if have[s] is None:
                have[s] = Q.run_a(S, X, fam, plan, s, R45[ds][s], i=i, seed=SEED_BASE + 10 * i + s); save(f'A_{ds}_{s}.pkl', have[s])
                print(f'   s{s}: {have[s]["seconds"]:.0f}s | T1 reproduced | checks passed')
        del S, X, fam
    R[ds] = have; print(f'{ds:18s} done')
assert sum(map(len, R.values())) == 40
print(f'48A complete: 40 streams; this session {time.time() - t_all:.0f}s')
''')

md('''## 3. 48A results: real arrivals against matched controls

Read the achieved alarm rates beside every detection count. The configurations share a calibration procedure, not a false-alarm rate.''')

code(r'''
E = Q.event_table(R); L = Q.lead(E); E.to_csv(OUT / '48A_events.csv', index=False)
SA = Q.summary_a(E); SA.to_csv(OUT / '48A_summary.csv', index=False); print(SA.round(3).to_string(index=False))
TF, TS = Q.threshold_free_table(E, LABS); TF.to_csv(OUT / '48A_threshold_free_by_dataset.csv', index=False); TS.to_csv(OUT / '48A_threshold_free.csv', index=False)
print('\nThreshold-free measure by dataset: share of window pairs with the real score above the control score, a tie counting 0.5 (fixed reference).')
print('0.5 means no net direction in these comparisons, not equal distributions. Empty cells are missing values, not zeros.')
print(TS.round(3).T.to_string(header=False)); print('\nShare of tied pairs by dataset:')
print(TF.pivot(index='config', columns='dataset', values='tied_share').loc[Q.CONFIGS, list(LABS)].round(3).to_string())
print('Events used:', int(TF.events.sum()), '| undefined events left out:', int(TF.undefined_events.sum()))
AL = Q.alarm_table(R); AL.to_csv(OUT / '48A_alarm_rates.csv', index=False)
print('\nThreshold exceedances (single windows), two-window alarms (each alarm updates the reference) and updated references:')
print(AL.round(2).to_string(index=False))
''')

code(r'''
TA = Q.lead_tests(L, LABS); TA.to_csv(OUT / '48A_lead_tests.csv', index=False)
print('Lead measure: (real only - control only) / events, per dataset'); print(TA[['test', *LABS, 'median', 'mean']].round(3).to_string(index=False))
print('\nExact one-sided signed-rank tests, Holm over the six:')
HOLM = ['test', 'n', 'm', 'p', 'p_two_sided', 'p_floor', 'holm_rank', 'multiplier', 'p_holm', 'wording']
BOUNDS = ['test', 'm', 'p_floor', 'holm_rank', 'lower_bound_first_step', 'lower_bound_this_step']
print(TA[HOLM].round(4).to_string(index=False)); print('p_holm is the final adjusted p-value and the only one to interpret.')
print('\nLower bounds per step, before the running maximum. They are limits of the design and never adjusted p-values:'); print(TA[BOUNDS].round(4).to_string(index=False))
print('\nMedians with one lab left out:'); print(pd.DataFrame(TA.leave_one_lab_out.tolist(), index=TA.test).round(3).to_string())
CO = Q.contrasts(L); CO.to_csv(OUT / '48A_contrasts.csv', index=False)
print('\nDirect paired contrasts (effects only, no test):'); print(CO.round(3).to_string(index=False))
RV = Q.relevance_table(R); RV.to_csv(OUT / '48A_relevance.csv', index=False)
print('\nFixed-reference score against the frozen classifier\'s error (medians over datasets):')
print(RV.groupby('config', sort=False)[['spearman_mean', 'auroc', 'undefined_streams']].agg(dict(spearman_mean='median', auroc='median', undefined_streams='sum')).round(3).to_string())
''')

md('## 4. 48A: what the 5% family swap could do, and what a labelled oracle sees')

code(r'''
BT = Q.bound_table(E); BT.to_csv(OUT / '48A_bounds.csv', index=False)
print('KS and MMD with the fixed reference: status of the 10 windows of each event'); print(BT.round(3).to_string(index=False))
OR = Q.oracle_reading(E); OR.to_csv(OUT / '48A_oracle.csv', index=False)
print('\nOracle:', E[E.config == 'T1'].oracle.value_counts().to_dict(), '(uses labels of the new family; not a detector)')
print(pd.crosstab(OR.reading, OR.config)[Q.CONFIGS].to_string())
C = E[E.config.str.startswith('C2ST')]
print('\nC2ST, fixed reference: change of the AUC split into the family part (limit 0.05) and the refit part (no limit claimed);')
print('grouped = identical vectors kept in one fold')
print(C.groupby('config')[['rise', 'family_part', 'refit_part', 'higher', 'grouped_higher', 'grouped_pairs', 'duplicate_share']].agg(
    dict(rise='median', family_part='median', refit_part='median', higher='mean', grouped_higher='mean', grouped_pairs='sum', duplicate_share='mean')).round(4).to_string())
CT = Q.cost_table(R); CT.to_csv(OUT / '48A_cost.csv', index=False); print('\nCost (medians over streams; seconds per window on one thread):'); print(CT.round(3).to_string(index=False))
''')

md('''## 5. 48B: retraining with all six configurations (checkpointed)

The frozen run of notebook 45 is repeated in every stream, and its T1 and fixed-schedule runs in one stream per dataset. They must match.''')

code(r'''
B = {}; t_all = time.time()
for i, (ds, file, lab, extra) in enumerate(M.PRIMARY):
    have = [load(f'B_{ds}_{s}.pkl') for s in range(M.N_STREAMS)]
    rep = next((s for s in range(M.N_STREAMS) if R45[ds][s]['trig']['T1']['purchases']), 0)
    if any(r is None for r in have):
        S, X, fam = data(ds, file, extra)
        for s in range(M.N_STREAMS):
            if have[s] is None:
                have[s] = Q.run_b(assemble(S, X, fam, s), R[ds][s], R45[ds][s], seed=SEED_BASE + 10 * i + s, repeat_t1=s == rep)
                save(f'B_{ds}_{s}.pkl', have[s]); print(f'   s{s}: {have[s]["seconds"]:.0f}s | {have[s]["runs"]} distinct runs | reproduced: {have[s]["repeated"]}')
        del S, X, fam
    B[ds] = have; print(f'{ds:18s} done')
assert sum(map(len, B.values())) == 40
print(f'48B complete: 40 streams; this session {time.time() - t_all:.0f}s')
''')

md('## 6. 48B results')

code(r'''
TB = Q.retraining_tests(B, LABS); TB.to_csv(OUT / '48B_lead_tests.csv', index=False)
print('Lead measure: weighted error of the periodic schedule with the same number of purchases, minus the triggered error (above 0: triggered better)')
print(TB[['test', *LABS, 'median', 'median_relative_reduction', 'meets_10_percent', 'harm', 'streams', 'streams_without_purchase']].round(4).to_string(index=False))
print('\nExact one-sided signed-rank tests, Holm over the six (p_holm is the final adjusted p-value):'); print(TB[HOLM].round(4).to_string(index=False))
print('\nLower bounds per step, before the running maximum (never adjusted p-values):'); print(TB[BOUNDS].round(4).to_string(index=False))
print('\nMedians with one lab left out:'); print(pd.DataFrame(TB.leave_one_lab_out.tolist(), index=TB.test).round(4).to_string())
AG = Q.against_table(B); AG.to_csv(OUT / '48B_against.csv', index=False)
print('\nAgainst other policies, with the labels of both sides (a gain with more labels does not show better timing):'); print(AG.round(4).to_string(index=False))
PR = Q.policy_rows(B); PR.to_csv(OUT / '48B_policies.csv', index=False)
print('\nMeans over the 40 streams:'); print(PR.groupby('policy', sort=False)[[c for c in PR if c not in ('dataset', 'stream', 'policy', 'purchase_windows')]].mean().round(4).to_string())
''')

md('## 7. Files and metadata')

code(r'''
import sklearn, scipy, joblib
raw = [dict(dataset=ds, stream=r['stream'], config=c, window=t, tau=f['tau'], fixed_real=f['fixed_real'][t], fixed_control=f['fixed_ctrl'][t],
            operational_real=f['real']['scores'][t], operational_control=f['ctrl']['scores'][t], alarm_real=t in f['real']['fires'], alarm_control=t in f['ctrl']['fires'],
            reference_updated_real=f['real']['updated'][t], reference_updated_control=f['ctrl']['updated'][t])
       for ds, v in R.items() for r in v for c, f in r['configs'].items() if f['defined'] for t in range(M.N_WIN)]
pd.DataFrame(raw).to_csv(OUT / '48A_window_scores.csv', index=False)
pd.DataFrame([dict(dataset=ds, stream=r['stream'], event=e, window=w, real=o['real'][k], control=o['ctrl'][k], threshold=o['thresholds'][k], duplicate_share=o['duplicate_share'])
              for ds, v in R.items() for r in v for e, o in r['oracle'].items() for k, w in enumerate(Q.EVENTS[e])]).to_csv(OUT / '48A_oracle_scores.csv', index=False)
meta = dict(code_commit=CODE_COMMIT, design_commit=DESIGN_COMMIT, approval_commit=APPROVAL_COMMIT, plan='design/PLAN_48.md', plan_sha256=PLAN_SHA, prereg_commit=PREREG_COMMIT,
            status='exploratory, designed after notebooks 45, 46 and 47', seeds=dict(base=SEED_BASE, rule='base + 10 * dataset number + stream'),
            undefined={ds: [c for r in v for c, f in r['configs'].items() if not f['defined']] for ds, v in R.items()},
            calibration={ds: [r['calibration'] for r in v] for ds, v in R.items()}, seconds_a={ds: [round(r['seconds']) for r in v] for ds, v in R.items()},
            seconds_b={ds: [round(r['seconds']) for r in v] for ds, v in B.items()}, processes=Q.JOBS,
            environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, scipy=scipy.__version__, joblib=joblib.__version__))
(OUT / '48_meta.json').write_text(json.dumps(meta, indent=1, default=str))
print('undefined configurations:', sum(map(len, meta['undefined'].values()))); print('written to', OUT)
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3'),
          language_info=dict(name='python'), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
open(sys.argv[1], 'w').write(json.dumps(nb, indent=1))
