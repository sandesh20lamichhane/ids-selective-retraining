"""Builds notebooks/70_schedules_patterns_memory.ipynb (Paper 2, notebook 70; exploratory).

Usage: python build_nb70.py out.ipynb <code commit> [<commit that records the approval of PLAN_70.md>]
Without the approval commit the notebook stops in its first cell.
"""
import json, sys
CODE_COMMIT = sys.argv[2]
APPROVAL_COMMIT = sys.argv[3] if len(sys.argv) > 3 else ''
assert len(CODE_COMMIT) == 40 and len(APPROVAL_COMMIT) in (0, 40)
DESIGN_COMMIT = 'ed1e1a7f60c32de7f280945f0ea9688474f97443'      # the version Sandesh reviewed and approved
PREREG_COMMIT = 'd4d05f2d37a949fb6007e3377489e407a69835e6'
NB45_CODE = 'bd38e6d18089a5778fe470d83dd2418744413220'
NB48_CODE = '0f79d1e166b92047f80a52bf94b38f49d318e91f'
NB49_CODE = '358a0f5c843921c04198b4cf0d2b3dfc44e7ecb9'
STATUS = f'approved at `{DESIGN_COMMIT[:7]}`, approval recorded in commit `{APPROVAL_COMMIT[:7]}`' if APPROVAL_COMMIT else '**not approved yet: this notebook stops in its first cell**'

cells = []
md = lambda s: cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
code = lambda s: cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r'''
# Notebook 70: schedules and label budget, gradual and recurring drift, memory

**Exploratory. Designed after the results of notebooks 45 to 49 were seen.** Plan: `design/PLAN_70.md`, ''' + STATUS + r'''.
Code: commit `''' + CODE_COMMIT[:7] + r'''`. Notebook 45 stays the primary analysis and is not changed.

* **70A:** how much does the error depend on when labels are bought, at an equal number of labels, and how does it fall with the budget?
* **70B:** does triggered retraining do better when the new families arrive gradually, or return?
* **70C:** does keeping all purchased batches help, compared with keeping only the newest?

**Resumable.** You can stop at any time. Every finished part of a stream is saved in `results/70/checkpoints/` (files A, B and C for each stream). To continue, after a stop or a disconnect, choose Runtime, Run all:
finished parts are loaded and only the part that was in progress starts again. CPU runtime, High-RAM recommended. More CPU cores make it faster: about 2 to 4 hours with 8 cores (an estimate). Output: `paper2_selective_retraining/results/70/`.
''')

code(r'''
import os, sys, json, time, pickle, hashlib, platform, subprocess
from pathlib import Path
import numpy as np, pandas as pd, sklearn, scipy, joblib
CODE_COMMIT = "''' + CODE_COMMIT + r'''"
APPROVAL_COMMIT = "''' + APPROVAL_COMMIT + r'''"
DESIGN_COMMIT = "''' + DESIGN_COMMIT + r'''"
assert APPROVAL_COMMIT, 'PLAN_70.md is not approved yet. Do not run this notebook on real data.'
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
CK49 = P2 / 'results' / '49' / 'checkpoints'
OUT = P2 / 'results' / '70'; CK = OUT / 'checkpoints'; CK.mkdir(parents=True, exist_ok=True)
PREREG_COMMIT = "''' + PREREG_COMMIT + r'''"
NB45_CODE = "''' + NB45_CODE + r'''"
NB48_CODE = "''' + NB48_CODE + r'''"
NB49_CODE = "''' + NB49_CODE + r'''"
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
unchanged(NB45_CODE, ['src/paper2/main45.py']); unchanged(NB48_CODE, ['src/paper2/main48.py', 'design/PLAN_48.md']); unchanged(NB49_CODE, ['src/paper2/main49.py', 'design/PLAN_49.md'])
unchanged(NB48_CODE, ['src/paper2/main47.py']); unchanged(APPROVAL_COMMIT, ['design/PLAN_70.md'])
unchanged(DESIGN_COMMIT, ['design/schedules_70.py', 'design/schedules_70.csv', 'design/patterns_70.py', 'design/patterns_70.csv'])
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
PLAN_SHA, PLAN48_SHA, PLAN49_SHA = (sha(REPO / 'design' / f'PLAN_{k}.md') for k in (70, 48, 49))
KEY = dict(code=CODE_COMMIT, plan=PLAN_SHA, sklearn=sklearn.__version__)
passed = CK / f'tests_{CODE_COMMIT[:12]}_{sklearn.__version__}.txt'
if not passed.exists():
    print('running the tests on synthetic data (a few minutes, once) ...')
    t = subprocess.run([sys.executable, '-W', 'ignore', str(REPO / 'tests' / 'test_main70.py')], capture_output=True, text=True)
    print(t.stdout); assert t.returncode == 0, t.stdout + t.stderr
    passed.write_text(t.stdout)
sys.path.insert(0, str(REPO))
from src.paper2 import main45 as M, main49 as N, main70 as Z
from src.paper2.runner import RF_KW, assemble
print('code at', CODE_COMMIT[:7], '| plan and frozen code unchanged | tests passed |', N.JOBS, 'processes | scikit-learn', sklearn.__version__)
print('random forest:', RF_KW)
if sklearn.__version__ != '1.6.1':
    print('NOTE: notebooks 48 and 49 ran with scikit-learn 1.6.1. The checks against their records decide whether this version gives the same results; if not, the run stops.')
SEED_BASE = 4500                      # stream seeds of notebook 45
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_colwidth', 90); pd.set_option('display.max_rows', 200)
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

md('## 1. Inputs: stream files and the saved records of notebooks 45, 48 and 49')

code(r'''
m42 = json.loads(META42.read_text()); LABS = {d: lab for d, _, lab, _ in M.PRIMARY}; assert list(LABS) == list(Z.S70.DATASETS)
R45, A48, B48, R49, INPUTS = {}, {}, {}, {}, {}
def read(f, want=None):
    INPUTS[f'{f.parent.parent.name}/{f.name}'] = sha(f); x = pickle.loads(f.read_bytes())
    assert want is None or (x['code'], x['plan']) == want, f'{f.name}: made by other code or another plan'
    return x if want is None else x['record']
for ds in LABS:
    sf = STREAMS / f'{ds}.parquet'; assert sha(sf).startswith(m42['files'][sf.name]), f'{ds}: stream file changed'
    k = range(M.N_STREAMS); R45[ds] = [read(CK45 / f'{ds}_{s}.pkl') for s in k]; A48[ds], B48[ds] = ([read(CK48 / f'{p}_{ds}_{s}.pkl', (NB48_CODE, PLAN48_SHA)) for s in k] for p in 'AB')
    R49[ds] = [read(CK49 / f'{ds}_{s}.pkl', (NB49_CODE, PLAN49_SHA)) for s in k]
T = pd.read_csv(REPO / 'design' / 'schedules_70.csv'); n_random = 0
assert T[T.kind == 'offset'].windows.tolist() == [str(list(w)) for n in range(1, 6) for w in Z.OFFSETS[n]] and T[T.kind.str.startswith('fixed')].windows.tolist() == [str(list(w)) for w in Z.FIXED_OFFSETS]
for i, ds in enumerate(LABS):
    for s in range(M.N_STREAMS):
        w = [str(list(w)) for v in Z.S70.random_schedules(i, s).values() for w in v]; assert T[(T.kind == 'random') & (T.dataset == ds) & (T.stream.astype(str) == str(s))].windows.tolist() == w; n_random += len(w)
active = sum(bool(N.schedules(a, b)['T1:triggered']) for ds in LABS for a, b in zip(R45[ds], B48[ds]))
saturated = sum(r['configs']['C2ST_R0']['defined'] and r['configs']['C2ST_R0']['tau'] >= 1 for v in A48.values() for r in v)
print(f'{sum(map(len, R45.values()))} streams | schedules equal to design/schedules_70.csv ({len(T)} rows) | T1 bought labels in {active} streams | C2ST with R0 cannot alarm in {saturated} streams')
assert (len(T), n_random, active, saturated) == (3288, 3200, 12, 11), 'the inputs differ from those in PLAN_70'
def data(ds, file, extra):
    t0 = time.time(); S = pd.read_parquet(STREAMS / f'{ds}.parquet'); X, fam, H = M.load_dataset(CLEAN, file, extra); del H
    assert (fam[S.row.to_numpy()] == S.family.to_numpy()).all(), f'{ds}: stream index does not match the data'
    plan, skipped, _ = M.control_plan(S, fam); assert not skipped, f'{ds}: controls skipped {skipped}'
    print(f'{ds:18s} loaded {X.shape} in {time.time() - t0:.0f}s'); return S, X, fam, plan
''')

md('''## 2. All runs, 40 streams, three parts each (checkpointed)

In every stream the run stops if a saved result of notebooks 45, 48 or 49 is not reproduced within the range that rounding at a probability of 0.5 allows, if a gradual or recurring stream differs from `design/patterns_70.csv`, if purchased rows differ from the
prediction of the plan, or if a detector does not repeat its saved scores and alarms in the quiet windows.''')

code(r'''
RA, RB, RC = {}, {}, {}; t_all = time.time(); spent = []; streams = [(ds, s) for ds in LABS for s in range(M.N_STREAMS)]
todo = lambda: sum(not (CK / f'{p}_{ds}_{s}.pkl').exists() for ds, s in streams for p in 'ABC'); print(f'{120 - todo()} of 120 parts already finished')
for i, (ds, file, lab, extra) in enumerate(M.PRIMARY):
    have = {(p, s): load(f'{p}_{ds}_{s}.pkl') for p in 'ABC' for s in range(M.N_STREAMS)}
    if any(r is None for r in have.values()):
        S, X, fam, plan = data(ds, file, extra)
        for s in range(M.N_STREAMS):
            if all(have[p, s] is not None for p in 'ABC'):
                continue
            seed = SEED_BASE + 10 * i + s; t0 = time.time(); new = [p for p in 'ABC' if have[p, s] is None]
            P = Z.prepare(S, X, fam, plan, s, assemble(S, X, fam, s), i=i, seed=seed); V = Z.version(P, X, fam, 'sudden')
            if have['A', s] is None:
                have['A', s] = r = Z.run_a(P, V, R45[ds][s], B48[ds][s], R49[ds][s], i=i, seed=seed); save(f'A_{ds}_{s}.pkl', r)
                print(f'   s{s} 70A: {r["seconds"]:.0f}s | {len(r["runs"])} schedules, {r["models"]} models | saved results reproduced, {len(r["forest_differences"])} differences')
            if have['B', s] is None:
                have['B', s] = r = Z.run_b(P, X, fam, A48[ds][s], R45[ds][s], have['A', s], i=i, seed=seed); save(f'B_{ds}_{s}.pkl', r)
                print(f'   s{s} 70B: {r["seconds"]:.0f}s | {r["models"]} models | quiet windows repeated by all detectors')
            if have['C', s] is None:
                have['C', s] = r = Z.run_c(P, X, fam, have['A', s], have['B', s], seed=seed); save(f'C_{ds}_{s}.pkl', r)
            if len(new) == 3: spent.append(time.time() - t0)
            left = todo() / 3; print(f'   s{s} done' + (f' | about {left * np.mean(spent) / 60:.0f} min left' if spent else f' | {left:.1f} streams left'), flush=True)
        del S, X, fam, plan, P, V
    RA[ds], RB[ds], RC[ds] = ([have[p, s] for s in range(M.N_STREAMS)] for p in 'ABC'); print(f'{ds:18s} done')
assert all(sum(map(len, R.values())) == 40 for R in (RA, RB, RC))
print(f'complete: 40 streams; this session {time.time() - t_all:.0f}s')
D = N.difference_rows(RA); D.to_csv(OUT / '70_forest_check.csv', index=False)
print(f'\nReplay of the saved results: all inside their feasible ranges. Counts that differ from the saved ones: {len(D)}')
if len(D): print(D.head(50).to_string(index=False))
q = pd.DataFrame([dict(pattern=p, trigger=c, d=v['quiet_difference']) for R in RB.values() for r in R for p, x in r['patterns'].items() for c, v in x['detection'].items() if v])
print('\nLargest difference of a quiet-window score from its saved value:'); print(q.pivot_table(index='trigger', columns='pattern', values='d', aggfunc='max', sort=False).to_string())
short = lambda T: T[[c for c in T if c not in ('leave_one_lab_out', 'leave_one_dataset_out', 'relative_leave_out') and not c.startswith('relative ')]]
STATS = ['n', 'm', 'zeros', 'p', 'p_two_sided', 'p_floor', 'hl', 'ci_low', 'ci_high', 'harm', 'meets_10_percent', 'streams_without_purchase']
def leave(T, name):
    for x in T.itertuples():
        o = x.relative_leave_out; v = {**o['leave_one_dataset_out'], **o['leave_one_lab_out']}
        print(f'  {name(x)}: median {x.median_relative_reduction:+.1%} | ' + ', '.join(f'without {k} {z:+.1%}' for k, z in v.items()))
''')

md('''## 3. 70A: is the trigger better than a typical evenly spaced schedule with equal labels?

Lead measure: mean error of all offset schedules with the same number of purchases, minus the triggered error. Above 0, the trigger is better. A stream without a purchase has a difference of exactly 0 and stays in.''')

code(r'''
T1, SA = Z.timing_tests(RA, LABS); pd.concat([T1, SA]).to_csv(OUT / '70A_offset_tests.csv', index=False)
print('T1 (primary)'); print(T1[[*LABS, 'median', 'median_relative_reduction']].round(4).to_string(index=False)); print(T1[STATS].round(4).to_string(index=False))
print('\nSix configurations, Holm over six'); print(SA[['test', *LABS, 'median', 'median_relative_reduction']].round(4).to_string(index=False))
print(SA[['test', *STATS, 'holm_rank', 'p_holm', 'wording']].round(4).to_string(index=False)); print('p_holm is the final adjusted p-value and the only one to interpret.')
print('\nRelative reductions with each dataset and each lab left out (read together, no test):'); leave(pd.concat([T1, SA]), lambda x: x.test)
RT = Z.random_table(RA, LABS); RT.to_csv(OUT / '70A_random_comparison.csv', index=False)
print('\nAgainst the mean of the random schedules (no test). sampling_error: standard error from drawing only 20 schedules per stream and budget'); print(RT.round(4).to_string(index=False))
SB = Z.share_beaten(RA); SB.to_csv(OUT / '70A_share_beaten.csv', index=False)
print('\nShare of the schedules with higher error than the trigger, streams with purchases:'); print(SB.groupby('trigger', sort=False)[['offsets_beaten', 'random_beaten']].agg(['median', 'min', 'max', 'size']).round(2).to_string())
''')

md('''## 4. 70A: were the named schedules unusual?

All 40 streams, no trigger involved, no test. Rank 1 is the lowest error. The best and the worst position are chosen in hindsight.''')

code(r'''
NS = Z.named_schedules(RA); NS.to_csv(OUT / '70A_named_schedules.csv', index=False)
for (name, w), g in NS.groupby(['schedule', 'windows'], sort=False):
    print(f'\n{name} {w}: error above the mean of its {g.offsets.iloc[0]} positions in {g.higher_than_mean.sum()} of 8 datasets, below in {(g.difference < 0).sum()}; median relative difference {g.relative_difference.median():+.1%}')
    print(g.drop(columns=['schedule', 'windows', 'purchases', 'offsets']).round(4).to_string(index=False))
F5 = Z.five_purchases(RA); F5.to_csv(OUT / '70A_five_purchases.csv', index=False)
print('\nThe two schedules with 2,500 labels and their typical positions'); print(F5.round(3).to_string(index=False))
''')

md('## 5. 70A: label budget, single purchases and alignment (descriptive)')

code(r'''
BC = Z.budget_curve(RA); BC.to_csv(OUT / '70A_budget_curve.csv', index=False)
print('Weighted error by number of labels. Best and worst are chosen in hindsight and are not policies.'); print(BC.round(4).to_string(index=False))
SP = Z.single_purchase(RA); SP.to_csv(OUT / '70A_single_purchase.csv', index=False)
print('\nOne purchase: relative error reduction against frozen by window'); print(SP.round(3).to_string(index=False))
SR = Z.schedule_rows(RA, RB); SR.to_csv(OUT / '70_schedules.csv.gz', index=False)
AL = Z.alignment(SR); AL.to_csv(OUT / '70A_alignment.csv', index=False)
print('\nRank correlation of the error with coverage and with actual exposure, within stream and number of purchases (schedules of a stream share data, so no test)'); print(AL.round(2).to_string(index=False))
DL = Z.delay_table(RA); DL.to_csv(OUT / '70A_delay.csv', index=False)
print('\nError inside an event by the windows from the arrival to the first purchase in it (none: no purchase in the event)'); print(DL.round(4).to_string(index=False))
''')

md('''## 6. 70B: detection of gradual and recurring drift

An alarm belongs to the event in which it is given. The strict rule also needs the window before the alarm to lie in the event. `real` means the gradual or recurring stream, `control` its matched control without new families.
In the gradual streams the families have switched completely only in windows 19 and 29, so an alarm after the full switch can hardly be observed.''')

code(r'''
E = Z.detection_rows(RB); E.to_csv(OUT / '70B_events.csv', index=False); Z.alarm_rows(RB).to_csv(OUT / '70B_scores.csv.gz', index=False)
DT = Z.detection_table(E); DT.to_csv(OUT / '70B_detection.csv', index=False)
for p in Z.NEW: print(f'\n{p}'); print(DT[DT.pattern == p].drop(columns='pattern').to_string(index=False))
print('\nAn alarm at a return is a change against the current reference. It does not mean that the family was recognised.')
''')

md('## 7. 70B: retraining on gradual and recurring drift')

code(r'''
TB = Z.pattern_tests(RB, LABS); TB.to_csv(OUT / '70B_tests.csv', index=False)
print('Matched periodic minus triggered'); print(TB[['family', 'pattern', 'test', *LABS, 'median', 'median_relative_reduction']].round(4).to_string(index=False))
print(TB[['pattern', 'test', *STATS, 'holm_rank', 'p_holm', 'wording']].round(4).to_string(index=False)); print('p_holm is the final adjusted p-value and the only one to interpret.')
print('\nRelative reductions with each dataset and each lab left out (read together, no test):'); leave(TB, lambda x: f'{x.pattern}, {x.test}')
AG = Z.pattern_against(RB); AG.to_csv(OUT / '70B_against.csv', index=False)
print('\nAgainst other schedules (no test). A gain with more labels does not show better timing.'); print(AG.drop(columns=list(LABS)).round(4).to_string(index=False))
RV = Z.return_table(RB); RV.to_csv(OUT / '70B_returns.csv', index=False)
print('\nRecurring: first visit and return, medians over datasets'); print(RV.groupby('policy', sort=False)[[c for c in RV if c not in ('policy', 'dataset')]].median().round(3).T.to_string())
FF = Z.first_five(RA, RB); FF.to_csv(OUT / '70B_first_five.csv', index=False)
print('\nAll patterns over the first five windows after a family arrives. The patterns use the same rows again and differ in exposure, so this does not isolate the speed of arrival.'); print(FF.drop(columns=list(LABS)).round(3).to_string(index=False))
FA = Z.first_five_alarms(RB, R45, A48); FA.to_csv(OUT / '70B_first_five_alarms.csv', index=False)
print('\nAlarms in the same five windows, streams'); print(FA.to_string(index=False))
''')

md('''## 8. 70C: keeping all purchased batches or only the newest

Fixed schedule in both arms, identical purchased rows, warm-up kept in both. The arm that keeps everything also trains on more rows, so forgetting and training size cannot be separated completely.''')

code(r'''
MT = Z.memory_test(RC, LABS); MT.to_csv(OUT / '70C_sudden_test.csv', index=False)
print('Sudden streams, newest only minus everything (above 0: keeping everything is better), two-sided test'); print(MT[[*LABS, 'median', 'median_relative_reduction', 'm', 'zeros', 'p', 'p_floor', 'hl', 'ci_low', 'ci_high']].round(4).to_string(index=False))
leave(MT, lambda x: 'leave-out medians')
MR, MC = Z.memory_returns(RC, RB); MR.to_csv(OUT / '70C_returns.csv', index=False); MC.to_csv(OUT / '70C_returns_counts.csv', index=False)
print('\nReturning attacks (no test)'); print(MR.round(3).to_string(index=False)); print(MC.to_string(index=False))
''')

md('## 9. Purchased rows, facts for the readings, files and metadata')

code(r'''
PU = Z.purchase_rows(RA, RB); PU.to_csv(OUT / '70_purchases.csv.gz', index=False); g = PU[PU.arriving != 'none']
print('Purchased rows by class, mean per purchase'); print(PU.groupby(['pattern', 'arriving'], sort=False)[['benign', 'known', 'A', 'B']].mean().round(1).to_string())
miss = g.assign(missing=g.arriving_rows == 0).groupby(['pattern', 'window']).missing.agg(['size', 'sum', 'mean']); print('\nPurchases without a row of the arriving family:'); print(miss[miss['sum'] > 0].round(3).to_string() if miss['sum'].any() else 'none')
F = Z.readings(T1, SA, NS, TB, MT, MC); print('\nFacts for the readings in section 7 of the plan:')
for k, v in F.items(): print(f'  {k}: {v}')
Z.window_rows(RA, RB, RC).to_csv(OUT / '70_window_counts.csv.gz', index=False)
meta = dict(code_commit=CODE_COMMIT, design_commit=DESIGN_COMMIT, approval_commit=APPROVAL_COMMIT, plan='design/PLAN_70.md', plan_sha256=PLAN_SHA, prereg_commit=PREREG_COMMIT, nb48_code=NB48_CODE, nb49_code=NB49_CODE,
            status='exploratory, designed after notebooks 45 to 49', seeds=dict(base=SEED_BASE, rule='base + 10 * dataset number + stream', random_schedules='7000 + 10 * dataset number + stream'), random_forest=RF_KW,
            facts=F, forest_differences=len(D), models=dict(A=sum(r['models'] for v in RA.values() for r in v), B=sum(r['models'] for v in RB.values() for r in v), C=sum(r['models'] for v in RC.values() for r in v)),
            input_sha256=INPUTS, processes=N.JOBS, seconds={k: {ds: [round(r['seconds']) for r in v] for ds, v in R.items()} for k, R in (('A', RA), ('B', RB), ('C', RC))},
            environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, scipy=scipy.__version__, joblib=joblib.__version__))
(OUT / '70_meta.json').write_text(json.dumps(meta, indent=1, default=str)); print('written to', OUT)
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3'),
          language_info=dict(name='python'), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
open(sys.argv[1], 'w').write(json.dumps(nb, indent=1))
