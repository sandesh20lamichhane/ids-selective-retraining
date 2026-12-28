"""Builds notebooks/72_attempted_label.ipynb (Paper 2, notebook 72: post hoc sensitivity to the label of "Attempted" flows).

Usage: python build_nb72.py out.ipynb <code commit>
"""
import json, sys
CODE_COMMIT = sys.argv[2]; assert len(CODE_COMMIT) == 40
PLAN_COMMIT = '07dfc2936fdcdcb44c59f3a3172003c10ac9f786'         # PLAN_72 approved by Sandesh and frozen
PREREG_COMMIT = 'd4d05f2d37a949fb6007e3377489e407a69835e6'
NB45_CODE = 'bd38e6d18089a5778fe470d83dd2418744413220'

cells = []
md = lambda s: cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
code = lambda s: cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r'''
# Notebook 72: "Attempted" flows as benign

**Post hoc sensitivity analysis of two datasets, CICIDS2017 and CSE-CIC-IDS2018 (10 streams).** Plan: `design/PLAN_72.md`, frozen at commit `''' + PLAN_COMMIT[:7] + r'''`. Code: commit `''' + CODE_COMMIT[:7] + r'''`. Notebook 45 stays the primary analysis and no earlier file is changed.

1. The original labels are run first and must reproduce notebook 45. Otherwise the notebook stops.
2. The same predictions are scored with the new labels.
3. The streams are run again with the new labels in training and in evaluation.

**Resumable.** You can stop at any time. Every finished stream is saved in `results/72/checkpoints/`. To continue, choose Runtime, Run all.
CPU runtime, High-RAM recommended. Expected time: under 40 minutes (an estimate, not measured). Output: `paper2_selective_retraining/results/72/`.
The folder `checkpoints` holds row-level data. Keep it private.
''')

code(r'''
import os, sys, json, time, pickle, hashlib, platform, subprocess
from pathlib import Path
import numpy as np, pandas as pd, sklearn, scipy, joblib
CODE_COMMIT = "''' + CODE_COMMIT + r'''"
PLAN_COMMIT = "''' + PLAN_COMMIT + r'''"
PREREG_COMMIT = "''' + PREREG_COMMIT + r'''"
NB45_CODE = "''' + NB45_CODE + r'''"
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
RESULTS = P2 / 'results'
STREAMS = RESULTS / '42' / 'streams'
OUT = RESULTS / '72'; CK = OUT / 'checkpoints'; CK.mkdir(parents=True, exist_ok=True)
REPO = Path('/content/ids-selective-retraining') if Path('/content').exists() else Path('/tmp/ids-selective-retraining')
if not REPO.exists():
    subprocess.run(['git', 'clone', '-q', 'https://github.com/sandesh20lamichhane/ids-selective-retraining', str(REPO)], check=True)
subprocess.run(['git', '-C', str(REPO), 'fetch', '-q', 'origin'], check=True)
subprocess.run(['git', '-C', str(REPO), 'checkout', '-q', CODE_COMMIT], check=True)
def unchanged(since, files):
    d = subprocess.run(['git', '-C', str(REPO), 'diff', '--stat', since, CODE_COMMIT, '--'] + files, capture_output=True, text=True, check=True).stdout
    assert d.strip() == '', f'files changed since {since[:7]}:\n' + d
FROZEN = ['src/paper2/runner.py', 'src/paper2/triggers.py', 'src/paper2/stats.py', 'src/paper2/main45.py']
unchanged(NB45_CODE, FROZEN); unchanged(PREREG_COMMIT, ['preregistration/PREREG_45.md', *FROZEN[:3]]); unchanged(PLAN_COMMIT, ['design/PLAN_72.md'])
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
KEY = dict(code=CODE_COMMIT, plan=sha(REPO / 'design' / 'PLAN_72.md'), sklearn=sklearn.__version__, numpy=np.__version__)
passed = CK / f'tests_{CODE_COMMIT[:12]}_{sklearn.__version__}_{np.__version__}.txt'
if not passed.exists():
    print('running the tests on synthetic data (about a minute, once) ...')
    for name in ('test_stats.py', 'test_main72.py'):
        t = subprocess.run([sys.executable, '-W', 'ignore', str(REPO / 'tests' / name)], capture_output=True, text=True)
        print(t.stdout); assert t.returncode == 0, t.stdout + t.stderr
    passed.write_text('passed')
sys.path.insert(0, str(REPO))
from src.paper2 import main45 as M, main71 as F, main72 as G
from src.paper2.runner import RF_KW
ENV = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, scikit_learn=sklearn.__version__, joblib=joblib.__version__, system=platform.platform(), cores=os.cpu_count())
(OUT / 'environment_72.txt').write_text(json.dumps(ENV, indent=1) + '\n\n' + subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout)
print('code at', CODE_COMMIT[:7], '| plan and frozen code unchanged | tests passed\n', ENV, '\nrandom forest:', RF_KW)
SEED_BASE = 4500                      # stream seeds of notebook 45
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_colwidth', 110); pd.set_option('display.max_rows', 300)
def save(name, r):
    f = CK / name; tmp = f.with_suffix('.tmp')
    with open(tmp, 'wb') as h:                 # complete on disk first, then renamed: a stop never leaves half a checkpoint
        h.write(pickle.dumps(dict(KEY, record=r))); h.flush(); os.fsync(h.fileno())
    tmp.replace(f); return r
def load(name):
    f = CK / name
    if not f.exists():
        return None
    d = pickle.loads(f.read_bytes())
    assert {k: d[k] for k in KEY} == KEY, f'{name} was made by other code, another plan or other package versions; move the folder results/72/checkpoints away and start again'
    return d['record']
CHECKS = {}; DS = [(i, *x) for i, x in enumerate(M.PRIMARY) if x[0] in G.DATASETS]      # the index gives the stream seeds of notebook 45
csv = lambda T, name: T.to_csv(OUT / name, index=False)
''')

md('''## 1. Inputs and the marked rows

Hashes against notebooks 42 and 45. Every cleaned row is followed back to its original row, where the mark is kept. The counts must equal those published after notebook 71.''')

code(r'''
m42, m45 = json.loads((RESULTS / '42' / '42_meta.json').read_text()), json.loads((RESULTS / '45' / '45_meta.json').read_text())
assert m45['code_commit'] == NB45_CODE and m45['seed_base'] == SEED_BASE, 'the saved run of notebook 45 used other code or seeds'
SAVED = pd.read_csv(REPO / 'results' / '45' / '45_per_stream_policy.csv'); PUBLIC = REPO / 'results' / '71' / 'attempted'
R45, INPUTS, MARK = {}, {}, {}; size = lambda f: [f.stat().st_size, f.stat().st_mtime]; known = load('input_hashes.pkl') or {}; t0 = time.time()
def equal_counts(a, b):
    k = [c for c in b if c == 'stream' or not pd.api.types.is_numeric_dtype(b[c])]; a, b = (x.sort_values(k).reset_index(drop=True)[list(b)] for x in (a, b)); return a.astype(str).equals(b.astype(str))
for i, ds, file, lab, extra in DS:
    for name, f in ((f'clean/{file}.parquet', CLEAN / f'{file}.parquet'), (f'streams/{ds}.parquet', STREAMS / f'{ds}.parquet')):
        if known.get(name, [None])[0] != size(f):             # hashed once per file version
            known[name] = [size(f), sha(f)]; save('input_hashes.pkl', known)
        INPUTS[name] = known[name][1]
    CHECKS[f'file hashes, {ds}'] = INPUTS[f'clean/{file}.parquet'] == m45['clean_sha256'][ds] and INPUTS[f'streams/{ds}.parquet'].startswith(m42['files'][f'{ds}.parquet']) and m45['stream_sha256_prefix'][ds] == m42['files'][f'{ds}.parquet']
    assert CHECKS[f'file hashes, {ds}'], f'{ds}: an input file differs from the one that notebook 45 used. Stop here and tell Claude.'
    R45[ds] = [pickle.loads((RESULTS / '45' / 'checkpoints' / f'{ds}_{s}.pkl').read_bytes()) for s in range(M.N_STREAMS)]
    m = load(f'marks_{ds}.pkl')
    if m is None:
        C = pd.read_parquet(CLEAN / f'{file}.parquet', columns=['family', 'time']); fam = C.family.astype(str).to_numpy(); mark, _ = G.COUNT.follow_back(THESIS_ROOT, ds, C)
        T = dict(zip(('segment', 'purchased', 'control'), G.COUNT.count_dataset(ds, pd.read_parquet(STREAMS / f'{ds}.parquet'), fam, mark, SAVED[SAVED.dataset == ds], i)))
        same = {k: equal_counts(t, pd.read_csv(PUBLIC / f'71_attempted_{k}.csv').query('dataset == @ds')) for k, t in T.items()}
        m = save(f'marks_{ds}.pkl', dict(mark=mark, same=same)); del C, fam
    MARK[ds] = m['mark']; CHECKS[f'counts of notebook 71, {ds}'] = all(m['same'].values())
    print(f'{ds:18s} files as in notebooks 42 and 45 | {int(m["mark"].sum()):,} marked rows in the cleaned file | counts equal to the published ones: {m["same"]}', flush=True)
    assert all(m['same'].values()), f'{ds}: the counts differ from those of notebook 71. Stop here and tell Claude.'
print(f'inputs read in {time.time() - t0:.0f}s')
''')

md('''## 2. Original labels first

The four T1 policies against the saved records of notebook 45. If one item is outside the borderline range, the notebook stops here and gives no new-label result.''')

code(r'''
def run_all(part, make):
    # one checkpoint per stream; a dataset is loaded only if one of its streams is missing
    out, spent, t_all = {}, [], time.time(); left = lambda: sum(not (CK / f'{part}_{ds}_{s}.pkl').exists() for _, ds, *_ in DS for s in range(M.N_STREAMS)); print(f'{10 - left()} of 10 streams already finished')
    for i, ds, file, lab, extra in DS:
        have = {s: load(f'{part}_{ds}_{s}.pkl') for s in range(M.N_STREAMS)}
        if any(r is None for r in have.values()):
            t0 = time.time(); S = pd.read_parquet(STREAMS / f'{ds}.parquet'); X, fam, H = M.load_dataset(CLEAN, file, extra); print(f'{ds:18s} loaded {X.shape} in {time.time() - t0:.0f}s', flush=True)
            assert (fam[S.row.to_numpy()] == S.family.to_numpy()).all() and len(MARK[ds]) == len(X); T = S if part == 'original' else G.relabel(S, MARK[ds])
            for s in range(M.N_STREAMS):
                if have[s] is None:
                    t0 = time.time(); have[s] = save(f'{part}_{ds}_{s}.pkl', make(S, T, X, H, ds, s, SEED_BASE + 10 * i + s)); spent.append(time.time() - t0)
                    print(f'   stream {s}: {spent[-1]:.0f}s | {have[s]["note"]} | about {left() * np.mean(spent) / 60:.0f} min left in this part', flush=True)
            del S, T, X, fam, H
        out.update({(ds, s): r for s, r in have.items()})
    print(f'complete: {len(out)} streams; this session {time.time() - t_all:.0f}s'); return out
def original(S, T, X, H, ds, s, seed):
    r = G.run_labels(T, X, H, s, seed=seed); c = G.compare_with_45(r, R45[ds][s]); wm, marks = G.marks_of(S, MARK[ds], s)
    mix = {p: G.purchase_mix(S, MARK[ds], s, x['retrain_windows'], seed) for p, x in r['runs'].items()}
    return dict(run=r, comparison=c, warm=wm, marks=marks, mix=mix, note='against notebook 45: ' + str(pd.Series([x['outcome'] for x in c]).value_counts().to_dict()))
ORIG = run_all('original', original)
C = pd.DataFrame([dict(dataset=ds, stream=s, **x) for (ds, s), r in ORIG.items() for x in r['comparison']]); csv(C, '72_reproduction.csv')
print('\n' + C.groupby(['kind', 'outcome']).size().unstack(fill_value=0).to_string())
if (C.outcome != F.EQUAL).any(): print('\nNot exactly equal:'); print(C[C.outcome != F.EQUAL].to_string(index=False))
CHECKS['original labels reproduce notebook 45'] = bool((C.outcome != F.OUTSIDE).all())
if not CHECKS['original labels reproduce notebook 45']: raise G.Stop('THE STOP RULE OF THE PLAN APPLIES: notebook 45 is not reproduced. No new-label result is produced. Please send this output to Claude.')
print('\nNotebook 45 is reproduced. The new labels may be used.')
''')

md('''## 3. New labels

First the predictions of section 2 are scored with the new labels (nothing is trained; the change must be exactly 11 A - 10 M in every window). Then every stream is run from the start with the new labels. If its purchase windows moved, the old windows are run as well.''')

code(r'''
def new_labels(S, T, X, H, ds, s, seed):
    o = ORIG[ds, s]; r = G.run_labels(T, X, H, s, seed=seed); scored = G.rescore(o['run'], o['marks'], r['y'])
    mix = {p: G.purchase_mix(S, MARK[ds], s, x['retrain_windows'], seed) for p, x in r['runs'].items()}; moved = r['trig']['purchases'] != o['run']['trig']['purchases']
    old = G.run_old_windows(T, X, H, s, o['run'], seed=seed) if moved else None
    return dict(run=r, scored=scored, mix=mix, old_windows=old, unmoved=G.check_unmoved(o['run'], scored, r, o['warm'], o['marks'], mix), note=f'T1 purchases {o["run"]["trig"]["purchases"]}, with new labels {r["trig"]["purchases"]}')
RUNS = run_all('new', new_labels)
U = pd.DataFrame([dict(dataset=ds, stream=s, **x) for (ds, s), r in RUNS.items() for x in r['unmoved']]); csv(U, '72_must_stay.csv'); print('\nResults that must not change (streams or policies without a marked training row):'); print(U.groupby('check').ok.agg(['sum', 'size']).to_string())
CHECKS['what must stay the same stays the same'] = bool(U.ok.all()); CHECKS['scoring identity in every window'] = True     # rescore stops otherwise
if not U.ok.all(): print(U[~U.ok].to_string(index=False)); raise G.Stop('a result changed that cannot depend on the new labels. Please send this output to Claude.')
''')

md('''## 4. Alarms and purchases''')

code(r'''
TR = pd.DataFrame([dict(dataset=ds, stream=s, marked_warm_up_rows=int(ORIG[ds, s]['warm'].sum()), version=v, threshold=t['tau'], threshold_disjoint=t['tau_disjoint'], threshold_random=t['tau_perm'], largest_score=max(t['scores']), alarms=str(t['fires']), purchases=str(t['purchases']))
                   for (ds, s), r in RUNS.items() for v, t in ((G.ORIGINAL, ORIG[ds, s]['run']['trig']), (G.NEW, r['run']['trig']))]); csv(TR, '72_alarms.csv'); print(TR.drop(columns=['threshold_disjoint', 'threshold_random']).round(4).to_string(index=False))
B = pd.DataFrame([dict(dataset=ds, stream=s, version=v, policy=p, windows=str(x['run']['runs'][p]['retrain_windows']), **x['mix'][p]) for (ds, s), r in RUNS.items() for v, x in ((G.ORIGINAL, ORIG[ds, s]), (G.NEW, r)) for p in G.POLICIES]); csv(B, '72_purchases.csv')
print('\nPurchases of T1 and of the matched schedule. attack_labels_new: attack labels that remain when marked rows count as benign.'); print(B[B.policy.isin(['triggered', 'periodic']) & (B.purchases > 0)].to_string(index=False))
''')

md('''## 5. Attack rate, recall, FN, FP and weighted error

The error total is 10 FN + FP. **Compare policies only within one version.** A lower error with the new labels is a change of the measure and not a better detector. Recall is computed from summed counts.''')

code(r'''
W = pd.DataFrame([x for (ds, s), r in RUNS.items() for x in G.stream_tables(ds, dict(stream=s, original=ORIG[ds, s]['run'], scored=r['scored'], new=r['run'], old_windows=r['old_windows']), ORIG[ds, s]['marks'])]); csv(W, '72_windows.csv')
P = G.part_table(W); csv(P, '72_parts.csv'); show = ['stream', 'part', 'version', 'policy', 'attack_rows', 'attack_percent', 'recall', 'fn', 'fp', 'error_total', 'marked_rows', 'marked_alerted']
r = W[(W.policy == 'frozen') & (W.version == G.NEW)].groupby(['dataset', 'stream']).attack_rows.agg(['min', 'max']); print('Attack rows per window of 2,000 with the new labels, lowest and highest (before: 100)'); print(r.to_string())
for _, ds, *_ in DS: print(f'\n{ds}, whole stream'); print(P[(P.dataset == ds) & (P.part == 'all')][show].drop(columns='part').round(4).to_string(index=False))
print('\nCICIDS2017 streams 2 and 3 by part, T1 and the matched schedule'); print(P[(P.dataset == 'cicids2017') & P.stream.isin([2, 3]) & (P.part != 'all') & P.policy.isin(['triggered', 'periodic'])][show].round(4).to_string(index=False))
''')

md('''## 6. Matched periodic minus T1

Positive: T1 had the lower weighted error.''')

code(r'''
D = G.pair_table(P); csv(D, '72_pairs.csv'); print(D.round(5).to_string(index=False)); E = G.dataset_table(D); csv(E, '72_datasets.csv'); print('\nThe five streams together'); print(E.round(5).to_string(index=False))
I = W[W.version == G.SCORING].groupby(['dataset', 'stream', 'policy'], sort=False)[['marked_rows', 'marked_alerted']].sum().reset_index(); I['change_of_error_total'] = 11 * I.marked_alerted - 10 * I.marked_rows; csv(I, '72_scoring_identity.csv')
print('\nScoring only: marked rows M, alerts on them A, change 11 A - 10 M'); print(I[I.marked_rows > 0].to_string(index=False))
''')

md('''## 7. H1 with two revised and six unchanged datasets

**Descriptive and post hoc. It does not replace the result of notebook 45.** With the other six datasets fixed, neither support for H1 nor a formal declaration of harm is possible, whatever the two CIC results are (section 6 of the plan). A loss in single datasets is possible and is shown in section 6.''')

code(r'''
H1 = pd.DataFrame([G.descriptive_h1(SAVED, D, v)[0] for v in (G.ORIGINAL, G.NEW)]).set_index('version'); H1.to_csv(OUT / '72_h1_descriptive.csv'); print(H1.T.to_string())
o = pd.read_csv(REPO / 'results' / '45' / '45_tests.csv').iloc[0]; CHECKS['H1 of notebook 45 recomputed'] = abs(H1.loc[G.ORIGINAL, 'p_one_sided_benefit'] - o.p) < 1e-12 and abs(H1.loc[G.ORIGINAL, 'median'] - o['median']) < 1e-9
print('\nOriginal column equal to notebook 45:', CHECKS['H1 of notebook 45 recomputed'])
''')

code(r'''
meta = dict(status='post hoc sensitivity analysis; notebook 45 stays primary', code_commit=CODE_COMMIT, plan='design/PLAN_72.md', plan_commit=PLAN_COMMIT, plan_sha256=KEY['plan'], prereg_commit=PREREG_COMMIT, nb45_code=NB45_CODE, frozen_files={f: sha(REPO / f) for f in FROZEN},
            seed_base=SEED_BASE, random_forest=RF_KW, environment=ENV, input_sha256=INPUTS, reproduction=C.outcome.value_counts().to_dict(), streams_with_moved_purchases=[f'{ds} {s}' for (ds, s), r in RUNS.items() if r['old_windows'] is not None], checks={k: bool(v) for k, v in CHECKS.items()},
            seconds={f'{ds} {s}': dict(original=round(ORIG[ds, s]['run']['seconds'], 1), new=round(r['run']['seconds'], 1)) for (ds, s), r in RUNS.items()})
(OUT / '72_meta.json').write_text(json.dumps(meta, indent=1, default=str)); print('Checks passed:', sum(map(bool, CHECKS.values())), 'of', len(CHECKS)); assert all(CHECKS.values()), CHECKS
print('Streams with moved purchase windows:', meta['streams_with_moved_purchases'] or 'none'); print('\nFINISHED. Everything is written to', OUT)
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3'), language_info=dict(name='python'), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
open(sys.argv[1], 'w').write(json.dumps(nb, indent=1))
