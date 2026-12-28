"""Builds notebooks/71_final_audit.ipynb (Paper 2, notebook 71: the final audit, no new experiment).

Usage: python build_nb71.py out.ipynb <code commit>
"""
import json, sys
CODE_COMMIT = sys.argv[2]; assert len(CODE_COMMIT) == 40
PLAN_COMMIT = 'fe3c6096b9b9d5827a2b973e7c0eb786e708e11e'         # PLAN_71 frozen after Sandesh's second review
PREREG_COMMIT = 'd4d05f2d37a949fb6007e3377489e407a69835e6'
NB45_CODE = 'bd38e6d18089a5778fe470d83dd2418744413220'

cells = []
md = lambda s: cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
code = lambda s: cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r'''
# Notebook 71: final statistical and reproducibility audit

**A check of notebooks 42 to 49 and 70. No new experiment, dataset, detector or test.** Plan: `design/PLAN_71.md`, frozen at commit `''' + PLAN_COMMIT[:7] + r'''`. Code: commit `''' + CODE_COMMIT[:7] + r'''`.

1. All 40 streams of notebook 45 are run again with its frozen code, its seeds and every policy, and compared with the saved results. The original results are only read and stay the primary analysis.
2. Rows, equal feature vectors, missing values and the use of future data are checked on the real datasets.
3. The saved results of all notebooks are recomputed with independent code.

**Resumable.** You can stop at any time. Every finished part is saved in `results/71/checkpoints/`. To continue after a stop or a disconnect, choose Runtime, Run all: finished parts are loaded and only the part that was in progress starts again.
CPU runtime, High-RAM recommended. The repeat should take about as long as notebook 45 did (about 70 minutes); the other checks come on top. Output: `paper2_selective_retraining/results/71/`.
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
OUT = RESULTS / '71'; REPEAT = OUT / 'repeat45'; CK = OUT / 'checkpoints'
for d in (REPEAT, CK): d.mkdir(parents=True, exist_ok=True)
REPO = Path('/content/ids-selective-retraining') if Path('/content').exists() else Path('/tmp/ids-selective-retraining')
if not REPO.exists():
    subprocess.run(['git', 'clone', '-q', 'https://github.com/sandesh20lamichhane/ids-selective-retraining', str(REPO)], check=True)
subprocess.run(['git', '-C', str(REPO), 'fetch', '-q', 'origin'], check=True)
subprocess.run(['git', '-C', str(REPO), 'checkout', '-q', CODE_COMMIT], check=True)
def unchanged(since, files):
    d = subprocess.run(['git', '-C', str(REPO), 'diff', '--stat', since, CODE_COMMIT, '--'] + files, capture_output=True, text=True, check=True).stdout
    assert d.strip() == '', f'files changed since {since[:7]}:\n' + d
FROZEN = ['src/paper2/runner.py', 'src/paper2/triggers.py', 'src/paper2/stats.py', 'src/paper2/main45.py']
unchanged(NB45_CODE, FROZEN); unchanged(PREREG_COMMIT, ['preregistration/PREREG_45.md', *FROZEN[:3]]); unchanged(PLAN_COMMIT, ['design/PLAN_71.md'])
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
KEY = dict(code=CODE_COMMIT, plan=sha(REPO / 'design' / 'PLAN_71.md'), sklearn=sklearn.__version__, numpy=np.__version__)
passed = CK / f'tests_{CODE_COMMIT[:12]}_{sklearn.__version__}_{np.__version__}.txt'
if not passed.exists():
    print('running the tests on synthetic data (a few minutes, once) ...')
    for name in ('test_stats.py', 'test_main71.py'):
        t = subprocess.run([sys.executable, '-W', 'ignore', str(REPO / 'tests' / name)], capture_output=True, text=True)
        print(t.stdout); assert t.returncode == 0, t.stdout + t.stderr
    passed.write_text('passed')
sys.path.insert(0, str(REPO))
from src.paper2 import main45 as M, main71 as F
from src.paper2.runner import RF_KW
ENV = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, scikit_learn=sklearn.__version__, joblib=joblib.__version__, system=platform.platform(), cores=os.cpu_count())
(OUT / 'environment_71.txt').write_text(json.dumps(ENV, indent=1) + '\n\n' + subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout)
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
    assert {k: d[k] for k in KEY} == KEY, f'{name} was made by other code, another plan or other package versions; move the folder results/71/checkpoints away and start again'
    return d['record']
CHECKS = {}
''')

md('''## 1. Inputs

The hashes of the cleaned data and of the stream files against those that notebooks 42 and 45 saved. The records of notebook 45 are read and never written.''')

code(r'''
m42, m45 = json.loads((RESULTS / '42' / '42_meta.json').read_text()), json.loads((RESULTS / '45' / '45_meta.json').read_text())
R45, INPUTS = {}, {}; LABS = {d: lab for d, _, lab, _ in M.PRIMARY}; t0 = time.time()
assert m45['code_commit'] == NB45_CODE and m45['seed_base'] == SEED_BASE, 'the saved run of notebook 45 used other code or seeds'
size = lambda f: [f.stat().st_size, f.stat().st_mtime]
known = load('input_hashes.pkl') or {}
for ds, file, lab, extra in M.PRIMARY:
    for name, f in ((f'clean/{file}.parquet', CLEAN / f'{file}.parquet'), (f'streams/{ds}.parquet', STREAMS / f'{ds}.parquet')):
        if known.get(name, [None])[0] != size(f):             # hashed once per file version
            known[name] = [size(f), sha(f)]; save('input_hashes.pkl', known)
        INPUTS[name] = known[name][1]
    ok = INPUTS[f'clean/{file}.parquet'] == m45['clean_sha256'][ds], INPUTS[f'streams/{ds}.parquet'].startswith(m42['files'][f'{ds}.parquet']) and m45['stream_sha256_prefix'][ds] == m42['files'][f'{ds}.parquet']
    CHECKS[f'file hashes, {ds}'] = all(ok); print(f'{ds:18s} cleaned data {"as in notebook 45" if ok[0] else "CHANGED"} | streams {"as in notebooks 42 and 45" if ok[1] else "CHANGED"}', flush=True)
    R45[ds] = []
    for s in range(M.N_STREAMS):
        f = RESULTS / '45' / 'checkpoints' / f'{ds}_{s}.pkl'; INPUTS[f'45/checkpoints/{f.name}'] = sha(f); R45[ds].append(pickle.loads(f.read_bytes()))
assert all(CHECKS.values()), 'an input file differs from the one that notebook 45 used. Stop here and tell Claude.'
FUTURE = F.choose_future_streams(R45)
print(f'inputs read in {time.time() - t0:.0f}s | streams for the future-data test: most T1 purchases {FUTURE["purchases"]}, none {FUTURE["none"]}')
''')

md('''## 2. The complete repeat of notebook 45 and the checks on the datasets (checkpointed)

Per dataset: the rows by number, then for each stream the repeat of all 11 policy runs and the controls, equal feature vectors and missing values. In two streams, everything after window 9, 14 or 24 is replaced and nothing before it may change.
Differences do not stop the run. They are collected, and section 6 gives the result.''')

code(r'''
import pyarrow.parquet as pq
RUN, ROWS, FUT = {}, {}, {}; t_all = time.time(); spent = []
jobs = [(ds, s) for ds in LABS for s in range(M.N_STREAMS)]; todo = lambda: sum(not (CK / f'{ds}_{s}.pkl').exists() for ds, s in jobs)
print(f'{40 - todo()} of 40 streams already finished')
for i, (ds, file, lab, extra) in enumerate(M.PRIMARY):
    ROWS[ds] = load(f'rows_{ds}.pkl'); have = {s: load(f'{ds}_{s}.pkl') for s in range(M.N_STREAMS)}
    tests = [(k, s, t) for k, (d, s) in FUTURE.items() if d == ds for t in F.FUTURE]; fut = {x: load('future_{}_{}_{}.pkl'.format(*x)) for x in tests}
    if ROWS[ds] is None or any(r is None for r in [*have.values(), *fut.values()]):
        t0 = time.time(); S = pd.read_parquet(STREAMS / f'{ds}.parquet'); X, fam, H = M.load_dataset(CLEAN, file, extra); plan, skipped, _ = M.control_plan(S, fam)
        drop = {'family', 'time', '__index_level_0__'}; cut = {M.key(e) for e in extra}; names = [c for c in pq.read_schema(CLEAN / f'{file}.parquet').names if c not in drop and M.key(c) not in cut]
        print(f'{ds:18s} loaded {X.shape} in {time.time() - t0:.0f}s', flush=True)
        if ROWS[ds] is None:
            ROWS[ds] = save(f'rows_{ds}.pkl', dict(checks=F.row_checks(S, fam, plan), skipped=skipped, families={int(s): dict(g[g.family != 'benign'].groupby('family').size()) for s, g in S[S.stream >= 0].groupby('stream')}))
        for s in range(M.N_STREAMS):
            if have[s] is not None:
                continue
            t0 = time.time(); r, w = F.repeat_stream(S, X, fam, H, s, plan.get(s), seed=SEED_BASE + 10 * i + s)
            miss, wrong = F.missing_values(S, X, s, plan.get(s), names)
            have[s] = save(f'{ds}_{s}.pkl', dict(record=r, windows=w, comparison=F.compare_stream(r, w, R45[ds][s]), counts=F.count_rows(w, R45[ds][s]), content=F.content_overlap(S, H, s), missing=miss, wrong=wrong))
            spent.append(time.time() - t0); o = pd.Series([x['outcome'] for x in have[s]['comparison']]).value_counts().to_dict()
            print(f'   stream {s}: {spent[-1]:.0f}s | against notebook 45: {o} | about {todo() * np.mean(spent) / 60:.0f} min left', flush=True)
        for (k, s, t), r in fut.items():
            if r is None:
                fut[k, s, t] = r = save(f'future_{k}_{s}_{t}.pkl', F.future_test(S, X, fam, H, s, (s + 1) % M.N_STREAMS, t, have[s]['record'], have[s]['windows'], seed=SEED_BASE + 10 * i + s))
                print(f'   stream {s}, all rows after window {t} replaced: {"nothing before it changed" if all(x["ok"] for x in r["rows"]) else "CHANGED"} ({r["seconds"]:.0f}s)', flush=True)
        del S, X, fam, H, plan
    RUN[ds] = [have[s] for s in range(M.N_STREAMS)]; FUT.update({(ds, *x): r for x, r in fut.items()}); print(f'{ds:18s} done', flush=True)
assert sum(map(len, RUN.values())) == 40 and len(FUT) == 6
print(f'complete: 40 streams; this session {time.time() - t_all:.0f}s')
R = {ds: [x['record'] for x in v] for ds, v in RUN.items()}
''')

md('''## 3. The repeat against notebook 45

`exactly equal`; `inside the borderline range`: not equal, but explained by rows with a forest probability of 0.5 up to rounding; `OUTSIDE THE RANGE`. Notebook 45 did not save the predictions of single rows, so the number of changed predictions is not known. FN and FP totals, their differences, borderline rows and ranges are given instead.''')

code(r'''
add = lambda key: pd.DataFrame([dict(dataset=ds, stream=s, **row) for ds, v in RUN.items() for s, x in enumerate(v) for row in x[key]])
C = add('comparison'); C.to_csv(REPEAT / '71_comparison.csv', index=False); N = add('counts'); N.to_csv(REPEAT / '71_fn_fp_totals.csv', index=False)
print(C.groupby(['kind', 'outcome']).size().unstack(fill_value=0).to_string())
print(f'\n{len(N)} policy runs. FN: notebook 45 {N.fn_saved.sum()}, repeat {N.fn_repeat.sum()}, sum of absolute differences {N.fn_difference.sum()}. FP: {N.fp_saved.sum()}, {N.fp_repeat.sum()}, {N.fp_difference.sum()}.')
print(f'Borderline rows: {N.borderline_attack_rows.sum()} attack and {N.borderline_benign_rows.sum()} benign predictions, in {((N.borderline_attack_rows + N.borderline_benign_rows) > 0).sum()} runs.')
D = N[(N.fn_difference > 0) | (N.fp_difference > 0)]
if len(D): print('\nRuns with different totals:'); print(D.to_string(index=False))
Q = C[C.outcome != F.EQUAL]
if len(Q): print('\nEverything that is not exactly equal:'); print(Q.to_string(index=False))
''')

md('''## 4. The tests of the repeat beside those of notebook 45

Computed only for this comparison. This is not new evidence: same data, same streams, same seeds.''')

code(r'''
T, D1 = M.primary_and_secondary(R, LABS); T.to_csv(REPEAT / 'repeat_45_tests.csv', index=False)
SENS = M.sensitivity(R, LABS, D1); SENS.to_csv(REPEAT / 'repeat_45_sensitivity.csv', index=False)
PT = M.policy_table(R); PT.to_csv(REPEAT / 'repeat_45_per_stream_policy.csv', index=False)
H1 = pd.DataFrame({'dataset': list(D1), 'lab': [LABS[d] for d in D1], 'd_i': [float(v) for v in D1.values()], 'd_i_exact': [str(v) for v in D1.values()]}); H1.to_csv(REPEAT / 'repeat_45_h1_dataset_differences.csv', index=False)
DG = M.diagnostics(R); TABLES = {'45_sensitivity.csv': (SENS, ['test']), '45_h1_dataset_differences.csv': (H1, ['dataset']), '45_tests.csv': (T, ['test'])}
for k in ('events', 'relevance', 'tests', 'control_pairs', 'control_counts', 'control_delay', 'event_rows', 'control_rows'):
    DG[k].to_csv(REPEAT / f'repeat_45_diag_{k}.csv', index=False); TABLES[f'45_diag_{k}.csv'] = (DG[k], [c for c in ('dataset', 'stream', 'trigger', 'event', 'measure') if c in DG[k]])
OLD = {k: pd.read_csv(RESULTS / '45' / k) for k in TABLES}
I = F.compare_inference(T, OLD['45_tests.csv']); I.to_csv(REPEAT / '71_inference.csv', index=False); print(I.round(6).to_string(index=False))
CELLS = []
for k, (new, keys) in TABLES.items():
    new = pd.read_csv(REPEAT / f'repeat_{k}'); d = F.compare_tables(new, OLD[k], keys); CELLS += [dict(table=k, **x) for x in d]; print(f'{k:36s} {len(OLD[k])} rows, cells that differ: {len(d)}')
pd.DataFrame(CELLS, columns=['table', 'row', 'column', 'saved', 'repeat']).to_csv(REPEAT / '71_table_differences.csv', index=False)
F.window_table({(ds, s): x['windows'] for ds, v in RUN.items() for s, x in enumerate(v)}).to_csv(REPEAT / '71_window_counts.csv.gz', index=False)
F.score_table(R).to_csv(REPEAT / '71_scores.csv.gz', index=False); F.threshold_table(R).to_csv(REPEAT / '71_thresholds.csv', index=False)
''')

md('## 5. Rows, equal feature vectors, missing values, future data')

code(r'''
A = pd.DataFrame([dict(dataset=ds, **x) for ds, r in ROWS.items() for x in r['checks']]); A.to_csv(OUT / '71_row_checks.csv', index=False); print('Rows by number'); print(A.pivot(index='check', columns='dataset', values='ok')[list(LABS)].to_string())
for ds, g in A.groupby('dataset', sort=False): CHECKS[f'rows, {ds}'] = bool(g.ok.all())
print('\nShared on purpose, not faults:'); print('\n'.join(f'  {a}: {b}' for a, b in F.SHARED_ON_PURPOSE))
O = pd.DataFrame([dict(dataset=ds, **x['content']) for ds, v in RUN.items() for x in v]); O.to_csv(OUT / '71_equal_vectors.csv', index=False)
print('\nEqual feature vectors under different row numbers: mean share over the 5 streams (known overlaps, reported and not repaired)'); print(O.groupby('dataset', sort=False).mean().drop(columns='stream').T.round(4).to_string())
o42 = pd.read_csv(RESULTS / '42' / '42_stream_overlap.csv'); J = O.merge(o42, on=['dataset', 'stream'], suffixes=('', '_42')); cols = [c for c in o42 if c not in ('dataset', 'stream')]
CHECKS['equal vectors as in notebook 42'] = len(J) == 40 and all((J[c].round(4) - J[f'{c}_42']).abs().max() < 1e-9 for c in cols); print('the four shares of notebook 42 are reproduced:', CHECKS['equal vectors as in notebook 42'])
V = pd.concat([x['missing'].assign(dataset=ds) for ds, v in RUN.items() for x in v], ignore_index=True); V.to_csv(OUT / '71_missing_by_feature.csv.gz', index=False); W = F.missing_summary(V); W.to_csv(OUT / '71_missing_summary.csv', index=False)
print('\nMissing values. A feature without any value in the warm-up is filled with 0 by the frozen rule. All counts are shown, zeros included.'); print(W.to_string(index=False))
Z = V[(V.filled_with_0 > 0) | (V.filled_from == 'no value in the warm-up')]; print('\nFeatures with cells filled with 0:' if len(Z) else '\nNo cell was filled with 0.')
if len(Z): print(Z.groupby(['dataset', 'feature', 'filled_from'], sort=False).agg(streams=('stream', 'nunique'), cells=('filled_with_0', 'sum')).reset_index().to_string(index=False))
wrong = [(ds, s, w) for ds, v in RUN.items() for s, x in enumerate(v) for w in x['wrong']]; CHECKS['missing values filled by the frozen rule only'] = not wrong; print('cells filled with anything else than the rule gives:', wrong or 'none')
E = pd.DataFrame([dict(dataset=ds, stream=s, chosen_for=k, replaced_after_window=t, **x) for (ds, k, s, t), r in FUT.items() for x in r['rows']]); E.to_csv(OUT / '71_future_data.csv', index=False)
CHECKS['no use of future data'] = bool(E.ok.all()); print('\nFuture data. ok: nothing up to that window changed. changed_later: the replacement did change later windows.'); print(E.pivot_table(index='run', columns=['dataset', 'stream', 'replaced_after_window'], values='ok', aggfunc='all').to_string())
print('Runs in which later windows changed:', int(E.changed_later.sum()), 'of', len(E)); print('Left out because they are retrospective by design: the matched schedules of T1, T2 and T0, and the random-time schedule of S3.')
''')

md('## 6. Result of the repeat and of the dataset checks')

code(r'''
VERDICT = F.verdict(C, I, CHECKS)
meta = dict(code_commit=CODE_COMMIT, plan_commit=PLAN_COMMIT, plan='design/PLAN_71.md', plan_sha256=KEY['plan'], prereg_commit=PREREG_COMMIT, nb45_code=NB45_CODE, frozen_files={f: sha(REPO / f) for f in FROZEN}, seeds=dict(base=SEED_BASE, rule='base + 10 * dataset number + stream'),
            random_forest=RF_KW, environment=ENV, input_sha256=INPUTS, future_streams={k: list(v) for k, v in FUTURE.items()}, controls_skipped={ds: r['skipped'] for ds, r in ROWS.items()}, checks=CHECKS, verdict=VERDICT, cells_that_differ=len(CELLS),
            seconds_per_stream={ds: [round(r['seconds'], 1) for r in v] for ds, v in R.items()}, status='audit; a reproduction with the same data, streams and seeds, not new evidence')
(OUT / '71_meta.json').write_text(json.dumps(meta, indent=1, default=str))
print('Repeat of notebook 45:', VERDICT['repeat']); print('Compared runs:', VERDICT['outcomes'], '| all p-values equal:', VERDICT['same_p_values'], '| all conclusions equal:', bool(I.same_conclusion.all()))
print('Dataset checks passed:', sum(CHECKS.values()), 'of', len(CHECKS))
print('\n*** STOP RULE OF THE PLAN APPLIES: ' + '; '.join(VERDICT['reasons']) + '. Nothing is corrected. Please tell Claude. ***' if VERDICT['stop'] else '\nNo reason to stop.')
''')

md('''## 7. Recomputation of all saved results (part A of the audit)

Runs `audit/71_audit.py` twice on the fresh copy of the repository: with the repository alone, where missing files must be listed as UNAVAILABLE, and with the result folders on Drive, where nothing may be unavailable.''')

code(r'''
def part_a(name, extra):
    p = subprocess.run([sys.executable, '-W', 'ignore', str(REPO / 'audit' / '71_audit.py'), '--out', str(OUT / name), *extra], capture_output=True, text=True); (OUT / f'{name}.txt').write_text(p.stdout + p.stderr)
    T = pd.read_csv(OUT / name / '71_checks.csv') if (OUT / name / '71_checks.csv').exists() and p.returncode in (0, 1) and 'Traceback' not in p.stderr else None; return p, T
subprocess.run(['git', '-C', str(REPO), 'status', '--short'])
p0, T0 = part_a('audit_repository_only', []); print('Repository only:', p0.stdout.strip().splitlines()[-1] if T0 is not None else p0.stderr[-1500:])
p1, T1 = part_a('audit_with_drive_files', ['--extra', str(RESULTS)]); print(p1.stdout if T1 is not None else p1.stdout + p1.stderr[-3000:])
bad = [] if T0 is not None and T1 is not None else ['part A did not finish']
if not bad: bad = T0.check[T0.result == 'FAIL'].tolist() + T1.check[T1.result != 'pass'].tolist()
print('\nPART A: every check passed and none is unavailable with the files on Drive.' if not bad else '\n*** PART A needs attention: ' + '; '.join(bad) + ' ***')
meta['part_a'] = dict(repository_only=None if T0 is None else T0.result.value_counts().to_dict(), with_drive_files=None if T1 is None else T1.result.value_counts().to_dict(), attention=bad); (OUT / '71_meta.json').write_text(json.dumps(meta, indent=1, default=str))
print('\nFINISHED. Everything is written to', OUT)
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3'), language_info=dict(name='python'), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
open(sys.argv[1], 'w').write(json.dumps(nb, indent=1))
