"""Builds notebooks/46_robustness.ipynb (Paper 2, notebook 46): the robustness analyses of PREREG_45 section 5.

Usage: python build_nb46.py out.ipynb <code commit>
"""
import json, sys
CODE_COMMIT = sys.argv[2]
assert len(CODE_COMMIT) == 40
PREREG_COMMIT = 'd4d05f2d37a949fb6007e3377489e407a69835e6'
NB45_CODE = 'bd38e6d18089a5778fe470d83dd2418744413220'

cells = []
md = lambda s: cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
code = lambda s: cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r'''
# Notebook 46: robustness analyses (no claim from any of them alone)

Pre-registration: `preregistration/PREREG_45.md` section 5 ("Notebook 46"), frozen at `''' + PREREG_COMMIT[:7] + r'''`.
How each analysis is run and read: `design/PLAN_46.md`, committed before this run. Code: commit `''' + CODE_COMMIT[:7] + r'''`.

Every analysis repeats the H1 comparison (T1 triggered against its budget-matched periodic comparator, cost
difference per dataset, exact Wilcoxon) with one setting changed:

| | Analysis | Source |
|---|---|---|
| R1, R2 | cost ratio 1:1 and 100:1 | notebook 45 checkpoints (no new runs) |
| R3, R4 | label delay 1 and 3 windows | 40 new stream runs each |
| R5, R6 | 250 and 1,000 labels per retrain (budget 2,500) | 40 each |
| R7 | matched 2% / 5% / 10% prevalence on 37 streams | 37 each at 2% and 10%; 5% from notebook 45 |
| R8 | UNSW-NB15 with the TTL columns restored | 5 |
| R9 | CIC-IoT-2023 flood subset | 5 |

The notebook first checks that the frozen code is unchanged, that it reproduces one notebook 45 stream exactly,
and that the prevalence rule gives the pre-registered set of 37 streams. It stops if any check fails.

**Resumable.** Each finished stream is saved in `results/46/checkpoints/<analysis>/`. After a disconnect, reopen
the notebook and choose Run all: finished streams load from their checkpoints. Standard CPU runtime; High-RAM
recommended (TON_IoT and UNSW-NB15). Output: `paper2_selective_retraining/results/46/`.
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
OUT = P2 / 'results' / '46'; CK = OUT / 'checkpoints'; CK.mkdir(parents=True, exist_ok=True)
CODE_COMMIT = "''' + CODE_COMMIT + r'''"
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
unchanged(NB45_CODE, ['src/paper2/main45.py'])
for t_ in ('test_stats.py', 'test_main46.py'):
    t = subprocess.run([sys.executable, str(REPO / 'tests' / t_)], capture_output=True, text=True)
    print(t.stdout); assert t.returncode == 0, t.stderr
sys.path.insert(0, str(REPO))
from src.paper2.runner import assemble
from src.paper2 import main45 as M
from src.paper2 import main46 as R46
print('code at', subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip(),
      '| frozen code unchanged since', PREREG_COMMIT[:7], '| main45 unchanged since', NB45_CODE[:7], '| tests passed')
SEED_BASE = 4500                      # same stream seeds as notebook 45: 4500 + 10 x dataset index + stream
CIC_IOT = ('cic_iot_2023_flood_only', 'cic_iot_2023', 'CIC', ['Number', 'Weight'])
''')

md('## 1. Inputs: stream files against notebook 42; notebook 45 checkpoints')

code(r'''
m42 = json.loads(META42.read_text())
for ds in [d[0] for d in M.PRIMARY] + [CIC_IOT[0]]:
    sf = STREAMS / f'{ds}.parquet'
    want = m42['files'][sf.name]; got = hashlib.sha256(sf.read_bytes()).hexdigest()
    assert got.startswith(want), f'{ds}: stream file changed since notebook 42'
    print(f'{ds:24s} stream file ok ({want})')
R45, LABS = {}, {}
for ds, file, lab, extra in M.PRIMARY:
    LABS[ds] = lab
    R45[ds] = [pickle.loads((CK45 / f'{ds}_{s}.pkl').read_bytes()) for s in range(M.N_STREAMS)]
    assert [r['stream'] for r in R45[ds]] == list(range(M.N_STREAMS))
R46.add_counts(R45)                       # FN, FP recovered exactly (checked against 10 FN + FP)
D45, _ = R46.h1_diffs(R45)
t45 = M.test_row('H1', D45, 'greater')
assert t45['p'] == 0.71875, f'notebook 45 H1 p not reproduced: {t45["p"]}'
print('notebook 45 checkpoints: 40 streams loaded; H1 p reproduced (0.71875); FN/FP recovered for every stream')
''')

md('## 2. Matched prevalence rule (R7), computed before any model runs')

code(r'''
PLAN7, RULE, KEPT, BEN_EXTRA = {}, [], {}, {}
for ds, file, lab, extra in M.PRIMARY:
    S = pd.read_parquet(STREAMS / f'{ds}.parquet')
    fam = pd.read_parquet(CLEAN / f'{file}.parquet', columns=['family'])['family'].astype(str).to_numpy()
    assert (fam[S.row.to_numpy()] == S.family.to_numpy()).all(), f'{ds}: stream index does not match the data'
    ex, T, kept = R46.prevalence_plan(S, fam)
    PLAN7[ds], KEPT[ds] = ex, kept
    T.insert(0, 'dataset', ds); RULE.append(T)
    BEN_EXTRA[ds] = {}
    for s in kept:
        _, spare = R46.benign_slice(S, fam, s)
        BEN_EXTRA[ds][s] = spare
        need = (2_000 - round(0.02 * 2_000) - 1_900) * M.N_WIN
        assert len(spare) >= need, f'{ds} stream {s}: {len(spare)} spare benign rows in its slice, {need} needed at 2%'
    print(f'{ds:18s} kept streams {kept}')
    del S, fam
RULE = pd.concat(RULE, ignore_index=True); RULE.to_csv(OUT / '46_prevalence_rule.csv', index=False)
dropped = {(ds, s) for ds in KEPT for s in range(M.N_STREAMS) if s not in KEPT[ds]}
print('dropped:', sorted(dropped))
print(RULE[~RULE.fits].to_string(index=False))
assert dropped == R46.EXPECTED_DROP, f'the rule gives a different set than PREREG_45 section 5: {sorted(dropped)}. STOP.'
print(f'rule reproduces the pre-registered set: {sum(len(v) for v in KEPT.values())} streams kept')
''')

md('## 3. Cost ratios 1:1 and 100:1 (R1, R2) from the notebook 45 checkpoints')

code(r'''
TESTS, BYDS, OPS = [], [], []
for name, w in (('R1 cost ratio 1:1', 1), ('R2 cost ratio 100:1', 100)):
    d, base = R46.h1_diffs(R45, fn_weight=w)
    TESTS.append(R46.h1_row(name, d, base)); BYDS += R46.by_dataset(name, d, base, D45)
print(pd.DataFrame(TESTS)[['test', 'n', 'm', 'zeros', 'p', 'p_two_sided', 'p_floor', 'median', 'hl', 'reading']].to_string(index=False))
''')

md('## 4. New runs (checkpointed per stream)')

code(r'''
VARIANTS = {'R3_delay1': dict(delay=1), 'R4_delay3': dict(delay=3),
            'R5_labels250': dict(per_retrain=250), 'R6_labels1000': dict(per_retrain=1000)}
RUNS = {k: {} for k in list(VARIANTS) + ['R7_prev02', 'R7_prev10', 'R8_unsw_ttl', 'R9_cic_iot']}
SECS = []
def ck_run(name, ds, s, fn):
    d = CK / name; d.mkdir(exist_ok=True); f = d / f'{ds}_{s}.pkl'
    if f.exists():
        return pickle.loads(f.read_bytes()), True
    r = fn(); r['stream'] = s; f.write_bytes(pickle.dumps(r)); SECS.append((name, ds, s, r['seconds']))
    return r, False
def show(name, ds, s, r, cached):
    print(f'   {name:14s} {ds:18s} s{s}: ' + ('checkpoint' if cached else f'{r["seconds"]:.0f}s') +
          f' | fires {r["trig"]["fires"]} | labels {r["policies"]["T1:triggered"]["labels"]}')

t_all = time.time()
for i, (ds, file, lab, extra) in enumerate(M.PRIMARY):
    names = list(VARIANTS) + ['R7_prev02', 'R7_prev10']
    want = {n: (KEPT[ds] if n.startswith('R7') else range(M.N_STREAMS)) for n in names}
    if all((CK / n / f'{ds}_{s}.pkl').exists() for n in names for s in want[n]) and (ds != 'unsw_nb15_full' or (CK / 'check' / 'ok.json').exists()):
        for n in names:
            RUNS[n][ds] = [pickle.loads((CK / n / f'{ds}_{s}.pkl').read_bytes()) for s in want[n]]
        print(f'{ds:18s} all from checkpoints'); continue
    t0 = time.time()
    S = pd.read_parquet(STREAMS / f'{ds}.parquet')
    X, fam, H = M.load_dataset(CLEAN, file, extra)
    assert (fam[S.row.to_numpy()] == S.family.to_numpy()).all(), f'{ds}: stream index does not match the data'
    print(f'{ds:18s} loaded {X.shape} in {time.time() - t0:.0f}s')
    if ds == 'unsw_nb15_full' and not (CK / 'check' / 'ok.json').exists():
        # reproduction check: notebook 45 settings through this code path must give notebook 45's counts
        A = assemble(S, X, fam, 0)
        r = R46.run_variant(A, seed=SEED_BASE)
        # fires, purchases and labels are label-free and model-free: they must match exactly
        assert r['trig']['fires'] == R45[ds][0]['trig']['T1']['fires'], 'check failed: fires differ'
        assert r['trig']['purchases'] == R45[ds][0]['trig']['T1']['purchases'], 'check failed: purchases differ'
        # error counts: exact match expected. The forest (n_jobs=-1, as pre-registered) adds tree probabilities in
        # parallel, so a row whose probability is exactly 0.5 can flip between runs. Tolerance (PLAN_46): at most
        # 30 differing rows (0.05% of 60,000) per policy; the difference and the tie rows are printed.
        diffs = {}
        for p in ('T1:frozen', 'T1:triggered', 'T1:periodic'):
            a, b = r['policies'][p], R45[ds][0]['policies'][p]
            assert (a['all_n'], a['labels'], a['retrains']) == (b['all_n'], b['labels'], b['retrains']), f'check failed: {p}'
            diffs[p] = abs(a['all_fn'] - b['all_fn']) + abs(a['all_fp'] - b['all_fp'])
        from src.paper2.runner import Detector
        from src.paper2.triggers import warmup_medians, fill
        med = warmup_medians(A['warm_X']); d0 = Detector(fill(A['warm_X'], med), A['warm_y'], med=med)
        ties = int(sum((d0.rf.predict_proba(fill(x, med))[:, 1] == 0.5).sum() for x in A['Xw']))
        print(f'   reproduction check (UNSW stream 0, {r["seconds"]:.0f}s): fires and purchases identical; '
              f'differing error rows {diffs}; frozen-model rows with probability exactly 0.5: {ties}')
        assert all(v <= 30 for v in diffs.values()), f'check failed: error counts differ by more than 30 rows {diffs}'
        (CK / 'check').mkdir(exist_ok=True)
        (CK / 'check' / 'ok.json').write_text(json.dumps(dict(seconds=r['seconds'], differing_rows=diffs, frozen_tie_rows=ties)))
        print('   reproduction check passed' + (' exactly' if not any(diffs.values()) else ' within the tie tolerance'))
    for n in names:
        RUNS[n][ds] = []
    for s in range(M.N_STREAMS):
        seed = SEED_BASE + 10 * i + s
        A = None
        for n, kw in VARIANTS.items():
            def go():
                global A
                A = A if A is not None else assemble(S, X, fam, s)
                return R46.run_variant(A, seed=seed, **kw)
            r, c = ck_run(n, ds, s, go); RUNS[n][ds].append(r); show(n, ds, s, r, c)
        if s in KEPT[ds]:
            A5, rows5 = R46.stream_at(S, X, fam, s, 0.05, PLAN7[ds], BEN_EXTRA[ds][s])
            ss = S[S.stream == s]
            assert all(np.array_equal(rows5[t], ss[ss.window == t].row.to_numpy()) for t in range(M.N_WIN)), \
                f'{ds} stream {s}: the 5% builder does not return the notebook 42 windows'
            for n, p in (('R7_prev02', 0.02), ('R7_prev10', 0.10)):
                r, c = ck_run(n, ds, s, lambda: R46.run_variant(
                    R46.stream_at(S, X, fam, s, p, PLAN7[ds], BEN_EXTRA[ds][s])[0], seed=seed, prevalence=p))
                RUNS[n][ds].append(r); show(n, ds, s, r, c)
        A = None
    del X, fam, H, S
print(f'primary datasets done; this session {time.time() - t_all:.0f}s')
''')

code(r'''
# R8: UNSW-NB15 with sttl, dttl, ct_state_ttl kept (same rows, same seeds as notebook 45)
ds, file, lab, extra = M.PRIMARY[0]
assert ds == 'unsw_nb15_full'
if all((CK / 'R8_unsw_ttl' / f'{ds}_{s}.pkl').exists() for s in range(M.N_STREAMS)):
    RUNS['R8_unsw_ttl'][ds] = [pickle.loads((CK / 'R8_unsw_ttl' / f'{ds}_{s}.pkl').read_bytes()) for s in range(M.N_STREAMS)]
else:
    S = pd.read_parquet(STREAMS / f'{ds}.parquet')
    X, fam, H = M.load_dataset(CLEAN, file, [])
    Xn, _, _ = M.load_dataset(CLEAN, file, extra); assert X.shape[1] == Xn.shape[1] + 3, 'TTL columns not restored'; del Xn
    print('UNSW with TTL:', X.shape)
    RUNS['R8_unsw_ttl'][ds] = []
    for s in range(M.N_STREAMS):
        r, c = ck_run('R8_unsw_ttl', ds, s, lambda: R46.run_variant(assemble(S, X, fam, s), seed=SEED_BASE + s))
        RUNS['R8_unsw_ttl'][ds].append(r); show('R8_unsw_ttl', ds, s, r, c)
    del X, fam, H, S

# R9: CIC-IoT-2023 flood subset, loaded as in notebook 43 (flood families only; Number and Weight dropped)
ds, file, lab, extra = CIC_IOT
if all((CK / 'R9_cic_iot' / f'{ds}_{s}.pkl').exists() for s in range(M.N_STREAMS)):
    RUNS['R9_cic_iot'][ds] = [pickle.loads((CK / 'R9_cic_iot' / f'{ds}_{s}.pkl').read_bytes()) for s in range(M.N_STREAMS)]
else:
    key = lambda c: ''.join(ch for ch in str(c).lower() if ch.isalnum())
    df = pd.read_parquet(CLEAN / f'{file}.parquet')
    df = df[df['family'].eq('benign') | df['family'].str.startswith(('ddos', 'dos', 'mirai'))].reset_index(drop=True)
    fam = df.pop('family').astype(str).to_numpy()
    if 'time' in df:
        df.pop('time')
    df = df.drop(columns=[c for c in df.columns if key(c) in {'number', 'weight'}])
    assert not any(key(c) in {'number', 'weight'} for c in df.columns)
    X = df.apply(pd.to_numeric, errors='coerce').astype('float32').replace([np.inf, -np.inf], np.nan).to_numpy(); del df
    S = pd.read_parquet(STREAMS / f'{ds}.parquet')
    assert (fam[S.row.to_numpy()] == S.family.to_numpy()).all(), 'CIC-IoT stream index does not match the data'
    print('CIC-IoT-2023 flood:', X.shape)
    RUNS['R9_cic_iot'][ds] = []
    for s in range(M.N_STREAMS):
        r, c = ck_run('R9_cic_iot', ds, s, lambda: R46.run_variant(assemble(S, X, fam, s), seed=SEED_BASE + 80 + s))
        RUNS['R9_cic_iot'][ds].append(r); show('R9_cic_iot', ds, s, r, c)
    del X, fam, S
print('all runs done')
''')

md('## 5. Completeness (a missing outcome stops the analysis)')

code(r'''
for n, R in RUNS.items():
    for ds, recs in R.items():
        want = KEPT[ds] if n.startswith('R7') else list(range(M.N_STREAMS))
        assert [r['stream'] for r in recs] == list(want), f'{n} {ds}: streams {[r["stream"] for r in recs]}'
        for r in recs:
            for p in ('T1:frozen', 'T1:triggered', 'T1:periodic'):
                assert r['policies'][p]['all_n'] == M.FLOWS_STREAM, f'{n} {ds} s{r["stream"]} {p}: flows'
            assert r['policies']['T1:triggered']['labels'] == r['policies']['T1:periodic']['labels']
for n in list(VARIANTS) + ['R7_prev02', 'R7_prev10']:
    assert list(RUNS[n]) == [d[0] for d in M.PRIMARY], f'{n}: a dataset is missing'
print('complete')
''')

md('## 6. Tests (robustness; no claim from any of them alone)')

code(r'''
for n in VARIANTS:
    d, base = R46.h1_diffs(RUNS[n])
    TESTS.append(R46.h1_row(n, d, base)); BYDS += R46.by_dataset(n, d, base, D45); OPS += R46.operational(n, RUNS[n])
# R7: the three levels on the same 37 streams; 5% from notebook 45
R5pc = {ds: [r for r in R45[ds] if r['stream'] in KEPT[ds]] for ds in R45}
for n, R in (('R7 prevalence 2%', RUNS['R7_prev02']), ('R7 prevalence 5%', R5pc), ('R7 prevalence 10%', RUNS['R7_prev10'])):
    d, base = R46.h1_diffs(R)
    TESTS.append(R46.h1_row(n, d, base, note='robustness; 37 matched streams')); BYDS += R46.by_dataset(n, d, base, D45)
    OPS += R46.operational(n, R)
# R8: UNSW with TTL, in place of notebook 45's UNSW, and UNSW alone (streams as units, direction only)
R8 = dict(R45); R8['unsw_nb15_full'] = RUNS['R8_unsw_ttl']['unsw_nb15_full']
d, base = R46.h1_diffs(R8)
TESTS.append(R46.h1_row('R8 UNSW with TTL (8 datasets)', d, base)); BYDS += R46.by_dataset('R8 UNSW with TTL (8 datasets)', d, base, D45)
OPS += R46.operational('R8 UNSW with TTL', RUNS['R8_unsw_ttl'])
for n, recs, cmp_ in (('R8 UNSW with TTL, streams', RUNS['R8_unsw_ttl']['unsw_nb15_full'], R45['unsw_nb15_full']),
                      ('R9 CIC-IoT-2023 flood, streams', RUNS['R9_cic_iot']['cic_iot_2023_flood_only'], None)):
    per = {f's{r["stream"]}': [r] for r in recs}
    d, base = R46.h1_diffs(per)
    TESTS.append(R46.h1_row(n, d, base, unit='stream', note='one dataset; streams are not independent datasets; direction only'))
    if cmp_ is not None:
        d0, _ = R46.h1_diffs({f's{r["stream"]}': [r] for r in cmp_})
        BYDS += R46.by_dataset(n, d, base, d0)
    else:
        BYDS += R46.by_dataset(n, d, base, {})
OPS += R46.operational('R9 CIC-IoT-2023 flood', RUNS['R9_cic_iot'])
TT = pd.DataFrame(TESTS); TT.to_csv(OUT / '46_tests.csv', index=False)
BD = pd.DataFrame(BYDS); BD.to_csv(OUT / '46_by_dataset.csv', index=False)
OP = pd.DataFrame(OPS); OP.to_csv(OUT / '46_operational.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(TT[['test', 'unit', 'n', 'm', 'zeros', 'p', 'p_two_sided', 'p_floor', 'median', 'min', 'max', 'hl', 'ci_low', 'ci_high',
          'practical_median_relative_reduction', 'positive', 'negative', 'harm', 'reading']].to_string(index=False))
print('\nNotebook 45 H1 for comparison: p = 0.71875, median relative reduction -0.0025.')
print('Every row is robustness: no claim rests on it alone; no correction across rows (PLAN_46 section 3).')
''')

code(r'''
OPM = OP.groupby(['analysis', 'policy'])[['all_cost', 'all_bal_acc', 'all_fa_per_10k_benign', 'all_miss_per_1k_attack',
                                          'labels', 'unused_budget', 'retrains', 'quiet_false_fires']].mean()
print(OPM.round(4).to_string())
sec = pd.DataFrame(SECS, columns=['analysis', 'dataset', 'stream', 'seconds'])
meta = dict(code_commit=CODE_COMMIT, prereg_commit=PREREG_COMMIT, nb45_code=NB45_CODE, seed_base=SEED_BASE,
            kept_streams={d: list(map(int, v)) for d, v in KEPT.items()}, dropped=sorted(map(list, dropped)),
            seconds_this_session=sec.groupby('analysis').seconds.describe().round(1).to_dict() if len(sec) else {},
            readings={r['test']: r['reading'] for r in TESTS})
(OUT / '46_meta.json').write_text(json.dumps(meta, indent=1, default=str))
print('written to', OUT)
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3'),
          language_info=dict(name='python'), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
open(sys.argv[1], 'w').write(json.dumps(nb, indent=1))
