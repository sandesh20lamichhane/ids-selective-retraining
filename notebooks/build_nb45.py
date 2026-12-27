"""Builds notebooks/45_main_experiment.ipynb (Paper 2, notebook 45): the pre-registered main experiment.

Usage: python build_nb45.py out.ipynb <code commit>
"""
import json, sys
CODE_COMMIT = sys.argv[2]
assert len(CODE_COMMIT) == 40
PREREG_COMMIT = 'd4d05f2d37a949fb6007e3377489e407a69835e6'

cells = []
md = lambda s: cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
code = lambda s: cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r'''
# Notebook 45: main experiment (pre-registered)

Pre-registration: `preregistration/PREREG_45.md`, frozen at commit `''' + PREREG_COMMIT[:7] + r'''` (2026-12-27).
Code: commit `''' + CODE_COMMIT[:7] + r'''`. Before anything runs, the notebook checks that the pre-registration, the
policy code (`runner.py`), the triggers (`triggers.py`) and the exact tests (`stats.py`) are byte-identical to the
frozen commit, and runs `tests/test_stats.py`.

* 8 primary datasets from 5 labs, 5 streams each (notebook 42 indices, sha256 checked), prevalence 5%.
* Per stream: T1 with every policy; T2 and T0 with their budget-matched periodic comparators; fixed-reference
  scores; matched no-new-family control streams (triggers only).
* Analysis: H1, S1-S5 with Holm, T0 robustness, sensitivity analyses, trigger diagnostics and controls
  (section 5a). Exact tests from `src/paper2/stats.py`.
* Seeds, fixed here before the run: stream seed = 4500 + 10 × dataset index (0-7, order below) + stream; the
  forest uses `random_state=42` (runner.RF_KW); controls use `default_rng(42 + 1000)` per dataset.

**Resumable.** Each finished stream is saved in `results/45/checkpoints/`. If Colab disconnects, reopen the notebook
and choose Run all: finished streams load from their checkpoints. Expected runtime: about 2-4 hours in total on a
standard CPU runtime (High-RAM recommended for TON_IoT and UNSW-NB15).

Output: `paper2_selective_retraining/results/45/`.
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
OUT = P2 / 'results' / '45'; CK = OUT / 'checkpoints'; CK.mkdir(parents=True, exist_ok=True)
CODE_COMMIT = "''' + CODE_COMMIT + r'''"
PREREG_COMMIT = "''' + PREREG_COMMIT + r'''"
REPO = Path('/content/ids-selective-retraining') if Path('/content').exists() else Path('/tmp/ids-selective-retraining')
if not REPO.exists():
    subprocess.run(['git', 'clone', '-q', 'https://github.com/sandesh20lamichhane/ids-selective-retraining', str(REPO)], check=True)
subprocess.run(['git', '-C', str(REPO), 'fetch', '-q', 'origin'], check=True)
subprocess.run(['git', '-C', str(REPO), 'checkout', '-q', CODE_COMMIT], check=True)
# frozen files must be unchanged since the pre-registration commit
FROZEN = ['preregistration/PREREG_45.md', 'src/paper2/runner.py', 'src/paper2/triggers.py', 'src/paper2/stats.py']
diff = subprocess.run(['git', '-C', str(REPO), 'diff', '--stat', PREREG_COMMIT, CODE_COMMIT, '--'] + FROZEN,
                      capture_output=True, text=True, check=True).stdout
assert diff.strip() == '', 'frozen files changed since the pre-registration commit:\n' + diff
anc = subprocess.run(['git', '-C', str(REPO), 'merge-base', '--is-ancestor', PREREG_COMMIT, CODE_COMMIT])
assert anc.returncode == 0, 'code commit does not descend from the pre-registration commit'
t = subprocess.run([sys.executable, str(REPO / 'tests' / 'test_stats.py')], capture_output=True, text=True)
print(t.stdout); assert t.returncode == 0, t.stderr
sys.path.insert(0, str(REPO))
from src.paper2.runner import assemble
from src.paper2 import main45 as M
print('code at', subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip(),
      '| pre-registration', PREREG_COMMIT[:7], '| frozen files unchanged, stats tests passed')
SEED_BASE = 4500
''')

md('## 1. Input integrity (stream files against notebook 42, clean files recorded)')

code(r'''
m42 = json.loads(META42.read_text())
CLEAN_SHA = {}
for i, (ds, file, lab, extra) in enumerate(M.PRIMARY):
    sf = STREAMS / f'{ds}.parquet'
    want = m42['files'][sf.name]; got = hashlib.sha256(sf.read_bytes()).hexdigest()
    assert got.startswith(want), f'{ds}: stream file changed since notebook 42 ({got[:16]} != {want})'
    CLEAN_SHA[ds] = hashlib.sha256((CLEAN / f'{file}.parquet').read_bytes()).hexdigest()
    print(f'{ds:18s} stream file ok ({want}) | clean sha256 {CLEAN_SHA[ds][:16]}')
''')

md('## 2. Run every stream (checkpointed)')

code(r'''
R, LABS, INFO = {}, {}, {}
t_all = time.time()
for i, (ds, file, lab, extra) in enumerate(M.PRIMARY):
    LABS[ds] = lab
    cks = [CK / f'{ds}_{s}.pkl' for s in range(M.N_STREAMS)]
    S = pd.read_parquet(STREAMS / f'{ds}.parquet')
    if all(c.exists() for c in cks) and (CK / f'{ds}_info.json').exists():
        R[ds] = [pickle.loads(c.read_bytes()) for c in cks]; INFO[ds] = json.loads((CK / f'{ds}_info.json').read_text())
        print(f'{ds:18s} loaded from checkpoints'); continue
    t0 = time.time()
    X, fam, H = M.load_dataset(CLEAN, file, extra)
    assert (fam[S.row.to_numpy()] == S.family.to_numpy()).all(), f'{ds}: stream index does not match the data'
    plan, skipped, seen_of = M.control_plan(S, fam)
    INFO[ds] = dict(lab=lab, features=int(X.shape[1]), control_skipped={int(k): v for k, v in skipped.items()},
                    seen_family={int(k): v for k, v in seen_of.items()},
                    nan_cells_stream_rows=int(np.isnan(X[S.row.to_numpy()]).sum()))
    print(f'{ds:18s} loaded {X.shape} in {time.time() - t0:.0f}s | controls skipped: {skipped or "none"}')
    R[ds] = []
    for s in range(M.N_STREAMS):
        if cks[s].exists():
            R[ds].append(pickle.loads(cks[s].read_bytes())); print(f'   stream {s}: checkpoint'); continue
        A = assemble(S, X, fam, s, row_hash=H)
        r = M.run_one_stream(A, S, s, plan.get(s), X, seed=SEED_BASE + 10 * i + s)
        r['unseen_share'] = float(np.mean(np.concatenate(A['unseen'])))
        cks[s].write_bytes(pickle.dumps(r)); R[ds].append(r)
        print(f'   stream {s}: {r["seconds"]:.0f}s | T1 fires {r["trig"]["T1"]["fires"]} | T2 {r["trig"]["T2"]["fires"]} '
              f'| T0 {r["trig"]["T0"]["fires"]} | control T1 {r["control"].get("T1", {}).get("fires", "skipped")}')
    (CK / f'{ds}_info.json').write_text(json.dumps(INFO[ds], indent=1))
    del X, fam, H, S
print(f'all streams done; this session {time.time() - t_all:.0f}s')
''')

md('## 3. Completeness (a missing primary outcome stops the analysis)')

code(r'''
assert list(R) == [d[0] for d in M.PRIMARY], 'a dataset is missing'
for ds, recs in R.items():
    assert [r['stream'] for r in recs] == list(range(M.N_STREAMS)), f'{ds}: a stream is missing'
    for r in recs:
        for p in [f'T1:{x}' for x in M.T1_POLICIES] + ['T2:triggered', 'T2:periodic', 'T0:triggered', 'T0:periodic']:
            rec = r['policies'][p]
            assert rec['all_n'] == M.FLOWS_STREAM, f'{ds} stream {r["stream"]} {p}: {rec["all_n"]} flows'
            assert np.isfinite(rec['all_bal_acc']), f'{ds} stream {r["stream"]} {p}: balanced accuracy missing'
        for trig in ('T1', 'T2', 'T0'):
            lab = {k: r['policies'][f'{trig}:{k}']['labels'] for k in ('triggered', 'periodic')}
            assert lab['triggered'] == lab['periodic'], f'{ds} stream {r["stream"]} {trig}: labels differ {lab}'
        assert r['policies']['T1:random_time']['labels'] == r['policies']['T1:triggered']['labels']
        assert r['policies']['T1:periodic_fixed']['retrain_windows'] == [4, 10, 16, 22, 28]
print('complete: 8 datasets x 5 streams; label matching and the fixed schedule verified')
''')

md('## 4. Primary and secondary tests (PREREG_45 sections 3, 3a and 4)')

code(r'''
T, D1 = M.primary_and_secondary(R, LABS)
T.to_csv(OUT / '45_tests.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(T[['test', 'alternative', 'n', 'm', 'zeros', 'p', 'p_two_sided', 'p_floor', 'median', 'hl', 'ci_low', 'ci_high',
         'ci_reference_coverage']].to_string(index=False))
print('\nHolm (S1-S5):'); print(T[['test', 'p', 'p_holm', 'significant_holm']].dropna(subset=['p_holm']).to_string(index=False))
h1 = T.iloc[0]
sig = 'statistically significant' if h1['supported'] else 'not statistically significant'
pract = 'at or above the practical threshold' if h1['practical_threshold_met'] else 'below the practical threshold'
print(f"\nH1: {sig} (one-sided p = {h1['p']:.4f}, floor {h1['p_floor']:.4f}), {pract} "
      f"(median relative reduction {h1['practical_median_relative_reduction']:.3f}).")
print('H1 verdict:', 'supported' if h1['supported'] else 'no evidence of benefit',
      '| harm:', 'yes' if h1['harm'] else 'no', '| HL CI coverage label: no-ties reference')
print('Leave-one-dataset-out medians:', np.round(h1['lodo_medians'], 6))
print('Leave-one-lab-out medians:', {k: round(v, 6) for k, v in h1['lolo_medians'].items()})
pd.DataFrame({'dataset': list(D1), 'lab': [LABS[d] for d in D1], 'd_i': [float(v) for v in D1.values()],
              'd_i_exact': [str(v) for v in D1.values()]}).to_csv(OUT / '45_h1_dataset_differences.csv', index=False)
''')

md('## 5. Sensitivity analyses and operational outcomes (labelled; no claims from them alone)')

code(r'''
SENS = M.sensitivity(R, LABS, D1); SENS.to_csv(OUT / '45_sensitivity.csv', index=False)
print(SENS[['test', 'n', 'm', 'p', 'p_floor', 'median', 'hl', 'ci_low', 'ci_high']].to_string(index=False))
PT = M.policy_table(R); PT.to_csv(OUT / '45_per_stream_policy.csv', index=False)
show = ['all_cost', 'all_bal_acc', 'all_fa_per_10k_benign', 'all_miss_per_1k_attack', 'recovery_delay_A', 'recovery_delay_B',
        'labels', 'unused_budget', 'retrains', 'fit_s', 'quiet_false_fires']
OPS = PT.groupby('policy')[show].mean(); OPS.to_csv(OUT / '45_operational_by_policy.csv')
print('\nMean over 40 streams, by policy:'); print(OPS.round(4).to_string())
''')

md('## 6. Trigger diagnostics and matched controls (section 5a; descriptive only)')

code(r'''
DG = M.diagnostics(R)
for k in ('events', 'relevance', 'tests', 'control_pairs', 'control_counts', 'control_delay'):
    if k in DG:
        DG[k].to_csv(OUT / f'45_diag_{k}.csv', index=False)
DG['event_rows'].to_csv(OUT / '45_diag_event_rows.csv', index=False)
DG['control_rows'].to_csv(OUT / '45_diag_control_rows.csv', index=False)
print('Events per dataset and trigger:'); print(DG['events'].to_string(index=False))
print('\nRelevance (fixed reference; degraded = frozen recall < 0.8):'); print(DG['relevance'].to_string(index=False))
print('\nDescriptive tests:'); print(DG['tests'].to_string(index=False))
if 'control_counts' in DG:
    print('\nPaired real vs control events:'); print(DG['control_counts'].to_string(index=False))
    print(DG['control_delay'].to_string(index=False))
    print('Controls estimate how often a trigger fires without a novel family; they do not show which detections the novel family caused.')
''')

code(r'''
meta = dict(code_commit=CODE_COMMIT, prereg_commit=PREREG_COMMIT, clean_sha256=CLEAN_SHA,
            stream_sha256_prefix={d: m42['files'][f'{d}.parquet'] for d in R}, seed_base=SEED_BASE, info=INFO,
            seconds_per_stream={d: [round(r['seconds'], 1) for r in R[d]] for d in R},
            unseen_share={d: [round(r['unseen_share'], 4) for r in R[d]] for d in R},
            h1=dict(p=float(T.iloc[0]['p']), supported=bool(T.iloc[0]['supported']), harm=bool(T.iloc[0]['harm']),
                    practical_threshold_met=bool(T.iloc[0]['practical_threshold_met'])))
(OUT / '45_meta.json').write_text(json.dumps(meta, indent=1, default=str))
print('written to', OUT)
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3'),
          language_info=dict(name='python'), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
open(sys.argv[1], 'w').write(json.dumps(nb, indent=1))
