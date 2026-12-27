"""Builds notebooks/44_trigger_diagnostics.ipynb (Paper 2, notebook 44): trigger diagnostics on CIC-IoT-2023 flood.

Usage: python build_nb44.py out.ipynb <code commit>
Protocol: design/DIAG_44.md (committed before the run).
"""
import json, sys
CODE_COMMIT = sys.argv[2]
assert len(CODE_COMMIT) == 40

cells = []
md = lambda s: cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
code = lambda s: cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r'''
# Notebook 44: trigger diagnostics (CIC-IoT-2023 flood subset only)

Protocol: `design/DIAG_44.md`, committed before this run. The code is pinned to commit `''' + CODE_COMMIT[:7] + r'''`.

**What it does:**
* It compares three triggers on **when they fire**:
  * T0, the original v3;
  * T1, the mean-KS trigger with calibration matched to the quiet traffic (primary in notebook 45);
  * T2, the mean of the k largest per-feature KS values, k = max(3, ceil(0.10·p)) (secondary).
* It uses the 5 CIC-IoT-2023 flood streams at 2%, 5% and 10% attack prevalence.

**What it does not do:**
* It runs no retraining policy and computes no cost comparison between policies.
* It does not open the 8 primary datasets.
* It chooses or tunes no trigger. The roles are fixed in the protocol.

**Labels:** used only afterwards, to describe detection and trigger relevance. The frozen warm-up model is the only
model fitted.

**Output:** `paper2_selective_retraining/results/44/`. **Runtime:** about 20-40 minutes.
''')

code(r'''
import os, sys, json, time, subprocess, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore', message='ks_2samp: Exact calculation unsuccessful')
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
OUT = P2 / 'results' / '44'; OUT.mkdir(parents=True, exist_ok=True)
CODE_COMMIT = "''' + CODE_COMMIT + r'''"
REPO = Path('/content/ids-selective-retraining') if Path('/content').exists() else Path('/tmp/ids-selective-retraining')
if not REPO.exists():
    subprocess.run(['git', 'clone', '-q', 'https://github.com/sandesh20lamichhane/ids-selective-retraining', str(REPO)], check=True)
subprocess.run(['git', '-C', str(REPO), 'fetch', '-q', 'origin'], check=True)
subprocess.run(['git', '-C', str(REPO), 'checkout', '-q', CODE_COMMIT], check=True)
sys.path.insert(0, str(REPO))
from src.paper2.triggers import TRIGGERS, calibrate, run_trigger, warmup_medians, fill, top_k, window_score
from src.paper2.runner import assemble, Detector, N_QUIET, N_DRIFT, FN_COST, FP_COST
from src.monitoring.ks_monitor import per_feature_ks
print('code at', subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip())
SEED, WIN, ONSETS, LAST_BUY = 44, 2_000, (N_QUIET, N_QUIET + N_DRIFT // 2), N_QUIET + N_DRIFT - 2
PREVS = (0.02, 0.05, 0.10)
''')

code(r'''
# Same loading as notebooks 42 and 43 (row positions in the stream index refer to this frame)
key = lambda c: ''.join(ch for ch in str(c).lower() if ch.isalnum())
df = pd.read_parquet(CLEAN / 'cic_iot_2023.parquet')
df = df[df['family'].eq('benign') | df['family'].str.startswith(('ddos', 'dos', 'mirai'))].reset_index(drop=True)
fam = df.pop('family').astype(str).to_numpy()
if 'time' in df:
    df.pop('time')
df = df.drop(columns=[c for c in df.columns if key(c) in {'number', 'weight'}])
X = df.apply(pd.to_numeric, errors='coerce').astype('float32').replace([np.inf, -np.inf], np.nan).to_numpy()
FEATURES = list(df.columns); P = X.shape[1]; K = top_k(P); del df
S = pd.read_parquet(STREAMS / 'cic_iot_2023_flood_only.parquet')
assert (fam[S.row.to_numpy()] == S.family.to_numpy()).all(), 'stream index does not match the data'
used = set(S.row.tolist())
nan_rows = int(np.isnan(X[S.row.to_numpy()]).any(1).sum()); nan_cells = int(np.isnan(X[S.row.to_numpy()]).sum())
print(f'{X.shape} | T2 averages the top {K} of {P} features | NaN in stream rows: {nan_cells} cells in {nan_rows} rows')
''')

md('## 1. Streams at 2%, 5% and 10% prevalence (extra rows only from rows no stream uses)')

code(r'''
rng = np.random.default_rng(SEED)
used_arr = np.fromiter(used, dtype=np.int64)
spare = {f_: rng.permutation(np.setdiff1d(np.flatnonzero(fam == f_), used_arr)).tolist() for f_ in np.unique(fam)}
ptr = {f_: 0 for f_ in spare}
reused = {}
def spare_rows(f_, n, s):
    """Rows no stream uses; if those run out, rows of the same family from OTHER streams (never this one; counted)."""
    p = ptr[f_]; out = list(spare[f_][p:p + n]); ptr[f_] = p + len(out)
    if len(out) < n:
        own = set(S.row[S.stream == s].tolist()) | set(S.row[S.stream == -1].tolist())
        other = [i for i in rng.permutation(np.flatnonzero(fam == f_)).tolist() if i in used and i not in own
                 and i not in taken[s]]
        assert len(other) >= n - len(out), f'not enough rows of {f_} for stream {s}'
        add = other[:n - len(out)]; out += add; reused[f_] = reused.get(f_, 0) + len(add)
    taken[s].update(out)
    return np.array(out, dtype=int)
taken = {s: set() for s in range(5)}

def stream_at(s, prev):
    """Row ids and labels of the 30 windows of stream s at prevalence prev (window size 2,000)."""
    ss = S[S.stream == s]; out = []
    for t in range(N_QUIET + N_DRIFT):
        w = ss[ss.window == t]; ben = w.row[w.family == 'benign'].to_numpy(); att = w.row[w.family != 'benign'].to_numpy()
        f_att = w.family[w.family != 'benign'].iloc[0]
        n_att = int(round(prev * WIN))
        if n_att <= len(att):
            att = att[:n_att]
        else:
            att = np.r_[att, spare_rows(f_att, n_att - len(att), s)]
        n_ben = WIN - n_att
        ben = ben[:n_ben] if n_ben <= len(ben) else np.r_[ben, spare_rows('benign', n_ben - len(ben), s)]
        rows = np.r_[ben, att]; y = np.r_[np.zeros(len(ben), int), np.ones(len(att), int)]
        out.append((rows, y, f_att))
    assert all(len(r) == WIN for r, _, _ in out)
    return out

ST = {(s, p): stream_at(s, p) for p in PREVS for s in range(5)}
for p in PREVS:
    a = [int(y.sum()) for s in range(5) for _, y, _ in ST[(s, p)]]
    print(f'prevalence {p:.0%}: attack rows per window {min(a)}-{max(a)}')
print('extra rows taken from other streams (spare rows ran out):', reused or 'none')
for (s, p), W in ST.items():
    allr = np.concatenate([r for r, _, _ in W]); assert len(set(allr.tolist())) == len(allr), f'row reused in stream {s} at {p}'
plan = S[S.segment.isin(['quiet', 'drift'])].groupby(['stream', 'segment']).family.agg(lambda x: sorted(set(x) - {'benign'}))
print(plan.to_string())
''')

md('## 2. Calibrate T0, T1, T2 and replay them (no labels, no model)')

code(r'''
cal_rows, win_rows, fks_rows, t0 = [], [], [], time.time()
for p in PREVS:
    for s in range(5):
        A = assemble(S, X, fam, s)
        med = warmup_medians(A['warm_X']); warm = fill(A['warm_X'], med)
        ref0, seen = warm[A['warm_y'] == 0], warm[A['warm_y'] == 1]
        calp = fill(A['cal_pool'], med)
        Xw = [fill(X[r], med) for r, _, _ in ST[(s, p)]]; yw = [y for _, y, _ in ST[(s, p)]]
        fixed = [per_feature_ks(ref0, W) for W in Xw]               # fixed-reference KS, for relevance
        for tr in TRIGGERS:
            cal = calibrate(ref0, calp, seen, WIN, p, tr, seed=SEED + s)
            run = run_trigger(ref0, Xw, cal['tau_eff'], tr, last_purchase_window=LAST_BUY)
            cal_rows.append(dict(prevalence=p, stream=s, **cal))
            for t in range(len(Xw)):
                win_rows.append(dict(prevalence=p, stream=s, trigger=tr, window=t, score=run['scores'][t],
                                     exceed=run['exceed'][t], fire=t in run['fires'], purchase=t in run['purchases'],
                                     score_fixed_ref=window_score(fixed[t], TRIGGERS[tr]['score']), tau=cal['tau_eff']))
        if p == 0.05:
            for t, f in enumerate(fixed):
                fks_rows.append(dict(stream=s, window=t, **{FEATURES[j]: float(f[j]) for j in range(P)}))
    print(f'prevalence {p:.0%} done ({time.time() - t0:.0f}s)')
CAL = pd.DataFrame(cal_rows); WN = pd.DataFrame(win_rows); FKS = pd.DataFrame(fks_rows)
CAL.to_csv(OUT / '44_calibration.csv', index=False); WN.to_csv(OUT / '44_per_window.csv', index=False)
FKS.to_csv(OUT / '44_feature_ks_5pct.csv', index=False)
print(CAL.pivot_table(index=['prevalence', 'stream'], columns='trigger', values='tau_eff').round(4).to_string())
''')

md('## 3. Outcomes 1-3: quiet fires, detection of each novel family, budget')

code(r'''
ev_rows = []
for (p, s, tr), g in WN.groupby(['prevalence', 'stream', 'trigger']):
    g = g.sort_values('window'); fires = g.window[g.fire].tolist(); buys = g.window[g.purchase].tolist()
    q = g[g.window < N_QUIET]
    for name, o in zip(('A', 'B'), ONSETS):
        first = next((f for f in fires if o <= f < o + 10), None)
        ev_rows.append(dict(prevalence=p, stream=s, trigger=tr, family_event=name, onset=o, detected=first is not None,
                            delay=(first - o) if first is not None else np.nan,
                            purchase_at_first_fire=(first in buys) if first is not None else False,
                            quiet_exceed=int(q.exceed.sum()), quiet_fires=int(q.fire.sum()),
                            budget_gone_before_20=len([b for b in buys if b < ONSETS[1]]) >= 5))
EV = pd.DataFrame(ev_rows); EV.to_csv(OUT / '44_events.csv', index=False)
one = EV.drop_duplicates(['prevalence', 'stream', 'trigger'])
SUM = pd.DataFrame({
    'quiet_exceed_per_100': one.groupby(['prevalence', 'trigger']).quiet_exceed.sum() / (5 * N_QUIET) * 100,
    'quiet_fires_per_100': one.groupby(['prevalence', 'trigger']).quiet_fires.sum() / (5 * N_QUIET) * 100,
    'families_detected_of_10': EV.groupby(['prevalence', 'trigger']).detected.sum(),
    'median_delay': EV.groupby(['prevalence', 'trigger']).delay.median(),
    'detected_with_budget_left': EV.groupby(['prevalence', 'trigger']).purchase_at_first_fire.sum(),
    'streams_budget_gone_before_B': one.groupby(['prevalence', 'trigger']).budget_gone_before_20.sum(),
})
SUM.to_csv(OUT / '44_summary.csv'); print(SUM.round(2).to_string())
''')

md('## 4. Outcome 5: do trigger scores follow the frozen model\'s errors? (labels used afterwards only)')

code(r'''
rel_rows, frz_rows = [], []
for s in range(5):
    A = assemble(S, X, fam, s); med = warmup_medians(A['warm_X'])
    det = Detector(fill(A['warm_X'], med), A['warm_y'], med=med)
    for t, (r, y, f_) in enumerate(ST[(s, 0.05)]):
        pr = det.predict(fill(X[r], med)); fn = int(((pr == 0) & (y == 1)).sum()); fp = int(((pr == 1) & (y == 0)).sum())
        frz_rows.append(dict(stream=s, window=t, family=f_, frozen_cost=(FN_COST * fn + FP_COST * fp) / len(y),
                             frozen_recall=1 - fn / max(1, int(y.sum()))))
FZ = pd.DataFrame(frz_rows); FZ.to_csv(OUT / '44_frozen_per_window.csv', index=False)
m = WN[WN.prevalence == 0.05].merge(FZ, on=['stream', 'window'])
for tr in TRIGGERS:
    g = m[m.trigger == tr]
    rho = [spearmanr(h.score_fixed_ref, h.frozen_cost).statistic for _, h in g.groupby('stream')]
    bad = (g.frozen_recall < 0.8).astype(int)
    auc = roc_auc_score(bad, g.score_fixed_ref) if 0 < bad.sum() < len(bad) else np.nan
    rel_rows.append(dict(trigger=tr, spearman_per_stream=[round(float(x), 3) for x in rho],
                         spearman_median=float(np.nanmedian(rho)), auroc_degraded_windows=auc, degraded_windows=int(bad.sum())))
REL = pd.DataFrame(rel_rows); REL.to_csv(OUT / '44_relevance.csv', index=False); print(REL.to_string())
''')

md('## 5. Outcome 6: why a family is missed (dilution vs looks benign on every feature)')

code(r'''
sep_rows = []
CALm = CAL[CAL.prevalence == 0.05].set_index(['stream', 'trigger'])
for s in range(5):
    A = assemble(S, X, fam, s); med = warmup_medians(A['warm_X']); ref0 = fill(A['warm_X'], med)[A['warm_y'] == 0]
    for name, o in zip(('A', 'B'), ONSETS):
        rows = np.concatenate([r[y == 1] for r, y, _ in ST[(s, 0.05)][o:o + 10]])
        D = per_feature_ks(ref0, fill(X[rows], med)); Ds = np.sort(D)
        ev = EV[(EV.prevalence == 0.05) & (EV.stream == s) & (EV.family_event == name)].set_index('trigger')
        rec = FZ[(FZ.stream == s) & FZ.window.between(o, o + 9)].frozen_recall.mean()
        sep_rows.append(dict(stream=s, event=name, family=ST[(s, 0.05)][o][2], frozen_recall=rec,
                             D_mean=D.mean(), D_topk=Ds[-K:].mean(), D_max=Ds[-1],
                             top_features=[FEATURES[j] for j in np.argsort(D)[-K:][::-1]],
                             pred_shift_mean=0.05 * D.mean(), pred_shift_topk=0.05 * Ds[-K:].mean(),
                             margin_T1=CALm.loc[(s, 'T1'), 'tau_eff'] - CALm.loc[(s, 'T1'), 'disjoint_mean'],
                             margin_T2=CALm.loc[(s, 'T2'), 'tau_eff'] - CALm.loc[(s, 'T2'), 'disjoint_mean'],
                             detected_T0=bool(ev.loc['T0', 'detected']), detected_T1=bool(ev.loc['T1', 'detected']),
                             detected_T2=bool(ev.loc['T2', 'detected'])))
SEP = pd.DataFrame(sep_rows)
def reading(r):
    if r.D_max >= 0.5 and not r.detected_T1 and r.detected_T2:
        return 'supports dilution'
    if r.D_max < 0.2:
        return 'looks benign on every feature'
    return 'unresolved' if not r.detected_T1 else 'detected by T1'
SEP['reading'] = SEP.apply(reading, axis=1)
SEP.to_csv(OUT / '44_family_separability.csv', index=False)
print(SEP.drop(columns=['top_features']).round(3).to_string())
''')

code(r'''
# Pre-stated flags (DIAG_44.md): reported to Sandesh, nothing changed automatically
t1 = SUM.loc[(0.05, 'T1')]
flags = {'T1 quiet fires per 100 quiet windows at 5% > 5': bool(t1.quiet_fires_per_100 > 5),
         'T1 misses more than half the family events at 5%': bool(t1.families_detected_of_10 < 5)}
meta = dict(code_commit=CODE_COMMIT, features=P, top_k=K, nan_cells_stream_rows=nan_cells, nan_rows_stream_rows=nan_rows,
            spare_rows_used={f_: ptr[f_] for f_ in ptr if ptr[f_]}, rows_from_other_streams=reused, flags=flags,
            note='diagnostics only: no retraining policy run, no policy cost compared, trigger roles fixed in DIAG_44.md')
(OUT / '44_meta.json').write_text(json.dumps(meta, indent=1, default=str))
for k, v in flags.items():
    print(('FLAG ' if v else 'ok   ') + k)
print(json.dumps({k: v for k, v in meta.items() if k != 'flags'}, indent=1, default=str))
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3'),
          language_info=dict(name='python'), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
open(sys.argv[1], 'w').write(json.dumps(nb, indent=1))
