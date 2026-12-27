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

**Run 2 (extension, added 2026-12-27 after run 1's results were seen; `DIAG_44.md` addendum):**
* It adds 20% and 40% attack prevalence.
* It adds three diagnostics:
  * the distance between each novel family and the seen family it replaces;
  * matched null streams, where the seen family continues and no new family arrives, so fires there are chance
    "detections";
  * benign-only variability: the stream's benign rows against consecutive calibration blocks.
* Run 1's outputs stay in `results/44/`.

**This version (2026-12-27, after Sandesh's review at 15:12 UTC):**
* **Fast, full-precision KS.** `src/paper2/triggers.py` computes the KS statistic directly, in float64. It skips
  scipy's exact p-value, which the triggers never use and which made the first run 2 attempt take hours. A check
  cell compares it with scipy on real windows.
* **Corrected missing-value fill.** NaN is now filled with the warm-up medians. Run 1 used 0 whenever the warm-up
  had no NaN.
* **Two output folders:**
  * `results/44/run3_historical/` replays 2%, 5% and 10% with run 1's zero fill. It **must** reproduce run 1
    exactly, or the notebook stops.
  * `results/44/run3_corrected/` holds all five levels with the corrected fill. Every diagnostic uses these. The
    changes the correction makes are listed in `44_median_correction_changes.csv`.
* **Input integrity.** The stream file's sha256 is checked against notebook 42's record, and the clean data file's
  hash is saved.
* **Checkpoints.** Every stream is saved when it is done. If Colab disconnects, run all cells again: finished
  streams are loaded, not recomputed.
* **No overwrites.** Older copies write to `results/44/` or `results/44/run2/`, so they cannot overwrite these
  files.

**Output:** `paper2_selective_retraining/results/44/run3_corrected/` and `run3_historical/`.

**Runtime:** a standard CPU runtime is enough (no GPU, no High-RAM). It takes about 20-40 minutes.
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
OUT = P2 / 'results' / '44' / 'run3_corrected'; OUT.mkdir(parents=True, exist_ok=True)      # corrected preprocessing
HIST = P2 / 'results' / '44' / 'run3_historical'; HIST.mkdir(parents=True, exist_ok=True)  # run 1's zero fill
CK = OUT / 'checkpoints'; CK.mkdir(exist_ok=True)
RUN1 = P2 / 'results' / '44'                    # run 1 outputs, for the mandatory historical check
CODE_COMMIT = "''' + CODE_COMMIT + r'''"
REPO = Path('/content/ids-selective-retraining') if Path('/content').exists() else Path('/tmp/ids-selective-retraining')
if not REPO.exists():
    subprocess.run(['git', 'clone', '-q', 'https://github.com/sandesh20lamichhane/ids-selective-retraining', str(REPO)], check=True)
subprocess.run(['git', '-C', str(REPO), 'fetch', '-q', 'origin'], check=True)
subprocess.run(['git', '-C', str(REPO), 'checkout', '-q', CODE_COMMIT], check=True)
sys.path.insert(0, str(REPO))
from src.paper2.triggers import TRIGGERS, calibrate, run_trigger, warmup_medians, fill, top_k, window_score
from src.paper2.runner import assemble, Detector, N_QUIET, N_DRIFT, FN_COST, FP_COST
from src.paper2.triggers import per_feature_ks          # fast, same statistic as scipy (checked below)
from src.monitoring.ks_monitor import per_feature_ks as per_feature_ks_scipy
import pickle
print('code at', subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip())
SEED, WIN, ONSETS, LAST_BUY = 44, 2_000, (N_QUIET, N_QUIET + N_DRIFT // 2), N_QUIET + N_DRIFT - 2
PREVS = (0.02, 0.05, 0.10, 0.20, 0.40)          # 0.20 and 0.40 added in run 2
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
import hashlib
sf = STREAMS / 'cic_iot_2023_flood_only.parquet'
m42 = json.loads((P2 / 'results' / '42' / '42_meta.json').read_text())
want = m42['files'][sf.name]; got = hashlib.sha256(sf.read_bytes()).hexdigest()
assert got.startswith(want), f'stream file changed since notebook 42: {got[:16]} != {want}'
CLEAN_SHA = hashlib.sha256((CLEAN / 'cic_iot_2023.parquet').read_bytes()).hexdigest()
print('stream file matches notebook 42 record', want, '| clean data sha256', CLEAN_SHA[:16])
S = pd.read_parquet(sf)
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
    key_ = (s, CUR_P); taken.setdefault(key_, set())
    """Rows no stream uses; if those run out, rows of the same family from OTHER streams (never this one; counted)."""
    p = ptr[f_]; out = list(spare[f_][p:p + n]); ptr[f_] = p + len(out)
    if len(out) < n:
        own = OWN[s]
        other = [i for i in rng.permutation(np.flatnonzero(fam == f_)).tolist() if i in used and i not in own
                 and i not in taken[key_]]
        if len(other) < n - len(out):
            raise LookupError(f'not enough rows of {f_} for stream {s}')
        add = other[:n - len(out)]; out += add; lab_ = f'{f_} @ ' + (f'null {CUR_P[1]:.0%}' if isinstance(CUR_P, tuple) else f'{CUR_P:.0%}')
        reused[lab_] = reused.get(lab_, 0) + len(add)
    taken[key_].update(out)
    return np.array(out, dtype=int)
taken = {}
OWN = {s: set(S.row[S.stream.isin([s, -1])].tolist()) for s in range(5)}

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

ST, SKIPPED = {}, []
for p in PREVS:
    CUR_P = p
    if p >= 0.20:                     # run 2 levels: independent replays, spare rows counted from the start again
        ptr = {f_: 0 for f_ in spare}
    for s in range(5):
        try:
            ST[(s, p)] = stream_at(s, p)
        except LookupError as e:
            SKIPPED.append((s, p, str(e))); print(f'SKIPPED stream {s} at {p:.0%}: {e}')
reused_by_prev = {}
for p in PREVS:
    a = [int(y.sum()) for s in range(5) if (s, p) in ST for _, y, _ in ST[(s, p)]]
    print(f'prevalence {p:.0%}: attack rows per window {min(a)}-{max(a)}' if a else f'prevalence {p:.0%}: no stream built')
print('extra rows taken from other streams, by family (spare rows ran out):', reused or 'none')
for (s, p), W in ST.items():
    allr = np.concatenate([r for r, _, _ in W]); assert len(set(allr.tolist())) == len(allr), f'row reused in stream {s} at {p}'
plan = S[S.segment.isin(['quiet', 'drift'])].groupby(['stream', 'segment']).family.agg(lambda x: sorted(set(x) - {'benign'}))
print(plan.to_string())
''')

md('## 2. Calibrate T0, T1, T2 and replay them (no labels, no model): historical and corrected preprocessing')

code(r'''
def historical_medians(warm_X):
    # The fill used in run 1 (bug): warm-up medians only if the warm-up had a NaN, otherwise 0 for every feature
    Xw_ = np.asarray(warm_X, dtype=np.float32)
    return np.nan_to_num(np.nanmedian(Xw_, axis=0)).astype(np.float32) if np.isnan(Xw_).any() \
        else np.zeros(Xw_.shape[1], np.float32)
MEDIANS = {'historical': historical_medians, 'corrected': warmup_medians}

# Check: the fast KS statistic equals scipy's on real windows (stream 0, 5%, first 5 windows)
A = assemble(S, X, fam, 0); med = warmup_medians(A['warm_X']); ref0 = fill(A['warm_X'], med)[A['warm_y'] == 0]
diffs = [np.abs(per_feature_ks(ref0, fill(X[r], med)) - per_feature_ks_scipy(ref0, fill(X[r], med))).max()
         for r, _, _ in ST[(0, 0.05)][:5]]
print(f'largest difference fast (float64) vs scipy KS: {max(diffs):.2e}')
assert max(diffs) < 1e-6, 'fast KS differs from scipy by more than rounding'   # some scipy versions round to float32

def replay(mode, prevs, out_dir):
    ck_dir = out_dir / 'checkpoints'; ck_dir.mkdir(parents=True, exist_ok=True)
    cal_rows, win_rows, fks_rows, t0 = [], [], [], time.time()
    for p in prevs:
        for s in range(5):
            if (s, p) not in ST:
                continue
            ck = ck_dir / f'replay_{p}_{s}.pkl'
            if ck.exists():
                c_, w_, f_ = pickle.loads(ck.read_bytes()); cal_rows += c_; win_rows += w_; fks_rows += f_
                continue
            n_c, n_w, n_f = len(cal_rows), len(win_rows), len(fks_rows)
            A = assemble(S, X, fam, s)
            med = MEDIANS[mode](A['warm_X']); warm = fill(A['warm_X'], med)
            ref0, seen = warm[A['warm_y'] == 0], warm[A['warm_y'] == 1]
            calp = fill(A['cal_pool'], med)
            Xw = [fill(X[r], med) for r, _, _ in ST[(s, p)]]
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
            ck.write_bytes(pickle.dumps((cal_rows[n_c:], win_rows[n_w:], fks_rows[n_f:])))
        print(f'{mode}: prevalence {p:.0%} done ({time.time() - t0:.0f}s)')
    CAL_, WN_, FKS_ = pd.DataFrame(cal_rows), pd.DataFrame(win_rows), pd.DataFrame(fks_rows)
    CAL_.to_csv(out_dir / '44_calibration.csv', index=False); WN_.to_csv(out_dir / '44_per_window.csv', index=False)
    FKS_.to_csv(out_dir / '44_feature_ks_5pct.csv', index=False)
    return CAL_, WN_, FKS_
''')

md("### 2a. Historical preprocessing (run 1's zero fill): must reproduce run 1 exactly (mandatory check)")

code(r'''
CAL_H, WN_H, _ = replay('historical', (0.02, 0.05, 0.10), HIST)
r1 = RUN1 / '44_per_window.csv'
assert r1.exists(), f'run 1 results not found at {r1}: the historical comparison is mandatory'
old = pd.read_csv(r1)
m = old.merge(WN_H, on=['prevalence', 'stream', 'trigger', 'window'], suffixes=('_1', '_h'))
print(f'{len(m)} of {len(old)} run-1 rows matched | largest score difference {(m.score_1 - m.score_h).abs().max():.2e} | '
      f'tau difference {(m.tau_1 - m.tau_h).abs().max():.2e} | exceedances that differ {(m.exceed_1 != m.exceed_h).sum()} | '
      f'fires that differ {(m.fire_1 != m.fire_h).sum()}')
assert len(m) == len(old) == len(WN_H), 'run 1 rows missing'
assert (m.exceed_1 == m.exceed_h).all() and (m.fire_1 == m.fire_h).all(), 'run 1 not reproduced'
assert (m.score_1 - m.score_h).abs().max() < 1e-6, 'run 1 scores not reproduced'
''')

md('### 2b. Corrected preprocessing (warm-up medians): all five prevalences; every later section uses these results')

code(r'''
CAL, WN, FKS = replay('corrected', PREVS, OUT)
print(CAL.pivot_table(index=['prevalence', 'stream'], columns='trigger', values='tau_eff').round(4).to_string())
# What the median correction changed (2%, 5%, 10%; corrected vs historical)
m = WN_H.merge(WN, on=['prevalence', 'stream', 'trigger', 'window'], suffixes=('_h', '_c'))
CH = m.assign(score_changed=(m.score_h - m.score_c).abs() > 1e-12, exceed_changed=m.exceed_h != m.exceed_c,
              fire_changed=m.fire_h != m.fire_c, purchase_changed=m.purchase_h != m.purchase_c)
CHS = CH.groupby(['prevalence', 'trigger', 'stream'])[['score_changed', 'exceed_changed', 'fire_changed',
                                                       'purchase_changed']].sum()
CHS = CHS[CHS.sum(axis=1) > 0]; CHS.to_csv(OUT / '44_median_correction_changes.csv')
print('Changes from the median correction (windows):'); print(CHS.to_string() if len(CHS) else 'none')
print('totals:', CH[['exceed_changed', 'fire_changed', 'purchase_changed']].sum().to_dict())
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

md('## 6. Run 2 addition: distance between each novel family and the seen family it replaces')

code(r'''
# Against a benign reference, a window scores roughly (attack share) x (attack-vs-benign distance), before AND after
# the drift. What a higher share amplifies is the novel-vs-seen difference, about pi x KS(novel, seen) per feature.
ns_rows = []
for s in range(5):
    A = assemble(S, X, fam, s); med = warmup_medians(A['warm_X']); warm = fill(A['warm_X'], med)
    seen_w = warm[A['warm_y'] == 1]
    for name, o in zip(('A', 'B'), ONSETS):
        rows = np.concatenate([r[y == 1] for r, y, _ in ST[(s, 0.05)][o:o + 10]])
        Dn = np.sort(per_feature_ks(seen_w, fill(X[rows], med)))
        for p in PREVS:
            if (s, p) not in ST:
                continue
            c = CAL[(CAL.prevalence == p) & (CAL.stream == s)].set_index('trigger')
            ev = EV[(EV.prevalence == p) & (EV.stream == s) & (EV.family_event == name)].set_index('trigger')
            ns_rows.append(dict(stream=s, event=name, family=ST[(s, 0.05)][o][2], prevalence=p,
                                Dns_mean=Dn.mean(), Dns_topk=Dn[-K:].mean(), Dns_max=Dn[-1],
                                shift_vs_seen_mean=p * Dn.mean(), shift_vs_seen_topk=p * Dn[-K:].mean(),
                                margin_T1=c.loc['T1', 'tau_eff'] - c.loc['T1', 'disjoint_mean'],
                                margin_T2=c.loc['T2', 'tau_eff'] - c.loc['T2', 'disjoint_mean'],
                                detected_T0=bool(ev.loc['T0', 'detected']), detected_T1=bool(ev.loc['T1', 'detected']),
                                detected_T2=bool(ev.loc['T2', 'detected'])))
NS = pd.DataFrame(ns_rows); NS.to_csv(OUT / '44_novel_vs_seen.csv', index=False)
print(NS[NS.prevalence == 0.05][['stream', 'event', 'family', 'Dns_mean', 'Dns_topk', 'Dns_max']].round(3).to_string())
print(NS.groupby('prevalence')[['shift_vs_seen_mean', 'margin_T1', 'shift_vs_seen_topk', 'margin_T2',
                                 'detected_T1', 'detected_T2']].agg({'shift_vs_seen_mean': 'median', 'margin_T1': 'median',
      'shift_vs_seen_topk': 'median', 'margin_T2': 'median', 'detected_T1': 'sum', 'detected_T2': 'sum'}).round(3).to_string())
''')

md('## 7. Run 2 addition: matched null streams (no family change) and benign-only variability')

code(r'''
# Null stream = the same stream at the same prevalence, but the drift windows keep the SEEN family (unused rows of it)
# instead of the novel families. Fires in windows 10-19 and 20-29 of a null stream are chance "detections".
def null_stream(s, p):
    real = ST[(s, p)]; out = list(real[:N_QUIET])
    seen_f = real[0][2]
    for t in range(N_QUIET, N_QUIET + N_DRIFT):
        r, y, _ = real[t]; ben = r[y == 0]; n_att = int(y.sum())
        out.append((np.r_[ben, spare_rows(seen_f, n_att, s)], y.copy(), seen_f))
    return out

NULL, null_rows = {}, []
for p in PREVS:
    CUR_P = ('null', p); ptr = {f_: 0 for f_ in spare}
    for s in range(5):
        if (s, p) not in ST:
            continue
        try:
            NULL[(s, p)] = null_stream(s, p)      # built even when loaded, so the spare-row order stays the same
        except LookupError as e:
            SKIPPED.append((s, f'null {p}', str(e))); print(f'SKIPPED null stream {s} at {p:.0%}: {e}'); continue
        ck = CK / f'null_{p}_{s}.pkl'
        if ck.exists():
            null_rows += pickle.loads(ck.read_bytes()); continue
        n_n = len(null_rows)
        A = assemble(S, X, fam, s); med = warmup_medians(A['warm_X']); ref0 = fill(A['warm_X'], med)[A['warm_y'] == 0]
        Xw = [fill(X[r], med) for r, _, _ in NULL[(s, p)]]
        for tr in TRIGGERS:
            tau = CAL[(CAL.prevalence == p) & (CAL.stream == s) & (CAL.trigger == tr)].tau_eff.iloc[0]
            run = run_trigger(ref0, Xw, tau, tr, last_purchase_window=LAST_BUY)
            for name, o in zip(('A', 'B'), ONSETS):
                first = next((f for f in run['fires'] if o <= f < o + 10), None)
                null_rows.append(dict(prevalence=p, stream=s, trigger=tr, family_event=name, null_detected=first is not None,
                                      null_delay=(first - o) if first is not None else np.nan))
        ck.write_bytes(pickle.dumps(null_rows[n_n:]))
NL = pd.DataFrame(null_rows); NL.to_csv(OUT / '44_null_events.csv', index=False)
CMP = pd.DataFrame({'real_detected_of_events': EV.groupby(['prevalence', 'trigger']).detected.sum(),
                    'null_detected_of_events': NL.groupby(['prevalence', 'trigger']).null_detected.sum(),
                    'events': EV.groupby(['prevalence', 'trigger']).size()})
CMP.to_csv(OUT / '44_real_vs_null.csv'); print(CMP.to_string())
''')

code(r'''
# Benign-only variability (5%): each window's own benign rows (1,900) against the warm-up benign reference, compared
# with 1,900-row consecutive blocks of the benign calibration pool (the blocks behind the disjoint thresholds).
var_rows = []
for s in range(5):
    A = assemble(S, X, fam, s); med = warmup_medians(A['warm_X']); ref0 = fill(A['warm_X'], med)[A['warm_y'] == 0]
    calp = fill(A['cal_pool'], med)
    stream_b = [per_feature_ks(ref0, fill(X[r[y == 0]], med)) for r, y, _ in ST[(s, 0.05)]]
    cal_b = [per_feature_ks(ref0, calp[i:i + 1900]) for i in range(0, len(calp) - 1899, 1900)]
    for kind in ('mean', 'topk'):
        sb = np.array([window_score(f, kind) for f in stream_b]); cb = np.array([window_score(f, kind) for f in cal_b])
        var_rows.append(dict(stream=s, score=kind, stream_benign_mean=sb.mean(), stream_benign_sd=sb.std(ddof=1),
                             stream_benign_min=sb.min(), stream_benign_max=sb.max(), cal_block_mean=cb.mean(),
                             cal_block_sd=cb.std(ddof=1), cal_block_max=cb.max(), n_cal_blocks=len(cb),
                             share_stream_benign_above_cal_max=float((sb > cb.max()).mean())))
VAR = pd.DataFrame(var_rows); VAR.to_csv(OUT / '44_benign_variability.csv', index=False)
print(VAR.round(4).to_string())
''')

code(r'''
# Pre-stated flags (DIAG_44.md): reported to Sandesh, nothing changed automatically
t1 = SUM.loc[(0.05, 'T1')]
flags = {'T1 quiet fires per 100 quiet windows at 5% > 5': bool(t1.quiet_fires_per_100 > 5),
         'T1 misses more than half the family events at 5%': bool(t1.families_detected_of_10 < 5)}
meta = dict(code_commit=CODE_COMMIT, clean_sha256=CLEAN_SHA, stream_sha256_prefix=want, features=P, top_k=K, nan_cells_stream_rows=nan_cells, nan_rows_stream_rows=nan_rows,
            spare_rows_used={f_: ptr[f_] for f_ in ptr if ptr[f_]}, rows_from_other_streams=reused, skipped=SKIPPED, flags=flags,
            note='diagnostics only: no retraining policy run, no policy cost compared, trigger roles fixed in DIAG_44.md')
(OUT / '44_meta.json').write_text(json.dumps(meta, indent=1, default=str))
for k, v in flags.items():
    print(('FLAG ' if v else 'ok   ') + k)
print(json.dumps({k: v for k, v in meta.items() if k != 'flags'}, indent=1, default=str))
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3'),
          language_info=dict(name='python'), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
open(sys.argv[1], 'w').write(json.dumps(nb, indent=1))
