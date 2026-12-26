import json, sys
cells = []
def md(s): cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
def code(s): cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r'''
# Notebook 35: audit of the adaptation results (Paper 2)

**Paper 2:** when does selective retraining help intrusion detection under a label budget?

This notebook adds no hypothesis. It re-runs notebook 27's UNSW-NB15 design **verbatim** (same streams, seeds, detector,
hardened v3 trigger) and saves what notebook 27 did not: per-window confusion counts for every policy, false-positive
rates, the label cost of *both* budgets, fire positions, attack prevalence, and a fingerprint of each quiet stream.

It answers six audit questions (printed at the end):

- **A1 Reproduction.** Do recall values match notebook 27's saved JSON to within 1e-6?
- **A2 Label cost.** What does each policy really spend (250 and 2,500 budgets separately)?
- **A3 False positives.** Does the "sign flip" survive when false-positive rate is reported next to recall?
- **A4 Onset window.** How much of sliding retraining's deficit comes from its first drift window, which it predicts with a model trained on a benign-only quiet window?
- **A5 Independence.** How many distinct quiet streams are there across the 12 seed x breadth cells?
- **A6 Pool memory.** How many times does the hardened trigger fire, i.e. does the label pool ever accumulate?

Runtime: about 15 to 30 minutes on a standard Colab CPU. Results go to `phd_thesis/paper2_retraining/results/35/`.
''')
code(r'''
import sys, hashlib, json, time, inspect
from pathlib import Path
try:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
except Exception:
    pass
THESIS_ROOT = Path('/content/drive/MyDrive/phd_thesis')
if str(THESIS_ROOT) not in sys.path:
    sys.path.insert(0, str(THESIS_ROOT))
OUT = THESIS_ROOT / 'paper2_retraining' / 'results' / '35'
OUT.mkdir(parents=True, exist_ok=True)

import numpy as np, pandas as pd
from src.utils.seeding import set_global_seed
from src.streaming.replay import train_detector
from src.adaptation.cost_eval import run_instrumented, micro_metrics
from src.adaptation.trigger_v3 import tau_v3, run_triggered_persist

# The code must be the code that produced the paper's numbers: compare with the
# public repository (github.com/sandesh20lamichhane/ids-drift-localization, main).
EXPECTED_SHA16 = {'src/adaptation/cost_eval.py': 'd7a7836837b31e43',
                  'src/adaptation/trigger_v3.py': '15f4a495f3c79828',
                  'src/streaming/replay.py': '75208d422c1c2730',
                  'src/monitoring/ks_monitor.py': '13f6213dbf947775'}
code_check = {}
for rel, want in EXPECTED_SHA16.items():
    got = hashlib.sha256((THESIS_ROOT / rel).read_bytes()).hexdigest()[:16]
    code_check[rel] = dict(expected=want, drive=got, same=(got == want))
    print(f"{rel:35s} drive {got}  repo {want}  {'OK' if got == want else 'DIFFERENT'}")
if not all(v['same'] for v in code_check.values()):
    print('\nWARNING: Drive src differs from the public repo. The run continues; A1 will show whether numbers still match.')
''')
code(r'''
# --- notebook 27 config, verbatim ---
RF_KW = dict(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
SEEDS         = [42, 7, 123, 2024]
BREADTHS      = [1, 2, 4]
WINDOW_SIZE   = 5000
QUIET_WINDOWS = 10
TRAIN_BENIGN  = 25000
BURN_IN, N_PERM, PERM_Q, K_PERSIST = 4, 200, 0.999, 2

# notebook 27 saved recall values (data/processed/phase7_27_regime_confirm_v3.json)
SAVED27 = json.loads(''' + "'''" + '__SAVED27__' + "'''" + r''')
SAVED27 = {(r['seed'], r['breadth']): r for r in SAVED27}
print('config set;', len(SAVED27), 'saved notebook-27 cells loaded')
''')
code(r'''
# --- UNSW loading, notebook 27 verbatim ---
def _find_unsw_files():
    for sub in ('data/processed', 'data/interim', 'data/raw'):
        d = THESIS_ROOT / sub
        if not d.exists():
            continue
        hits = []
        for p in ('unsw*.parquet', 'UNSW*.parquet', '*unsw*.parquet'):
            hits += list(d.rglob(p))
        if hits:
            return ('parquet', sorted(set(hits)))
    for sub in ('data/raw', 'data/raw/unsw_nb15', 'data/raw/UNSW-NB15'):
        d = THESIS_ROOT / sub
        if d.exists():
            csvs = [c for c in sorted(d.rglob('*.csv')) if 'unsw' in c.name.lower()]
            if csvs:
                return ('csv', csvs)
    return (None, [])

def _pick(df, names):
    low = {c.lower(): c for c in df.columns}
    for nm in names:
        if nm.lower() in low:
            return low[nm.lower()]
    return None

kind, files = _find_unsw_files()
assert kind is not None, 'No UNSW parquet/csv found.'
print('UNSW files:', [str(f.relative_to(THESIS_ROOT)) for f in files])
df_raw = (pd.concat([pd.read_parquet(p) for p in files], ignore_index=True) if kind == 'parquet'
          else pd.concat([pd.read_csv(p, low_memory=False) for p in files], ignore_index=True))
cat_col = _pick(df_raw, ['attack_category', 'attack_cat', 'attackcat', 'category'])
lab_col = _pick(df_raw, ['label', 'Label', 'is_attack'])
id_like = [c for c in df_raw.columns if c.lower() in (
    'id', 'srcip', 'dstip', 'sport', 'dsport', 'stime', 'ltime', 'source_file', 'attempted')]
fams = df_raw[cat_col].astype(str).str.strip().str.lower().replace(
    {'': 'benign', 'normal': 'benign', 'nan': 'benign', '-': 'benign'})
feat = df_raw.drop(columns=[c for c in [cat_col, lab_col] + id_like if c], errors='ignore')
feat = feat.apply(pd.to_numeric, errors='coerce')
feat = feat.loc[:, feat.notna().mean() > 0.99].fillna(0.0).astype('float32')
X_all = feat.to_numpy(); fam = fams.to_numpy()
y_attack = (fam != 'benign').astype(int); is_benign = (fam == 'benign')
attack_order = list(pd.Series(fam[y_attack == 1]).value_counts().index)
print(f'UNSW {kind}: {len(X_all):,} rows, {feat.shape[1]} features; benign {is_benign.sum():,}')
print('family counts:', pd.Series(fam).value_counts().to_dict())
''')
code(r'''
def windows_of(n, size):
    b = list(range(0, n, size)) + [n]
    return [(b[i], b[i + 1]) for i in range(len(b) - 1)]

def build_regime(seen_fams, seed):
    """notebook 27 verbatim, plus the row indices it used (returned, not changed)."""
    novel_fams = [f for f in attack_order if f not in seen_fams]
    rng = np.random.default_rng(seed)
    benign_idx = np.where(is_benign)[0]; rng.shuffle(benign_idx)
    seen_idx = np.where(np.isin(fam, seen_fams))[0]
    novel_idx = np.where(np.isin(fam, novel_fams))[0]; rng.shuffle(novel_idx)
    n_trb = min(TRAIN_BENIGN, len(benign_idx) // 2)
    warm = np.concatenate([benign_idx[:n_trb], seen_idx]); rng.shuffle(warm)
    Xtr, ytr = X_all[warm], y_attack[warm]
    warm_benign_pos = np.flatnonzero(y_attack[warm] == 0)
    rest = benign_idx[n_trb:]; q_take = min(len(rest), QUIET_WINDOWS * WINDOW_SIZE)
    quiet_rows = rest[:q_take]; drift_benign = rest[q_take:]
    n_fill = min(len(drift_benign), len(novel_idx))
    drift_rows = np.concatenate([novel_idx, drift_benign[:n_fill]]); rng.shuffle(drift_rows)
    stream_idx = np.concatenate([quiet_rows, drift_rows])
    Xs, ys, fam_s = X_all[stream_idx], y_attack[stream_idx], fam[stream_idx]
    wins = windows_of(len(Xs), WINDOW_SIZE)
    is_drift = [bool(np.isin(fam_s[a:b], novel_fams).any()) for (a, b) in wins]
    extra = dict(quiet_rows=quiet_rows, n_novel=len(novel_idx), n_drift_benign=int(n_fill),
                 n_warm=len(warm), n_warm_attack=int(ytr.sum()))
    return Xtr, ytr, warm_benign_pos, Xs, ys, wins, is_drift, extra

def fp16(a):
    return hashlib.sha256(np.sort(np.asarray(a)).tobytes()).hexdigest()[:16]
print('helpers ready')
''')
code(r'''
win_rows, cell_rows = [], []
t0 = time.time()
for seed in SEEDS:
    set_global_seed(seed)
    rf = dict(RF_KW); rf['random_state'] = seed
    for b in BREADTHS:
        seen = attack_order[:b]
        Xtr, ytr, bpos, Xs, ys, wins, is_drift, extra = build_regime(seen, seed)
        det0 = train_detector(Xtr, ytr, rf)
        nev = run_instrumented(Xs, ys, wins, det0, rf, policy='never', seed=seed)
        asl = run_instrumented(Xs, ys, wins, det0, rf, policy='always_sliding', seed=seed)

        bperm = np.random.default_rng(seed).permutation(len(bpos))
        half = len(bpos) // 2
        REF_T = Xtr[bpos[bperm[:half]]]
        CAL_T = Xtr[bpos[bperm[half:]]]
        burn = [Xs[wins[i][0]:wins[i][1]] for i in range(BURN_IN)]
        cal = tau_v3(REF_T, CAL_T, burn, WINDOW_SIZE, n_perm=N_PERM, perm_q=PERM_Q, seed=seed)
        start = wins[BURN_IN][0]
        wins_t = [(a - start, c - start) for (a, c) in wins[BURN_IN:]]
        Xs_t, ys_t = Xs[start:], ys[start:]
        t25 = run_triggered_persist(Xs_t, ys_t, wins_t, det0, rf, reference0=REF_T,
                                    tau=cal['tau_eff'], budget=2500, k_persist=K_PERSIST, seed=seed)
        t250 = run_triggered_persist(Xs_t, ys_t, wins_t, det0, rf, reference0=REF_T,
                                     tau=cal['tau_eff'], budget=250, k_persist=K_PERSIST, seed=seed)

        # one row per policy x window, indexed on the full stream (triggered runs start at BURN_IN)
        runs = dict(frozen=(nev, 0), sliding=(asl, 0), trig2500=(t25, BURN_IN), trig250=(t250, BURN_IN))
        for pol, (run, off) in runs.items():
            for r in run['per_window']:
                i = r['window'] + off
                a, c = wins[i]
                win_rows.append(dict(seed=seed, breadth=b, policy=pol, window=i, drift=is_drift[i],
                                     n=c - a, n_attack=int(ys[a:c].sum()), tp=r['tp'], fp=r['fp'],
                                     fn=r['fn'], tn=r['tn'], labels=r['labels'],
                                     retrained=bool(r['retrained'])))
        onset = is_drift.index(True)
        cell_rows.append(dict(seed=seed, breadth=b, n_windows=len(wins), onset=onset,
                              n_drift=int(sum(is_drift)), tau_eff=cal['tau_eff'],
                              fires_2500=[i + BURN_IN for i in t25['triggers']],
                              fires_250=[i + BURN_IN for i in t250['triggers']],
                              labels_2500=t25['label_cost'], labels_250=t250['label_cost'],
                              labels_sliding=asl['label_cost'], quiet_fp16=fp16(extra['quiet_rows']),
                              sliding_train_attacks_at_onset=int(ys[wins[onset - 1][0]:wins[onset - 1][1]].sum()),
                              **{k: v for k, v in extra.items() if k != 'quiet_rows'}))
        print(f"seed {seed:>4} breadth {b}: {len(wins)} windows, onset {onset}, "
              f"fires2500 {cell_rows[-1]['fires_2500']} ({time.time() - t0:.0f}s)")

W = pd.DataFrame(win_rows); C = pd.DataFrame(cell_rows)
W.to_csv(OUT / '35_per_window.csv', index=False)
C.to_json(OUT / '35_cells.json', orient='records', indent=1)
print('saved per-window and per-cell records')
''')
code(r'''
def agg(g):
    tp, fp, fn, tn = g.tp.sum(), g.fp.sum(), g.fn.sum(), g.tn.sum()
    rec = tp / (tp + fn) if tp + fn else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    fpr = fp / (fp + tn) if fp + tn else np.nan
    return pd.Series(dict(recall=rec, precision=prec, fpr=fpr,
                          f1=2 * prec * rec / (prec + rec) if prec + rec else np.nan,
                          bal_acc=(rec + 1 - fpr) / 2, fp=int(fp), labels=int(g.labels.sum())))

D = W[W.drift]
S = D.groupby(['seed', 'breadth', 'policy']).apply(agg).reset_index()
S = S.merge(C[['seed', 'breadth', 'onset']], on=['seed', 'breadth'])
# A4: drift-window metrics without the first drift window
D1 = D.merge(C[['seed', 'breadth', 'onset']], on=['seed', 'breadth'])
S_x = D1[D1.window > D1.onset].groupby(['seed', 'breadth', 'policy']).apply(agg).reset_index()
S = S.merge(S_x[['seed', 'breadth', 'policy', 'recall', 'fpr']].rename(
    columns={'recall': 'recall_excl_onset', 'fpr': 'fpr_excl_onset'}), on=['seed', 'breadth', 'policy'], how='left')
# labels over the whole monitored stream (not only drift windows)
L = W.groupby(['seed', 'breadth', 'policy']).labels.sum().rename('labels_total').reset_index()
S = S.merge(L, on=['seed', 'breadth', 'policy'])
Q = W[~W.drift].groupby(['seed', 'breadth', 'policy']).apply(agg)[['fpr']].rename(
    columns={'fpr': 'fpr_quiet'}).reset_index()
S = S.merge(Q, on=['seed', 'breadth', 'policy'], how='left')
S.to_csv(OUT / '35_policy_summary.csv', index=False)
wide = S.pivot_table(index=['seed', 'breadth'], columns='policy',
                     values=['recall', 'fpr', 'recall_excl_onset', 'labels_total']).round(4)
display(wide)
''')
code(r'''
P = S.set_index(['seed', 'breadth', 'policy'])
lines, verdict = [], {}
# A1 reproduction
diffs, ldiffs = [], []
for (s, b), r in SAVED27.items():
    if (s, b, 'frozen') not in P.index:
        continue
    for pol, key in (('frozen', 'frozen'), ('sliding', 'ceiling'), ('trig2500', 'cheap'), ('trig250', 'cheap250')):
        diffs.append(abs(P.loc[(s, b, pol), 'recall'] - r[key]))
    ldiffs.append(abs(C.set_index(['seed', 'breadth']).loc[(s, b), 'labels_250'] - r['labels_250']))
verdict['A1_max_abs_recall_diff'] = float(max(diffs)); verdict['A1_max_abs_label_diff'] = float(max(ldiffs))
ok = max(diffs) < 1e-6 and max(ldiffs) == 0
lines.append(f"A1 reproduction: max |recall difference| vs notebook 27 = {max(diffs):.2e}, label difference {max(ldiffs):.0f} -> {'REPRODUCED' if ok else 'NOT REPRODUCED'}")
# A2 label cost
lc = S.pivot_table(index=['seed', 'breadth'], columns='policy', values='labels_total')
lines.append(f"A2 labels per stream: trig250 {int(lc.trig250.min())}-{int(lc.trig250.max())}, "
             f"trig2500 {int(lc.trig2500.min())}-{int(lc.trig2500.max())}, sliding {int(lc.sliding.min()):,}-{int(lc.sliding.max()):,}")
# A3 FPR next to recall
for b in BREADTHS:
    sub = S[S.breadth == b].groupby('policy')[['recall', 'fpr']].mean()
    lines.append(f"A3 breadth {b} (mean of seeds): " + '; '.join(
        f"{p} recall {sub.loc[p, 'recall']:.3f} FPR {sub.loc[p, 'fpr']:.3f}" for p in ['frozen', 'sliding', 'trig250', 'trig2500']))
# A4 onset window
sl = S[S.policy == 'sliding']; t25 = S[S.policy == 'trig2500']
m = sl.merge(t25, on=['seed', 'breadth'], suffixes=('_sl', '_t'))
wins_all = int((m.recall_t > m.recall_sl).sum()); wins_x = int((m.recall_excl_onset_t > m.recall_excl_onset_sl).sum())
lines.append(f"A4 trig2500 > sliding in recall: {wins_all}/{len(m)} on all drift windows, {wins_x}/{len(m)} without the first drift window; "
             f"sliding's training window at onset holds {C.sliding_train_attacks_at_onset.max()} attacks (max over cells)")
# A5 independence
nq = C.quiet_fp16.nunique()
lines.append(f"A5 distinct quiet streams: {nq} of {len(C)} cells")
# A6 pool memory
nf = C.fires_2500.apply(len)
lines.append(f"A6 hardened-trigger fires per stream: {nf.value_counts().sort_index().to_dict()} (fires: count of streams)")
print('\n'.join(lines))
meta = dict(notebook='35_adaptation_audit', generated=time.strftime('%Y-%m-%d %H:%M:%S'),
            code_check=code_check, audit=lines, verdict=verdict,
            data_files=[str(f.relative_to(THESIS_ROOT)) for f in files], n_rows=int(len(X_all)))
(OUT / '35_audit_meta.json').write_text(json.dumps(meta, indent=1, default=str))
print('\nsaved to', OUT)
''')
nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3'),
          language_info=dict(name='python'), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
saved = json.dumps(json.load(open(sys.argv[1]))['records'])
s = json.dumps(nb, indent=1).replace('__SAVED27__', saved.replace('\\', '\\\\').replace('"', '\\"'))
open(sys.argv[2], 'w').write(s)
