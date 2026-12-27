"""Builds notebooks/42_design_checks.ipynb (Paper 2, notebook 42; numbered 37 until 2026-12-27).

Part A runs only data checks that come before any policy comparison: the label-conflict and overlap audit, the
fixed eligibility rule, the stream indices with their assertions, and the power simulation of the planned test.
No detector is fitted. The design under review is design/DESIGN_42.md.
"""
import json, sys
from pathlib import Path
here = Path(__file__).parent

cells = []
md = lambda s: cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
code = lambda s: cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r'''
# Notebook 42: label conflicts, stream indices and power, before the design is frozen

Design under review: `design/DESIGN_42.md` in github.com/sandesh20lamichhane/ids-selective-retraining.
**No detector is fitted in this notebook**, so nothing here can be tuned to a policy result.

1. **Label-conflict and overlap audit** on the final model features of all 11 datasets (9 primary, 2 robustness):
   distinct vectors, rows whose vector also occurs with the opposite binary label, the unavoidable error floor
   that follows, conflicts between attack families, and per-family conflict rates.
2. **Eligibility rule, fixed in DESIGN_42.md before this notebook was run:** a family whose rows conflict with
   benign at a rate above 20% cannot take a seen or novel role; a dataset stays primary only if at most 5% of its
   remaining attack rows conflict with benign and it keeps 3 or more families with at least 1,000 rows. The two
   datasets screened in notebook 41 (Kitsune, N-BaIoT) are judged by the same rule; they are skipped if 41 has
   not been run.
3. **Stream indices** (5 streams per dataset, controlled stream replay) built from row positions and checked by
   assertions before anything is fitted. Train/evaluation vector overlap is measured per stream.
4. **Power simulation** of the planned test (exact Wilcoxon on dataset means, 7-lab structure, ties, one- and
   two-sided) for the final number of primary datasets.

Fixed feature handling: family and time are never features; UNSW `sttl`, `dttl`, `ct_state_ttl` and CIC-IoT
`Number`/`Weight` are removed (and asserted absent); +/-inf becomes NaN (filled with the training median inside
the policies, notebook 44).

**Output:** `paper2_selective_retraining/results/42/` (`42_label_conflicts.csv`, `42_family_conflicts.csv`,
`42_roles.csv`, `42_stream_plan.csv`, `42_stream_overlap.csv`, `42_power.csv`, `streams/<dataset>.parquet`,
`42_meta.json`). Runtime: about 10-20 minutes (the power cell is about 4-8 minutes). High-RAM runtime recommended.
''')

code(r'''
import os, sys, json, time, itertools, hashlib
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
OUT = P2 / 'results' / '42'
(OUT / 'streams').mkdir(parents=True, exist_ok=True)
assert CLEAN.is_dir(), f'clean folder missing: {CLEAN}'

SEED = 37
# Stream design (DESIGN_42.md section 5)
WIN, PREV, N_QUIET, N_DRIFT = 2_000, 0.05, 10, 20
ATT_WIN = int(WIN * PREV); BEN_WIN = WIN - ATT_WIN                      # 100 attack + 1,900 benign per window
WARM_BENIGN, WARM_SEEN = 10_000, 1_000
N_STREAMS, CAL_BENIGN = 5, 12_000
BENIGN_PER_STREAM = WARM_BENIGN + (N_QUIET + N_DRIFT) * BEN_WIN        # 67,000
SEEN_PER_STREAM = WARM_SEEN + N_QUIET * ATT_WIN                         # 2,000
NOVEL_PER_FAMILY = (N_DRIFT // 2) * ATT_WIN                             # 1,000 per novel family (A then B)
# Eligibility rule (DESIGN_42.md section 6), fixed before this notebook was run
FAMILY_CONFLICT_MAX, DATASET_CONFLICT_MAX, MIN_FAMILIES = 0.20, 0.05, 3
print('benign per stream', BENIGN_PER_STREAM, '| benign needed per dataset', N_STREAMS * BENIGN_PER_STREAM + CAL_BENIGN)
''')

code(r'''
DATASETS = [  # name, clean file, lab, design role, extra columns to remove
    ('unsw_nb15_full',          'unsw_nb15_full',  'UNSW Canberra', 'primary',    ['sttl', 'dttl', 'ct_state_ttl']),
    ('ton_iot_full',            'ton_iot_full',    'UNSW Canberra', 'primary',    []),
    ('cicids2017',              'cicids2017',      'CIC',           'primary',    []),
    ('cse_cic_ids2018',         'cse_cic_ids2018', 'CIC',           'primary',    []),
    ('hikari_2021',             'hikari_2021',     'HIKARI',        'primary',    []),
    ('cidds_001',               'cidds_001',       'Coburg',        'primary',    []),
    ('ctu_13',                  'ctu_13',          'CTU',           'primary',    []),
    ('litnet_2020',             'litnet_2020',     'Kaunas',        'primary',    []),
    ('5g_nidd',                 '5g_nidd',         'Oulu',          'primary',    []),
    ('cic_iot_2023_flood_only', 'cic_iot_2023',    'CIC',           'robustness', ['Number', 'Weight']),
    ('edge_iiotset',            'edge_iiotset',    'Edge (Ferrag)', 'robustness', []),
    # screened in notebook 41 (new lab), judged by the same rule; skipped if 41 has not written the file yet
    ('kitsune',                 'kitsune',         'Ben-Gurion',    'candidate (nb41)', []),
    ('n_baiot',                 'n_baiot',         'Ben-Gurion',    'candidate (nb41)', []),
]
_missing = [d[0] for d in DATASETS if not (CLEAN / f'{d[1]}.parquet').exists()]
DATASETS = [d for d in DATASETS if d[0] not in _missing]
print('datasets in this run:', [d[0] for d in DATASETS], '| clean file missing (skipped):', _missing)
key = lambda c: ''.join(ch for ch in str(c).lower() if ch.isalnum())

def load(name, file, extra):
    df = pd.read_parquet(CLEAN / f'{file}.parquet')
    if name == 'cic_iot_2023_flood_only':
        df = df[df['family'].eq('benign') | df['family'].str.startswith(('ddos', 'dos', 'mirai'))].reset_index(drop=True)
    fam = df.pop('family').astype(str).to_numpy()
    t = df.pop('time') if 'time' in df else None
    drop = [c for c in df.columns if key(c) in {key(e) for e in extra}]
    df = df.drop(columns=drop)
    for e in extra:
        assert not any(key(c) == key(e) for c in df.columns), f'{name}: {e} still present'
    X = df.apply(pd.to_numeric, errors='coerce').astype('float32')
    n_inf = int(np.isinf(X.to_numpy()).sum())
    X = X.replace([np.inf, -np.inf], np.nan)
    return X, fam, t, drop, n_inf

def row_hash(X):
    return pd.util.hash_pandas_object(X, index=False).to_numpy()
''')

md('## 1-2. Label-conflict audit and the fixed eligibility rule')

code(r'''
conf_rows, fam_rows, cache = [], [], {}
for name, file, lab, role, extra in DATASETS:
    t0 = time.time()
    X, fam, t, dropped, n_inf = load(name, file, extra)
    h = row_hash(X); att = fam != 'benign'
    g = pd.DataFrame({'h': h, 'a': att, 'fam': fam})
    per = g.groupby('h').agg(n_a=('a', 'sum'), n=('a', 'size'))
    per['n_fam'] = g[att].drop_duplicates(['h', 'fam']).groupby('h').size().reindex(per.index, fill_value=0)
    per['n_b'] = per['n'] - per['n_a']
    mixed = per[(per.n_a > 0) & (per.n_b > 0)]
    hb = per.index[per.n_b > 0]; hf = per.index[per.n_fam > 1]
    N = len(g)
    conf_rows.append(dict(
        dataset=name, lab=lab, design_role=role, rows=N, benign=int((~att).sum()), attack=int(att.sum()),
        features=X.shape[1], removed_columns='|'.join(dropped), infinite_values_set_to_nan=n_inf,
        distinct_vectors=len(per), distinct_share=round(len(per) / N, 4),
        attack_rows_conflicting_with_benign=round(mixed.n_a.sum() / max(att.sum(), 1), 4),
        benign_rows_conflicting_with_attack=round(mixed.n_b.sum() / max((~att).sum(), 1), 4),
        error_floor_unweighted=round(np.minimum(per.n_a, per.n_b).sum() / N, 5),
        error_floor_cost_10_1=round(np.minimum(10 * per.n_a, per.n_b).sum() / N, 5),
        attack_rows_shared_across_families=round(per.loc[per.n_fam > 1, 'n_a'].sum() / max(att.sum(), 1), 4),
        largest_vector_share=round(per.n.max() / N, 4), seconds=round(time.time() - t0, 1)))
    in_b = pd.Series(h).isin(hb).to_numpy(); in_f = pd.Series(h).isin(hf).to_numpy()
    for f_, idx in pd.Series(np.arange(N)).groupby(fam, sort=False):
        if f_ == 'benign':
            continue
        ix = idx.to_numpy()
        fam_rows.append(dict(dataset=name, family=f_, rows=len(ix), distinct_vectors=int(pd.unique(h[ix]).size),
                             conflict_with_benign=round(in_b[ix].mean(), 4),
                             shared_with_other_family=round(in_f[ix].mean(), 4)))
    cache[name] = dict(h=h, fam=fam, t=t)
    del X, g, per
    print(f'{name:24s} done in {time.time() - t0:5.1f}s')
C = pd.DataFrame(conf_rows); F = pd.DataFrame(fam_rows)
C.to_csv(OUT / '42_label_conflicts.csv', index=False); F.to_csv(OUT / '42_family_conflicts.csv', index=False)
pd.set_option('display.width', 250)
print(C[['dataset', 'design_role', 'rows', 'distinct_share', 'attack_rows_conflicting_with_benign',
         'benign_rows_conflicting_with_attack', 'error_floor_unweighted', 'error_floor_cost_10_1',
         'attack_rows_shared_across_families', 'infinite_values_set_to_nan']].to_string(index=False))
''')

code(r'''
# Fixed rule (DESIGN_42.md section 6): families first, then datasets
F['role_eligible'] = (F.conflict_with_benign <= FAMILY_CONFLICT_MAX) & (F.rows >= NOVEL_PER_FAMILY)
role_rows = []
for name, file, lab, role, extra in DATASETS:
    f = F[F.dataset == name]; ok = f[f.role_eligible]
    rem = ok.rows.sum()
    conf_rem = float((ok.rows * ok.conflict_with_benign).sum() / rem) if rem else 1.0
    passes = (conf_rem <= DATASET_CONFLICT_MAX) and (len(ok) >= MIN_FAMILIES)
    final = role if role == 'robustness' else ('primary' if passes else 'robustness (failed conflict rule)')
    role_rows.append(dict(dataset=name, lab=lab, design_role=role, eligible_families=len(ok),
                          excluded_families='|'.join(f.loc[~f.role_eligible & (f.rows >= NOVEL_PER_FAMILY), 'family']),
                          remaining_attack_conflict=round(conf_rem, 4), passes_rule=passes, final_role=final))
R = pd.DataFrame(role_rows); R.to_csv(OUT / '42_roles.csv', index=False)
print(R.to_string(index=False))
PRIMARY = R.loc[R.final_role == 'primary', 'dataset'].tolist()
print(f'\nPrimary datasets after the rule: {len(PRIMARY)} from {R.loc[R.final_role == "primary", "lab"].nunique()} labs')
''')

md('## 3. Stream indices (controlled stream replay) and their assertions')

code(r'''
def allocate(sizes):
    """Ordered novel pairs (A, B), no pair repeated; seen = largest remaining family outside the pair.
    Pairs chosen so a family runs short as rarely as possible, then evenly. Returns the plan and the shortfalls."""
    fams = sorted(sizes, key=lambda x: (-sizes[x], x)); left = dict(sizes); used = set(); plan = []; short_list = []
    novel_count = {x: 0 for x in fams}
    for s in range(N_STREAMS):
        best = None
        for a, b in itertools.permutations(fams, 2):
            if (a, b) in used:
                continue
            rest = [x for x in fams if x not in (a, b) and sizes[x] >= SEEN_PER_STREAM]
            if not rest:
                continue
            seen = max(rest, key=lambda x: (left[x], -fams.index(x)))
            short = (left[a] < NOVEL_PER_FAMILY) + (left[b] < NOVEL_PER_FAMILY) + (left[seen] < SEEN_PER_STREAM)
            k = (short, novel_count[a] + novel_count[b], fams.index(a), fams.index(b))
            if best is None or k < best[0]:
                best = (k, a, b, seen)
        assert best is not None, 'no family large enough for the seen role'
        _, a, b, seen = best; used.add((a, b)); novel_count[a] += 1; novel_count[b] += 1
        for x, n in ((seen, SEEN_PER_STREAM), (a, NOVEL_PER_FAMILY), (b, NOVEL_PER_FAMILY)):
            if left[x] < n:
                short_list.append((s, x))
            left[x] -= n
        plan.append((seen, a, b))
    return plan, short_list

plan_rows, ov_rows = [], []
for name, file, lab, role, extra in DATASETS:
    fam, h = cache[name]['fam'], cache[name]['h']
    rng = np.random.default_rng(SEED)
    elig = F[(F.dataset == name) & F.role_eligible]
    n_seen_ok = int((elig.rows >= SEEN_PER_STREAM).sum())
    if not bool(R.loc[R.dataset == name, 'passes_rule'].iloc[0]) or len(elig) < MIN_FAMILIES or n_seen_ok < 1:
        print(f'{name:24s} SKIPPED: fails the conflict rule ({len(elig)} eligible families); no streams built')
        continue
    plan, short = allocate(dict(zip(elig.family, elig.rows)))
    # benign: saved order (time-sorted at cleaning where a time column exists); calibration = last 12,000;
    # stream s takes the first 67,000 rows of the s-th equal slice of the rest
    ben = np.flatnonzero(fam == 'benign')
    if len(ben) < N_STREAMS * BENIGN_PER_STREAM + CAL_BENIGN:
        print(f'{name:24s} SKIPPED: {len(ben):,} benign rows, fewer than the {N_STREAMS * BENIGN_PER_STREAM + CAL_BENIGN:,} needed')
        R.loc[R.dataset == name, 'final_role'] = 'robustness (not enough benign rows)'
        continue
    cal = ben[-CAL_BENIGN:]; rest = ben[:-CAL_BENIGN]; L = len(rest) // N_STREAMS
    pools = {f_: list(rng.permutation(np.flatnonzero(fam == f_))) for f_ in elig.family}
    take_ptr = {f_: 0 for f_ in pools}
    def take(f_, n):
        p, pool = take_ptr[f_], pools[f_]
        if p + n > len(pool):                              # shortfall: reuse from the start (reported)
            out = np.array([pool[(p + i) % len(pool)] for i in range(n)])
        else:
            out = np.array(pool[p:p + n])
        take_ptr[f_] = p + n; return out
    recs = [pd.DataFrame(dict(stream=-1, segment='calibration', window=-1, row=cal, family='benign'))]
    for s, (seen, a, b) in enumerate(plan):
        bb = rest[s * L: s * L + BENIGN_PER_STREAM]
        seen_rows = take(seen, SEEN_PER_STREAM); a_rows = take(a, NOVEL_PER_FAMILY); b_rows = take(b, NOVEL_PER_FAMILY)
        recs.append(pd.DataFrame(dict(stream=s, segment='warmup', window=-1,
                                      row=np.r_[bb[:WARM_BENIGN], seen_rows[:WARM_SEEN]],
                                      family=['benign'] * WARM_BENIGN + [seen] * WARM_SEEN)))
        bw = bb[WARM_BENIGN:].reshape(N_QUIET + N_DRIFT, BEN_WIN)
        for w in range(N_QUIET + N_DRIFT):
            if w < N_QUIET:
                seg, af, ar = 'quiet', seen, seen_rows[WARM_SEEN + w * ATT_WIN: WARM_SEEN + (w + 1) * ATT_WIN]
            else:
                d = w - N_QUIET; seg = 'drift'
                af, src = (a, a_rows) if d < N_DRIFT // 2 else (b, b_rows)
                j = d % (N_DRIFT // 2); ar = src[j * ATT_WIN:(j + 1) * ATT_WIN]
            win = pd.DataFrame(dict(stream=s, segment=seg, window=w, row=np.r_[bw[w], ar],
                                    family=['benign'] * BEN_WIN + [af] * ATT_WIN))
            recs.append(win.sample(frac=1.0, random_state=SEED + 1000 * s + w))     # shuffle inside the window
        plan_rows.append(dict(dataset=name, stream=s, seen=seen, novel_A=a, novel_B=b,
                              benign_rows=f'{bb[0]}-{bb[-1]}'))
    S = pd.concat(recs, ignore_index=True)
    S['attack'] = S.family != 'benign'
    # ---- assertions before anything is fitted ----
    ev = S[S.segment.isin(['quiet', 'drift'])]
    wsz = ev.groupby(['stream', 'window']).agg(n=('row', 'size'), a=('attack', 'sum'))
    assert (wsz.n == WIN).all() and (wsz.a == ATT_WIN).all(), f'{name}: window size or prevalence wrong'
    assert wsz.reset_index().groupby('stream').size().eq(N_QUIET + N_DRIFT).all()
    benign_ids = S.loc[~S.attack, 'row']
    assert benign_ids.is_unique, f'{name}: a benign row is used twice'
    attack_reuse = int(S.loc[S.attack, 'row'].duplicated().sum())
    assert attack_reuse == 0 or short, f'{name}: attack rows reused without a reported shortfall'
    for s, (seen, a, b) in enumerate(plan):
        assert not S[(S.stream == s) & S.segment.isin(['warmup', 'quiet']) & S.family.isin([a, b])].shape[0], \
            f'{name}: novel family appears before drift in stream {s}'
        within = S[(S.stream == s) & S.attack]['row']
        assert within.is_unique, f'{name}: attack row reused inside stream {s}'
    assert (fam[S.row.to_numpy()] == S.family.to_numpy()).all(), f'{name}: family mismatch'
    S.insert(0, 'dataset', name); S.to_parquet(OUT / 'streams' / f'{name}.parquet', index=False)
    # ---- train/evaluation vector overlap per stream ----
    for s in range(N_STREAMS):
        warm = S[(S.stream == s) & (S.segment == 'warmup')]
        wh = pd.unique(h[warm.row]); wbh = pd.unique(h[warm.row[~warm.attack]])
        e = S[(S.stream == s) & S.segment.isin(['quiet', 'drift'])]
        nov = e[(e.segment == 'drift') & e.attack]
        ov_rows.append(dict(dataset=name, stream=s,
            eval_rows_seen_in_warmup=round(pd.Series(h[e.row]).isin(wh).mean(), 4),
            eval_benign_seen_in_warmup=round(pd.Series(h[e.row[~e.attack]]).isin(wh).mean(), 4),
            novel_attack_rows_equal_to_warmup_benign=round(pd.Series(h[nov.row]).isin(wbh).mean(), 4),
            novel_attack_rows_seen_in_warmup=round(pd.Series(h[nov.row]).isin(wh).mean(), 4)))
    print(f'{name:24s} streams ok | families {len(elig)} | attack rows reused {attack_reuse} | shortfalls {short or "none"}')
PRIMARY = R.loc[R.final_role == 'primary', 'dataset'].tolist(); R.to_csv(OUT / '42_roles.csv', index=False)
P = pd.DataFrame(plan_rows); O = pd.DataFrame(ov_rows)
P.to_csv(OUT / '42_stream_plan.csv', index=False); O.to_csv(OUT / '42_stream_overlap.csv', index=False)
print(P.to_string(index=False) if len(P) else 'no streams built')
if len(O):
    print('\nTrain/evaluation overlap (mean over streams):')
    print(O.groupby('dataset', sort=False).mean(numeric_only=True).drop(columns='stream').round(3).to_string())
''')

md('''## 4. Power of the planned test (same code as `design/power_sim_37b.py`)

The simulation is rerun here for the final number of primary datasets. Effects are given in units of the SD of a
dataset mean (dz_dataset) and of a stream (dz_stream); no "small/medium/large" labels.''')

code(r'''
# Lab structure taken from the roles table itself (no hard-coded mapping): datasets with the same lab share a lab effect
from scipy.stats import wilcoxon
prim = R.set_index('dataset').loc[PRIMARY]
assert prim['lab'].notna().all() and len(prim) >= 5, 'every primary dataset needs a lab; at least 5 datasets'
LABS_P = pd.factorize(prim['lab'])[0]
print(f'{len(PRIMARY)} primary datasets, {LABS_P.max() + 1} labs:', dict(zip(PRIMARY, prim['lab'])))
prng = np.random.default_rng(3703)
N_SIM, ALPHA, M, TIE, LAB_RHO = 2000, 0.05, N_STREAMS, 0.2, 0.1
def sim_one(dz, rho):
    k = len(LABS_P)
    lab_eff = prng.normal(0, np.sqrt(LAB_RHO), LABS_P.max() + 1)[LABS_P]
    u = prng.normal(0, np.sqrt(rho - LAB_RHO), k) + lab_eff
    d = dz + u[:, None] + prng.normal(0, np.sqrt(1 - rho), (k, M))
    d[prng.random((k, M)) < TIE] = 0.0
    dm = d.mean(1)
    if not np.any(dm):
        return False, False, False
    p1 = wilcoxon(dm, alternative='greater', method='exact').pvalue
    p2 = wilcoxon(dm, alternative='two-sided', method='exact').pvalue
    lodo = all(np.median(np.delete(dm, j)) > 0 for j in range(k))
    lolo = all(np.median(dm[LABS_P != L]) > 0 for L in np.unique(LABS_P))
    return p1 < ALPHA, p1 < ALPHA and lodo and lolo, p2 < ALPHA and dm.mean() > 0
rows = []
for rho in (0.15, 0.3, 0.5, 0.7):
    sd_dm = np.sqrt(rho + (1 - rho) / M)
    for dzd in np.round(np.r_[0.0, np.arange(0.3, 1.81, 0.1)], 2):
        r = np.array([sim_one(dzd * sd_dm, rho) for _ in range(N_SIM)])
        rows.append(dict(n_datasets=len(LABS_P), n_labs=int(LABS_P.max() + 1), rho=rho, dz_dataset=dzd,
                         dz_stream=round(dzd * sd_dm, 3), power_one_sided=r[:, 0].mean(),
                         power_with_lodo_lolo=r[:, 1].mean(), power_two_sided=r[:, 2].mean()))
PW = pd.DataFrame(rows); PW.to_csv(OUT / '42_power.csv', index=False)
print('dz_dataset = 0 rows are the false-positive rates.')
print(PW.pivot_table(index='dz_dataset', columns='rho', values=['power_one_sided', 'power_two_sided']).round(3).to_string())
''')

code(r'''
meta = dict(notebook='42_design_checks', generated=time.strftime('%Y-%m-%d %H:%M:%S'), primary=PRIMARY,
            n_primary=len(PRIMARY), n_labs=int(R.loc[R.final_role == 'primary', 'lab'].nunique()),
            rule=dict(family_conflict_max=FAMILY_CONFLICT_MAX, dataset_conflict_max=DATASET_CONFLICT_MAX,
                      min_families=MIN_FAMILIES),
            stream=dict(window=WIN, prevalence=PREV, quiet=N_QUIET, drift=N_DRIFT, warm_benign=WARM_BENIGN,
                        warm_seen=WARM_SEEN, streams=N_STREAMS, calibration_benign=CAL_BENIGN),
            files={p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted((OUT / 'streams').glob('*.parquet'))})
(OUT / '42_meta.json').write_text(json.dumps(meta, indent=1))
print(json.dumps(meta, indent=1))
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3'),
          language_info=dict(name='python'), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
open(sys.argv[1], 'w').write(json.dumps(nb, indent=1))
