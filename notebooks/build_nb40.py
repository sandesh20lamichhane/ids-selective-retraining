"""Builds notebooks/37B_conflict_source_check.ipynb (Paper 2, notebook 37B).
(Renamed 2026-12-27: this was notebook 37B. Its saved outputs stay in results/37B/, and its code is unchanged.)

Notebook 37's label-conflict audit failed HIKARI-2021 (every probing and bruteforce-xml row has a feature-identical
benign twin) and LITNET-2020 (95% of attack rows share their features with benign rows). Sandesh chose
(2026-12-27) to keep the committed conflict rule unchanged and first check whether these conflicts are cleaning
errors. This notebook reads the RAW files, rebuilds the model features the same way, and asks where each
conflict comes from. It changes no clean file and no rule.
"""
import json, sys
from pathlib import Path
here = Path(__file__).parent
nb36b = json.loads((here / '37_dataset_fixes.ipynb').read_text())['cells']
SHARED_FEATURES = nb36b[2]['source']
assert 'ID_COLUMNS' in SHARED_FEATURES

cells = []
md = lambda s: cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
code = lambda s: cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r'''
# Notebook 37B: where do the HIKARI and LITNET label conflicts come from?

Notebook 37 applied the conflict rule committed in `design/DESIGN_37.md` (bef5c17) before the run. HIKARI-2021 and
LITNET-2020 failed it. **The rule is not changed here** (Sandesh, 2026-12-27). This notebook only asks whether the
conflicts are a **cleaning error** (which would be fixed, and notebook 37 rerun with the same rule) or a
**property of the data** (the datasets then stay robustness-only).

For each dataset, from the raw files:
1. **Reproduce** notebook 37's conflict rate with model features rebuilt from the raw rows (same identifier list,
   same dataset-specific removals, numeric text spelled one way, float32 as in the clean files).
2. **Label columns side by side**: HIKARI `traffic_category` x `Label` (and whether benign twins are `Background`
   or `Benign`); LITNET `attack_t` x `attack_a` and the source file of each twin.
3. **Same record twice?** For each conflicting attack row: does a benign row exist that is identical on **all raw
   columns** except the label columns and exported row numbers (same addresses, ports, times)? If yes, one flow carries two labels.
4. **Which removed columns separate the twins?** For each removed column, the share of conflicting attack rows
   whose value also occurs among the benign rows of the same feature vector. A low share means that column
   (e.g. addresses or time) separates attack from benign, so the flows are different flows that look identical
   once identifiers are removed.

**Pre-stated reading (written before this notebook was run):**
- If most conflicting attack rows have an identical benign record on all raw columns (step 3), or the benign twins
  come from one category or file that contains the attack traffic itself, the conflict is a **cleaning error**:
  the fix is to keep the attack label for duplicated records, and notebook 37 is rerun with the rule unchanged.
- If the twins differ in addresses, ports or time (step 4) and are not the same record, the conflict is a
  **property of the data** once identifiers are removed, and the dataset stays robustness-only.

Output: `paper2_selective_retraining/results/37B/`.
''')

code(r'''
import os, re, json, zipfile, io, time
from pathlib import Path
import numpy as np, pandas as pd, requests
try:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
except Exception:
    pass
# ---- Drive paths: the only place to change them. ----
MYDRIVE = Path('/content/drive/MyDrive')
THESIS_ROOT = MYDRIVE / 'PhD_IDS_research' / 'shared'
P2 = MYDRIVE / 'PhD_IDS_research' / 'paper2_selective_retraining'
RAW = THESIS_ROOT / 'data' / 'raw'
OUT = P2 / 'results' / '37B'; OUT.mkdir(parents=True, exist_ok=True)
SCRATCH = Path('/content/p2_downloads') if Path('/content').exists() else Path('/tmp/p2_downloads')
SCRATCH.mkdir(parents=True, exist_ok=True)
HIKARI_URL = 'https://zenodo.org/records/5199540/files/ALLFLOWMETER_HIKARI2021.csv.zip?download=1'
SEED = 37
''')

code(SHARED_FEATURES)

code(r'''
LITNET_COLS = (['id'] + [f'ts_{p}' for p in ('year', 'month', 'day', 'hour', 'min', 'second')]
               + [f'te_{p}' for p in ('year', 'month', 'day', 'hour', 'min', 'second')]
               + ['td', 'sa', 'da', 'sp', 'dp', 'pr'] + [f'flag{i}' for i in range(1, 7)]
               + ['fwd', 'stos', 'ipkt', 'ibyt', 'opkt', 'obyt', 'in_if', 'out_if', 'sas', 'das', 'smk', 'dmk', 'dtos',
                  'dir', 'nh', 'nhb', 'svln', 'dvln', 'ismc', 'odmc', 'idmc', 'osmc'] + [f'mpls{i}' for i in range(1, 11)]
               + ['cl', 'sl', 'al', 'ra', 'eng', 'exid', 'tr'] + [f'rule_flag{i}' for i in range(64, 83)]
               + ['attack_t', 'attack_a'])
assert len(LITNET_COLS) == 85
LITNET_DROP = (['id', 'sa', 'da', 'sp', 'dp', 'in_if', 'out_if', 'sas', 'das', 'nh', 'nhb', 'svln', 'dvln', 'ismc', 'odmc',
                'idmc', 'osmc', 'ra', 'eng', 'exid', 'tr', 'attack_a']
               + [c for c in LITNET_COLS if c.startswith(('ts_', 'te_', 'rule_flag'))])
NORMAL = {'normal', 'benign', 'benigntraffic', 'none', '0', 'background', '-', ''}

def load_hikari_raw():
    z = SCRATCH / 'hikari2021.csv.zip'
    if not z.exists():
        with requests.get(HIKARI_URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(z, 'wb') as f:
                for ch in r.iter_content(1 << 20):
                    f.write(ch)
    with zipfile.ZipFile(z) as zz:
        names = [n for n in zz.namelist() if n.lower().endswith('.csv') and '__macosx' not in n.lower()]
        print('csv files in the zip:', names)
        df = pd.concat([pd.read_csv(zz.open(n), low_memory=False) for n in names], ignore_index=True)
    cat = df['traffic_category'].astype(str).str.strip()
    fam = np.where(cat.str.lower().isin(NORMAL), 'benign', cat.str.lower())
    label_cols = [c for c in df.columns if key(c) in LABEL_COLUMNS]
    removed = [c for c in df.columns if (key(c) in ID_COLUMNS or is_index_name(c)) and c not in label_cols]
    return df, fam, label_cols, removed, {'category': cat.to_numpy()}

def load_litnet_raw():
    files = sorted((RAW / 'litnet_2020').glob('*_FLOWS.zip'))
    assert files, 'LITNET files missing (run notebook 36C first)'
    rng = np.random.default_rng(36); parts = []            # same benign sample as notebook 36C (seed 36, 150k per file)
    for f in files:
        with zipfile.ZipFile(f) as z:
            name = [n for n in z.namelist() if n.lower().endswith('.csv')][0]
            x = pd.read_csv(z.open(name), header=None, names=LITNET_COLS, low_memory=False)
        at = x['attack_t'].astype(str).str.strip().str.lower()
        b = np.flatnonzero(at.isin(['none', 'normal', '']).to_numpy())
        if len(b) > 150_000:
            x = x.drop(index=x.index[np.setdiff1d(b, rng.choice(b, 150_000, replace=False))])
        x['_file'] = f.stem; parts.append(x)
        print(f'  {f.name}: {len(x):,} rows kept')
    df = pd.concat(parts, ignore_index=True)
    at = df['attack_t'].astype(str).str.strip().str.lower()
    fam = np.where(at.isin(['none', 'normal', '']), 'benign', at)
    label_cols = ['attack_t', 'attack_a', '_file']
    removed = [c for c in LITNET_DROP if c != 'attack_a']
    return df, fam, label_cols, removed, {'attack_a': df['attack_a'].to_numpy(), 'file': df['_file'].to_numpy()}

def model_hash(df, drop):
    """Model features rebuilt as in 36B: drop identifiers/labels, numeric as float32, text spelled one way."""
    cols = [c for c in df.columns if c not in drop]
    parts = {}
    for c in cols:
        v = pd.to_numeric(df[c], errors='coerce')
        if v.notna().mean() > 0.99:
            parts[c] = v.astype('float32').fillna(0.0)
        else:
            t = canon_text(df[c])
            if 2 <= t.nunique() <= 32:
                parts[c] = t
    M = pd.DataFrame(parts)
    M = M.loc[:, M.nunique() > 1]
    return pd.util.hash_pandas_object(M, index=False).to_numpy(), list(M.columns)
print('loaders ready')
''')

code(r'''
summary, fam_rows, sep_rows, twin_rows = [], [], [], []
for name, loader in (('hikari_2021', load_hikari_raw), ('litnet_2020', load_litnet_raw)):
    t0 = time.time()
    df, fam, label_cols, removed, extra = loader()
    att = fam != 'benign'
    h, feats = model_hash(df, set(label_cols) | set(removed))
    removed = [c for c in df.columns if c not in feats and c not in label_cols]   # everything the model does not see
    print(f'{name}: {len(feats)} model features; not used by the model: {removed}')
    g = pd.DataFrame({'h': h, 'a': att})
    per = g.groupby('h')['a'].agg(['sum', 'size']); per['b'] = per['size'] - per['sum']
    mixed_h = per.index[(per['sum'] > 0) & (per['b'] > 0)]
    in_mixed = pd.Series(h).isin(mixed_h).to_numpy()
    conf_att = att & in_mixed
    # 3. same record twice: identical on ALL raw columns except label columns
    rec_cols = [c for c in df.columns if c not in label_cols and not is_index_name(c)]   # row numbers differ between copies
    full = pd.util.hash_pandas_object(df[rec_cols].astype(str), index=False).to_numpy()
    ben_full = pd.Index(pd.unique(full[~att]))
    same_record = pd.Series(full[conf_att]).isin(ben_full).to_numpy()
    summary.append(dict(dataset=name, raw_rows=len(df), model_features=len(feats), attack_rows=int(att.sum()),
                        attack_rows_conflicting_with_benign=round(conf_att.sum() / att.sum(), 4),
                        conflicting_attack_rows_with_identical_benign_record=round(same_record.mean(), 4) if len(same_record) else None,
                        exact_raw_duplicates_any_label=int(pd.Series(full).duplicated().sum()),
                        seconds=round(time.time() - t0, 1)))
    for f_ in sorted(set(fam[att])):
        m = fam == f_
        fam_rows.append(dict(dataset=name, family=f_, rows=int(m.sum()), conflict_with_benign=round(in_mixed[m].mean(), 4),
                             identical_benign_record=round(pd.Series(full[m & conf_att]).isin(ben_full).mean(), 4)
                             if (m & conf_att).any() else 0.0))
    # 2. which kind of benign row is the twin? (HIKARI category, LITNET file / attack_a)
    twin_ben = (~att) & in_mixed
    for k, v in extra.items():
        tab = pd.crosstab(pd.Series(v[twin_ben | conf_att], name=k),
                          pd.Series(np.where(att, 'attack', 'benign')[twin_ben | conf_att], name='side'))
        for idx, r in tab.iterrows():
            twin_rows.append(dict(dataset=name, column=k, value=idx, attack_rows=int(r.get('attack', 0)),
                                  benign_twin_rows=int(r.get('benign', 0))))
    # 4. which removed columns separate the twins? share of conflicting attack rows whose value also occurs
    #    among benign rows with the same feature vector
    sub = df.loc[conf_att | twin_ben, removed].astype(str).copy()
    sub['_h'] = h[conf_att | twin_ben]; sub['_a'] = att[conf_att | twin_ben]
    if len(sub) > 2_000_000:
        sub = sub.sample(2_000_000, random_state=SEED)
    for c in removed:
        bset = set(zip(sub.loc[~sub._a, '_h'], sub.loc[~sub._a, c]))
        a = sub.loc[sub._a, ['_h', c]]
        shared = np.mean([(hh, vv) in bset for hh, vv in zip(a['_h'], a[c])]) if len(a) else np.nan
        sep_rows.append(dict(dataset=name, removed_column=c, attack_value_also_in_benign_twin=round(float(shared), 4),
                             distinct_values=int(sub[c].nunique())))
    # label columns side by side
    if name == 'hikari_2021':
        print(pd.crosstab(df['traffic_category'], df['Label']).to_string())
    else:
        print(pd.crosstab(pd.Series(fam, name='attack_t'), df['attack_a']).to_string())
    print(f'{name}: done in {time.time() - t0:.0f}s\n')
    del df
S = pd.DataFrame(summary); Fm = pd.DataFrame(fam_rows); Sep = pd.DataFrame(sep_rows); Tw = pd.DataFrame(twin_rows)
for d, n in ((S, 'summary'), (Fm, 'families'), (Sep, 'separating_columns'), (Tw, 'twin_sources')):
    d.to_csv(OUT / f'37B_{n}.csv', index=False)
pd.set_option('display.width', 250)
print(S.to_string(index=False)); print(); print(Fm.to_string(index=False)); print()
print(Tw.to_string(index=False)); print()
print(Sep.sort_values(['dataset', 'attack_value_also_in_benign_twin']).to_string(index=False))
print('\nsaved to', OUT)
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3'),
          language_info=dict(name='python'), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
open(sys.argv[1], 'w').write(json.dumps(nb, indent=1))
