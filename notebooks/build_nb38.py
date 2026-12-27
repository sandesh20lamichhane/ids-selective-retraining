"""Builds notebooks/36C_extra_datasets.ipynb (Paper 2, notebook 36C).
(Renamed 2026-12-27: this was notebook 36C. Its saved outputs stay in results/36C/, and its code is unchanged.)

Reuses notebook 36B's identifier list, feature encoding and leakage checks verbatim (cells 2 and 3 of
37_dataset_fixes.ipynb), so LITNET-2020 and 5G-NIDD are judged by exactly the same rules.
"""
import json, sys
from pathlib import Path
here = Path(__file__).parent
nb36b = json.loads((here / '37_dataset_fixes.ipynb').read_text())['cells']
SHARED_FEATURES, SHARED_CHECKS = nb36b[2]['source'], nb36b[3]['source']
assert 'ID_COLUMNS' in SHARED_FEATURES and 'def checks' in SHARED_CHECKS

cells = []
md = lambda s: cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
code = lambda s: cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r'''
# Notebook 36C: two more datasets for Paper 2 (LITNET-2020, 5G-NIDD)

Notebook 36B left 8 primary datasets from 6 labs (CIC-IoT-2023 moved to a robustness check). The power
simulation for notebook 37 shows that 8 dataset-level units are thin, so Sandesh asked (2026-12-27) to add the two
remaining candidates from new labs. Both are judged by **exactly** notebook 36B's rules: the eligibility rule
(50,000 benign rows, 3 families with 1,000 rows, 8 features), the fixed identifier list, uniform spelling of
numeric text, and the four leakage checks (single-feature AUC, id-like, order-like within benign, text-only
model). The code for those parts is copied unchanged from 36B.

| Dataset | Lab | How it is obtained | Terms |
| --- | --- | --- | --- |
| LITNET-2020 | Kaunas University of Technology | **automatic**: the per-attack flow files from the authors' GitHub repository (Git LFS for the larger ones) | "made freely available for research purposes" (repository README); cite Damasevicius et al., Electronics 2020 |
| 5G-NIDD | University of Oulu | **manual** (IEEE DataPort needs a free login): `Combined.zip` | CC BY 4.0 (IEEE DataPort page); cite Samarakoon et al. |

**Manual step for 5G-NIDD.** Sign in at https://ieee-dataport.org/documents/5g-nidd-comprehensive-network-intrusion-detection-dataset-generated-over-5g-wireless ,
download `Combined.zip` (about 27 MB), and put it, unopened, in
`MyDrive/PhD_IDS_research/shared/data/raw/5g_nidd/`. Then run this notebook. If LITNET's automatic download fails
(for example if the repository's Git LFS quota is used up), the notebook prints the file names to download by
hand from https://github.com/Grigaliunas/electronics9050800/tree/master/dataset into
`MyDrive/PhD_IDS_research/shared/data/raw/litnet_2020/`.

**Dataset-specific columns removed (in addition to 36B's identifier list), fixed before any result was seen.**
- *LITNET-2020* files have no header; columns are named by position from the paper's feature table. Removed:
  flow id, start/end time parts, addresses, ports, router interface ids, AS numbers, next-hop and router addresses,
  MAC addresses, VLAN ids, exporter fields, and **columns 64-82 and 84, which are the authors' rule-based attack
  indicators and the attack flag** (label-derived). The label is column 83 (`attack_t`, "none" = benign).
- *5G-NIDD*: `Attack Tool` (label-derived), `Label`, `Seq` (Argus sequence id), `Offset` (record position in the capture file), addresses, ports, start/last time.

**Output:** `shared/data/clean/litnet_2020.parquet`, `shared/data/clean/5g_nidd.parquet`,
`paper2_selective_retraining/results/36C/` (`36C_dataset_registry.csv`, `36C_column_flags.csv`,
`36C_single_feature_auc.csv`, and `36C_all_datasets.csv`, which joins 36B's registry and adds design status).
''')

code(r'''
import os, re, sys, json, time, glob, hashlib, zipfile, io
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
RAW, CLEAN = THESIS_ROOT / 'data' / 'raw', THESIS_ROOT / 'data' / 'clean'
OUT = P2 / 'results' / '36C'
for d in (RAW / 'litnet_2020', RAW / '5g_nidd', OUT):
    d.mkdir(parents=True, exist_ok=True)
assert CLEAN.is_dir(), f'clean folder missing: {CLEAN}'

MIN_BENIGN, MIN_FAMILIES, MIN_FAMILY_ROWS, MIN_FEATURES = 50_000, 3, 1_000, 8      # unchanged from notebook 36
MAX_ROWS, SEED = 1_500_000, 36
WIN, N_QUIET, N_DRIFT, PREV, WARM_BENIGN = 2_000, 10, 20, 0.05, 10_000
BENIGN_PER_STREAM = WARM_BENIGN + (N_QUIET + N_DRIFT) * int(WIN * (1 - PREV))       # 67,000
NOVEL_PER_STREAM = N_DRIFT * int(WIN * PREV)                                        # 2,000
AUC_FLAG, ORDER_FLAG, ID_UNIQUE = 0.99, 0.95, 0.90
print('paths ready:', RAW)
''')

code(SHARED_FEATURES)
code(SHARED_CHECKS)

code(r'''
# ---- Downloads ----
LITNET_REPO = 'Grigaliunas/electronics9050800'
LITNET_FILES = ['BLASTER_WORM_FLOWS.zip', 'FRAGMENTATION_FLOWS.zip', 'HTTP_FLOOD_FLOWS.zip', 'ICMP_FLOOD_FLOWS.zip',
                'LAND_ATTACK_FLOWS.zip', 'REAPER_WORM_FLOWS.zip', 'RED_WORM_FLOWS.zip', 'SCANNING_SPREAD_FLOWS.zip',
                'SMURF_FLOWS.zip', 'SPAM_FLOWS.zip', 'SYN_FLOOD_FLOWS.zip', 'UDP_FLOOD_FLOWS.zip']

def _stream(url, dest, **kw):
    with requests.get(url, stream=True, timeout=120, **kw) as r:
        r.raise_for_status()
        tmp = dest.with_suffix('.part')
        with open(tmp, 'wb') as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.rename(dest)

def github_file(repo, path, dest):
    """Raw GitHub file; follows Git LFS pointers through the public LFS batch API."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest
    raw = f'https://raw.githubusercontent.com/{repo}/master/{path}'
    _stream(raw, dest)
    head = dest.read_bytes()[:200]
    if head.startswith(b'version https://git-lfs'):
        txt = dest.read_text()
        oid = re.search(r'oid sha256:([0-9a-f]+)', txt).group(1); size = int(re.search(r'size (\d+)', txt).group(1))
        dest.unlink()
        r = requests.post(f'https://github.com/{repo}.git/info/lfs/objects/batch', timeout=60,
                          headers={'Accept': 'application/vnd.git-lfs+json', 'Content-Type': 'application/vnd.git-lfs+json'},
                          json=dict(operation='download', transfers=['basic'], objects=[dict(oid=oid, size=size)]))
        r.raise_for_status()
        obj = r.json()['objects'][0]
        if 'actions' not in obj:
            raise RuntimeError(f'LFS refused {path}: {obj.get("error")}')
        act = obj['actions']['download']
        _stream(act['href'], dest, headers=act.get('header', {}))
        got = hashlib.sha256(dest.read_bytes()).hexdigest()
        assert got == oid, f'checksum mismatch for {path}'
    print(f'  {dest.name}: {dest.stat().st_size / 1e6:.0f} MB')
    return dest

missing = []
for f in LITNET_FILES:
    try:
        github_file(LITNET_REPO, f'dataset/{f}', RAW / 'litnet_2020' / f)
    except Exception as e:
        missing.append(f); print(f'  {f}: download failed ({e})')
if missing:
    print('\nLITNET files to download by hand from https://github.com/Grigaliunas/electronics9050800/tree/master/dataset')
    print('into', RAW / 'litnet_2020', ':', ', '.join(missing))
nidd = sorted((RAW / '5g_nidd').glob('*'))
print('\n5G-NIDD files in Drive:', [p.name for p in nidd] or 'none yet (see the manual step in the header)')
''')

code(r'''
# ---- Loaders: return (df, family array, time array or None, note) ----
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

def load_litnet(benign_cap_per_file=150_000):
    files = sorted((RAW / 'litnet_2020').glob('*_FLOWS.zip'))
    if not files:
        return None
    rng = np.random.default_rng(SEED); parts = []
    for f in files:
        with zipfile.ZipFile(f) as z:
            name = [n for n in z.namelist() if n.lower().endswith('.csv')][0]
            x = pd.read_csv(z.open(name), header=None, names=LITNET_COLS, low_memory=False)
        fam = x['attack_t'].astype(str).str.strip().str.lower()
        x['_fam'] = np.where(fam.isin(['none', 'normal', '']), 'benign', fam)
        t = pd.to_datetime(dict(year=x.ts_year, month=x.ts_month, day=x.ts_day, hour=x.ts_hour, minute=x.ts_min,
                                second=x.ts_second), errors='coerce')
        x['_t'] = t.astype('int64') // 10**9
        b = np.flatnonzero(x['_fam'].to_numpy() == 'benign')
        if len(b) > benign_cap_per_file:
            drop = np.setdiff1d(b, rng.choice(b, benign_cap_per_file, replace=False))
            x = x.drop(index=x.index[drop])
        x['_file'] = f.stem
        parts.append(x); print(f'  {f.name}: {len(x):,} rows kept; attacks {int((x._fam != "benign").sum()):,}')
    df = pd.concat(parts, ignore_index=True)
    n0 = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if c not in ('_file',)]).sort_values('_t', kind='stable')
    print(f'  duplicates across files removed: {n0 - len(df):,}')
    fam, t = df.pop('_fam').to_numpy(), df.pop('_t').to_numpy()
    return df.drop(columns=LITNET_DROP + ['attack_t', '_file']), fam, t, \
        f'{len(files)} per-attack flow files (GitHub), <= {benign_cap_per_file:,} benign per file, deduplicated, time order'

NIDD_DROP = {'attacktool', 'label', 'seq', 'offset', 'srcaddr', 'dstaddr', 'sport', 'dport', 'starttime', 'lasttime', 'srcid'}
def load_nidd():
    files = sorted((RAW / '5g_nidd').glob('*'))
    if not files:
        return None
    frames = []
    for f in files:
        if f.suffix == '.zip':
            with zipfile.ZipFile(f) as z:
                for n in z.namelist():
                    if n.lower().endswith('.csv') and 'combined' in n.lower():
                        frames.append(pd.read_csv(z.open(n), low_memory=False))
        elif f.suffix == '.csv' and 'combined' in f.name.lower():
            frames.append(pd.read_csv(f, low_memory=False))
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    at = [c for c in df.columns if key(c) == 'attacktype'][0]
    fam = df[at].astype(str).str.strip().str.lower().replace({'benign': 'benign', 'normal': 'benign'}).to_numpy()
    tc = [c for c in df.columns if key(c) == 'starttime']
    t = pd.to_numeric(df[tc[0]], errors='coerce').to_numpy() if tc else None
    if t is not None and np.isfinite(t).mean() > 0.9:
        order = np.argsort(t, kind='stable'); df = df.iloc[order].reset_index(drop=True); fam, t = fam[order], t[order]
    df = df.drop(columns=[c for c in df.columns if key(c) in NIDD_DROP or c == at])
    return df, fam, t, 'Combined.csv (IEEE DataPort), Argus flows' + (', time order' if t is not None else '')
print('loaders ready')
''')

code(r'''
PLAN = [
    ('litnet_2020', 'Kaunas Univ. of Technology', load_litnet, 'freely available for research purposes (README); cite Damasevicius et al. 2020'),
    ('5g_nidd', 'Univ. of Oulu', load_nidd, 'CC BY 4.0 (IEEE DataPort); cite Samarakoon et al. 2022'),
]
registry = []
for name, lab, loader, licence in PLAN:
    print(f'\n=== {name} ({lab})')
    row = dict(dataset=name, lab=lab, licence=licence); t0 = time.time(); clean = None
    try:
        got = loader()
        if got is None:
            row.update(status='missing', note=f'no files in {RAW / name}')
        else:
            df, fam, t, note = got
            row.update(note=note, rows=len(df))
            X, num, cat, dropped, onehot = feature_matrix(df); del df
            row.update(dropped_columns=', '.join(map(str, dropped)), encoded_columns=', '.join(map(str, cat)))
            row.update(eligibility(X, fam)); row['status'] = 'eligible' if row.pop('eligible') else 'not eligible'
            row.update(checks(name, X, fam, onehot))
            if row['status'] == 'eligible':
                clean = X.copy(); clean['family'] = fam
                if t is not None:
                    clean['time'] = t
                clean = thin(clean)
    except Exception as e:
        row.update(status='error', note=f'{type(e).__name__}: {e}'[:300])
    if clean is not None:
        out = CLEAN / f'{name}.parquet'; clean.to_parquet(out, index=False)
        row.update(clean_file=str(out.relative_to(THESIS_ROOT)), clean_rows=len(clean),
                   sha16=hashlib.sha256(out.read_bytes()).hexdigest()[:16])
        # streams after the 1.5M-row cap, from the saved file (the number notebook 37 will see)
        nb = int((clean['family'] == 'benign').sum()); row['disjoint_streams_saved'] = nb // BENIGN_PER_STREAM
    row['seconds'] = round(time.time() - t0)
    print({k: row.get(k) for k in ('status', 'rows', 'n_benign', 'n_families_1000', 'families_ge_2000', 'n_features',
                                   'max_single_feature_auc', 'top_feature', 'text_only_auc', 'disjoint_streams_saved', 'reason', 'note')})
    registry.append(row)
R = pd.DataFrame(registry); R.to_csv(OUT / '36C_dataset_registry.csv', index=False)
FL = pd.DataFrame(flag_rows, columns=['dataset', 'column', 'check', 'value']); FL.to_csv(OUT / '36C_column_flags.csv', index=False)
pd.DataFrame(auc_rows).to_csv(OUT / '36C_single_feature_auc.csv', index=False)
print('\nColumn flags for a person to judge:'); print(FL.to_string(index=False) if len(FL) else '  none')
''')

code(r'''
# ---- All datasets together, with Sandesh's 2026-12-27 decisions and streams counted from the saved files ----
B = pd.read_csv(P2 / 'results' / '36B' / '36B_dataset_registry.csv')
ROLE = {'unsw_nb15_full': 'primary (sttl, dttl, ct_state_ttl removed; restored in a sensitivity run)',
        'cicids2017': 'primary', 'cse_cic_ids2018': 'primary', 'ton_iot_full': 'primary', 'hikari_2021': 'primary',
        'cidds_001': 'primary', 'ctu_13': 'primary', 'edge_iiotset': 'primary',
        'cic_iot_2023': 'not used (all classes: unreliable labels)',
        'cic_iot_2023_flood_only': 'robustness only (Number and Weight removed)'}
A = pd.concat([B, R], ignore_index=True)
A['role'] = A['dataset'].map(ROLE)
m = A['role'].isna()
A.loc[m, 'role'] = np.where(A.loc[m, 'status'] == 'eligible', 'primary if no open flag', 'not eligible')
saved = {}
for d in A['dataset']:
    f = CLEAN / f"{'cic_iot_2023' if d.startswith('cic_iot_2023') else d}.parquet"
    if f.exists():
        fam = pd.read_parquet(f, columns=['family'])['family']
        if d == 'cic_iot_2023_flood_only':
            fam = fam[fam.eq('benign') | fam.str.startswith(('ddos', 'dos', 'mirai'))]
        att = fam[fam != 'benign'].value_counts()
        saved[d] = dict(benign_saved=int((fam == 'benign').sum()), families_ge_2000_saved=int((att >= NOVEL_PER_STREAM).sum()))
S = pd.DataFrame.from_dict(saved, orient='index')
A = A.drop(columns=[c for c in S.columns if c in A], errors='ignore').merge(S, left_on='dataset', right_index=True, how='left')
A['disjoint_streams_saved'] = A['benign_saved'] // BENIGN_PER_STREAM
A.to_csv(OUT / '36C_all_datasets.csv', index=False)
show = ['dataset', 'lab', 'status', 'role', 'benign_saved', 'disjoint_streams_saved', 'families_ge_2000_saved',
        'max_single_feature_auc', 'top_feature']
print(A[[c for c in show if c in A]].to_string(index=False))
prim = A[A['role'].str.startswith('primary') & (A['status'] == 'eligible')]
print(f'\nPrimary candidates: {len(prim)} datasets from {prim.lab.nunique()} labs;',
      f'minimum disjoint streams among them: {int(prim.disjoint_streams_saved.min())}')
(OUT / '36C_meta.json').write_text(json.dumps(dict(notebook='36C_extra_datasets', generated=time.strftime('%Y-%m-%d %H:%M:%S'),
    n_primary_candidates=int(len(prim)), n_labs=int(prim.lab.nunique())), indent=1))
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3'),
          language_info=dict(name='python'), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
open(sys.argv[1], 'w').write(json.dumps(nb, indent=1))
