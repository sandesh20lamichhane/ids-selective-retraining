"""Builds notebooks/37C_new_lab_datasets.ipynb (Paper 2, notebook 37C).
(Renamed 2026-12-27: this was notebook 37C. Its saved outputs stay in results/37C/, and its code is unchanged.)

Sandesh chose (2026-12-27) to screen 2-3 more datasets from new labs under the committed rule, unchanged, because
notebook 37 left 6 primary datasets from 4 labs. This notebook downloads Kitsune and N-BaIoT (both Ben-Gurion
University, CC BY 4.0, UCI repository), applies notebook 36B's identifier list, encoding, eligibility rule and
leakage checks verbatim (cells 2 and 3 of 36B), and writes clean files. Notebook 37 then runs its unchanged
conflict audit, eligibility rule, stream builder and power simulation on all datasets.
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
# Notebook 37C: screening datasets from a new lab (Kitsune, N-BaIoT)

Notebook 37 left **6 primary datasets from 4 labs**. Sandesh chose (2026-12-27) to screen more datasets from new
labs **under the committed rule, unchanged**. These datasets are added after notebook 37's conflict results were
seen, but before any model comparison. The paper will say so.

| Dataset | Lab | Rows | Labels | Licence |
| --- | --- | --- | --- | --- |
| Kitsune (Mirsky et al., NDSS 2018) | Ben-Gurion University | 27 M packets in 9 attack captures | per packet, 0/1, by attack window; family = capture | CC BY 4.0 (UCI 516) |
| N-BaIoT (Meidan et al., IEEE Pervasive Computing 2018) | Ben-Gurion University | 7.1 M rows, 9 IoT devices | per file: benign capture, or one Mirai/BASHLITE attack | CC BY 4.0 (UCI 442) |

Both use the same 115 AfterImage features: statistics over damped time windows. Both come from one lab, so they
count as **one** lab in the leave-one-lab-out check. Their known weak points will be reported:
* In N-BaIoT, the label is the capture file (as in CIC-IoT-2023), so attack files may hold some benign packets.
* In Kitsune, every capture starts with benign traffic from one of two networks.

**Considered and not screened:**
* *UGR'16* (Granada): 236 GB of NetFlow. Its "background" traffic is unverified, it has only about 7 flow
  features after identifiers are removed, and its host can't be reached from here.
* *Gotham 2025* (Cardiff): packet-header fields only, almost all of them identifiers, so it would collapse
  like Edge-IIoTset.
* *WUSTL-IIoT-2021*: only 2 attack families with 1,000 or more rows.
* *TII-SSRC-23*: 1,301 benign flows.

**What this notebook does:**
* Downloads both datasets from UCI into the Colab disk (about 19 GB in total, roughly 20-40 minutes).
* Keeps at most 150,000 benign and 150,000 attack rows per Kitsune capture, and at most 20,000 rows per N-BaIoT
  device and attack.
* Applies 36B's identifier list, encoding, eligibility rule (50,000 benign rows, 3 families with 1,000 rows,
  8 features) and leakage checks, unchanged.
* Writes `shared/data/clean/kitsune.parquet` and `n_baiot.parquet`.

**Then run notebook 37 again.** It already lists both datasets as candidates. Its conflict audit and its
20% / 5% / 3-family rule decide whether they become primary.

Output: `paper2_selective_retraining/results/37C/` (`37C_dataset_registry.csv`, `37C_column_flags.csv`,
`37C_single_feature_auc.csv`, `37C_files_seen.csv`).
''')

code(r'''
import os, re, sys, json, time, glob, hashlib, zipfile, gzip, io, shutil, subprocess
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
OUT = P2 / 'results' / '37C'; OUT.mkdir(parents=True, exist_ok=True)
SCRATCH = Path('/content/p2_downloads') if Path('/content').exists() else Path('/tmp/p2_downloads')
SCRATCH.mkdir(parents=True, exist_ok=True)
assert CLEAN.is_dir(), f'clean folder missing: {CLEAN}'
KITSUNE_URL = 'https://archive.ics.uci.edu/static/public/516/kitsune+network+attack+dataset.zip'
NBAIOT_URL = 'https://archive.ics.uci.edu/static/public/442/detection+of+iot+botnet+attacks+n+baiot.zip'

MIN_BENIGN, MIN_FAMILIES, MIN_FAMILY_ROWS, MIN_FEATURES = 50_000, 3, 1_000, 8      # unchanged from notebook 36
MAX_ROWS, SEED = 1_500_000, 36
WIN, N_QUIET, N_DRIFT, PREV, WARM_BENIGN = 2_000, 10, 20, 0.05, 10_000
BENIGN_PER_STREAM = WARM_BENIGN + (N_QUIET + N_DRIFT) * int(WIN * (1 - PREV))       # 67,000
NOVEL_PER_STREAM = N_DRIFT * int(WIN * PREV)                                        # 2,000
AUC_FLAG, ORDER_FLAG, ID_UNIQUE = 0.99, 0.95, 0.90
KIT_CAP, NBA_CAP = 150_000, 20_000
print('paths ready; free disk on Colab:', shutil.disk_usage(SCRATCH).free // 2**30, 'GB')
''')

code(SHARED_FEATURES)
code(SHARED_CHECKS)

code(r'''
def fetch(url, dest):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    t0 = time.time()
    with requests.get(url, stream=True, timeout=120, headers={'User-Agent': 'research-download'}) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + '.part')
        with open(tmp, 'wb') as f:
            for chunk in r.iter_content(1 << 22):
                f.write(chunk)
        tmp.rename(dest)
    print(f'  downloaded {dest.name}: {dest.stat().st_size / 1e9:.1f} GB in {(time.time() - t0) / 60:.0f} min')
    return dest

def open_member(zf, name):
    f = zf.open(name)
    return gzip.open(f) if name.lower().endswith('.gz') else f

files_seen = []

def load_kitsune():
    zf = zipfile.ZipFile(fetch(KITSUNE_URL, SCRATCH / 'kitsune.zip'))
    names = [n for n in zf.namelist() if not n.endswith('/') and '__macosx' not in n.lower()]
    feats = [n for n in names if re.search(r'_dataset\.csv(\.gz)?$', n, re.I)]
    assert feats, f'no *_dataset.csv files found; members: {names[:30]}'
    rng = np.random.default_rng(SEED); parts = []
    for ci, fn in enumerate(sorted(feats)):
        attack = re.sub(r'_dataset\.csv(\.gz)?$', '', Path(fn).name, flags=re.I)
        labn = [n for n in names if re.search(r'labels?\.csv(\.gz)?$', n, re.I) and Path(n).name.lower().startswith(attack.lower())]
        assert len(labn) == 1, f'{attack}: label file not found uniquely: {labn}'
        lab = pd.read_csv(open_member(zf, labn[0]), header=None)
        y = pd.to_numeric(lab.iloc[:, -1], errors='coerce').dropna().astype(int).to_numpy()   # drops a header row if any
        ben, att = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
        keep = np.zeros(len(y), bool)
        keep[rng.choice(ben, min(KIT_CAP, len(ben)), replace=False)] = True
        keep[rng.choice(att, min(KIT_CAP, len(att)), replace=False)] = True
        got, start = [], 0
        for ch in pd.read_csv(open_member(zf, fn), header=None, chunksize=500_000, dtype='float32'):
            if ch.shape[1] == 116:                      # an exported row index in front of the 115 features
                ch = ch.iloc[:, 1:]
            assert ch.shape[1] == 115, f'{attack}: {ch.shape[1]} columns, expected 115'
            m = keep[start:start + len(ch)]
            got.append(ch[m]); start += len(ch)
        assert start == len(y), f'{attack}: {start} feature rows but {len(y)} labels'
        x = pd.concat(got, ignore_index=True); x.columns = [f'k{i:03d}' for i in range(115)]
        idx = np.flatnonzero(keep)
        x['_fam'] = np.where(y[idx] == 1, attack.lower(), 'benign'); x['_t'] = ci * 100_000_000 + idx
        parts.append(x)
        files_seen.append(dict(dataset='kitsune', file=fn, rows=len(y), benign=len(ben), attack=len(att), kept=len(x)))
        print(f'  {attack}: {len(y):,} packets ({len(att):,} attack), kept {len(x):,}')
    df = pd.concat(parts, ignore_index=True)
    fam, t = df.pop('_fam').to_numpy(), df.pop('_t').to_numpy()
    return df, fam, t, f'UCI 516, {len(feats)} captures, <= {KIT_CAP:,} benign and attack packets per capture, capture order'

def unrar(path, into):
    into.mkdir(parents=True, exist_ok=True)
    if not (shutil.which('unrar') or shutil.which('7z')):
        subprocess.run(['apt-get', '-qq', 'install', '-y', 'unrar'], capture_output=True)
    if shutil.which('unrar'):
        cmd = ['unrar', 'x', '-o+', '-inul', str(path), str(into) + '/']
    else:
        cmd = ['7z', 'x', '-y', '-bd', str(path), f'-o{into}']
    r = subprocess.run(cmd, capture_output=True)
    assert r.returncode == 0, f'could not extract {path}: {r.stderr[:300]}'

def load_nbaiot():
    z = fetch(NBAIOT_URL, SCRATCH / 'nbaiot.zip'); root = SCRATCH / 'nbaiot'
    if not root.exists():
        with zipfile.ZipFile(z) as zz:
            zz.extractall(root)
        for inner in list(root.rglob('*.zip')):              # nested zips, if any
            with zipfile.ZipFile(inner) as zz:
                zz.extractall(inner.parent)
    for rar in sorted(root.rglob('*.rar')):
        target = rar.parent / rar.stem
        if not target.exists():
            unrar(rar, target)
    rng = np.random.default_rng(SEED); parts = []
    benign_files = sorted(root.rglob('benign_traffic.csv'))
    assert benign_files, f'no benign_traffic.csv found under {root}'
    for di, bf in enumerate(benign_files):
        device = bf.parent.name
        todo = [(bf, 'benign')]
        for botnet in ('mirai', 'gafgyt'):
            for f in sorted((bf.parent).rglob('*.csv')):
                rel = f.relative_to(bf.parent).as_posix().lower()
                if f != bf and rel.startswith(botnet):
                    todo.append((f, f'{botnet}_{f.stem.lower()}'))
        for f, fam_name in todo:
            x = pd.read_csv(f, dtype='float32')
            n = len(x)
            if fam_name != 'benign' and n > NBA_CAP:
                x = x.iloc[np.sort(rng.choice(n, NBA_CAP, replace=False))]
            x['_fam'] = fam_name; x['_t'] = di * 100_000_000 + np.arange(len(x))
            parts.append(x)
            files_seen.append(dict(dataset='n_baiot', file=f.relative_to(root).as_posix(), rows=n, kept=len(x), family=fam_name))
        print(f'  {device}: {len(todo)} files')
    df = pd.concat(parts, ignore_index=True)
    fam, t = df.pop('_fam').to_numpy(), df.pop('_t').to_numpy()
    return df, fam, t, f'UCI 442, {len(benign_files)} devices, label = capture file, <= {NBA_CAP:,} rows per device and attack'
print('loaders ready')
''')

code(r'''
PLAN = [
    ('kitsune', 'Ben-Gurion University', load_kitsune, 'CC BY 4.0 (UCI 516); cite Mirsky et al., NDSS 2018'),
    ('n_baiot', 'Ben-Gurion University', load_nbaiot, 'CC BY 4.0 (UCI 442); cite Meidan et al., IEEE Pervasive Computing 2018'),
]
registry = []
for name, lab, loader, licence in PLAN:
    print(f'\n=== {name} ({lab})')
    row = dict(dataset=name, lab=lab, licence=licence); t0 = time.time(); clean = None
    try:
        df, fam, t, note = loader()
        row.update(note=note, rows=len(df))
        X, num, cat, dropped, onehot = feature_matrix(df); del df
        row.update(dropped_columns=', '.join(map(str, dropped)), encoded_columns=', '.join(map(str, cat)))
        row.update(eligibility(X, fam)); row['status'] = 'eligible' if row.pop('eligible') else 'not eligible'
        row.update(checks(name, X, fam, onehot))
        if row['status'] == 'eligible':
            clean = X.copy(); clean['family'] = fam; clean['time'] = t
            clean = thin(clean)
    except Exception as e:
        row.update(status='error', note=f'{type(e).__name__}: {e}'[:400])
    if clean is not None:
        out = CLEAN / f'{name}.parquet'; clean.to_parquet(out, index=False)
        nb = int((clean['family'] == 'benign').sum())
        row.update(clean_file=str(out.relative_to(THESIS_ROOT)), clean_rows=len(clean), benign_saved=nb,
                   sha16=hashlib.sha256(out.read_bytes()).hexdigest()[:16],
                   benign_enough_for_5_streams=nb >= 5 * BENIGN_PER_STREAM + 12_000)
    row['seconds'] = round(time.time() - t0)
    print({k: row.get(k) for k in ('status', 'rows', 'n_benign', 'n_families_1000', 'n_features', 'max_single_feature_auc',
                                   'top_feature', 'text_only_auc', 'benign_saved', 'benign_enough_for_5_streams', 'reason', 'note')})
    registry.append(row)
R = pd.DataFrame(registry); R.to_csv(OUT / '37C_dataset_registry.csv', index=False)
FL = pd.DataFrame(flag_rows, columns=['dataset', 'column', 'check', 'value']); FL.to_csv(OUT / '37C_column_flags.csv', index=False)
pd.DataFrame(auc_rows).to_csv(OUT / '37C_single_feature_auc.csv', index=False)
pd.DataFrame(files_seen).to_csv(OUT / '37C_files_seen.csv', index=False)
print('\nColumn flags for a person to judge:'); print(FL.to_string(index=False) if len(FL) else '  none')
print('\nNext: run notebook 37 again (it lists kitsune and n_baiot as candidates and applies the unchanged rule).')
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3'),
          language_info=dict(name='python'), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
open(sys.argv[1], 'w').write(json.dumps(nb, indent=1))
