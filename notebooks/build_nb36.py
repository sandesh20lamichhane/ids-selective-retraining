"""Builds notebooks/36_dataset_check.ipynb (Paper 2, notebook 36)."""
import json, sys
cells = []
md = lambda s: cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
code = lambda s: cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r'''
# Notebook 36: dataset availability and eligibility check (Paper 2)

The power simulation (`design/power_sim_36*.py`) needs **at least 8 independent datasets** with 6-8 streams each.
This notebook decides which candidate datasets qualify. It trains no model and tests no hypothesis.

For every candidate it (1) downloads the data itself where the source allows a direct download, otherwise looks for a
file you placed in Drive, (2) maps rows to *benign* or an *attack family*, (3) applies the eligibility rule below, which
was fixed before any data was inspected, and (4) saves a cleaned sample to Drive for notebooks 37-39.

**Eligibility rule (fixed in advance)**
- at least 50,000 benign rows;
- at least 3 attack families with at least 1,000 rows each (one family seen in warm-up, two or more novel);
- at least 8 numeric features after encoding (identifiers, addresses, ports and timestamps excluded);
- a readable label column, and a licence or terms that allow academic use.

Time order, the producing lab and the licence are recorded, not used to exclude. Two safeguards are reported for
a person to judge, never used to drop a dataset automatically: (1) label leakage, by column name and by any single
feature whose AUC for attack vs benign is 0.99 or more (`36_single_feature_auc.csv`); (2) whether the planned streams
can be built (benign rows per stream, families with enough rows), and the licence or terms of use. The primary analysis treats each
dataset as one unit; a sensitivity analysis treats each **lab** as one unit (UNSW Canberra and CIC each contribute
several datasets).

**Output:** `phd_thesis/paper2_retraining/data/` (one parquet sample per eligible dataset) and
`phd_thesis/paper2_retraining/results/36/36_dataset_registry.csv`.

**Deviation log**
- *Run 1 (2026-12-26 17:03 UTC).* The feature filter matched column names by substring, so it also dropped byte and
  packet counts whose names contain `src`, `dst` or `type` (TON_IoT, CTU-13), and it did not encode categorical
  columns, which the rule above counts ("after encoding"). CICIDS2017 and CSE-CIC-IDS2018 were not found because
  the project stores them as day files read by `src.data.loaders`. CTU-13 families were scenarios; the same botnet
  appears in several scenarios. All four are implementation errors, fixed before any model was trained; the
  eligibility rule itself is unchanged. Run 2 re-assesses every dataset with the fixed code.
- *Before run 2, from Sandesh's review.* `src/data/loaders.py` fixes its data path when imported; the notebook now
  sets it to the current layout and checks that the CICIDS day files are there. Added the two safeguards above.

**Manual downloads.** Where a source needs a login or a form, the notebook prints where to get the file and the Drive
folder to put it in; re-run the notebook afterwards. Everything already present is skipped.
''')

code(r'''
import os, re, io, sys, json, time, zipfile, tarfile, hashlib, glob
from pathlib import Path
import numpy as np, pandas as pd, requests
try:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
except Exception:
    pass
# ---- Drive paths: the only place to change them. Works before and after the Drive reorganization. ----
MYDRIVE = Path('/content/drive/MyDrive')
if (MYDRIVE / 'PhD_IDS_research' / 'shared').exists():          # new layout
    THESIS_ROOT = MYDRIVE / 'PhD_IDS_research' / 'shared'
    P2 = THESIS_ROOT.parent / 'paper2_selective_retraining'
    RAW_DRIVE, CLEAN = THESIS_ROOT / 'data' / 'raw', THESIS_ROOT / 'data' / 'clean'
else:                                                             # old layout
    THESIS_ROOT = MYDRIVE / 'phd_thesis'
    P2 = THESIS_ROOT / 'paper2_retraining'
    RAW_DRIVE, CLEAN = P2 / 'data' / 'raw', P2 / 'data' / 'clean'
OUT = P2 / 'results' / '36'
os.environ['THESIS_ROOT'] = str(THESIS_ROOT)                     # src modules read this when imported
if str(THESIS_ROOT) not in sys.path:
    sys.path.insert(0, str(THESIS_ROOT))                          # for src.data.loaders
import src.data.loaders as loaders                                # and patch it in case it was imported before
loaders.THESIS_ROOT = THESIS_ROOT
loaders.PROCESSED = THESIS_ROOT / 'data' / 'processed'
for d in ('cicids2017', 'cse_cic_ids2018'):
    print(f"{d:16s} day files: {len(list((loaders.PROCESSED / d).glob('*.parquet')))}")
assert (loaders.PROCESSED / 'cicids2017').is_dir() and (loaders.PROCESSED / 'cse_cic_ids2018').is_dir(), \
    f'CICIDS day files not under {loaders.PROCESSED}'
print('layout:', THESIS_ROOT)
SCRATCH = Path('/content/p2_downloads') if Path('/content').exists() else Path('/tmp/p2_downloads')
for d in (RAW_DRIVE, CLEAN, OUT, SCRATCH):
    d.mkdir(parents=True, exist_ok=True)

MIN_BENIGN, MIN_FAMILIES, MIN_FAMILY_ROWS, MIN_FEATURES = 50_000, 3, 1_000, 8
MAX_ROWS = 1_500_000        # cap per cleaned sample (stratified by family, all families kept)
SEED = 36
print('Drive folders ready:', P2)
''')

code(r'''
def fetch(url, dest, min_bytes=1_000):
    """Stream a URL to dest (skips if present). Returns dest or None on failure."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > min_bytes:
        return dest
    try:
        with requests.get(url, stream=True, timeout=60, headers={'User-Agent': 'research-download'}) as r:
            r.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + '.part')
            with open(tmp, 'wb') as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            tmp.rename(dest)
        print(f'  downloaded {dest.name} ({dest.stat().st_size / 1e6:.0f} MB)')
        return dest
    except Exception as e:
        print(f'  download failed for {url}: {e}')
        return None

def list_links(index_url, pattern):
    """Links on a plain directory-index page that match a regex."""
    try:
        html = requests.get(index_url, timeout=60).text
    except Exception as e:
        print('  index not reachable:', e); return []
    return sorted({requests.compat.urljoin(index_url, h) for h in re.findall(r'href="([^"]+)"', html) if re.search(pattern, h)})

def manual_files(name, patterns=('*.csv', '*.parquet', '*.zip', '*.csv.gz')):
    d = RAW_DRIVE / name; d.mkdir(parents=True, exist_ok=True)
    return sorted(f for p in patterns for f in d.rglob(p))

def unzip_all(path, into):
    into = Path(into); into.mkdir(parents=True, exist_ok=True)
    if str(path).endswith('.zip'):
        with zipfile.ZipFile(path) as z: z.extractall(into)
    elif str(path).endswith(('.tar.bz2', '.tar.gz', '.tgz')):
        with tarfile.open(path) as t: t.extractall(into)
    return into

def read_any(files, usecols=None, nrows=None):
    parts = []
    for f in files:
        f = str(f)
        if f.endswith('.parquet'):
            parts.append(pd.read_parquet(f))
        else:
            parts.append(pd.read_csv(f, low_memory=False, nrows=nrows, encoding_errors='replace'))
    return pd.concat(parts, ignore_index=True) if parts else None

def pick(df, names):
    low = {c.lower().strip(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None
print('helpers ready')
''')

code(r'''
# ---- One loader per candidate. Each returns (df, family_col, time_col or None, note) or None. ----
# family values: 'benign' for normal traffic, otherwise an attack family name (lower case).
NORMAL = {'normal', 'benign', 'benigntraffic', 'none', '0', 'background', '-', ''}

def fam_from(series, mapping=None):
    s = series.astype(str).str.strip().str.lower()
    if mapping:
        s = s.map(lambda v: mapping(v))
    return s.where(~s.isin(NORMAL), 'benign')

def load_drive_existing(stem_patterns, fam_names, time_names=()):
    """Datasets already used in the project (in phd_thesis/data/processed)."""
    hits = []
    for p in stem_patterns:
        hits += list((THESIS_ROOT / 'data' / 'processed').rglob(p))
    hits = sorted(set(h for h in hits if h.suffix in ('.parquet', '.csv')))
    if not hits:
        return None
    print('  files:', [str(h.relative_to(THESIS_ROOT)) for h in hits][:6], '...' if len(hits) > 6 else '')
    df = read_any(hits)
    fc = pick(df, fam_names)
    return df, fc, pick(df, list(time_names)), 'existing project copy'

def load_unsw():
    return load_drive_existing(['UNSW_NB15_*set.parquet'], ['attack_cat', 'attack_category'], ['stime'])

def load_cicids2017():
    from src.data.loaders import load_cicids2017 as _load, CICIDS2017_DAY_ORDER
    parts = []
    for i, day in enumerate(CICIDS2017_DAY_ORDER):
        try:
            X, y, meta = _load(day=day)
        except FileNotFoundError:
            continue
        X = X.copy(); X['_family'] = meta['attack_category'].astype(str).str.strip().str.lower().values
        X['_order'] = i * 10_000_000 + np.arange(len(X))
        parts.append(X)
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True)
    df['_family'] = df['_family'].where(~df['_family'].isin(NORMAL), 'benign')
    return df, '_family', '_order', 'project copy (corrected CICIDS2017), day order Mon-Fri'

def load_cse2018(per_day_cap=150_000):
    from src.data.loaders import load_cse_cic_ids2018 as _load, CSE2018_DAY_ORDER
    fmap = pd.read_csv(THESIS_ROOT / 'reports/tables/24_family_map.csv')
    c2f = dict(zip(fmap['attack_category'], fmap['family']))
    rng = np.random.default_rng(SEED); parts = []
    for i, day in enumerate(CSE2018_DAY_ORDER):
        try:
            X, y, meta = _load(day=day)
        except FileNotFoundError:
            continue
        fam = np.where(y.values == 1, meta['attack_category'].astype(str).map(c2f).fillna('unmapped').str.lower().values, 'benign')
        keep = []
        for f in pd.unique(fam):            # cap every family per day, keep all small ones
            idx = np.flatnonzero(fam == f)
            keep.append(idx if len(idx) <= per_day_cap else rng.choice(idx, per_day_cap, replace=False))
        keep = np.sort(np.concatenate(keep))
        Xd = X.iloc[keep].copy(); Xd['_family'] = fam[keep]
        Xd['_order'] = i * 10_000_000 + keep
        parts.append(Xd); del X, y, meta
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True)
    return df, '_family', '_order', f'project copy (improved CSE-CIC-IDS2018), day order, <= {per_day_cap:,} rows per family per day'

def load_hikari():
    z = fetch('https://zenodo.org/records/5199540/files/ALLFLOWMETER_HIKARI2021.csv.zip?download=1',
              SCRATCH / 'hikari2021.csv.zip')
    if z is None:
        return None
    d = unzip_all(z, SCRATCH / 'hikari2021')
    df = read_any(sorted(d.rglob('*.csv')))
    return df, pick(df, ['traffic_category']), None, 'Zenodo 5199540, CC BY 4.0'

def load_cidds001():
    z = fetch('https://www.hs-coburg.de/wp-content/uploads/2024/11/CIDDS-001.zip', SCRATCH / 'cidds001.zip')
    if z is None:
        return None
    d = unzip_all(z, SCRATCH / 'cidds001')
    files = [f for f in d.rglob('*.csv') if 'openstack' in str(f).lower()] or sorted(d.rglob('*.csv'))
    df = read_any(files)
    ac = pick(df, ['attackType'])
    df['_family'] = df[ac].astype(str).str.strip().replace({'---': 'benign'})
    flags = pick(df, ['Flags'])
    if flags:
        for i, ch in enumerate('UAPRSF'):
            df[f'flag_{ch}'] = df[flags].astype(str).str[i].ne('.').astype(int)
    return df, '_family', pick(df, ['Date first seen']), 'hs-coburg.de, cite Ring et al.; OpenStack part'

CTU_BOTNET = {1: 'neris', 2: 'neris', 3: 'rbot', 4: 'rbot', 5: 'virut', 6: 'menti', 7: 'sogou',
              8: 'murlo', 9: 'neris', 10: 'rbot', 11: 'rbot', 12: 'nsis.ay', 13: 'virut'}

def load_ctu13():
    z = fetch('https://mcfp.felk.cvut.cz/publicDatasets/CTU-13-Dataset/CTU-13-Dataset.tar.bz2', SCRATCH / 'ctu13.tar.bz2')
    if z is None:
        return None
    d = unzip_all(z, SCRATCH / 'ctu13')
    parts = []
    for f in sorted(d.rglob('*.binetflow')):
        x = pd.read_csv(f, low_memory=False)
        lab = x['Label'].astype(str)
        x = x[~lab.str.contains('Background')]                 # background flows are unlabelled
        sc = re.search(r'/(\d+)/', str(f))
        botnet = CTU_BOTNET.get(int(sc.group(1)), 'unknown') if sc else 'unknown'
        x['_family'] = np.where(x['Label'].str.contains('Botnet'), botnet, np.where(x['Label'].str.contains('Normal'), 'benign', 'other'))
        x = x[x['_family'] != 'other']
        parts.append(x)
    df = pd.concat(parts, ignore_index=True)
    return df, '_family', pick(df, ['StartTime']), 'CTU Prague; background flows dropped; family = botnet (scenario mapping from the CTU-13 page)'

def load_cic_iot2023(n_files=4):
    files = manual_files('cic_iot_2023')
    if not files:
        for base in ('http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/Dataset/CSV/MERGED_CSV/',
                     'http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/CSV/MERGED_CSV/',
                     'http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/Dataset/CSV/'):
            links = list_links(base, r'\.csv$')
            print(f'  {base}: {len(links)} csv links')
            if links:
                files = [f for f in (fetch(u, SCRATCH / Path(u).name) for u in links[:n_files]) if f]
                break
    if not files:
        try:   # community mirror on Hugging Face; same CSVs as the UNB release (check row counts)
            from huggingface_hub import list_repo_files, hf_hub_download
            names = [n for n in list_repo_files('bencorn/CIC-IoT-2023', repo_type='dataset') if n.endswith('.csv')]
            print(f'  Hugging Face mirror: {len(names)} csv files')
            files = [Path(hf_hub_download('bencorn/CIC-IoT-2023', n, repo_type='dataset', local_dir=SCRATCH / 'ciciot'))
                     for n in names[:n_files]]
        except Exception as e:
            print('  mirror failed:', e)
    if not files:
        return None
    df = read_any(files)
    lc = pick(df, ['label'])
    fam = lambda v: 'benign' if 'benign' in v else re.split(r'[-_]', v)[0]   # DDoS-ICMP_Flood -> ddos
    df['_family'] = fam_from(df[lc], fam)
    return df, '_family', None, f'CIC (UNB); {len(files)} CSV files; families = attack categories'

def load_ton_iot():
    files = manual_files('ton_iot')
    if not files:
        try:
            from huggingface_hub import snapshot_download
            p = snapshot_download('codymlewis/TON_IoT_network', repo_type='dataset', local_dir=SCRATCH / 'ton_iot')
            files = sorted(Path(p).rglob('*.csv')) + sorted(Path(p).rglob('*.parquet'))
            note = 'Hugging Face mirror of UNSW train_test_network (check row counts against UNSW)'
        except Exception as e:
            print('  mirror failed:', e); return None
    else:
        note = 'UNSW SharePoint copy (manual)'
    df = read_any(files)
    return df, pick(df, ['type']), pick(df, ['ts']), note

def load_manual(name, fam_names, time_names=(), mapping=None, note='manual download'):
    files = manual_files(name)
    if not files:
        return None
    df = read_any(files)
    fc = pick(df, fam_names)
    if fc and mapping:
        df['_family'] = fam_from(df[fc], mapping); fc = '_family'
    return df, fc, pick(df, list(time_names)), note

CANDIDATES = [
    # name, lab, loader, where to get it if manual
    ('unsw_nb15', 'UNSW Canberra', load_unsw, 'already in Drive', 'free for academic research; cite Moustafa and Slay'),
    ('cicids2017', 'CIC (UNB)', load_cicids2017, 'already in Drive', 'free for research; cite Sharafaldin et al. and Engelen et al.'),
    ('cse_cic_ids2018', 'CIC (UNB)', load_cse2018, 'already in Drive', 'public (AWS open data); cite CIC and Liu et al.'),
    ('ton_iot', 'UNSW Canberra', load_ton_iot, 'https://research.unsw.edu.au/projects/toniot-datasets (Train_Test_datasets/Train_Test_Network_dataset)', 'free for academic research (UNSW page); commercial use needs permission'),
    ('bot_iot', 'UNSW Canberra', lambda: load_manual('bot_iot', ['category'], ['stime']), 'https://research.unsw.edu.au/projects/bot-iot-dataset (5% extracted CSV files)', 'free for academic research (UNSW); check page'),
    ('cic_iot_2023', 'CIC (UNB)', load_cic_iot2023, 'https://www.unb.ca/cic/datasets/iotdataset-2023.html (CSV/MERGED_CSV)', 'no licence stated on UNB page; cite Neto et al. 2023 (CHECK)'),
    ('cic_ddos2019', 'CIC (UNB)', lambda: load_manual('cic_ddos2019', ['label', 'Label'], ['timestamp']), 'https://www.unb.ca/cic/datasets/ddos-2019.html (CSV files)', 'UNB: free for research; cite Sharafaldin et al. 2019 (CHECK)'),
    ('edge_iiotset', 'Ferrag et al. (TII / Guelma)', lambda: load_manual('edge_iiotset', ['Attack_type'], ()), 'https://ieee-dataport.org/documents/edge-iiotset-new-comprehensive-realistic-cyber-security-dataset-iot-and-iiot-applications (DNN-EdgeIIoT-dataset.csv)', 'IEEE DataPort terms (CHECK); a serialisation artefact is reported (arXiv 2608.15761)'),
    ('hikari_2021', 'Ferriyan et al. (Tokyo / Indonesia)', load_hikari, 'automatic (Zenodo)', 'CC BY 4.0'),
    ('cidds_001', 'Hochschule Coburg', load_cidds001, 'automatic', 'terms of use: cite Ring et al.; no licence named (CHECK)'),
    ('ctu_13', 'CTU Prague', load_ctu13, 'automatic', 'no licence named on page; widely used for research (CHECK)'),
    ('litnet_2020', 'Kaunas Univ. of Technology', lambda: load_manual('litnet_2020', ['attack_t', 'attack_type', 'attack'], ['ts', 'te']), 'https://github.com/Grigaliunas/electronics9050800 (dataset folder, ALLinONE.zip)', 'free for research purposes (paper); no licence file (CHECK)'),
    ('5g_nidd', 'Univ. of Oulu', lambda: load_manual('5g_nidd', ['Attack Type', 'attack_type'], ('Stime',)), 'https://ieee-dataport.org/documents/5g-nidd-comprehensive-network-intrusion-detection-dataset-generated-over-5g-wireless (Combined.csv)', 'IEEE DataPort terms (CHECK)'),
]
assert all(len(c) == 5 for c in CANDIDATES)
print(len(CANDIDATES), 'candidates;', len({c[1] for c in CANDIDATES}), 'labs')
''')

code(r'''
# Identifier, address, port, time and label columns are excluded by name token; counts such as
# src_bytes or dst_pkts are kept. Text columns with 2-32 values are one-hot encoded.
ID_TOKENS = {'ip', 'ipv4', 'ipv6', 'addr', 'address', 'srcaddr', 'dstaddr', 'port', 'sport', 'dport', 'pt',
             'originh', 'originp', 'responh', 'responp', 'uid', 'id', 'flowid', 'timestamp', 'ts', 'te', 'stime',
             'ltime', 'starttime', 'date', 'seen', 'mac', 'srcip', 'dstip', 'dsport'}
COUNT_TOKENS = {'bytes', 'byts', 'pkts', 'packets', 'len', 'length'}
LABEL_NAMES = {'label', 'attack_cat', 'attack_category', 'attack_type', 'attack', 'type', 'category', 'subcategory',
               'class', 'attacktype', 'attackid', 'attackdescription', 'traffic_category', '_family', 'family',
               '_order', 'attempted', 'source_file', 'detect_threat', 'attack_label', 'attack type', 'label_n'}

def feature_matrix(df, label_col):
    keep_num, cat = [], []
    for c in df.columns:
        name = str(c).strip().lower()
        if c == label_col or name in LABEL_NAMES:
            continue
        toks = set(re.split(r'[^a-z0-9]+', name)) | {re.sub(r'[^a-z0-9]', '', name)}
        if toks & ID_TOKENS and not toks & COUNT_TOKENS:
            continue
        col = pd.to_numeric(df[c], errors='coerce')
        if col.notna().mean() > 0.99:
            keep_num.append(c)
        elif 2 <= df[c].nunique(dropna=True) <= 32:
            cat.append(c)
    X = df[keep_num].apply(pd.to_numeric, errors='coerce').fillna(0.0)
    if cat:
        X = pd.concat([X, pd.get_dummies(df[cat].astype(str), prefix=cat, dtype='float32')], axis=1)
    X = X.loc[:, X.nunique() > 1]
    return X, keep_num, cat

SEP_ROWS, SEP_FLAG = 200_000, 0.99
sep_rows = []                                   # every feature's single-feature AUC, saved for review

def single_feature_auc(X, fam, name):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X), size=min(SEP_ROWS, len(X)), replace=False)
    y = (np.asarray(fam)[idx] != 'benign').astype(int)
    out = []
    for c in X.columns:
        v = X[c].to_numpy()[idx]
        if np.nanstd(v) == 0:
            continue
        a = roc_auc_score(y, v)
        out.append((c, max(a, 1 - a)))
    out.sort(key=lambda t: -t[1])
    for c, a in out:
        sep_rows.append(dict(dataset=name, feature=c, auc=round(a, 4)))
    flagged = [f'{c} ({a:.3f})' for c, a in out if a >= SEP_FLAG]
    return dict(max_single_feature_auc=round(out[0][1], 4) if out else None,
                top_feature=out[0][0] if out else None,
                n_features_auc_ge_0_99=len(flagged), features_auc_ge_0_99='; '.join(flagged[:10]))

# Planned stream (design draft): warm-up 10,000 benign + seen family; 10 quiet + 20 drift windows of 2,000 flows
# at 5% attack prevalence. Streams within a dataset may reuse benign rows (the dataset is the unit); disjoint
# capacity is reported so the design can say how far streams overlap.
WIN, N_QUIET, N_DRIFT, PREV, WARM_BENIGN = 2_000, 10, 20, 0.05, 10_000

def stream_capacity(fam):
    counts = pd.Series(np.asarray(fam)).value_counts()
    benign = int(counts.get('benign', 0)); att = counts.drop('benign', errors='ignore')
    benign_per_stream = WARM_BENIGN + (N_QUIET + N_DRIFT) * int(WIN * (1 - PREV))
    novel_per_stream = N_DRIFT * int(WIN * PREV)
    usable = att[att >= novel_per_stream]
    return dict(benign_per_stream=benign_per_stream, disjoint_streams_by_benign=benign // benign_per_stream,
                families_with_enough_rows_for_one_stream=int(len(usable)),
                stream_family_orders=int(len(usable) * max(len(usable) - 1, 0)))

def assess(name, lab, loader, source):
    row = dict(dataset=name, lab=lab, source=source, status='missing')
    try:
        got = loader()
    except Exception as e:
        row.update(status='error', note=f'{type(e).__name__}: {e}'[:300]); return row, None
    if got is None:
        row['note'] = 'no data; ' + ('download failed' if source.startswith('automatic') else
                                     'not found under phd_thesis/data/processed' if source == 'already in Drive' else
                                     f'place files in {RAW_DRIVE / name}')
        return row, None
    df, fc, tc, note = got
    row.update(note=note, rows=len(df))
    if fc is None:
        row.update(status='no label column', columns=', '.join(map(str, df.columns[:60]))); return row, None
    fam = fam_from(df[fc]) if fc != '_family' else df[fc].astype(str)
    X, num_cols, cat_cols = feature_matrix(df, fc)
    row.update(numeric_columns=len(num_cols), encoded_columns=', '.join(map(str, cat_cols)))
    counts = fam.value_counts()
    n_benign = int(counts.get('benign', 0))
    big = counts.drop('benign', errors='ignore')
    big = big[big >= MIN_FAMILY_ROWS]
    ok = (n_benign >= MIN_BENIGN) and (len(big) >= MIN_FAMILIES) and (X.shape[1] >= MIN_FEATURES)
    row.update(status='eligible' if ok else 'not eligible', n_benign=n_benign, n_families_1000=len(big),
               families=json.dumps({k: int(v) for k, v in counts.items()}), n_features=X.shape[1],
               time_column=tc or '', label_column=fc,
               reason='' if ok else '; '.join(r for r, bad in [
                   (f'benign {n_benign} < {MIN_BENIGN}', n_benign < MIN_BENIGN),
                   (f'families {len(big)} < {MIN_FAMILIES}', len(big) < MIN_FAMILIES),
                   (f'features {X.shape[1]} < {MIN_FEATURES}', X.shape[1] < MIN_FEATURES)] if bad))
    if not ok:
        return row, None
    clean = X.astype('float32')
    clean['family'] = fam.values
    if tc:
        clean['time'] = df[tc].values
    if len(clean) > MAX_ROWS:   # keep every family; thin the largest ones
        rng = np.random.default_rng(SEED)
        share = MAX_ROWS / len(clean)
        keep = clean.groupby('family', group_keys=False).apply(
            lambda g: g if len(g) <= 20_000 else g.sample(max(20_000, int(len(g) * share)), random_state=SEED))
        clean = keep.sort_index()
    row['clean_rows'] = len(clean)
    # Safeguard 1a: no label-like column in the feature matrix (by name)
    bad = [c for c in X.columns if re.search(r'label|attack|class|categor|family|threat|^type$|_type$', str(c), re.I)
           and not re.search(r'qtype|dns|http', str(c), re.I)]
    row['label_like_columns'] = ', '.join(map(str, bad))
    # Safeguard 1b: any single feature that nearly separates attack from benign (reported, not used to drop)
    row.update(single_feature_auc(X, fam, name))
    # Safeguard 2: can the planned streams be built?
    row.update(stream_capacity(fam))
    return row, clean

reg_file = OUT / '36_dataset_registry.csv'
if reg_file.exists() and not (OUT / '36_dataset_registry_run1.csv').exists():
    reg_file.rename(OUT / '36_dataset_registry_run1.csv')       # keep run 1 as it was
registry = []
for name, lab, loader, source, licence in CANDIDATES:
    print(f'\n=== {name} ({lab})')
    t0 = time.time()
    row, clean = assess(name, lab, loader, source)
    if clean is not None:
        out = CLEAN / f'{name}.parquet'
        clean.to_parquet(out, index=False)
        row['clean_file'] = str(out.relative_to(THESIS_ROOT))
        row['sha16'] = hashlib.sha256(out.read_bytes()).hexdigest()[:16]
    row['licence'] = licence
    row['seconds'] = round(time.time() - t0)
    print({k: row.get(k) for k in ('status', 'rows', 'n_benign', 'n_families_1000', 'n_features', 'reason', 'note')})
    registry.append(row)
    pd.DataFrame(registry).to_csv(OUT / '36_dataset_registry.csv', index=False)   # saved after every dataset
''')

code(r'''
pd.DataFrame(sep_rows).to_csv(OUT / '36_single_feature_auc.csv', index=False)
R = pd.DataFrame(registry)
el = R[R.status == 'eligible']
print(f'eligible datasets: {len(el)} (need >= 8);  eligible labs: {el.lab.nunique()}')
print(el[['dataset', 'lab', 'n_benign', 'n_families_1000', 'n_features', 'time_column']].to_string(index=False))
print('\nSafeguards (for a person to judge; nothing is dropped automatically):')
print(el[['dataset', 'label_like_columns', 'max_single_feature_auc', 'top_feature', 'n_features_auc_ge_0_99',
          'disjoint_streams_by_benign', 'families_with_enough_rows_for_one_stream', 'licence']].to_string(index=False))
todo = R[R.status != 'eligible'][['dataset', 'status', 'reason', 'note', 'source']]
print('\nnot eligible or missing:\n', todo.to_string(index=False))
meta = dict(notebook='36_dataset_check', generated=time.strftime('%Y-%m-%d %H:%M:%S'),
            rule=dict(MIN_BENIGN=MIN_BENIGN, MIN_FAMILIES=MIN_FAMILIES, MIN_FAMILY_ROWS=MIN_FAMILY_ROWS,
                      MIN_FEATURES=MIN_FEATURES, MAX_ROWS=MAX_ROWS),
            n_eligible=int(len(el)), n_labs=int(el.lab.nunique()))
(OUT / '36_meta.json').write_text(json.dumps(meta, indent=1))
print('\nsaved', OUT / '36_dataset_registry.csv')
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3'),
          language_info=dict(name='python'), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
open(sys.argv[1], 'w').write(json.dumps(nb, indent=1))
