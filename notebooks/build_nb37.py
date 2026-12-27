"""Builds notebooks/36B_dataset_fixes.ipynb (Paper 2, notebook 36B)."""
# (Renamed 2026-12-27: this was notebook 36B. Its saved outputs stay in results/36B/, and its code is unchanged.)
import json, sys
cells = []
md = lambda s: cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
code = lambda s: cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r'''
# Notebook 36B: dataset fixes, extra datasets and leakage checks (Paper 2)

Notebook 36 (run 2, 2026-12-26) found 7 eligible datasets. Sandesh's review and a check of its registry and
single-feature AUC files found four problems, which this notebook fixes before notebook 37 is designed:

1. **HIKARI-2021** kept two exported row indexes, `Unnamed: 0` (single-feature AUC 0.929, the strongest feature) and
   `Unnamed: 0.1` (0.704). Neither safeguard caught them: the name check looked only for label words, and 0.93 is
   below the 0.99 flag.
2. **TON_IoT** came from the small train-test file (50,000 benign rows), which cannot fill one planned stream
   (67,000 benign rows). The full processed network files (`Network_dataset_1-23.csv`) are already in Drive.
   Its encoded text fields included certificate names, DNS fields and similar strings.
3. **UNSW-NB15** came from the training/testing partition (93,000 benign rows, one stream without reuse). The four
   full CSV files (about 2.2 million benign flows, in time order) are already in Drive.
4. **CIC-IoT-2023 and Edge-IIoTset** are already in Drive under `PhD-AI-Cyber/data/`. Notebook 36 looked only in
   `shared/data/raw/`; CIC-IoT-2023's per-class CSVs have no label column (the class is the folder name).

**What this notebook does**
- **Identifiers removed from every dataset, by a fixed list written before any result was seen:** row indexes
  (`Unnamed: *`, `index`), addresses and ports, timestamps, TCP sequence and acknowledgement numbers, checksums,
  stream and transaction ids, and free-text fields that name hosts, URLs, certificates, DNS queries, user agents or
  payloads (list `ID_COLUMNS` below). These describe *which* capture a row came from, not how the traffic behaved.
- **Text placeholders made uniform:** a text value that is a number ("0", "0.0") is written one way before
  encoding. Edge-IIoTset is reported to write absent fields as "0" in normal traffic and "0.0" in attack traffic,
  so the raw spelling alone reveals the label (arXiv 2608.15761).
- **Four leakage checks, reported for a person to judge (nothing below is dropped automatically):**
  (a) single features with AUC >= 0.99 for attack vs benign; (b) *id-like* columns: whole numbers with more than
  90% distinct values (information only, since durations and byte counts often look like this); (c) *order-like* columns: within benign traffic, Spearman correlation with row order of 0.95
  or more (a counter or clock); (d) *text-only model*: a depth-8 decision tree trained only on the encoded text
  columns, scored on held-out rows (AUC >= 0.99 means the text fields alone identify attacks).
- **Re-checks the other datasets** (CICIDS2017, CSE-CIC-IDS2018, CIDDS-001, CTU-13) from their notebook-36 clean
  files with the same identifier list and checks. Nothing is downloaded again.

**Rules carried over unchanged from notebook 36:** at least 50,000 benign rows; at least 3 attack families with
1,000 or more rows; at least 8 features after encoding. **Added for the stream design:** a dataset is *design-ready*
when it is eligible, can fill at least one complete planned stream without reusing a benign row (67,000 benign; at
least 3 families with 2,000 rows), and has no open leakage flag. Streams beyond the disjoint capacity reuse benign
rows with a different seed; this is reported per dataset, since the analysis treats the dataset as the unit.

**Judgments left to Sandesh (printed at the end, nothing decided here):**
- *CIC-IoT-2023 labels.* Each row's label is its capture file's name. A 2026 re-analysis (arXiv 2612.10484) reports
  that in web, spoofing, reconnaissance and brute-force captures most windows are ordinary benign traffic, while
  flood captures (DDoS, DoS, Mirai) are reliable, and that the `Number` column encodes a per-capture setting. The
  notebook reports CIC-IoT-2023 twice: all families, and flood families only. `Number` and `Weight` are flagged.
- *UNSW-NB15:* full CSV files replace the partition for the count (same lab, same capture; it counts once).

**Output:** `PhD_IDS_research/shared/data/clean/<dataset>.parquet` (notebook-36 HIKARI and TON files are kept as
`*_nb36.parquet`) and `paper2_selective_retraining/results/36B/` (`36B_dataset_registry.csv`,
`36B_column_flags.csv`, `36B_single_feature_auc.csv`, `36B_meta.json`).
''')

code(r'''
import os, re, sys, json, time, glob, hashlib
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
RAW, CLEAN = THESIS_ROOT / 'data' / 'raw', THESIS_ROOT / 'data' / 'clean'
OLD = MYDRIVE / 'PhD-AI-Cyber' / 'data'          # older project folder holding TON_IoT, CIC-IoT-2023, Edge-IIoTset
OUT = P2 / 'results' / '36B'
assert CLEAN.is_dir(), f'notebook 36 clean folder missing: {CLEAN}'
OUT.mkdir(parents=True, exist_ok=True)

SOURCES = {   # first pattern that matches wins
    'unsw_nb15_full': [RAW / 'unsw_nb15' / 'UNSW-NB15_[1-4].csv', OLD / 'raw' / 'unsw_nb15' / 'UNSW-NB15_[1-4].csv',
                       OLD / 'raw' / 'unsw_nb15' / '*' / 'UNSW-NB15_[1-4].csv'],
    'ton_iot_full': [OLD / 'interim' / 'ton_iot' / 'Processed_datasets' / 'Processed_Network_dataset' / 'Network_dataset_*.csv',
                     RAW / 'ton_iot_full' / 'Network_dataset_*.csv'],
    'cic_iot_2023': [OLD / 'interim' / 'ciciot2023' / 'CSV' / '*' / '*.csv', RAW / 'cic_iot_2023' / 'CSV' / '*' / '*.csv'],
    'edge_iiotset': [OLD / 'raw' / 'edge_iiotset' / 'DNN-EdgeIIoT-dataset.csv', RAW / 'edge_iiotset' / 'DNN-EdgeIIoT-dataset.csv'],
}
def find(name):
    for p in SOURCES[name]:
        hits = sorted(glob.glob(str(p)))
        if hits:
            return [Path(h) for h in hits]
    return []
for k in SOURCES:
    f = find(k); print(f'{k:16s} {len(f):4d} files', f'(e.g. {f[0].relative_to(MYDRIVE)})' if f else '')

MIN_BENIGN, MIN_FAMILIES, MIN_FAMILY_ROWS, MIN_FEATURES = 50_000, 3, 1_000, 8      # unchanged from notebook 36
MAX_ROWS, SEED = 1_500_000, 36
WIN, N_QUIET, N_DRIFT, PREV, WARM_BENIGN = 2_000, 10, 20, 0.05, 10_000             # planned stream (design draft)
BENIGN_PER_STREAM = WARM_BENIGN + (N_QUIET + N_DRIFT) * int(WIN * (1 - PREV))       # 67,000
NOVEL_PER_STREAM = N_DRIFT * int(WIN * PREV)                                        # 2,000
AUC_FLAG, ORDER_FLAG, ID_UNIQUE = 0.99, 0.95, 0.90
''')

code(r'''
# ---- Identifier columns: removed from every dataset (fixed before results were seen). Matching ignores case and
# punctuation, so 'Src IP', 'src_ip' and 'ip.src_host' are all caught. ----
ID_COLUMNS = {
    # row indexes written by exports
    'unnamed0', 'unnamed01', 'index', 'level0', 'rowid',
    # addresses, ports, hosts
    'srcip', 'dstip', 'srcport', 'dstport', 'sport', 'dport', 'dsport', 'srcaddr', 'dstaddr', 'ipsrchost', 'ipdsthost',
    'arpdstprotoipv4', 'arpsrcprotoipv4', 'tcpsrcport', 'tcpdstport', 'udpport', 'httptlsport', 'srcmac', 'dstmac',
    # time stamps and capture clocks
    'ts', 'te', 'stime', 'ltime', 'starttime', 'timestamp', 'datefirstseen', 'frametime', 'icmptransmittimestamp',
    # sequence / acknowledgement numbers, checksums, stream and transaction ids
    'stcpb', 'dtcpb', 'tcpseq', 'tcpack', 'tcpackraw', 'tcpchecksum', 'icmpchecksum', 'icmpseqle', 'udpstream',
    'mbtcptransid', 'uid', 'flowid',
    # free text naming hosts, URLs, certificates, DNS names, user agents, payloads, messages
    'dnsquery', 'sslsubject', 'sslissuer', 'httpuri', 'httpreferrer', 'httpuseragent', 'weirdaddl',
    'httpfiledata', 'httprequesturiquery', 'httpreferer', 'httprequestfulluri', 'tcppayload', 'tcpoptions',
    'dnsqryname', 'mqttmsg', 'mqtttopic',
}
LABEL_COLUMNS = {'label', 'attackcat', 'attackcategory', 'attacktype', 'attack', 'type', 'category', 'subcategory',
                 'class', 'attackid', 'attackdescription', 'trafficcategory', 'family', 'attacklabel', 'labeln',
                 'detectthreat', 'time', 'sourcefile'}
key = lambda c: re.sub(r'[^a-z0-9]', '', str(c).lower())
is_index_name = lambda c: key(c).startswith('unnamed') or key(c) in {'index', 'level0', 'rowid'}

def canon_text(s):
    """Same spelling for the same value: '0', '0.0', ' 0 ' -> '0'; other text stripped."""
    s = s.astype(str).str.strip()
    u = pd.Series(s.unique())
    num = pd.to_numeric(u, errors='coerce')
    fix = {a: format(float(b), 'g') for a, b in zip(u, num) if pd.notna(b)}
    return s.map(lambda v: fix.get(v, v))

def feature_matrix(df, skip=()):
    """Numeric columns kept as numbers; text columns with 2-32 values one-hot encoded; identifiers removed."""
    num, cat, dropped = [], [], []
    for c in df.columns:
        if c in skip or key(c) in LABEL_COLUMNS:
            continue
        if key(c) in ID_COLUMNS or is_index_name(c):
            dropped.append(c); continue
        col = pd.to_numeric(df[c], errors='coerce')
        if col.notna().mean() > 0.99:
            num.append(c)
        else:
            t = canon_text(df[c])
            if 2 <= t.nunique() <= 32:
                df[c] = t; cat.append(c)
            else:
                dropped.append(c)                                   # free text with many values
    X = df[num].apply(pd.to_numeric, errors='coerce').fillna(0.0).astype('float32')
    if cat:
        X = pd.concat([X, pd.get_dummies(df[cat], prefix=cat, prefix_sep='=', dtype='float32')], axis=1)
    X = X.loc[:, X.nunique() > 1]
    onehot = [c for c in X.columns if any(str(c).startswith(f'{k}=') for k in cat)]
    return X, num, cat, dropped, onehot
print(len(ID_COLUMNS), 'identifier names')
''')

code(r'''
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from scipy.stats import spearmanr
auc_rows, flag_rows = [], []

def checks(name, X, fam, onehot=()):
    """Leakage checks (a)-(d). Returns summary fields; details go to the flag and AUC tables."""
    rng = np.random.default_rng(SEED)
    fam = np.asarray(fam)
    idx = np.sort(rng.choice(len(X), size=min(200_000, len(X)), replace=False))
    y = (fam[idx] != 'benign').astype(int)
    res = {}
    # (a) single-feature AUC
    aucs = []
    for c in X.columns:
        v = X[c].to_numpy()[idx]
        if np.nanstd(v) > 0 and 0 < y.mean() < 1:
            a = roc_auc_score(y, v); aucs.append((c, max(a, 1 - a)))
    aucs.sort(key=lambda t: -t[1])
    for c, a in aucs:
        auc_rows.append(dict(dataset=name, feature=c, auc=round(a, 4)))
        if a >= AUC_FLAG:
            flag_rows.append(dict(dataset=name, column=c, check='single-feature AUC', value=round(a, 4)))
    res.update(max_single_feature_auc=round(aucs[0][1], 4) if aucs else None, top_feature=aucs[0][0] if aucs else None,
               n_auc_ge_0_99=sum(a >= AUC_FLAG for _, a in aucs))
    # (b) id-like and (c) order-like (within benign rows, in the order the rows were read)
    ben = np.flatnonzero(fam == 'benign')
    ben = ben[np.linspace(0, len(ben) - 1, min(len(ben), 100_000)).astype(int)] if len(ben) else ben
    n_id = n_ord = 0
    for c in X.columns:
        if str(c) in onehot:
            continue
        v = X[c].to_numpy()[idx]
        if np.all(np.mod(v, 1) == 0) and len(np.unique(v)) / len(v) > ID_UNIQUE:
            n_id += 1; flag_rows.append(dict(dataset=name, column=c, check='id-like (whole numbers, >90% distinct)',
                                             value=round(len(np.unique(v)) / len(v), 3)))
        if len(ben) > 1000:
            vb = X[c].to_numpy()[ben]
            if np.nanstd(vb) > 0:
                r = spearmanr(vb, np.arange(len(vb))).correlation
                if abs(r) >= ORDER_FLAG:
                    n_ord += 1; flag_rows.append(dict(dataset=name, column=c, check='order-like (benign, vs row order)',
                                                      value=round(r, 3)))
    res.update(n_id_like=n_id, n_order_like=n_ord)
    # (d) text-only model
    if len(onehot) and 0 < y.mean() < 1:
        Xt = X[list(onehot)].to_numpy()[idx]
        tr = rng.random(len(idx)) < 0.7
        m = DecisionTreeClassifier(max_depth=8, random_state=SEED).fit(Xt[tr], y[tr])
        a = roc_auc_score(y[~tr], m.predict_proba(Xt[~tr])[:, 1])
        res['text_only_auc'] = round(a, 4)
        if a >= AUC_FLAG:
            flag_rows.append(dict(dataset=name, column='(all encoded text columns)', check='text-only model AUC', value=round(a, 4)))
    else:
        res['text_only_auc'] = None
    # stream capacity
    counts = pd.Series(fam).value_counts()
    nb = int(counts.get('benign', 0)); att = counts.drop('benign', errors='ignore')
    res.update(disjoint_streams=nb // BENIGN_PER_STREAM, families_ge_2000=int((att >= NOVEL_PER_STREAM).sum()))
    res['complete_stream'] = bool(nb >= BENIGN_PER_STREAM and res['families_ge_2000'] >= MIN_FAMILIES)
    return res

def eligibility(X, fam):
    counts = pd.Series(np.asarray(fam)).value_counts()
    nb = int(counts.get('benign', 0)); big = counts.drop('benign', errors='ignore'); big = big[big >= MIN_FAMILY_ROWS]
    reasons = [r for r, bad in [(f'benign {nb} < {MIN_BENIGN}', nb < MIN_BENIGN),
                                (f'families {len(big)} < {MIN_FAMILIES}', len(big) < MIN_FAMILIES),
                                (f'features {X.shape[1]} < {MIN_FEATURES}', X.shape[1] < MIN_FEATURES)] if bad]
    return dict(eligible=not reasons, reason='; '.join(reasons), n_benign=nb, n_families_1000=len(big),
                n_features=X.shape[1], families=json.dumps({k: int(v) for k, v in counts.items()}))

def thin(clean):
    if len(clean) <= MAX_ROWS:
        return clean
    share = MAX_ROWS / len(clean)
    return clean.groupby('family', group_keys=False).apply(
        lambda g: g if len(g) <= 20_000 else g.sample(max(20_000, int(len(g) * share)), random_state=SEED)).sort_index()
print('checks ready')
''')

code(r'''
# ---- Loaders. Each returns (df, family array, time array or None, note). ----
def cap_per_family(df, fam_col, cap, rng):
    keep = []
    for f, idx in df.groupby(fam_col).indices.items():
        keep.append(idx if len(idx) <= cap else np.sort(rng.choice(idx, cap, replace=False)))
    return df.iloc[np.sort(np.concatenate(keep))]

UNSW_COLS = ['srcip', 'sport', 'dstip', 'dsport', 'proto', 'state', 'dur', 'sbytes', 'dbytes', 'sttl', 'dttl', 'sloss',
             'dloss', 'service', 'Sload', 'Dload', 'Spkts', 'Dpkts', 'swin', 'dwin', 'stcpb', 'dtcpb', 'smeansz', 'dmeansz',
             'trans_depth', 'res_bdy_len', 'Sjit', 'Djit', 'Stime', 'Ltime', 'Sintpkt', 'Dintpkt', 'tcprtt', 'synack',
             'ackdat', 'is_sm_ips_ports', 'ct_state_ttl', 'ct_flw_http_mthd', 'is_ftp_login', 'ct_ftp_cmd', 'ct_srv_src',
             'ct_srv_dst', 'ct_dst_ltm', 'ct_src_ltm', 'ct_src_dport_ltm', 'ct_dst_sport_ltm', 'ct_dst_src_ltm',
             'attack_cat', 'Label']

def load_unsw_full():
    files = find('unsw_nb15_full')
    if len({f.name for f in files}) < 4:
        return None
    files = sorted({f.name: f for f in files}.values(), key=lambda f: f.name)
    df = pd.concat([pd.read_csv(f, header=None, names=UNSW_COLS, low_memory=False) for f in files], ignore_index=True)
    cat = df['attack_cat'].fillna('').astype(str).str.strip().str.lower().replace({'backdoors': 'backdoor'})
    fam = np.where(pd.to_numeric(df['Label'], errors='coerce').fillna(0).to_numpy() == 0, 'benign', cat)
    fam = np.where(fam == '', 'unlabelled', fam)
    t = pd.to_numeric(df['Stime'], errors='coerce').to_numpy()
    order = np.argsort(t, kind='stable')                      # time order
    df = df.iloc[order].reset_index(drop=True)
    return df.drop(columns=['attack_cat', 'Label']), fam[order], t[order], 'full CSV files UNSW-NB15_1-4, sorted by Stime'

def load_ton_full(cap_per_file=40_000):
    files = find('ton_iot_full')
    if not files:
        return None
    rng = np.random.default_rng(SEED); parts = []
    for f in files:
        x = pd.read_csv(f, low_memory=False, usecols=lambda c: key(c) not in {'srcip', 'dstip', 'dnsquery', 'sslsubject',
                        'sslissuer', 'httpuri', 'httpuseragent', 'httpreferrer'})
        x['_fam'] = x['type'].astype(str).str.strip().str.lower().replace({'normal': 'benign'})
        parts.append(cap_per_family(x, '_fam', cap_per_file, rng))
        print(f'  {f.name}: {len(x):,} rows -> {len(parts[-1]):,}')
        del x
    df = pd.concat(parts, ignore_index=True)
    t = pd.to_numeric(df['ts'], errors='coerce').to_numpy()
    order = np.argsort(t, kind='stable'); df = df.iloc[order].reset_index(drop=True)
    fam = df.pop('_fam').to_numpy()
    return df.drop(columns=['label', 'type']), fam, t[order], \
        f'full processed network files ({len(files)}), <= {cap_per_file:,} rows per family per file, sorted by ts'

CIC_FLOOD = ('ddos', 'dos', 'mirai')
def load_cic_iot(cap_per_class=150_000):
    files = find('cic_iot_2023')
    if not files:
        return None
    by_class = {}
    for f in files:
        by_class.setdefault(f.parent.name, []).append(f)
    rng = np.random.default_rng(SEED); parts = []
    for cls, fs in sorted(by_class.items()):
        fam = 'benign' if 'benign' in cls.lower() else cls.strip().lower()
        fs = [fs[i] for i in rng.permutation(len(fs))]
        got, n = [], 0
        for f in fs:
            x = pd.read_csv(f, low_memory=False)
            got.append(x); n += len(x)
            if fam != 'benign' and n >= cap_per_class:
                break
        x = pd.concat(got, ignore_index=True)
        if fam != 'benign' and len(x) > cap_per_class:
            x = x.iloc[np.sort(rng.choice(len(x), cap_per_class, replace=False))]
        x['_fam'] = fam; x['_file'] = cls
        parts.append(x); print(f'  {cls}: {len(x):,} rows from {len(got)} of {len(fs)} files')
    df = pd.concat(parts, ignore_index=True)
    lab = [c for c in df.columns if key(c) == 'label']
    fam = df.pop('_fam').to_numpy(); df = df.drop(columns=['_file'] + lab)
    return df, fam, None, f'per-class CSV folders ({len(by_class)}); label = folder name; <= {cap_per_class:,} rows per attack class'

def load_edge(chunk=400_000):
    files = find('edge_iiotset')
    if not files:
        return None
    parts = []
    for x in pd.read_csv(files[0], low_memory=False, chunksize=chunk, dtype=str):
        parts.append(x)
    df = pd.concat(parts, ignore_index=True)
    fam = df['Attack_type'].astype(str).str.strip().str.lower().replace({'normal': 'benign'}).to_numpy()
    t = df['frame.time'].to_numpy() if 'frame.time' in df else None
    return df.drop(columns=['Attack_type', 'Attack_label']), fam, t, 'DNN-EdgeIIoT-dataset.csv (packet-level rows)'

def load_clean(name, drop_index=True):
    """Notebook-36 clean file: features + family (+ time)."""
    f = CLEAN / f'{name}.parquet'
    if not f.exists():
        return None
    df = pd.read_parquet(f)
    fam = df.pop('family').astype(str).to_numpy()
    t = df.pop('time').to_numpy() if 'time' in df else None
    return df, fam, t, f'notebook-36 clean file re-checked ({f.name})'
print('loaders ready')
''')

code(r'''
# name, lab, loader, licence / terms
PLAN = [
    ('unsw_nb15_full', 'UNSW Canberra', load_unsw_full, 'free for academic research; cite Moustafa and Slay'),
    ('cicids2017', 'CIC (UNB)', lambda: load_clean('cicids2017'), 'free for research; cite Sharafaldin et al. and Engelen et al.'),
    ('cse_cic_ids2018', 'CIC (UNB)', lambda: load_clean('cse_cic_ids2018'), 'public (AWS open data); cite CIC and Liu et al.'),
    ('ton_iot_full', 'UNSW Canberra', load_ton_full, 'free for academic research (UNSW); commercial use needs permission'),
    ('hikari_2021', 'Ferriyan et al. (Tokyo / Indonesia)', lambda: load_clean('hikari_2021'), 'CC BY 4.0 (Zenodo 5199540)'),
    ('cidds_001', 'Hochschule Coburg', lambda: load_clean('cidds_001'), 'terms of use: cite Ring et al.; no licence named (CHECK)'),
    ('ctu_13', 'CTU Prague', lambda: load_clean('ctu_13'), 'no licence named on page; widely used for research (CHECK)'),
    ('cic_iot_2023', 'CIC (UNB)', load_cic_iot, 'no licence stated on the UNB page; academic use with citation of Neto et al. 2023 (CHECK)'),
    ('edge_iiotset', 'Ferrag et al. (TII / Guelma)', load_edge, 'CC BY 4.0 on IEEE DataPort; free for academic research; cite Ferrag et al. 2022'),
]
REWRITE = {'hikari_2021', 'ton_iot_full', 'unsw_nb15_full', 'cic_iot_2023', 'edge_iiotset'}   # new clean files

def run(name, lab, loader, licence):
    row = dict(dataset=name, lab=lab, licence=licence)
    t0 = time.time()
    got = loader()
    if got is None:
        row.update(status='missing', note='no files found; paths tried: ' + '; '.join(str(p) for p in SOURCES.get(name, [CLEAN]))); return row, None
    df, fam, t, note = got
    row.update(note=note, rows=len(df))
    X, num, cat, dropped, onehot = feature_matrix(df)
    del df
    row.update(dropped_columns=', '.join(map(str, dropped)), encoded_columns=', '.join(map(str, cat)))
    row.update(eligibility(X, fam))
    row['status'] = 'eligible' if row.pop('eligible') else 'not eligible'
    row.update(checks(name, X, fam, onehot))
    clean = None
    if row['status'] == 'eligible' and (name in REWRITE or dropped):
        clean = X.copy(); clean['family'] = fam
        if t is not None:
            clean['time'] = t
        clean = thin(clean)
    row['seconds'] = round(time.time() - t0)
    return row, clean

registry = []
for name, lab, loader, licence in PLAN:
    print(f'\n=== {name} ({lab})')
    try:
        row, clean = run(name, lab, loader, licence)
    except Exception as e:
        row, clean = dict(dataset=name, lab=lab, licence=licence, status='error', note=f'{type(e).__name__}: {e}'[:300]), None
    if clean is not None:
        out = CLEAN / f'{name}.parquet'
        if out.exists() and not (CLEAN / f'{name}_nb36.parquet').exists():
            out.rename(CLEAN / f'{name}_nb36.parquet')                    # keep notebook 36's file
        clean.to_parquet(out, index=False)
        row.update(clean_file=str(out.relative_to(THESIS_ROOT)), clean_rows=len(clean),
                   sha16=hashlib.sha256(out.read_bytes()).hexdigest()[:16])
    print({k: row.get(k) for k in ('status', 'rows', 'n_benign', 'n_families_1000', 'n_features', 'max_single_feature_auc',
                                   'top_feature', 'n_id_like', 'n_order_like', 'text_only_auc', 'disjoint_streams', 'reason', 'note')})
    registry.append(row)
    pd.DataFrame(registry).to_csv(OUT / '36B_dataset_registry.csv', index=False)
    pd.DataFrame(flag_rows, columns=['dataset', 'column', 'check', 'value']).to_csv(OUT / '36B_column_flags.csv', index=False)
''')

code(r'''
# CIC-IoT-2023, flood families only (labels by capture name are reliable for floods; see header)
if (CLEAN / 'cic_iot_2023.parquet').exists():
    c = pd.read_parquet(CLEAN / 'cic_iot_2023.parquet')
    keep = c['family'].eq('benign') | c['family'].str.startswith(CIC_FLOOD)
    c = c[keep]; fam = c.pop('family').to_numpy(); c = c.drop(columns=['time'], errors='ignore')
    row = dict(dataset='cic_iot_2023_flood_only', lab='CIC (UNB)', licence=PLAN[7][3], rows=len(c),
               note='cic_iot_2023 restricted to benign + DDoS/DoS/Mirai classes (same clean file)')
    row.update(eligibility(c, fam)); row['status'] = 'eligible' if row.pop('eligible') else 'not eligible'
    row.update(checks('cic_iot_2023_flood_only', c, fam))
    registry.append(row)
pd.DataFrame(registry).to_csv(OUT / '36B_dataset_registry.csv', index=False)
pd.DataFrame(auc_rows).to_csv(OUT / '36B_single_feature_auc.csv', index=False)
FL = pd.DataFrame(flag_rows, columns=['dataset', 'column', 'check', 'value'])
FL.to_csv(OUT / '36B_column_flags.csv', index=False)
print('saved to', OUT)
''')

code(r'''
R = pd.DataFrame(registry)
# id-like flags are information only (durations and byte counts are often whole numbers with many values);
# single-feature AUC, order-like and text-only flags stay open until a person decides
FO = FL[~FL['check'].str.startswith('id-like')]
open_flags = FO.groupby('dataset').size() if len(FO) else pd.Series(dtype=int)
R['open_flags'] = R['dataset'].map(open_flags).fillna(0).astype(int)
R['design_ready'] = (R['status'] == 'eligible') & R['complete_stream'].fillna(False).astype(bool) & (R['open_flags'] == 0)
cols = ['dataset', 'lab', 'status', 'n_benign', 'n_families_1000', 'families_ge_2000', 'n_features', 'disjoint_streams',
        'max_single_feature_auc', 'top_feature', 'text_only_auc', 'n_id_like', 'n_order_like', 'open_flags', 'design_ready']
print(R[[c for c in cols if c in R]].to_string(index=False))
print('\nColumn flags for a person to judge (nothing was dropped because of these):')
print(FL.to_string(index=False) if len(FL) else '  none')
main = R[~R['dataset'].isin(['cic_iot_2023_flood_only'])]
el = main[main.status == 'eligible']
print(f'\nEligible: {len(el)} datasets from {el.lab.nunique()} labs; design-ready with no open flag: {int(main.design_ready.sum())}')
print('Need >= 8 datasets. Lab sensitivity counts UNSW Canberra and CIC (UNB) once each.')
print('\nFor Sandesh to decide: (1) each flagged column: drop, or keep with a reason; (2) CIC-IoT-2023 all families or',
      'flood families only; (3) licence rows marked CHECK.')
meta = dict(notebook='36B_dataset_fixes', generated=time.strftime('%Y-%m-%d %H:%M:%S'),
            rule=dict(MIN_BENIGN=MIN_BENIGN, MIN_FAMILIES=MIN_FAMILIES, MIN_FAMILY_ROWS=MIN_FAMILY_ROWS,
                      MIN_FEATURES=MIN_FEATURES, BENIGN_PER_STREAM=BENIGN_PER_STREAM, NOVEL_PER_STREAM=NOVEL_PER_STREAM,
                      AUC_FLAG=AUC_FLAG, ORDER_FLAG=ORDER_FLAG, ID_UNIQUE=ID_UNIQUE),
            id_columns=sorted(ID_COLUMNS), n_eligible=int(len(el)), n_labs=int(el.lab.nunique()))
(OUT / '36B_meta.json').write_text(json.dumps(meta, indent=1))
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3'),
          language_info=dict(name='python'), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
open(sys.argv[1], 'w').write(json.dumps(nb, indent=1))
