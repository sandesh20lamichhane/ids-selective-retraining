"""Builds notebooks/36D_edge_iiotset_check.ipynb (Paper 2, notebook 36D)."""
# (Renamed 2026-12-27: this was notebook 36D. Its saved outputs stay in results/36D/, and its code is unchanged.)
import json, sys
cells = []
md = lambda s: cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
code = lambda s: cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r'''
# Notebook 36D: is Edge-IIoTset parsed correctly? (Paper 2)

Sandesh's audit of the 36C clean files (2026-12-27) found that Edge-IIoTset's 1,517,356 saved rows have only 3,493
distinct feature vectors; all 82,170 DDoS-UDP rows share one vector, which also appears in 78,699 DDoS-ICMP and
4,056 benign rows; and every DDoS-UDP row has an IP-address-like string in the time column. This notebook decides
whether that comes from (a) the source file (misaligned columns), (b) our own cleaning (the identifier list removed
the columns that made packets differ), or (c) the data itself (packet-level rows of floods are identical apart
from identifiers). It reads the raw `DNN-EdgeIIoT-dataset.csv` only; it trains nothing and changes no file.

Checks
1. **Fields per line** in the raw text, by attack type: a misaligned row has a different number of commas, or the
   right number with values in the wrong columns.
2. **What each column holds, by attack type**: share of values that look like an IPv4 address, a date/time, a
   number, or are empty/"0". A time column holding IP addresses in one class only means shifted columns.
3. **Distinct vectors before and after our cleaning**: on all raw columns, on raw columns minus our identifier
   list, and on the encoded 36B feature matrix. If the collapse appears only after cleaning, it is ours.
4. **Which removed columns separate the identical rows** (e.g. ports, sequence numbers, timestamps).
5. A sample of raw lines per attack type is saved for a person to read.

Output: `paper2_selective_retraining/results/36D/` (`36D_fields_per_line.csv`, `36D_column_profile.csv`,
`36D_distinct_vectors.csv`, `36D_separating_columns.csv`, `36D_raw_samples.csv`).
''')

code(r'''
import re, csv, json, collections
from pathlib import Path
import numpy as np, pandas as pd
try:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
except Exception:
    pass
MYDRIVE = Path('/content/drive/MyDrive')
P2 = MYDRIVE / 'PhD_IDS_research' / 'paper2_selective_retraining'
SRC = MYDRIVE / 'PhD-AI-Cyber' / 'data' / 'raw' / 'edge_iiotset' / 'DNN-EdgeIIoT-dataset.csv'
OUT = P2 / 'results' / '36D'; OUT.mkdir(parents=True, exist_ok=True)
assert SRC.exists(), SRC
print(SRC, f'{SRC.stat().st_size / 1e9:.2f} GB')
''')

code(r'''
# 1. Fields per line (csv module, so quoted commas are handled), by the last field (Attack_type)
with open(SRC, newline='', encoding='utf-8', errors='replace') as f:
    rd = csv.reader(f)
    header = next(rd)
    n_head = len(header)
    counts = collections.Counter(); samples = collections.defaultdict(list)
    for row in rd:
        lab = row[-1].strip() if row else ''
        counts[(lab, len(row))] += 1
        if len(samples[lab]) < 5:
            samples[lab].append(row)
print('header fields:', n_head)
F = pd.DataFrame([dict(attack_type=k[0], n_fields=k[1], rows=v) for k, v in counts.items()]).sort_values(['attack_type', 'n_fields'])
F.to_csv(OUT / '36D_fields_per_line.csv', index=False)
print(F.to_string(index=False))
S = pd.DataFrame([dict(attack_type=k, line=i, **{h: (r[j] if j < len(r) else '<missing>') for j, h in enumerate(header)})
                  for k, rows in samples.items() for i, r in enumerate(rows)])
S.to_csv(OUT / '36D_raw_samples.csv', index=False)
''')

code(r'''
# 2. What each column holds, by attack type
df = pd.read_csv(SRC, dtype=str, low_memory=False, keep_default_na=False)
lab = df['Attack_type'].str.strip()
IP = re.compile(r'^\d{1,3}(\.\d{1,3}){3}$')
def profile(s):
    s = s.str.strip()
    num = pd.to_numeric(s, errors='coerce').notna()
    return dict(ip_like=s.str.match(IP).mean(), date_like=s.str.contains(r'\d{4}|:\d\d:', regex=True).mean() * (~num).mean(),
                numeric=num.mean(), empty_or_zero=s.isin(['', '0', '0.0']).mean(), n_distinct=s.nunique())
rows = []
for t, g in df.groupby(lab):
    for c in df.columns:
        if c == 'Attack_type':
            continue
        p = profile(g[c]); p.update(attack_type=t, column=c); rows.append(p)
P = pd.DataFrame(rows)[['attack_type', 'column', 'ip_like', 'date_like', 'numeric', 'empty_or_zero', 'n_distinct']]
P.to_csv(OUT / '36D_column_profile.csv', index=False)
print('Columns holding IP-like values, by attack type (share > 0.5):')
print(P[P.ip_like > 0.5].pivot(index='column', columns='attack_type', values='ip_like').round(2).fillna('').to_string())
print('\nframe.time by attack type:')
print(P[P.column == 'frame.time'][['attack_type', 'ip_like', 'date_like', 'numeric', 'empty_or_zero', 'n_distinct']].round(3).to_string(index=False))
''')

code(r'''
# 3. Distinct vectors: raw, raw minus our identifier list, encoded 36B matrix (same rules as 36B)
ID_COLUMNS_36B = ['frame.time', 'ip.src_host', 'ip.dst_host', 'arp.dst.proto_ipv4', 'arp.src.proto_ipv4', 'icmp.checksum',
                  'icmp.seq_le', 'icmp.transmit_timestamp', 'http.file_data', 'http.request.uri.query', 'http.referer',
                  'http.request.full_uri', 'http.tls_port', 'tcp.ack', 'tcp.ack_raw', 'tcp.checksum', 'tcp.dstport',
                  'tcp.options', 'tcp.payload', 'tcp.seq', 'tcp.srcport', 'udp.port', 'udp.stream', 'dns.qry.name',
                  'mqtt.msg', 'mqtt.topic', 'mbtcp.trans_id']
feat_all = [c for c in df.columns if c not in ('Attack_type', 'Attack_label')]
ID_COLUMNS_36B = [c for c in ID_COLUMNS_36B if c in df.columns]
feat_kept = [c for c in feat_all if c not in ID_COLUMNS_36B]
def canon(s):
    u = pd.Series(s.unique()); n = pd.to_numeric(u, errors='coerce')
    fix = {a: format(float(b), 'g') for a, b in zip(u, n) if pd.notna(b)}
    return s.str.strip().map(lambda v: fix.get(v, v))
kept_canon = df[feat_kept].apply(canon)
def n_distinct(frame, mask=None):
    f = frame if mask is None else frame[mask]
    return int(pd.util.hash_pandas_object(f, index=False).nunique())
rows = []
for t in ['ALL'] + sorted(lab.unique()):
    m = None if t == 'ALL' else (lab == t).to_numpy()
    rows.append(dict(attack_type=t, rows=int(len(df) if m is None else m.sum()),
                     distinct_raw_all_columns=n_distinct(df[feat_all], m),
                     distinct_raw_minus_identifiers=n_distinct(df[feat_kept], m),
                     distinct_after_canonical_text=n_distinct(kept_canon, m)))
D = pd.DataFrame(rows); D.to_csv(OUT / '36D_distinct_vectors.csv', index=False)
print(D.to_string(index=False))
''')

code(r'''
# 4. Which removed columns separate rows that are identical after cleaning?
h = pd.util.hash_pandas_object(kept_canon, index=False)
big = h.value_counts().index[:5]                                   # the five largest identical groups
rows = []
for k, hv in enumerate(big):
    m = (h == hv).to_numpy()
    for c in ID_COLUMNS_36B:
        rows.append(dict(group=k, group_rows=int(m.sum()), labels=json.dumps(lab[m].value_counts().head(4).to_dict()),
                         column=c, distinct_values=int(df.loc[m, c].nunique()),
                         example=' | '.join(df.loc[m, c].astype(str).unique()[:3])))
SEP = pd.DataFrame(rows); SEP.to_csv(OUT / '36D_separating_columns.csv', index=False)
for k in range(len(big)):
    g = SEP[SEP.group == k]
    print(f'\nGroup {k}: {g.group_rows.iloc[0]:,} rows, labels {g.labels.iloc[0]}')
    print(g.sort_values('distinct_values', ascending=False).head(8)[['column', 'distinct_values', 'example']].to_string(index=False))
print('\nsaved to', OUT)
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3'),
          language_info=dict(name='python'), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
open(sys.argv[1], 'w').write(json.dumps(nb, indent=1))
