"""Counts for the eligibility rules of notebook 76: IoT-SFC, UWF-ZeekData (six collections), UGR'16, Appraise H2020 and
OD-IDS2022. Labels and records only, no model.

IoT-SFC: Zenodo 23371775, iot_dataset_v7.zip, connection records only (log_type conn). UWF: datasets.uwf.edu/data, parquet folders, all
conn records. UGR'16: nesg.ugr.es, extracted attack files May to August 2016 and the first 300 MB of the week of 1 August as a SAMPLE of
background (20.4 million of 17 billion flows), so its twin rates are lower bounds. Feature vector = flow fields with destination port,
without addresses, source port and time. "Twin" = the same vector also occurs with a benign label. Cut = first third of the time span.
Appraise and OD-IDS2022: Kaggle, ittibydgoszcz/appraise-h2020-real-labelled-netflow-dataset and nd50095800/od-ids2022.
Files are expected in the folder given (names as downloaded); see the plan for the reading of the results.
Usage: python count_candidates_76.py iot|uwf|ugr|kaggle folder out.csv
"""
import collections, csv, glob, hashlib, io, os, subprocess, sys, zipfile
import numpy as np, pandas as pd
ZEEK = 'port proto service duration orig_bytes resp_bytes orig_pkts resp_pkts orig_ip_bytes resp_ip_bytes conn_state history missed_bytes'.split()

def summary(name, d):
    """d: ts, vec, attack, type. One line per attack type and one for the whole collection."""
    cut = d.ts.min() + (d.ts.max() - d.ts.min()) / 3; ben = set(d.vec[~d.attack]); A = d[d.attack]; tw = A.vec.isin(ben)
    hour = d.ts // 3600; shared = (~d.attack & hour.isin(set(hour[d.attack]))).sum(); day = lambda t: pd.to_datetime(t, unit='s').strftime('%Y-%m-%d %H:%M')
    rows = [dict(collection=name, type='ALL', rows=len(A), benign=int((~d.attack).sum()), first=day(d.ts.min()), last=day(d.ts.max()), twin=tw.mean(),
                 share_after_cut=d.attack[d.ts > cut].mean(), attacks_before_cut=int(d.attack[d.ts <= cut].sum()), benign_in_attack_hours=int(shared))]
    for t, x in A.groupby('type'):
        rows.append(dict(collection=name, type=t, rows=len(x), first=day(x.ts.min()), last=day(x.ts.max()), twin=tw[x.index].mean(), after_cut=(x.ts > cut).mean()))
    keep = {r['type'] for r in rows[1:] if r['twin'] <= .2}; k = A.type.isin(keep); rows[0]['twin_of_types_up_to_20pct'] = tw[k].mean()
    return rows

def iot(folder):
    z = zipfile.ZipFile(glob.glob(folder + '/*.zip')[0] if not os.path.exists(folder + '/csv.zip') else folder + '/csv.zip')
    r = csv.reader(io.TextIOWrapper(z.open('iot_dataset_v7.csv'), errors='replace')); h = next(r); i = {c: j for j, c in enumerate(h)}
    F = [i['resp_p' if c == 'port' else c] for c in ZEEK]; out = []
    for x in r:
        if x[i['log_type']] == 'conn':
            v = hashlib.blake2b('|'.join(x[j] for j in F).encode(), digest_size=8).digest()
            out.append((float(x[i['ts']]), int.from_bytes(v, 'little', signed=True), x[i['attack']] == '1', sys.intern(x[i['type_of_attack']])))
    return summary('IoT-SFC', pd.DataFrame(out, columns='ts vec attack type'.split()))

def uwf(folder):
    P = collections.defaultdict(list); C = ['dest_port_zeek'] + ZEEK[1:]; text = {'proto', 'service', 'conn_state', 'history'}
    for f in sorted(glob.glob(folder + '/*.parquet')):                     # <collection>__<week>.parquet
        d = pd.read_parquet(f, columns=C + ['ts', 'uid', 'label_tactic'])
        for c in C: d[c] = d[c].astype('string' if c in text else 'float64')
        t = d.label_tactic.fillna('none').astype(str)
        e = pd.DataFrame(dict(ts=d.ts, uid=d.uid, vec=pd.util.hash_pandas_object(d[C], index=False).values, type=t, attack=t.str.lower() != 'none'))
        P[os.path.basename(f).split('__')[0]].append(e)
    rows = []
    for c, L in P.items():
        d = pd.concat(L, ignore_index=True); n = len(d); d = d.drop_duplicates(['uid', 'vec', 'type']).reset_index(drop=True)
        r = summary(c, d); r[0]['repeated_records_removed'] = n - len(d); rows += r
    return rows

def ugr(folder):
    key = lambda x: hash((x[1], *x[5:12])); lines = lambda c: subprocess.Popen(c, shell=True, stdout=subprocess.PIPE, text=True).stdout; bg = set()
    for l in lines("curl -sS -r 0-300000000 https://nesg.ugr.es/nesg-ugr16/download/attack/august/week1/august_week1_csv.tar.gz | tar -xzOf - 2>/dev/null"):
        x = l.rstrip('\n').split(',')
        if len(x) == 13 and x[12] == 'background': bg.add(key(x))
    n, m, late, first, last = collections.Counter(), collections.Counter(), collections.Counter(), {}, {}
    for f in sorted(glob.glob(folder + '/*/*_csv.tar.gz')):
        t = os.path.basename(f).split('_')[0]
        for l in lines(f"tar -xzOf '{f}' 2>/dev/null"):
            x = l.rstrip('\n').split(',')
            if len(x) == 13:
                n[t] += 1; m[t] += key(x) in bg; late[t] += x[0] >= '2016-05-12'
                first[t] = min(first.get(t, x[0]), x[0]); last[t] = max(last.get(t, x[0]), x[0])
    total = 10.14e9   # flows after 12 May: published totals (13.0 and 3.9 billion) spread over the weeks by file size, about 3% uncertain
    keep = [t for t in n if t != 'botnet' and m[t] / n[t] <= .2]           # the botnet part was inserted by the authors
    rows = [dict(collection="UGR'16", type='ALL', rows=sum(n[t] for t in keep), share_after_cut=sum(late[t] for t in keep) / total,
                 twin_of_types_up_to_20pct=sum(m[t] for t in keep) / sum(n[t] for t in keep))]
    return rows + [dict(collection="UGR'16", type=t, rows=n[t], first=first[t][:16], last=last[t][:16], twin=m[t] / n[t], after_cut=late[t] / n[t]) for t in sorted(n)]

def kaggle(folder):
    d = pd.read_csv(folder + '/APPRAISE_NETFLOW.csv', low_memory=False); n = len(d); d = d.drop_duplicates().reset_index(drop=True)
    F = ['IN_PKTS', 'IN_BYTES', 'OUT_PKTS', 'OUT_BYTES', 'L4_DST_PORT', 'TCP_FLAGS', 'PROTOCOL', 'L7_PROTO', 'dur']; d['dur'] = d.LAST_SWITCHED - d.FIRST_SWITCHED
    e = pd.DataFrame(dict(ts=d.FIRST_SWITCHED, vec=pd.util.hash_pandas_object(d[F], index=False), attack=d.ANOMALY == 1, type=d.ANOMALY_CATEGORY))
    r = summary('Appraise H2020', e); r[0]['repeated_records_removed'] = n - len(d); A, B = d[d.ANOMALY == 1], d[d.ANOMALY == 0]
    r[0]['attacks_from_sources_with_benign'] = A.IPV4_SRC_ADDR.isin(set(B.IPV4_SRC_ADDR)).mean()
    r[0]['attacks_on_targets_with_benign'] = A.IPV4_DST_ADDR.isin(set(B.IPV4_SRC_ADDR) | set(B.IPV4_DST_ADDR)).mean()
    o = pd.read_csv(folder + '/OD-IDS2022-Dataset.csv', usecols=['Label']).Label                                # no time column in the file
    return r + [dict(collection='OD-IDS2022', type='ALL', rows=int((o != 'BENIGN').sum()), benign=int((o == 'BENIGN').sum()))]

if __name__ == '__main__':
    D = pd.DataFrame(dict(iot=iot, uwf=uwf, ugr=ugr, kaggle=kaggle)[sys.argv[1]](sys.argv[2])); D.round(4).to_csv(sys.argv[3], index=False)
    print(D.round(3).to_string())
