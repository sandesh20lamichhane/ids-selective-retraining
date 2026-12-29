"""Label and record counts of Unraveled (Myneni et al., 2023) for the eligibility rules of notebook 76. No model, no feature values shown.

Source: public bucket dapt2021 (processed/network-flows, 173 files, 3.7 GB), read as a stream and not stored.
Feature vector = the 60 numeric flow columns before application_name, without identifiers, addresses, source port and time stamps.
First count only: the cleaning code of notebook 42 repeats it before a dataset is named in Addendum 2.
Usage: python count_unraveled_76.py out.csv
"""
import concurrent.futures as cf, csv, hashlib, io, re, sys, urllib.parse, urllib.request
import pandas as pd
URL = 'https://dapt2021.s3.amazonaws.com/'
OUT = {'id', 'expiration_id', 'src_ip', 'src_mac', 'src_oui', 'src_port', 'dst_ip', 'dst_mac', 'dst_oui', 'vlan_id', 'tunnel_id'}

def one(key):
    with urllib.request.urlopen(URL + urllib.parse.quote(key)) as f:
        r = csv.reader(io.TextIOWrapper(f, errors='replace')); h = next(r)
        F = [j for j, c in enumerate(h[:h.index('application_name')]) if c not in OUT and 'seen' not in c]
        t, src = h.index('bidirectional_first_seen_ms'), h.index('src_ip')
        rows = [(int(float(x[t])), int.from_bytes(hashlib.blake2b(','.join(x[j] for j in F).encode(), digest_size=8).digest(), 'little', signed=True),
                 x[src], x[-4], x[-3], len(x) != len(h)) for x in r]
    d = pd.DataFrame(rows, columns='t vec src activity stage shifted'.split())
    return d.astype(dict(src='string', activity='string', stage='string'))

if __name__ == '__main__':
    s = urllib.request.urlopen(URL + '?list-type=2&max-keys=1000').read().decode()
    keys = [k for k in re.findall(r'<Key>(.*?)</Key>', s) if k.startswith('processed/network-flows/') and k.endswith('.csv')]
    with cf.ProcessPoolExecutor(8) as e:
        D = pd.concat(e.map(one, keys), ignore_index=True)
    print(len(keys), 'files', len(D), 'records', int(D.shifted.sum()), 'with shifted columns (left out below)')
    D = D[~D.shifted]; D['attack'] = D.stage != 'Benign'; benign = set(D.vec[~D.attack])
    cut = D.t.min() + (D.t.max() - D.t.min()) / 3; g = D.t.sort_values().diff()
    print('time', *pd.to_datetime([D.t.min(), D.t.max()], unit='ms'), '; gaps over 8 h:', int((g > 8 * 3.6e6).sum()))
    print('first third:', int(D.attack[D.t <= cut].sum()), 'attacks; share afterwards', round(D.attack[D.t > cut].mean(), 4))
    b = D.groupby('src').attack.agg(lambda a: (~a).sum()); print('attacks from sources with 100+ benign flows', round((D[D.attack].src.map(b) >= 100).mean(), 4))
    A = D[D.attack].assign(twin=lambda x: x.vec.isin(benign), later=lambda x: x.t > cut)
    T = A.groupby('activity').agg(rows=('t', 'size'), vectors=('vec', 'nunique'), benign_twin=('twin', 'mean'), first=('t', 'min'), last=('t', 'max'), after_first_third=('later', 'mean'))
    T['first'], T['last'] = (pd.to_datetime(T[c], unit='ms').dt.floor('min') for c in ('first', 'last'))
    keep = A[A.activity.map(T.benign_twin) <= .2]; print('attack rows with a benign twin, families up to 20%:', round(keep.twin.mean(), 4))
    T.round(4).sort_values('rows', ascending=False).to_csv(sys.argv[1]); print(T.round(3).to_string())
