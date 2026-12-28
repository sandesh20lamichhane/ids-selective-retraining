"""Count the "Attempted" flows of the corrected CICIDS2017 and CSE-CIC-IDS2018 releases inside the streams.

Counts only. Nothing is trained, no saved result is read for a test or changed, and no row number is written.

The cleaned files do not keep the mark, but they keep `time` = 10,000,000 * day + row in the converted day file. The
converted day files hold the mark (`attempted`), so every stream row can be followed back to it. Before counting, the
hashes of the cleaned and stream files are compared with those of notebooks 42 and 45, and the family of every row is
compared with the original category. The rows bought by each policy of notebook 45 are drawn again with its seeds.

Usage: python audit/71_attempted_count.py <shared folder> <results folder of paper 2> <output folder>
"""
import ast, hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.paper2 import main45 as M

DAYS = dict(cicids2017=['monday', 'tuesday', 'wednesday', 'thursday', 'friday'],
            cse_cic_ids2018=['wed_14_02', 'thu_15_02', 'fri_16_02', 'tue_20_02', 'wed_21_02', 'thu_22_02', 'fri_23_02',
                             'wed_28_02', 'thu_01_03', 'fri_02_03'])
DAY_STEP, SEED_BASE, WINDOW, LAST = 10_000_000, 4500, 2_000, 28


def follow_back(shared, ds, C):
    """Mark of every cleaned row, and a table per day and category of the converted files."""
    fmap = None
    if ds == 'cse_cic_ids2018':
        m = pd.read_csv(shared / 'reports' / 'tables' / '24_family_map.csv')
        fmap = dict(zip(m.attack_category, m.family))
    time, fam = C.time.to_numpy(np.int64), C.family.astype(str).to_numpy()
    assert len(np.unique(time)) == len(time) and time.min() >= 0 and time.max() < len(DAYS[ds]) * DAY_STEP
    mark, days = np.zeros(len(C), bool), []
    for i, day in enumerate(DAYS[ds]):
        d = pd.read_parquet(shared / 'data' / 'processed' / ds / f'{day}.parquet',
                            columns=['label', 'attack_category', 'attempted'])
        d['attack_category'] = d.attack_category.astype('category')
        here = np.flatnonzero(time // DAY_STEP == i)
        o = d.iloc[time[here] % DAY_STEP]                        # fails if a row does not exist
        name = {c: (fmap.get(str(c), 'unmapped') if fmap else str(c)).strip().lower() for c in d.attack_category.cat.categories}
        family = np.where(o.label.to_numpy() == 0, 'benign', o.attack_category.map(name).astype(str))
        assert (family == fam[here]).all(), f'{ds} {day}: the family of a cleaned row differs from its original row'
        mark[here] = o.attempted.to_numpy(bool)
        x = d[d.label != 0]
        t = x.groupby('attack_category', observed=True).attempted.agg(converted_rows='size', attempted='sum').reset_index()
        days.append(t.assign(day=day, family=[name[c] for c in t.attack_category]).astype({'attack_category': str}))
    return mark, pd.concat(days, ignore_index=True)


def purchased_positions(windows, seed, everything=False):
    """(window, positions in the window) of each purchase: the same draws as src/paper2/runner.py."""
    rng = np.random.default_rng(seed)
    return [(t, rng.choice(WINDOW, size=WINDOW if everything else 500, replace=False)) for t in sorted(windows)]


def count_dataset(ds, S, fam, mark, policies, i_dataset):
    """fam, mark: one value per row of the cleaned file. Returns the tables per segment, purchase and control."""
    assert (fam[S.row.to_numpy()] == S.family.to_numpy()).all(), 'family of a stream row differs'
    S = S.assign(attempted=mark[S.row.to_numpy()])
    assert not S.loc[~S.attack, 'attempted'].any(), 'a benign row carries the mark'
    seg, buy, con = [], [], []
    plan, _, seen_of = M.control_plan(S, fam)
    for s in range(M.N_STREAMS):
        x = S[S.stream == s]
        part = np.where(x.segment == 'warmup', 'warm-up', np.where(x.window < 10, 'windows 0-9',
                        np.where(x.window < 20, 'windows 10-19', 'windows 20-29')))
        for (p, f), g in x[x.attack].groupby([part[x.attack.to_numpy()], 'family']):
            seg.append(dict(dataset=ds, stream=s, part=p, family=f, attack_rows=len(g), attempted=int(g.attempted.sum())))
        W = {t: x[x.window == t] for t in range(30)}
        assert all(len(w) == WINDOW for w in W.values())
        for _, r in policies[policies.stream == s].iterrows():
            full = r.policy.endswith('full_cumulative')
            windows = list(range(LAST + 1)) if full else ast.literal_eval(r.retrain_windows)
            rows = [W[t].iloc[idx] for t, idx in purchased_positions(windows, SEED_BASE + 10 * i_dataset + s, full)]
            b = pd.concat(rows) if rows else x.iloc[:0]
            assert full or len(b) == r.labels, f'{ds} {s} {r.policy}: labels differ from the saved run'
            buy.append(dict(dataset=ds, stream=s, policy=r.policy, purchases=len(rows), labels=len(b),
                            attack_labels=int(b.attack.sum()), attempted=int(b.attempted.sum())))
        if plan.get(s) is not None:
            rows = np.concatenate([np.asarray(v) for v in (plan[s].values() if isinstance(plan[s], dict) else plan[s])])
            con.append(dict(dataset=ds, stream=s, replacement_rows=len(rows), attempted=int(mark[rows].sum())))
    return pd.DataFrame(seg), pd.DataFrame(buy), pd.DataFrame(con)


def main(shared, results, out):
    out.mkdir(parents=True, exist_ok=True)
    sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    m42 = json.loads((REPO / 'results' / '42' / '42_meta.json').read_text())
    m45 = json.loads((REPO / 'results' / '45' / '45_meta.json').read_text())
    pol = pd.read_csv(REPO / 'results' / '45' / '45_per_stream_policy.csv')
    T = dict(family=[], day=[], segment=[], purchased=[], control=[])
    for i, (ds, file, lab, extra) in enumerate(M.PRIMARY):
        if ds not in DAYS:
            continue
        clean, stream = shared / 'data' / 'clean' / f'{file}.parquet', results / '42' / 'streams' / f'{ds}.parquet'
        assert sha(clean) == m45['clean_sha256'][ds], f'{ds}: the cleaned file is not the one of notebook 45'
        assert sha(stream).startswith(m42['files'][f'{ds}.parquet']), f'{ds}: the stream file is not the one of notebook 42'
        C = pd.read_parquet(clean, columns=['family', 'time'])
        fam = C.family.astype(str).to_numpy()
        mark, days = follow_back(shared, ds, C)
        print(f'{ds}: file hashes as in notebooks 42 and 45; all {len(C):,} cleaned rows followed back, families equal', flush=True)
        a = days.groupby('family')[['converted_rows', 'attempted']].sum().rename(columns={'attempted': 'converted_attempted'})
        b = pd.DataFrame(dict(family=fam, m=mark))[fam != 'benign'].groupby('family').m.agg(cleaned_rows='size', cleaned_attempted='sum')
        T['family'].append(a.join(b, how='outer').fillna(0).astype(int).reset_index().assign(dataset=ds))
        T['day'].append(days[['day', 'attack_category', 'family', 'converted_rows', 'attempted']].assign(dataset=ds))
        for k, t in zip(('segment', 'purchased', 'control'),
                        count_dataset(ds, pd.read_parquet(stream), fam, mark, pol[pol.dataset == ds], i)):
            T[k].append(t)
    pd.set_option('display.width', 200); pd.set_option('display.max_rows', 500)
    for k, t in T.items():
        t = pd.concat(t, ignore_index=True)
        t = t[['dataset'] + [c for c in t if c != 'dataset']]
        t.to_csv(out / f'71_attempted_{k}.csv', index=False)
        print(f'\n--- {k} ---\n{t.to_string(index=False)}')
    print(f'\nDONE. Counts only, no row numbers. Files in {out}')


if __name__ == '__main__':
    main(*(Path(a) for a in sys.argv[1:4]))
