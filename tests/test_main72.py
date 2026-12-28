"""Tests for src/paper2/main72.py (notebook 72), on synthetic data only. Run: python tests/test_main72.py
Every check must pass on an unchanged run and must fail on an altered one."""
import copy, sys
from fractions import Fraction
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np, pandas as pd
from fake_streams import make
from src.paper2 import main45 as M, main71 as F, main72 as G, runner
from src.paper2.runner import assemble
from src.paper2.triggers import fill, warmup_medians

ROOT = Path(__file__).resolve().parents[1]
RF = dict(n_estimators=6, max_depth=6, random_state=42, n_jobs=-1); SEED = 4500; W = {}
SAVED = pd.read_csv(ROOT / 'results' / '45' / '45_per_stream_policy.csv')


def world():
    """Stream 0: marked rows everywhere. Stream 1: none. Stream 2: in windows 20-29 only."""
    if not W:
        X, fam, S = make(3, p=6, strength=1.0); H = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy(); rng = np.random.default_rng(1); mark = np.zeros(len(X), bool)
        a = S[S.attack]; x = a[a.stream == 0].row.to_numpy(); mark[rng.choice(x, 1_200, replace=False)] = True
        y = a[(a.stream == 2) & (a.window >= 20)].row.to_numpy(); mark[rng.choice(y, 850, replace=False)] = True
        W.update(X=X, S=S, H=H, mark=mark, N=G.relabel(S, mark))
        for s in (0, 1, 2):
            W[f'o{s}'] = G.run_labels(S, X, H, s, seed=SEED + s, rf_kw=RF); W[f'n{s}'] = G.run_labels(W['N'], X, H, s, seed=SEED + s, rf_kw=RF)
            W[f'm{s}'] = G.marks_of(S, mark, s); W[f'r{s}'] = G.rescore(W[f'o{s}'], W[f'm{s}'][1], W[f'n{s}']['y'])
    return W


def stops(f, *a, **k):
    try:
        f(*a, **k)
    except G.Stop:
        return True
    return False


def test_relabel_changes_the_label_and_nothing_else():
    w = world(); S, N, m = w['S'], w['N'], w['mark'][w['S'].row.to_numpy()]
    assert (S.drop(columns=['family', 'attack']) == N.drop(columns=['family', 'attack'])).all().all() and m.sum() == 2_050
    assert (N.family[m] == 'benign').all() and (N.family[~m] == S.family[~m]).all() and (N.attack == (N.family != 'benign')).all() and (S.attack == (S.family != 'benign')).all()
    bad = w['mark'].copy(); bad[S[S.family == 'benign'].row.iloc[0]] = True; assert stops(G.relabel, S, bad)


def test_original_labels_equal_notebook_45_code():
    w = world(); keep = runner.Detector, runner.run_policy
    for s in (0, 1):
        A = assemble(w['S'], w['X'], None, s, row_hash=w['H']); old = M.run_one_stream(A, w['S'], s, None, w['X'], seed=SEED + s, rf_kw=RF); old['unseen_share'] = float(np.mean(np.concatenate(A['unseen'])))
        rows = G.compare_with_45(w[f'o{s}'], old); assert {r['outcome'] for r in rows} == {F.EQUAL} and [r['run'] for r in rows[:5]] == ['T1:frozen', 'T1:triggered', 'T1:periodic', 'T1:periodic_fixed', 'T1'], rows
        bad = copy.deepcopy(old); bad['trig']['T1']['purchases'] = [3]; assert F.OUTSIDE in {r['outcome'] for r in G.compare_with_45(w[f'o{s}'], bad)}
        bad = copy.deepcopy(old); r = bad['policies']['T1:periodic_fixed']
        for k, n in dict(all=60_000, noonset=56_000).items(): r[f'{k}_fa_per_10k_benign'] += 1e4 / (n * .95); r[f'{k}_num'] += 1
        assert [x['run'] for x in G.compare_with_45(w[f'o{s}'], bad) if x['outcome'] == F.OUTSIDE] == ['T1:periodic_fixed']
    assert (runner.Detector, runner.run_policy) == keep


def test_labels_change_in_all_four_places():
    w = world(); wm, ms = w['m0']; assert wm.sum() > 0 and sum(m.sum() for m in ms) > 0
    a, b = (assemble(T, w['X'], None, 0, row_hash=w['H']) for T in (w['S'], w['N']))
    assert (a['warm_y'] - b['warm_y'] == wm).all() and len(b['warm_benign']) == len(a['warm_benign']) + wm.sum()                          # training, reference
    assert all((x - y == m).all() for x, y, m in zip(a['yw'], b['yw'], ms)) and all(np.array_equal(x, y, equal_nan=True) for x, y in zip(a['Xw'], b['Xw']))      # scoring; rows and order
    assert w['o0']['trig']['tau'] != w['n0']['trig']['tau']                                                                                # calibration
    mix = G.purchase_mix(w['S'], w['mark'], 0, (4, 10, 16, 22, 28), SEED); seen = []; keep = runner.Detector
    class D(keep):
        def __init__(self, X, y, *a, **k): super().__init__(X, y, *a, **k); seen.append((len(y), int(np.sum(y))))
    runner.Detector = D
    try: G.run_labels(w['N'], w['X'], w['H'], 0, seed=SEED, rf_kw=RF)
    finally: runner.Detector = keep
    assert mix['labels'] == 2_500 and mix['marked'] > 0 and (13_500, 1_000 - int(wm.sum()) + mix['attack_labels_new']) in seen, (mix, seen)      # purchases


def test_no_marked_row_gives_identical_results():
    w = world(); o, n = w['o1'], w['n1']; assert not w['m1'][0].any() and not any(m.any() for m in w['m1'][1])
    assert o['trig'] == n['trig'] and all(o['runs'][p]['trained_on'] == n['runs'][p]['trained_on'] and [{k: x[k] for k in G.COUNTS} for x in o['runs'][p]['per_window']] == [{k: x[k] for k in G.COUNTS} for x in n['runs'][p]['per_window']] == w['r1'][p] for p in G.POLICIES)


def unmoved(s, new=None, scored=None):
    w = world(); n = new or w[f'n{s}']; mix = {p: G.purchase_mix(w['S'], w['mark'], s, n['runs'][p]['retrain_windows'], SEED + s) for p in G.POLICIES}
    return G.check_unmoved(w[f'o{s}'], scored or w[f'r{s}'], n, *w[f'm{s}'], mix)


def test_checks_of_what_must_stay():
    assert len(unmoved(0)) == 0                                             # marked warm-up rows: everything may move
    r = unmoved(1); assert len(r) == 6 and all(x['ok'] for x in r)
    r = unmoved(2); assert len(r) >= 2 and all(x['ok'] for x in r) and 'threshold' in r[0]['check'] and 'frozen' in r[1]['check'] and not any('without any' in x['check'] for x in r)
    bad = copy.deepcopy(world()['n1']); bad['trig']['tau'] += 1e-12; r = unmoved(1, bad); assert [x['ok'] for x in r] == [False, True, True, True, True, False]
    bad = copy.deepcopy(world()['n2']); v = bad['runs']['frozen']['per_window'][5]
    for k in ('fp', 'fp_min', 'fp_max'): v[k] += 1
    assert not unmoved(2, bad)[1]['ok']


def test_scoring_identity():
    w = world(); o, ms, y = w['o0'], w['m0'][1], w['n0']['y']; M_, A_ = sum(int(m.sum()) for m in ms), {}
    for p in G.POLICIES:
        old, new = ({k: sum(c[k] for c in L) for k in G.COUNTS} for L in (o['runs'][p]['per_window'], w['r0'][p])); A_[p] = sum(int((q & m).sum()) for q, m in zip(o['runs'][p]['pred'], ms))
        assert G.total(new) - G.total(old) == 11 * A_[p] - 10 * M_ and new['fp'] - old['fp'] == A_[p] and old['fn'] - new['fn'] == M_ - A_[p] and sum(new.values()) == 60_000
    assert 0 < A_['frozen'] < M_ and len(set(A_.values())) > 1
    bad = copy.deepcopy(o); bad['runs']['frozen']['per_window'][4]['fp'] += 1; assert stops(G.rescore, bad, ms, y)       # a wrong count
    bad = [m.copy() for m in ms]; bad[7][np.flatnonzero(bad[7])[0]] = False; assert stops(G.rescore, o, bad, y)           # a wrong mark
    assert 840 - 11 * 76 == 4 and 840 - 11 * 77 == -7                                                                        # the example in the plan


def test_old_windows():
    w = world(); r = G.run_old_windows(w['N'], w['X'], w['H'], 0, w['o0'], seed=SEED, rf_kw=RF); assert w['o0']['trig']['purchases'], 'the synthetic stream must buy'
    for p in ('triggered', 'periodic'): assert r['runs'][p]['retrain_windows'] == w['o0']['runs'][p]['retrain_windows'] and r['runs'][p]['trained_on'] == w['o0']['runs'][p]['trained_on']
    r = G.run_old_windows(w['N'], w['X'], w['H'], 2, w['o2'], seed=SEED + 2, rf_kw=RF)                                      # nothing moved here: the same as the main version
    for p in ('triggered', 'periodic'): assert [{k: x[k] for k in G.COUNTS} for x in r['runs'][p]['per_window']] == [{k: x[k] for k in G.COUNTS} for x in w['n2']['runs'][p]['per_window']]
    assert stops(G.run_old_windows, w['N'], w['X'], w['H'], 0, w['o0'], seed=SEED + 9, rf_kw=RF)                             # other rows bought


def test_unequal_labels_in_a_pair_stop():
    w = world(); keep = G.run_stream
    def wrong(*a, **k):
        runs, cal, sec = keep(*a, **k); runs['periodic']['labels'] += 500; return runs, cal, sec
    G.run_stream = wrong
    try: assert stops(G.run_labels, w['S'], w['X'], w['H'], 1, seed=SEED + 1, rf_kw=RF)
    finally: G.run_stream = keep


def test_tables():
    w = world(); rows = []
    for s in (0, 1, 2): rows += G.stream_tables('cicids2017', dict(stream=s, original=w[f'o{s}'], scored=w[f'r{s}'], new=w[f'n{s}'], old_windows=None), w[f'm{s}'][1])
    T = pd.DataFrame(rows); assert len(T) == 3 * 4 * 3 * 30 and (T.rows == 2_000).all() and (T.error_total == 10 * T.fn + T.fp).all() and (T[T.version == G.ORIGINAL].attack_percent == 5).all()
    x = T[T.version != G.ORIGINAL].merge(T[T.version == G.ORIGINAL], on=['stream', 'policy', 'window'], suffixes=('', '_o')); assert (x.attack_rows == x.attack_rows_o - x.marked_rows).all()
    P = G.part_table(T); assert len(P) == 3 * 4 * 3 * 4 and (P[P.part == 'all'].rows == 60_000).all()
    q = P[(P.stream == 2) & (P.version == G.NEW) & (P.part == 'windows 20-29') & (P.policy == 'frozen')].iloc[0]; assert q.attack_rows == 150 and q.attack_percent == 0.75 and q.recall == q.tp / 150
    Z = T.copy(); Z['tn'] += Z.fn; Z['fp'] += Z.tp; Z[['tp', 'fn', 'attack_rows']] = 0; assert G.part_table(Z).recall.isna().all()       # no attack left: undefined, not 0
    D = G.pair_table(P); assert len(D) == 9 and (D.difference_total == D.periodic_total - D.triggered_total).all()
    assert len(G.dataset_table(D)) == 0                                                                                               # three streams are not a dataset
    five = pd.concat([D[D.stream == 0].assign(stream=s) for s in range(5)]); E = G.dataset_table(five); assert len(E) == 3 and (E.streams_trigger_better + E.streams_equal + E.streams_trigger_worse == 5).all()
    assert np.allclose(E.difference, D[D.stream == 0].difference)


def original_pairs():
    x = SAVED[SAVED.dataset.isin(G.DATASETS) & SAVED.policy.isin(['T1:triggered', 'T1:periodic'])].pivot(index=['dataset', 'stream'], columns='policy', values='all_num').reset_index()
    return pd.DataFrame(dict(dataset=x.dataset, stream=x.stream, version=G.ORIGINAL, periodic_total=x['T1:periodic'], triggered_total=x['T1:triggered']))


def test_h1_with_original_labels_is_notebook_45():
    h, d = G.descriptive_h1(SAVED, original_pairs(), G.ORIGINAL); o = pd.read_csv(ROOT / 'results' / '45' / '45_tests.csv').iloc[0]
    for a, b in (('p_one_sided_benefit', 'p'), ('p_two_sided', 'p_two_sided'), ('median', 'median'), ('hodges_lehmann', 'hl'), ('ci_low', 'ci_low'), ('ci_high', 'ci_high')): assert abs(h[a] - o[b]) < 1e-12, (a, h[a], o[b])
    assert abs(h['median_relative_reduction_percent'] - 100 * o.practical_median_relative_reduction) < 1e-9 and (h['trigger_better'], h['equal'], h['trigger_worse']) == (2, 2, 4) and not h['harm_rule_met']


def test_what_is_known_before_the_run():
    """Section 6 of the plan: neither support nor harm is possible for any two CIC values."""
    _, d = G.descriptive_h1(SAVED, original_pairs(), G.ORIGINAL); six = {k: v for k, v in d.items() if k not in G.DATASETS}; assert len(six) == 6
    mags = sorted({abs(v) for v in six.values()} | {Fraction(0)}); grid = set(mags)
    for a, b in zip(mags, [*mags[1:], mags[-1] + 1]): grid |= {a + (b - a) / 3, a + 2 * (b - a) / 3}
    grid = sorted(grid | {-x for x in grid}); H = [G.h1_summary({**six, 'cicids2017': a, 'cse_cic_ids2018': b}) for a in grid for b in grid]; assert len(H) == 1_225
    p1, p2 = [h['p_one_sided_benefit'] for h in H], [h['p_two_sided'] for h in H]
    assert (min(p1), max(p1), min(p2), min(h['ci_high'] for h in H)) == (0.4453125, 0.984375, 0.046875, 0.0) and not any(h['harm_rule_met'] for h in H)
    h = G.h1_summary({**six, 'cicids2017': Fraction(-3, 100), 'cse_cic_ids2018': Fraction(-4, 100)}); assert (h['p_two_sided'], h['ci_high'], h['harm_rule_met']) == (0.046875, 0.0, False)
    h = G.h1_summary({k: Fraction(-i - 1, 100) for i, k in enumerate(d)}); assert h['harm_rule_met']                                  # the rule itself works


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f(); print('ok  ', name, flush=True)
    print('all tests passed')
