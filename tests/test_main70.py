"""Tests for src/paper2/main70.py (notebook 70), on synthetic data only. Run: python tests/test_main70.py
Every check that can stop a run is made to fail once here."""
import copy, sys
from fractions import Fraction
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np, pandas as pd
from fake_streams import make
from src.paper2 import main45 as M, main48 as Q, main49 as N, main70 as Z
from src.paper2.runner import Detector, assemble, run_policy

RF = dict(n_estimators=6, max_depth=6, random_state=42, n_jobs=-1)
SEED, NAMES = 4500, ['w', 'x', 'y', 'z']


def raises(f, text=''):
    try:
        f()
    except AssertionError as e:
        assert text in str(e), f'stopped for another reason: {e}'
        return
    raise SystemExit('a check did not stop the run: ' + text)


# ---------------------------------------------------------------- design files and small rules
def test_design_files():
    root = Path(__file__).resolve().parents[1] / 'design'; T, P = pd.read_csv(root / 'schedules_70.csv'), pd.read_csv(root / 'patterns_70.csv')
    assert {n: len(v) for n, v in Z.OFFSETS.items()} == {1: 29, 2: 19, 3: 15, 4: 11, 5: 9} and len(Z.FIXED_OFFSETS) == 5 and len(T) == 3288
    assert T[T.kind == 'offset'].windows.tolist() == [str(list(w)) for n in range(1, 6) for w in Z.OFFSETS[n]]
    for i, ds in enumerate(Z.S70.DATASETS):
        for s in range(5):
            assert T[(T.kind == 'random') & (T.dataset == ds) & (T.stream.astype(str) == str(s))].windows.tolist() == [str(list(w)) for v in Z.S70.random_schedules(i, s).values() for w in v]
    assert [x for x, *_ in M.PRIMARY] == list(Z.S70.DATASETS)
    assert [tuple(x) for x in P.drop(columns='rows').itertuples(index=False)] == [(p, t, i, k - 1, f, o, w) for p in Z.D70.PATTERNS for t, v in Z.D70.sources(p).items() for i, k, f, o, w in v]
    # the table of the plan, written out again by hand
    own, ctl = {t: 100 * t + np.arange(100) for t in range(10, 30)}, {t: 10_000 + 100 * t + np.arange(100) for t in range(10, 30)}
    g, r = Z.D70.build('gradual', own, ctl)[0], Z.D70.build('recurring', own, ctl)[0]
    assert (g[12] == np.r_[1200 + np.arange(30), 11_200 + np.arange(30, 100)]).all() and (g[22] == np.r_[2200 + np.arange(30), 1200 + np.arange(30, 100)]).all()
    assert (r[17] == own[22]).all() and (r[22] == own[17]).all() and (r[11] == own[11]).all() and (r[27] == own[27]).all()


def test_small_rules():
    assert [Z.arriving('recurring', t) for t in (9, 10, 14, 15, 19, 20, 24, 25, 29)] == [None, 'A', 'A', 'B', 'B', 'A', 'A', 'B', 'B'] and [Z.arriving('gradual', t) for t in (10, 19, 20)] == ['A', 'A', 'B']
    ev = Z.EVENTS['recurring']['B first']; fires = [10, 15, 18]
    assert (Z.alarm_in(fires, ev), Z.alarm_in(fires, ev, True)) == (15, 18) and Z.alarm_in([15], ev, True) is None and Z.alarm_in([20], ev) is None and Z.alarm_in([16], ev, True) == 16
    assert Z.rank([3, 1, 2], 2) == 2 and Z.rank([1, 1, 5], 1) == 1.5 and Z.rank([4, 4, 4], 4) == 2
    assert Z.delay((9, 13, 21), range(10, 20)) == 3 and Z.delay((9, 21), range(10, 20)) is None and Z.delay((10,), range(10, 20)) == 0
    assert abs(Z.random_error([60_000, 120_000]) - (np.sqrt(.5) / np.sqrt(2))) < 1e-12
    c = np.zeros((30, 4), int); c[3] = [0, 7, 2, 0]; assert Z.num(c) == 27 and Z.num(c, range(4, 30)) == 0 and Z.num(c, range(3, 4)) == 27


# ---------------------------------------------------------------- one world, used by the remaining tests
def shuffled(S):
    """Windows in the stored order of notebook 42: benign, then attacks, then DataFrame.sample with seed 37 + 1000 * stream + window."""
    out = [S[S.window < 0]]
    for (s, w), g in S[S.window >= 0].groupby(['stream', 'window']):
        b = (g.family == 'benign').to_numpy(); out.append(pd.concat([g[b], g[~b]]).sample(frac=1.0, random_state=37 + 1000 * s + w))
    return pd.concat(out, ignore_index=True)


WORLD = {}
def world():
    if not WORLD:
        X, F, S = make(3, p=6, strength=1.0); S = shuffled(S); plan, sk, _ = M.control_plan(S, F); assert not sk; Q.N_RANDOM = 20; streams = []
        for s in (0, 1):
            A = assemble(S, X, F, s); r45 = M.run_one_stream(A, S, s, plan[s], X, seed=SEED + s, rf_kw=RF); a48 = Q.run_a(S, X, F, plan, s, r45, i=0, seed=SEED + s)
            b48 = Q.run_b(A, a48, r45, seed=SEED + s, repeat_t1=False, rf_kw=RF); r49 = N.run_stream(A, r45, b48, seed=SEED + s, rf_kw=RF, hgb_kw=dict(N.HGB_KW, max_iter=2))
            streams.append(dict(A=A, r45=r45, a48=a48, b48=b48, r49=r49, seed=SEED + s))
        WORLD.update(X=X, F=F, S=S, plan=plan, streams=streams)
        for s, k in enumerate(streams):
            k['P'] = Z.prepare(S, X, F, plan, s, k['A'], i=0, seed=SEED + s); k['V'] = Z.version(k['P'], X, F, 'sudden')
            k['a'] = Z.run_a(k['P'], k['V'], k['r45'], k['b48'], k['r49'], i=0, seed=SEED + s, rf_kw=RF)
            k['b'] = Z.run_b(k['P'], X, F, k['a48'], k['r45'], k['a'], i=0, seed=SEED + s, rf_kw=RF); k['c'] = Z.run_c(k['P'], X, F, k['a'], k['b'], seed=SEED + s, rf_kw=RF)
    return WORLD


def frozen_runner(k, Xw, w, memory):
    """The unchanged runner of notebook 45."""
    P = k['P']; r = run_policy('periodic', Xw, P['yw'], Detector(P['warm'], P['warm_y'], RF, med=P['med']), P['warm'], P['warm_y'], med=P['med'], retrain_at=w, seed=k['seed'], rf_kw=RF, memory=memory)
    return Z.counts(r['per_window'])


def test_runs_against_the_frozen_runner():
    W = world(); k = W['streams'][0]; a, b, c = k['a'], k['b'], k['c']; rng = np.random.default_rng(0)
    some = [(), Z.FIXED, (9, 19), Z.MATCHED[5], *[sorted(a['runs'])[j] for j in rng.choice(len(a['runs']), 8, replace=False)]]
    for w in some: assert np.array_equal(a['runs'][w]['counts'], frozen_runner(k, k['P']['Xw'], w, 'accumulate')), w
    for p in Z.NEW:
        Xw, runs = Z.version(k['P'], W['X'], W['F'], p)['Xw'], b['patterns'][p]['runs']
        for w in [(), Z.FIXED, *list(runs)[:3]]: assert np.array_equal(runs[w]['counts'], frozen_runner(k, Xw, w, 'accumulate')), (p, w)
    for p in ('sudden', 'recurring'):
        assert np.array_equal(c['newest'][p], frozen_runner(k, Z.version(k['P'], W['X'], W['F'], p)['Xw'], Z.FIXED, 'replace')), p
    assert not np.array_equal(c['newest']['recurring'], c['everything']['recurring']) and len(a['runs']) >= 5 + 83 + 60
    # deterministic, also with one process
    drop = lambda r: repr({x: ({p: {m: n for m, n in q.items() if not m.startswith('seconds')} for p, q in v.items() if p == 'recurring'} if x == 'patterns' else v) for x, v in r.items() if x != 'models' and not x.startswith('seconds')})
    j, N.JOBS, Q.JOBS, Z.NEW = N.JOBS, 1, 1, ('recurring',); assert drop(b) == drop(Z.run_b(k['P'], W['X'], W['F'], k['a48'], k['r45'], a, i=0, seed=k['seed'], rf_kw=RF)); N.JOBS = Q.JOBS = j; Z.NEW = ('gradual', 'recurring')


def test_patterns_and_detectors():
    W = world()
    for k in W['streams']:
        # on the original stream the detector code returns every saved score, alarm and purchase, not only the quiet ones
        d = Z.detect(k['P'], k['V'], W['X'], 'sudden', k['r45'], k['a48'])
        for t in Z.TRIGGERS:
            o = k['r45']['trig']['T1'] if t == 'T1' else k['a48']['configs'][t]['real']
            assert d[t]['fires'] == list(o['fires']) and d[t]['purchases'] == list(o['purchases']) and np.allclose(d[t]['scores'], o['scores'], atol=1e-7), t
        s = k['P']['stream']; G = Z.version(k['P'], W['X'], W['F'], 'gradual'); R = Z.version(k['P'], W['X'], W['F'], 'recurring'); fam = W['F']
        for t in range(10, 20):
            n = 10 * (t - 9); assert (fam[G['slots'][t]] == f'a{s}').sum() == n and (fam[G['slots'][t]] == 'seen').sum() == 100 - n
            assert (fam[G['slots'][t + 10]] == f'b{s}').sum() == n and (fam[G['slots'][t + 10]] == f'a{s}').sum() == 100 - n
            assert np.isin(G['slots'][t][n:], W['plan'][s][t]).all()                                         # known rows are the control's own rows of the window
        assert [fam[R['slots'][t][0]][0] for t in range(10, 30)] == ['a'] * 5 + ['b'] * 5 + ['a'] * 5 + ['b'] * 5
        for p in Z.NEW:
            for w, x in k['b']['patterns'][p]['runs'].items():
                assert all(sum(v[c] for c in ('benign', 'known', 'A', 'B')) == 500 for v in x['bought'])
        x = k['b']['patterns']['recurring']['runs'][Z.FIXED]; e = [v['arriving_rows'] for v in x['bought']]                 # purchases 4, 10 (A), 16 (B), 22 (A), 28 (B)
        assert np.isnan(e[0]) and x['exposure'] == [0] + [e[1]] * 4 + [0] * 2 + [e[2]] * 3 + [e[1]] * 3 + [e[1] + e[3]] * 2 + [e[2]] * 4 + [e[2] + e[4]]
        assert k['c']['known_new_rows']['recurring']['newest'][10:13] == [0, 0, 0] and k['c']['known_new_rows']['recurring']['newest'][15:19] == [0] * 4
        assert k['c']['known_new_rows']['recurring']['everything'][10:13] == [e[1]] * 3 and k['c']['known_new_rows']['recurring']['everything'][15:19] == [e[2]] * 4


def test_every_stop():
    W = world(); k = W['streams'][0]; X, F, S, P, V = W['X'], W['F'], W['S'], k['P'], k['V']
    A = lambda r45=k['r45'], b48=k['b48'], r49=k['r49'], P=P, V=V, i=0: Z.run_a(P, V, r45, b48, r49, i=i, seed=k['seed'], rf_kw=RF)
    x = copy.deepcopy(k['r49']); x['windows']['RF'][()][12]['fn'] += 1; raises(lambda: A(r49=x), 'notebook 49, (), window 12, fn')
    x = copy.deepcopy(k['r45']); x['policies']['T1:frozen']['all_fa_per_10k_benign'] += 1e4 / 57_000; x['policies']['T1:frozen']['all_num'] += 1; raises(lambda: A(r45=x), 'not reproduced')
    keep = Z.D70.composition
    Z.D70.composition = lambda *a: [dict(v, A=v['A'] + 1) for v in keep(*a)]; raises(A, 'differ from the prediction'); Z.D70.composition = keep
    real = Z.D70.attack_positions; Z.D70.attack_positions = lambda s, t: real(s, t + 1); raises(lambda: Z.prepare(S, X, F, W['plan'], 0, k['A'], i=0, seed=k['seed']), 'not where the plan expects'); Z.D70.attack_positions = real
    q = dict(P, own=dict(P['own'])); q['own'][14] = q['own'][13]; raises(lambda: Z.version(q, X, F, 'recurring'), 'used twice')
    q = dict(P, own=dict(P['own'])); q['own'][14] = q['own'][25]; raises(lambda: Z.version(q, X, F, 'recurring'), 'families differ')
    q = dict(P, own=dict(P['own'])); q['own'][14], q['own'][13] = q['own'][13], q['own'][14]; raises(lambda: Z.version(q, X, F, 'sudden'), 'does not return the original')
    x = copy.deepcopy(k['r45']); x['trig']['T1']['scores'][4] += 1e-6; raises(lambda: Z.detect(P, V, X, 'sudden', x, k['a48']), 'T1: quiet windows differ')
    x = copy.deepcopy(k['a48']); x['configs']['C2ST_R1']['real']['scores'][4] += 1e-4; raises(lambda: Z.detect(P, V, X, 'sudden', k['r45'], x), 'C2ST_R1: quiet windows differ')
    x = copy.deepcopy(k['a48']); x['configs']['KS_R0']['real']['fires'].insert(0, 3); raises(lambda: Z.detect(P, V, X, 'sudden', k['r45'], x), 'KS_R0: quiet windows differ')
    Z.NEW = ('recurring',); B = lambda a: Z.run_b(P, X, F, k['a48'], k['r45'], a, i=0, seed=k['seed'], rf_kw=RF)
    x = copy.deepcopy(k['a']); x['runs'][()]['counts'][15, 1] += 1; raises(lambda: B(x), 'rows that did not change')
    x = copy.deepcopy(k['a']); x['runs'][()]['counts'][21, 2] += 1; raises(lambda: B(x), 'do not follow the moved rows'); Z.NEW = ('gradual', 'recurring')
    x = copy.deepcopy(k['a']); x['runs'][Z.FIXED]['counts'][10, 1] += 1; raises(lambda: Z.run_c(P, X, F, x, k['b'], seed=k['seed'], rf_kw=RF), 'before the second purchase')
    x = copy.deepcopy(k['a']); x['plans']['T1:triggered'] = (); x['saved']['T1:triggered']['num'] = x['saved']['T1:frozen']['num'] + 1; raises(lambda: Z.difference({'d': [x]}, 'T1', Z.offset_group), 'without a purchase')


# ---------------------------------------------------------------- tables against direct calculations
def made_up(seed=0):
    """Four datasets of two streams with random counts in place of model results. The schedules and purchases are the real ones."""
    rng = np.random.default_rng(seed); W = world(); RA, RB, RC = {}, {}, {}
    def noise(runs):
        for w, x in runs.items():
            fn, fp = rng.integers(0, 101, 30), rng.integers(0, 40, 30); x['counts'] = np.c_[100 - fn, fp, fn, 1900 - fp]
    for ds in NAMES:
        RA[ds], RB[ds], RC[ds] = [], [], []
        for k in W['streams']:
            a, b, c = copy.deepcopy((k['a'], k['b'], k['c'])); noise(a['runs']); [noise(q['runs']) for q in b['patterns'].values()]
            buys = {t: [sorted(rng.choice(range(1, 29), n, replace=False).tolist()) for n in (rng.integers(0, 6),)][0] for t in Z.TRIGGERS}
            for t, w in buys.items():
                w = tuple(int(v) for v in w); a['runs'].setdefault(w, dict(counts=a['runs'][(9, 19)]['counts'][::-1], bought=[], exposure=[0])); m = Z.MATCHED[len(w)] if w else ()
                a['plans'][f'{t}:triggered'], a['plans'][f'{t}:periodic'] = w, m
            a['saved'] = {p: dict(num=Z.num(a['runs'][w]['counts']), labels=500 * len(w)) for p, w in a['plans'].items()}
            c['everything'] = dict(sudden=a['runs'][Z.FIXED]['counts'], recurring=b['patterns']['recurring']['runs'][Z.FIXED]['counts']); c['newest'] = {p: v[::-1] for p, v in c['everything'].items()}
            RA[ds].append(a); RB[ds].append(b); RC[ds].append(c)
    return RA, RB, RC


def test_tables():
    RA, RB, RC = made_up(); labs = dict(w='l1', x='l1', y='l2', z='l3'); e = lambda r, w, sel=range(30): sum(10 * int(r['runs'][w]['counts'][t][2]) + int(r['runs'][w]['counts'][t][1]) for t in sel)
    T1, S = Z.timing_tests(RA, labs); rows = pd.concat([T1, S]).set_index('test'); assert len(S) == 6 and len(T1) == 1 and 'p_holm' not in T1
    for t in Z.TRIGGERS:
        d, rel = {}, {}
        for ds in NAMES:
            x = []; b = []
            for r in RA[ds]:
                w = r['plans'][f'{t}:triggered']; g = Z.OFFSETS[len(w)] if w else [()]; m = Fraction(sum(e(r, v) for v in g), len(g) * 60_000); x.append(m - Fraction(e(r, w), 60_000)); b.append(m); assert w or x[-1] == 0
            d[ds] = sum(x) / 2; rel[ds] = float(sum(x) / sum(b)); assert rows.loc[t, ds] == float(d[ds])
        assert rows.loc[t, 'median_relative_reduction'] == np.median(list(rel.values())) and rows.loc[t, 'meets_10_percent'] == (np.median(list(rel.values())) >= .1)
        assert rows.loc[t, 'p'] == M.test_row('', d, 'greater')['p'] and rows.loc[t, 'streams_without_purchase'] == sum(not r['plans'][f'{t}:triggered'] for v in RA.values() for r in v)
    # exact ties: the same difference over 19 and over 29 schedules stays a tie
    from src.paper2.stats import signed_rank_exact
    assert signed_rank_exact([Fraction(19 * 7, 19 * 60_000), Fraction(-29 * 7, 29 * 60_000)], 'greater')['p'] == signed_rank_exact([1, -1], 'greater')['p']

    Rn = Z.random_table(RA, labs).set_index(['trigger', 'dataset'])
    for ds in NAMES:
        se = 0; diff = 0
        for r in RA[ds]:
            w = r['plans']['T1:triggered']; g = [()] if not w else Z.OFFSETS[1] if len(w) == 1 else r['random'][len(w)]; v = np.array([e(r, u) for u in g]) / 60_000
            se += (v.std(ddof=1) ** 2 / 20) if len(w) > 1 else 0; diff += v.mean() - e(r, w) / 60_000
        x = Rn.loc[('T1', ds)]; assert abs(x.sampling_error - np.sqrt(se) / 2) < 1e-12 and abs(x.difference - diff / 2) < 1e-12
        assert x.sign == ('equal' if x.difference == 0 else 'uncertain from the draw of schedules' if abs(x.difference) < 2 * x.sampling_error else 'lower error' if x.difference > 0 else 'higher error')
    H = Z.share_beaten(RA); r = RA['w'][0]; w = r['plans']['T1:triggered']; h = H[(H.trigger == 'T1') & (H.dataset == 'w') & (H.stream == 0)]
    assert len(h) == bool(w) and (not w or h.offsets_beaten.iloc[0] == np.mean([(e(r, g) > e(r, w)) + .5 * (e(r, g) == e(r, w)) for g in Z.OFFSETS[len(w)]]))

    NS = Z.named_schedules(RA); assert len(NS) == 24
    for w, g in (((9, 19), Z.OFFSETS[2]), (Z.MATCHED[5], Z.OFFSETS[5]), (Z.FIXED, Z.FIXED_OFFSETS)):
        x = NS[(NS.windows == str(list(w))) & (NS.dataset == 'y')].iloc[0]; v = {u: (e(RA['y'][0], u) + e(RA['y'][1], u)) / 120_000 for u in g}
        assert np.isclose(x.error, v[w]) and np.isclose(x.mean_of_offsets, np.mean(list(v.values()))) and x['rank'] == 1 + sum(u < v[w] for u in v.values()) and np.isclose(x.best_error, min(v.values())) and np.isclose(v[tuple(eval(x.worst_offset_in_hindsight))], max(v.values()))
    F5 = Z.five_purchases(RA).set_index(['row', 'quantity']); fz = sum(e(r, ()) for r in RA['z']); fx = sum(e(r, Z.FIXED) for r in RA['z']); assert np.isclose(F5.loc[('fixed (4, 10, 16, 22, 28)', 'relative reduction against frozen'), 'z'], 1 - fx / fz)
    assert np.isclose(F5.loc[('matched minus fixed', 'weighted error'), 'z'], (sum(e(r, Z.MATCHED[5]) for r in RA['z']) - fx) / 120_000)
    U = Z.single_purchase(RA).set_index('window'); assert len(U) == 29 and np.isclose(U.loc[12, 'x'], 1 - sum(e(r, (12,)) for r in RA['x']) / sum(e(r, ()) for r in RA['x']))
    C = Z.budget_curve(RA); y = C[(C.kind == 'mean of all offsets') & (C.labels == 1000)].iloc[0]; assert np.isclose(y.w, np.mean([e(r, g) for r in RA['w'] for g in Z.OFFSETS[2]]) / 60_000)
    lo, hi, mid = (C[(C.labels == 1500) & C.kind.str.startswith(q)].iloc[0] for q in ('best', 'worst', 'mean of 20')); assert all(lo[d] < mid[d] < hi[d] for d in NAMES) and C[C.kind == 'mean of 20 random schedules'].labels.tolist() == [1000, 1500, 2000, 2500]
    D = Z.delay_table(RA); assert D.datasets.max() == 4 and 'none' in set(D.delay); q = D[(D.purchases == 1) & (D.event == 'A') & (D.delay == 3)].iloc[0]
    assert np.isclose(q.median_error, np.median([np.mean([e(r, (13,), range(10, 20)) for r in RA[d]]) / 20_000 for d in NAMES]))

    T = Z.schedule_rows(RA, RB); assert not T.duplicated(['pattern', 'dataset', 'stream', 'windows']).any() and T[T.pattern == 'sudden'].coverage.notna().all() and T['delay A'].isna().any() and len(Z.alignment(T)) == 10
    x = T[(T.pattern == 'sudden') & (T.windows == '[9, 19]')]; assert (x.coverage == 0).all() and x.kinds.str.contains('offset').all() and x['delay A'].isna().sum() == 0 and (x['delay A'] == 9).all() and x['delay B'].isna().all()

    # detection: from hand-made alarms
    q = RB['w'][0]['patterns']['recurring']['detection']['T1']; q.update(fires=[3, 10, 15, 17, 27], control_fires=[15, 21])
    E = Z.detection_rows(RB); g = E[(E.dataset == 'w') & (E.stream == 0) & (E.pattern == 'recurring') & (E.trigger == 'T1')].set_index('event')
    assert g.pair.tolist() == ['real only', 'both', 'control only', 'real only'] and g.strict_pair.tolist() == ['neither', 'real only', 'control only', 'real only'] and g.delay.tolist()[:2] == [0, 0] and np.isnan(g.delay['A return'])
    assert g.border_alarm.tolist() == [True, True, False, False] and g.control_border_alarm.tolist() == [False, True, False, False]
    DT = Z.detection_table(E); assert (DT[Z.PAIRS].sum(axis=1) == DT.events).all() and (DT[[f'strict: {p}' for p in Z.PAIRS]].sum(axis=1) == 8).all() and len(DT) == 7 * 6

    B = Z.pattern_tests(RB, labs); assert B.groupby('family', sort=False).size().tolist() == [2, 6, 6]
    for x in B.itertuples():
        v = [sum(e(r, r['plans'][f'{x.test}:periodic']) - e(r, r['plans'][f'{x.test}:triggered']) for r in (s['patterns'][x.pattern] for s in RB[d])) / 120_000 for d in NAMES]; assert np.allclose([getattr(x, d) for d in NAMES], v)
    AG = Z.pattern_against(RB); assert len(AG) == 2 * 22 and (AG[AG.against == 'mean of the offsets, equal labels'].labels == AG[AG.against == 'mean of the offsets, equal labels'].labels_against).all()
    V = Z.return_table(RB); c = [RB['x'][s]['patterns']['recurring']['runs'][()]['counts'][20:25] for s in (0, 1)]; x = V[(V.policy == 'frozen') & (V.dataset == 'x')].iloc[0]
    assert np.isclose(x['recall A return'], sum(v[:, 0].sum() for v in c) / 1000) and np.isclose(x['error A return'], sum(10 * v[:, 2].sum() + v[:, 1].sum() for v in c) / 20_000)
    assert len(Z.first_five(RA, RB)) == 3 * 2 * 9
    k = world()['streams']; FA = Z.first_five_alarms(RB, {d: [z['r45'] for z in k] for d in NAMES}, {d: [z['a48'] for z in k] for d in NAMES}); assert len(FA) == 42 and (FA[Z.PAIRS].sum(axis=1) == 8).all()
    x = FA[(FA.pattern == 'sudden') & (FA.trigger == 'T1') & (FA.family == 'B')].iloc[0]; assert x['both'] + x['real only'] == 4 * sum(any(20 <= f < 25 for f in z['r45']['trig']['T1']['fires']) for z in k)
    x = FA[(FA.pattern == 'recurring') & (FA.trigger == 'T1') & (FA.family == 'B')].iloc[0]; n = [r['patterns']['recurring']['detection']['T1']['control_fires'] for v in RB.values() for r in v]; assert x['both'] + x['control only'] == sum(any(15 <= f < 20 for f in z) for z in n)

    G = Z.memory_test(RC, labs); assert np.isclose(G.w[0], sum(Z.num(r['newest']['sudden']) - Z.num(r['everything']['sudden']) for r in RC['w']) / 120_000) and G.p[0] == G.p_two_sided[0]
    MR, MC = Z.memory_returns(RC, RB); x = MR[(MR.dataset == 'z') & (MR.windows == '20-22')].iloc[0]; c = [r['everything']['recurring'][20:23] for r in RC['z']]
    assert np.isclose(x['recall everything'], sum(v[:, 0].sum() for v in c) / 600) and x['rows of the family in training, newest'] == 0 and x['rows of the family in training, everything'] > 10 and '25-28' in set(MR.windows)
    P = Z.purchase_rows(RA, RB); assert set(P.pattern) == set(Z.D70.PATTERNS); w = Z.window_rows(RA, RB, RC); assert (w[['tp', 'fp', 'fn', 'tn']].sum(axis=1) == 2000).all() and not w.duplicated(['pattern', 'dataset', 'stream', 'memory', 'windows', 'window']).any()
    assert len(Z.alarm_rows(RB)) == 8 * 2 * 7 * 30; f = Z.readings(T1, S, NS, B, G, MC); assert f['A_9_19_above_offset_mean_in_datasets'] == NS[NS.windows == '[9, 19]'].higher_than_mean.sum() and len(f['C_recall_higher_with_everything_in_datasets']) == 2


if __name__ == '__main__':
    import time
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            t = time.time(); f(); n += 1; print(f'ok {k} ({time.time() - t:.0f} s)', flush=True)
    print(f'{n} tests passed')
