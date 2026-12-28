"""Tests for src/paper2/main48.py (notebook 48), on synthetic data only. Run: python tests/test_main48.py
Every check that can stop a run is made to fail once here."""
import copy, sys, warnings
from fractions import Fraction
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from fake_streams import make
from src.paper2 import main45 as M, main48 as Q
from src.paper2.runner import assemble, run_policy, Detector
from src.paper2.triggers import fill, run_trigger, warmup_medians

rng = np.random.default_rng(0)
RF = dict(n_estimators=10, max_depth=8, random_state=42, n_jobs=-1)
SEED = 4500


def raises(f, text=''):
    try:
        f()
    except AssertionError as e:
        assert text in str(e), f'stopped for another reason: {e}'
        return
    raise SystemExit('a check did not stop the run: ' + text)


# ---------------------------------------------------------------- pieces
def test_mmd():
    B = rng.normal(size=(1000, 4)); m = Q.MMD(B, B[:400]); A, C = rng.normal(size=(60, 4)), rng.normal(.4, 1, (70, 4))
    r = lambda X: m.rank(X).astype(float)
    def k(a, b):
        d = ((a[:, None] - b[None]) ** 2).sum(-1); return np.mean([np.exp(-d / (2 * m.h2 * s ** 2)).mean() for s in (.5, 1, 2)])
    exact = np.sqrt(k(r(A), r(A)) - 2 * k(r(A), r(C)) + k(r(C), r(C)))
    assert abs(m.distance(A, C) - exact) < 1e-6 and m.distance(A, A) < 1e-3
    h = np.median(((r(B[:200])[:, None] - r(B[200:400])[None]) ** 2).sum(-1)); assert abs(m.h2 - h) < 1e-6
    assert not Q.MMD(np.ones((100, 3)), np.ones((50, 3))).defined                       # no positive distance
    c = Q.MMD(np.c_[B, np.ones(1000)], np.c_[B, np.ones(1000)][:400])                   # constant column
    assert np.allclose(c.rank(np.c_[A, np.r_[np.ones(20), np.zeros(20), np.full(20, 2.)]])[:, 4], [.5] * 20 + [0] * 20 + [1] * 20)


def test_auc_and_c2st():
    a, b = rng.integers(0, 6, 300) / 5, rng.integers(1, 7, 300) / 5
    assert abs(Q.auc(a, b) - roc_auc_score(np.r_[np.zeros(300), np.ones(300)], np.r_[a, b])) < 1e-12
    ref, W = rng.normal(size=(2000, 5)).astype('f4'), rng.normal(size=(2000, 5)).astype('f4')
    s = Q.c2st(ref, W, W); assert (s[2:] == 0).all() and .45 < s[0] < .55
    assert np.array_equal(Q.parallel([('c2st', ref, W, W)] * 2)[1][0], s)               # same trees in a worker process
    assert Q.c2st(ref, W + np.float32(1.5))[0] > .9
    C = W.copy(); C[-100:] = 9
    d = Q.c2st(ref, C, W); assert .02 < d[2] <= .05 and d[3] <= .025                    # a full family part, within its limit


def test_group_folds():
    ref = rng.normal(size=(2000, 3)).astype('f4'); W = rng.normal(size=(2000, 3)).astype('f4'); W[:300] = W[0]; ref[:200] = W[0]
    inv = np.unique(np.vstack([ref, W]), axis=0, return_inverse=True)[1].ravel(); f, ok = Q.group_folds(inv, 2000)
    assert ok and all(len(set(f[inv == g])) == 1 for g in (inv[0], inv[2000], inv[3000])) and abs(f.mean() - .5) < .01
    v, dup = Q.c2st_grouped(ref, W); assert np.isfinite(v) and .1 < dup < .15
    W[:] = W[0]; ref[:200] = rng.normal(size=(200, 3)); v, dup = Q.c2st_grouped(ref, W); assert np.isnan(v)     # one class in one fold


def test_alarm_rule_equals_frozen_trigger():
    n = 0
    for i in range(12):
        W = [rng.normal(.3 * (t > 9) * rng.random(), 1, (200, 5)).astype('f4') for t in range(30)]; ref = rng.normal(size=(300, 5)).astype('f4')
        X = np.vstack([ref, *W]); win = {'R0': np.arange(300), **{Q.arm('real', t): 300 + 200 * t + np.arange(200) for t in range(30)}}
        a = Q.operate(Q.Scorer('KS', lambda r: X[r], win), 'R0', .11, 'real'); b = run_trigger(ref, W, .11, 'T1', last_purchase_window=28)
        assert all(a[k] == b[k] for k in ('fires', 'purchases', 'exceed')) and np.allclose(a['scores'], b['scores'], atol=1e-12)
        assert a['updated'] == [bool([f for f in b['fires'] if f < t]) for t in range(30)]; n += len(a['fires'])
    assert n > 15


def test_ties():
    assert Q.higher([1, 2, 3, 1 + 1e-12], [0, 2, 4, 1]).tolist() == [1, .5, 0, .5]


def test_window_status():
    s = Q.window_status(.5, [.6, .4, .4, .4], [.9, .05, .1, .2])
    assert s.tolist() == ['control over the threshold', 'below the gap', 'equal to the gap', 'inconclusive']


def test_holm():
    p = [1 / 256, 1 / 256, 1 / 256, 1 / 64, .5, 1]; T = Q.holm_table([dict(test=str(i), p=x, p_floor=1 / 64 if i == 3 else 1 / 256) for i, x in enumerate(p)])
    assert np.allclose(T.p_holm, M.holm(np.array(p))) and T.p_holm[3] == 3 / 64 and T.wording[3].startswith('evidence')
    assert T.lower_bound_first_step[3] == 6 / 64 and T.lower_bound_this_step[3] == 3 / 64 and T.holm_rank[3] == 4
    U = Q.holm_table([dict(test=str(i), p=1 / 64, p_floor=1 / 64) for i in range(6)]); assert (U.p_holm == 6 / 64).all()
    V = Q.holm_table([dict(test=str(i), p=1 / 256, p_floor=1 / 256) for i in range(6)])      # a step's bound is not the adjusted p-value
    assert (V.p_holm == 6 / 256).all() and V.lower_bound_this_step.min() == 1 / 256 and (V.p_holm >= V.lower_bound_this_step).all()
    N = Q.holm_table([dict(test='a', p=1 / 256, p_floor=1 / 256), dict(test='b', p=None, p_floor=None)])
    assert N.p_holm[0] == 2 / 256 and np.isnan(N.p_holm[1]) and N.wording[1] == 'not available'


def test_disjoint():
    Q.disjoint(a=[1, 2], b=[3]); raises(lambda: Q.disjoint(a=[1, 2], b=[2]), 'both a and b'); raises(lambda: Q.disjoint(a=[1, 1]), 'twice')


# ---------------------------------------------------------------- one whole synthetic stream
def world(strength=2.5, p=8):
    X, F, S = make(3, p=p, strength=strength); plan, sk, _ = M.control_plan(S, F); assert not sk
    A = assemble(S, X, F, 0)
    return X, F, S, plan, A, M.run_one_stream(A, S, 0, plan[0], X, seed=SEED, rf_kw=RF)


def test_whole_stream():
    Q.N_RANDOM = 20                                              # fewer random calibration windows, for speed only
    X, F, S, plan, A, r45 = world()
    go = lambda S=S, X=X, plan=plan, r45=r45: Q.run_a(S, X, F, plan, 0, r45, i=0, seed=SEED)
    R = go(); again = go()
    drop = lambda r: {k: v for k, v in r.items() if k not in ('cost', 'seconds')}
    assert repr(drop(R)) == repr(drop(again))                    # deterministic, so a restart changes nothing
    for c in Q.CONFIGS:                                          # a strong new family
        cf = R['configs'][c]; assert np.mean(np.array(cf['fixed_real'])[10:] > np.array(cf['fixed_ctrl'])[10:]) > .8, c
        assert cf['fixed_real'][:10] == cf['fixed_ctrl'][:10] and len(cf['cal']) == 26
    assert R['configs']['C2ST_R1']['real']['fires'] and all(o['real_detected'] and not o['ctrl_detected'] for o in R['oracle'].values())
    assert all(len(o['tau']) == 2 and min(o['tau']) >= Q.ORACLE_FLOOR for o in R['oracle'].values())

    # identical real and control rows give identical results everywhere
    S0 = S.copy()
    for t in range(10, 30):
        k = (S0.stream == 0) & (S0.window == t) & S0.attack; S0.loc[k, 'row'] = plan[0][t]; S0.loc[k, 'family'] = 'seen'
    A0 = assemble(S0, X, F, 0); r0 = M.run_one_stream(A0, S0, 0, plan[0], X, seed=SEED, rf_kw=RF)
    N = Q.run_a(S0, X, F, plan, 0, r0, i=0, seed=SEED); E0 = Q.event_table({'d': [N]})
    assert (E0[E0.config != 'T1'].higher == .5).all() and not E0.pair.isin(['real only', 'control only']).any()
    assert all(N['configs'][c]['real'] == N['configs'][c]['ctrl'] for c in Q.CONFIGS) and np.allclose(N['configs']['C2ST_R1']['family_part'], 0)
    assert all(v == 0 for v in Q.lead(E0)['C2ST_R1'].values())

    # every stop, made to happen once
    bad = copy.deepcopy(r45); bad['trig']['T1']['scores'][5] += 1e-6; raises(lambda: go(r45=bad), 'not reproduced')
    bad = copy.deepcopy(r45); bad['trig']['T1']['tau'] += 1e-6; raises(lambda: go(r45=bad), 'threshold not reproduced')
    T = S.copy(); wu = T.index[(T.stream == 0) & (T.segment == 'warmup') & (T.family == 'benign')]
    T.loc[wu[:9999], 'row'] = S.row[S.segment == 'calibration'].to_numpy()[:9999]; raises(lambda: Q.choose_rows(T, F, plan, 0, i=0, seed=SEED), 'both')
    T = S.copy(); wu = T.index[(T.stream == 0) & (T.segment == 'warmup') & T.attack]; q = T.index[(T.stream == 0) & (T.window == 3) & T.attack]
    T.loc[wu[:1000], 'row'] = np.resize(T.row[q].to_numpy(), 1000); raises(lambda: Q.choose_rows(T, F, plan, 0, i=0, seed=SEED), 'twice')
    d0, Q.MMD.distance = Q.MMD.distance, lambda self, a, b: 0.0; raises(go, 'bound violated'); Q.MMD.distance = d0
    c0, Q.c2st = Q.c2st, None; Q.parallel, p0 = (lambda jobs: [(np.array([.5, .5, .2, 0.]), 0.) for _ in jobs]), Q.parallel
    raises(go, 'outside its limit'); Q.c2st, Q.parallel = c0, p0
    rows = Q.choose_rows(S, F, plan, 0, i=0, seed=SEED); med = warmup_medians(A['warm_X']); get = lambda r: fill(X[r], med)
    rows['real'][11] = np.r_[rows['real'][11][:1900], rows['cal'][0][-100:]]                 # a calibration row as oracle training row
    raises(lambda: Q.oracle(rows, get, lambda j: get(rows['cal'][j]), 'A'), 'both')

    # an undefined MMD is excluded and counted, never treated as silent
    u0, Q.MMD.__init__ = Q.MMD.__init__, (lambda self, b, r, f=Q.MMD.__init__: (f(self, b, r), setattr(self, 'defined', False), None)[-1])
    U = go(); Q.MMD.__init__ = u0
    EU = Q.event_table({'d': [U]}); assert 'd' not in Q.lead(EU).get('MMD_R0', {}) and Q.summary_a(EU).set_index('config').undefined_events['MMD_R1'] == 2

    # retraining: same purchases give the frozen runner's triggered run; notebook 45's runs are reproduced or the run stops
    BR = Q.run_b(A, R, r45, seed=SEED, repeat_t1=True, rf_kw=RF); BU = Q.run_b(A, U, r45, seed=SEED, repeat_t1=False, rf_kw=RF)
    assert BR['repeated'] == ['frozen', 'triggered', 'periodic', 'periodic_fixed'] and 'MMD_R0:triggered' not in BU['policies']
    cf = R['configs']['C2ST_R1']['real']; warm = fill(A['warm_X'], med); Xw = [fill(x, med) for x in A['Xw']]
    d = run_policy('triggered', Xw, A['yw'], Detector(warm, A['warm_y'], RF, med=med), warm, A['warm_y'], med=med, trig=cf, seed=SEED, rf_kw=RF)
    e = M._policy_record(d, 2500); g = BR['policies']['C2ST_R1:triggered']; assert len(cf['purchases']) and all(e[k] == g[k] for k in e if k != 'fit_s')
    bad = copy.deepcopy(r45); bad['policies']['T1:frozen']['all_num'] += 1; raises(lambda: Q.run_b(A, R, bad, seed=SEED, repeat_t1=False, rf_kw=RF), 'frozen run')
    bad = copy.deepcopy(r45); bad['policies']['T1:periodic_fixed']['all_num'] += 1; raises(lambda: Q.run_b(A, R, bad, seed=SEED, repeat_t1=True, rf_kw=RF), 'periodic_fixed run')

    # tables
    labs = dict(d='x', e='y'); E = Q.event_table({'d': [R], 'e': [N]}); L = Q.lead(E); T = Q.lead_tests(L, labs)
    assert len(T) == 6 and L['C2ST_R1']['d'] == Fraction(sum(p == 'real only' for p in E[(E.config == 'C2ST_R1') & (E.dataset == 'd')].pair), 2)
    a = Q.alarm_table({'d': [R], 'e': [N]}); assert (a.windows == np.tile([20, 40], 6)).all()
    b = Q.bound_table(E); assert (b[[f for f in Q.STATUS]].sum(axis=1) == 40).all()
    assert len(Q.contrasts(L)) == 7 and len(Q.relevance_table({'d': [R]})) == 6 and len(Q.oracle_reading(E)) == 24 and len(Q.cost_table({'d': [R]})) == 3
    F, G = Q.threshold_free_table(E, labs); G = G.set_index('config'); h = E[(E.config == 'KS_R0') & (E.dataset == 'd')].higher.mean()
    assert len(F) == 12 and G.d['KS_R0'] == h and G.e['KS_R0'] == .5 and abs(G['mean']['KS_R0'] - (h + .5) / 2) < 1e-12 and G['median without x']['KS_R0'] == .5
    assert (F[F.dataset == 'e'].tied_share == 1).all() and (F.window_pairs == 20).all()
    F, G = Q.threshold_free_table(Q.event_table({'d': [U], 'e': [N]}), labs); m = F[(F.config == 'MMD_R0') & (F.dataset == 'd')].iloc[0]
    assert np.isnan(m.real_above_control) and (m.events, m.undefined_events) == (0, 2) and G.set_index('config').datasets['MMD_R0'] == 1
    # nothing left to summarise: missing values, no warnings and no zeros
    with warnings.catch_warnings():
        warnings.simplefilter('error'); EU = Q.event_table({'d': [U]}); LU = Q.lead(EU); one = dict(d='x'); BO = {'d': [BU]}
        a, r = Q.lead_tests(LU, one).set_index('test'), Q.retraining_tests(BO, one).set_index('test'); g = Q.against_table(BO)
        assert a.wording['MMD_R0'] == r.wording['MMD_R1'] == 'not available' and np.isnan(a.p_holm['MMD_R0']) and np.isnan(a['mean']['MMD_R0'])
        assert np.isnan(a.leave_one_lab_out['KS_R0']['x']) and g[g.config == 'MMD_R0'].labels_mean.isna().all() and (g[g.config == 'MMD_R0'].streams == 0).all()
        for f in (Q.summary_a, Q.bound_table, Q.oracle_reading): f(EU)
        Q.contrasts(LU); Q.alarm_table({'d': [U]}); Q.relevance_table({'d': [U]}); Q.cost_table({'d': [U]}); Q.threshold_free_table(EU, one)
    BB = {'d': [BR], 'e': [BU]}; V = Q.retraining_tests(BB, labs); assert len(V) == 6 and np.isnan(V.set_index('test').e['MMD_R0'])
    assert len(Q.against_table(BB)) == 24 and len(Q.policy_rows(BB)) == 28


if __name__ == '__main__':
    import time
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            t = time.time(); f(); n += 1; print(f'ok {k} ({time.time() - t:.0f} s)', flush=True)
    print(f'{n} tests passed')
