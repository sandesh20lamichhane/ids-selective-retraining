"""Tests for src/paper2/main49.py (notebook 49), on synthetic data only. Run: python tests/test_main49.py
Every check that can stop a run is made to fail once here."""
import copy, sys
from fractions import Fraction
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from fake_streams import make
from src.paper2 import main45 as M, main48 as Q, main49 as N, runner
from src.paper2.runner import Detector, assemble, run_policy
from src.paper2.triggers import fill, warmup_medians

RF = dict(n_estimators=10, max_depth=8, random_state=42, n_jobs=-1)
HGB = dict(N.HGB_KW, max_iter=15)
SEED = 4500
BUYS = dict(KS_R0=[11, 21], KS_R1=[14], MMD_R0=[], MMD_R1=[3, 12, 22], C2ST_R0=[11, 13, 17, 21, 25], C2ST_R1=[11, 24])


def raises(f, text=''):
    try:
        f()
    except AssertionError as e:
        assert text in str(e), f'stopped for another reason: {e}'
        return
    raise SystemExit('a check did not stop the run: ' + text)


def test_settings():
    d = HistGradientBoostingClassifier().get_params(); k = N.HGB_KW
    assert {x for x in k if k[x] != d[x]} == {'early_stopping', 'random_state'} and k['early_stopping'] is False


def test_feasible_range():
    a = 1e-12                       # attacks: 3 found, 2 missed, 4 borderline (1 of them found); benign: 5 right, 1 wrong, 2 borderline
    p = np.array([.9] * 3 + [.1] * 2 + [.5 + a, .5 - a, .5 - a, .5 - a] + [.2] * 5 + [.8] + [.5 + a, .5 - a]); y = np.r_[np.ones(9), np.zeros(8)]
    w = N.window_counts(np.c_[1 - p, p], y)
    assert (w['tp'], w['fn'], w['fp'], w['tn']) == (4, 5, 2, 6) and [w[k] for k in ('fn_min', 'fn_max', 'fp_min', 'fp_max')] == [2, 6, 1, 3]
    assert N.compare('x', (5, 2), [w], [0]) == []
    assert [d['count'] for d in N.compare('x', (6, 1), [w], [0])] == ['fn', 'fp']                       # allowed, and listed
    raises(lambda: N.compare('x', (7, 2), [w], [0]), 'not reproduced'); raises(lambda: N.compare('x', (5, 4), [w], [0]), 'not reproduced')
    raises(lambda: N.compare('x', (1, 2), [w], [0]), 'feasible 2 to 6')
    # 20 borderline attack rows, all found by the replay: 15 more misses are feasible, 15 fewer are not
    p = np.r_[np.full(20, .5 + a), np.full(30, .1)]; w = N.window_counts(np.c_[1 - p, p], np.ones(50))
    N.compare('x', (45, 0), [w], [0]); raises(lambda: N.compare('x', (15, 0), [w], [0]), 'feasible 30 to 50')
    assert N.window_counts(np.c_[[.5], [.5]], np.ones(1))['fn'] == 1                                    # an exact tie is benign, as in scikit-learn


def world(s=0, strength=1.2):
    X, F, S = make(3, p=8, strength=strength); plan, sk, _ = M.control_plan(S, F); A = assemble(S, X, F, s)
    r45 = M.run_one_stream(A, S, s, plan[s], X, seed=SEED, rf_kw=RF)
    rec = dict(stream=s, configs={c: dict(defined=True, real=dict(purchases=w, fires=w)) for c, w in BUYS.items()})
    return A, r45, Q.run_b(A, rec, r45, seed=SEED, repeat_t1=False, rf_kw=RF)


def test_whole_stream():
    A, r45, r48 = world(); go = lambda a=r45, b=r48: N.run_stream(A, a, b, seed=SEED, rf_kw=RF, hgb_kw=HGB); R = go()
    drop = lambda r: repr({k: v if k != 'policies' else {p: {a: b for a, b in x.items() if a != 'fit_s'} for p, x in v.items()} for k, v in r.items() if not k.startswith('seconds')})
    assert drop(R) == drop(go())                                    # deterministic, so a restart changes nothing
    N.JOBS, j = 1, N.JOBS; assert drop(R) == drop(go()); N.JOBS = j  # and independent of the number of processes
    assert R['forest'] == {p: (r45 if p.startswith('T1') else r48)['policies'][p] for p in R['schedules']}

    # both classifiers against the frozen runner of notebook 45, window by window
    med = warmup_medians(A['warm_X']); warm = fill(A['warm_X'], med); Xw = [fill(x, med) for x in A['Xw']]
    class Boosted(Detector):
        def __init__(self, X, y, rf_kw=None, med=None):
            self.med, self.fit_s = med, 0.; self.rf = HistGradientBoostingClassifier(**HGB).fit(X, y)
    keep = runner.Detector
    for kind, cls in (('RF', keep), ('HGB', Boosted)):
        runner.Detector = cls
        for w, per in R['windows'][kind].items():
            r = run_policy('periodic', Xw, A['yw'], cls(warm, A['warm_y'], RF, med=med), warm, A['warm_y'], med=med, retrain_at=w, seed=SEED, rf_kw=RF)
            assert all(a[k] == b[k] for a, b in zip(r['per_window'], per) for k in ('tp', 'fp', 'fn', 'tn', 'labels')), (kind, w)
    runner.Detector = keep
    assert R['policies']['T1:frozen']['all_num'] != R['forest']['T1:frozen']['all_num'] and R['models'] < sum(len(w) + 1 for w in R['windows']['RF'])

    # every stop, made to happen once
    def bad(which, f):
        a, b = copy.deepcopy(r45), copy.deepcopy(r48); f(a if which == 45 else b); return lambda: go(a, b)
    def move(rec, k, fn, fp):                                       # move errors between parts of the stream
        n = rec[f'{k}_rows']; rec[f'{k}_miss_per_1k_attack'] += 1e3 * fn / (.05 * n); rec[f'{k}_fa_per_10k_benign'] += 1e4 * fp / (.95 * n); rec[f'{k}_num'] += 10 * fn + fp
    def total(r): move(r['policies']['C2ST_R1:triggered'], 'all', 0, 1)
    def drift_only(r): move(r['policies']['KS_R0:triggered'], 'drift', 1, 0)             # same total, one miss moved from quiet to drift
    def arrival(r): move(r['policies']['KS_R0:triggered'], 'noonset', -1, 0)
    raises(bad(48, total), 'C2ST_R1:triggered, quiet, fp'); raises(bad(48, drift_only), 'KS_R0:triggered, quiet, fn'); raises(bad(48, arrival), 'KS_R0:triggered, arrival, fn')
    raises(bad(48, lambda r: r['policies']['KS_R0:triggered'].update(all_num=1)), 'disagree')
    raises(bad(48, lambda r: r['policies']['KS_R0:triggered'].update(all_fa_per_10k_benign=.01)), 'whole number')
    raises(bad(45, lambda r: r['frozen_recall'].__setitem__(12, r['frozen_recall'][12] + (.01 if r['frozen_recall'][12] < 1 else -.01))), 'T1:frozen, window 12')
    raises(bad(48, lambda r: r['policies']['MMD_R1:periodic'].update(retrain_windows=[7, 14, 22])), 'not the matched schedule')
    raises(bad(45, lambda r: r['policies']['T1:triggered']['retrain_windows'].append(27)), 'T1 purchases differ')
    raises(bad(45, lambda r: r['policies']['T1:periodic_fixed'].update(retrain_windows=[4])), 'not as registered')
    raises(bad(48, lambda r: r['policies']['KS_R1:triggered'].update(labels=1000)), 'labels differ'); raises(bad(48, lambda r: r.update(stream=1)), 'different streams')
    raises(lambda: N.replay('RF', RF, warm, A['warm_y'], Xw, A['yw'], [(3, 29)], SEED), 'not allowed')
    f, n = N.purchased_rows, iter(range(10 ** 6)); real = N.replay
    N.replay = lambda kind, *a: (lambda x: ([r['rows'].__setitem__(0, r['rows'][0][::-1]) for w, r in x[0].items() if w and kind == 'HGB'], x)[1])(real(kind, *a))
    raises(go, 'bought different rows'); N.replay = real

    # tables, on two synthetic datasets of two streams each
    A2, q45, q48 = world(1); R2 = N.run_stream(A2, q45, q48, seed=SEED, rf_kw=RF, hgb_kw=HGB); T = {'d': [R, R2], 'e': [R2, R2]}; labs = dict(d='x', e='y')
    cost = lambda r, p, k='policies': Fraction(r[k][p]['all_num'], 60_000)
    adv = lambda r, t, k='policies': cost(r, f'{t}:periodic', k) - cost(r, f'{t}:triggered', k)
    P, S2 = N.primary_test(T, labs), N.secondary_tests(T, labs); assert P.d[0] == float((adv(R, 'T1') + adv(R2, 'T1')) / 2) and len(S2) == 6 and S2.p_holm.notna().all()
    assert S2.set_index('test').d['KS_R0'] == float((adv(R, 'KS_R0') + adv(R2, 'KS_R0')) / 2)
    C = N.classifier_table(T).set_index(['trigger', 'scale', 'row']); x = C.loc[('KS_R0', 'absolute')]
    assert x.d['random forest'] == float((adv(R, 'KS_R0', 'forest') + adv(R2, 'KS_R0', 'forest')) / 2) and abs(x.d['difference'] - x.d['gradient boosting'] + x.d['random forest']) < 1e-12 and len(C) == 42
    Z = N.schedule_sensitivity(T).set_index('trigger')
    assert Z.streams_9_19['KS_R0'] == 4 and Z.d['KS_R0'] == Z.median_9_19_set_to_0['KS_R0'] == 0 and Z.nonzero_possible['KS_R0'] == 2 and Z.nonzero_possible_9_19_set_to_0['KS_R0'] == 0
    assert Z.streams_9_19['C2ST_R0'] == 0 and Z['median']['C2ST_R0'] == Z.median_9_19_set_to_0['C2ST_R0'] and Z.floor_two_sided['C2ST_R0'] == .5
    assert Z.nonzero_possible['KS_R1'] == Z.nonzero_possible['MMD_R0'] == 0 and C.loc[('KS_R1', 'absolute', 'gradient boosting'), 'd'] == 0    # window 14 is also the matched one
    L = N.leave_out_table(T, labs); assert len(L) == 14 and np.allclose(L['without d'], L['without x'])
    G = N.against_table(T); g = G[(G.classifier == 'gradient boosting') & (G.policy == 'T1:periodic_fixed')].iloc[0]; assert len(G) == 30 and (g.labels, g.labels_against) == (2500, 0)
    E = N.event_table(T); assert len(E) == 8 and E.RF.dtype == bool
    assert sum(r < .8 for r in r45['frozen_recall'][10:20]) >= 5 or not E.RF[0]
    W = N.window_rows(T); assert len(W) == 30 * sum(len(x) for v in T.values() for r in v for x in r['windows'].values())
    assert len(N.policy_rows(T)) == 2 * 4 * 16 and len(N.difference_rows(T)) == sum(len(r['forest_differences']) for v in T.values() for r in v)
    assert N.readings(P, S2, G)['fixed_schedule_lowers_error_in_datasets'] == g.datasets_lower
    B = copy.deepcopy(T); B['d'][0]['policies']['KS_R1:triggered']['all_num'] += 1; raises(lambda: N.secondary_tests(B, labs), 'schedules are equal')
    B = copy.deepcopy(T)
    for v in B.values():
        for r in v: r['schedules']['T1:periodic'] = r['schedules']['T1:triggered']
    if P.m[0]: raises(lambda: N.primary_test(B, labs), 'schedules are equal')


if __name__ == '__main__':
    import time
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            t = time.time(); f(); n += 1; print(f'ok {k} ({time.time() - t:.0f} s)', flush=True)
    print(f'{n} tests passed')
