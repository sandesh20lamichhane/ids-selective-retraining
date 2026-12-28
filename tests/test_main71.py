"""Tests for src/paper2/main71.py (notebook 71), on synthetic data only. Run: python tests/test_main71.py
Every check must pass on an unchanged run and must fail on an altered one."""
import copy, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np, pandas as pd
from fake_streams import make
from src.paper2 import main45 as M, main71 as F, runner
from src.paper2.runner import assemble

RF = dict(n_estimators=6, max_depth=6, random_state=42, n_jobs=-1); SEED = 4500; W = {}


def world():
    if not W:
        X, fam, S = make(3, p=6, strength=1.0); H = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy(); plan, sk, _ = M.control_plan(S, fam); assert not sk
        W.update(X=X, fam=fam, S=S, H=H, plan=plan)
        for s in (0, 1):
            A = assemble(S, X, fam, s, row_hash=H); r = M.run_one_stream(A, S, s, plan[s], X, seed=SEED + s, rf_kw=RF); r['unseen_share'] = float(np.mean(np.concatenate(A['unseen'])))
            W[f'old{s}'] = r; W[f'new{s}'] = F.repeat_stream(S, X, fam, H, s, plan[s], seed=SEED + s, rf_kw=RF)
    return W


def test_feasible_range():
    p = np.array([[.4, .6], [.6, .4], [.5, .5], [.5 - 1e-12, .5 + 1e-12], [.5, .5]]); y = np.array([0, 1, 1, 0, 0])
    assert F.feasible(p, y) == dict(fn_min=1, fn_max=2, fp_min=1, fp_max=3)


def test_repeat_equals_the_frozen_code():
    w = world(); keep = runner.Detector, runner.run_policy, M._policy_record
    for s in (0, 1):
        new, win = w[f'new{s}']; rows = F.compare_stream(new, win, w[f'old{s}']); assert len(rows) == 11 + 3 + 2 + 3 + 1 + 1 and {r['outcome'] for r in rows} == {F.EQUAL}, [r for r in rows if r['outcome'] != F.EQUAL]
        assert all(len(v) == 30 for v in win.values()) and [x['window'] for x in win['T1:triggered'] if x['labels']] == new['trig']['T1']['purchases']
        c = F.count_rows(win, w[f'old{s}']); assert len(c) == 11 and all(x['fn_difference'] == x['fp_difference'] == 0 and 10 * x['fn_saved'] + x['fp_saved'] == new['policies'][x['policy']]['all_num'] for x in c)
    assert (runner.Detector, runner.run_policy, M._policy_record) == keep and runner.Detector.__name__ == 'Detector'      # put back
    try:
        with F.watch(): raise KeyboardInterrupt
    except KeyboardInterrupt: pass
    assert (runner.Detector, runner.run_policy, M._policy_record) == keep                                                    # also after a stop


def outcome(change, s=0):
    w = world(); old = copy.deepcopy(w[f'old{s}']); new, win = copy.deepcopy(w[f'new{s}']); change(old, new, win)
    return [r for r in F.compare_stream(new, win, old) if r['outcome'] != F.EQUAL]


def alter(rec, fn=0, fp=0, part='quiet'):
    """One more or less FN or FP in a saved record, consistently in all its fields that the comparison reads."""
    for k, n in dict(all=60_000, drift=40_000, noonset=56_000).items():
        if part == 'quiet' and k == 'drift': continue
        rec[f'{k}_miss_per_1k_attack'] += 1e3 * fn / (n * .05); rec[f'{k}_fa_per_10k_benign'] += 1e4 * fp / (n * .95); rec[f'{k}_num'] += 10 * fn + fp


def test_alterations_are_caught():
    p = 'T1:full_cumulative'
    r = outcome(lambda o, n, w: alter(o['policies'][p], fp=1)); assert [(x['run'], x['outcome']) for x in r] == [(p, F.OUTSIDE)], r
    def border(o, n, w): alter(o['policies'][p], fp=1); w[p][3]['fp_max'] += 1
    r = outcome(border); assert [(x['run'], x['outcome']) for x in r] == [(p, F.INSIDE)], r
    def unseen(o, n, w): o['policies'][p]['unseen_num'] += 10
    assert [x['outcome'] for x in outcome(unseen)] == [F.OUTSIDE]
    def window(o, n, w): o['policies'][p]['retrain_windows'][3] += 1
    assert [x['outcome'] for x in outcome(window)] == [F.OUTSIDE]
    def recovery(o, n, w): o['policies'][p]['recovery_delay_A'] += 1
    assert [x['outcome'] for x in outcome(recovery)] == [F.OUTSIDE]
    def tau(o, n, w): o['trig']['T2']['tau'] += 1e-12
    assert [(x['run'], x['outcome']) for x in outcome(tau)] == [('T2', F.INSIDE)]
    def score(o, n, w): o['trig']['T0']['scores'][7] += 1e-6
    assert [(x['run'], x['outcome']) for x in outcome(score)] == [('T0', F.OUTSIDE)]
    def alarm(o, n, w): o['trig']['T1']['fires'] = [*o['trig']['T1']['fires'], 29]
    assert [(x['run'], x['outcome']) for x in outcome(alarm)] == [('T1', F.OUTSIDE)]
    def control(o, n, w): o['control']['T1']['fires'] = [*o['control']['T1']['fires'], 29]
    assert [(x['kind'], x['outcome']) for x in outcome(control)] == [('control', F.OUTSIDE)]
    def frozen(o, n, w): o['frozen_cost'][12] += 1 / 2_000
    assert [(x['kind'], x['outcome']) for x in outcome(frozen)] == [('frozen, per window', F.OUTSIDE)]


def test_inference_and_verdict():
    T = pd.read_csv(Path(__file__).resolve().parents[1] / 'results' / '45' / '45_tests.csv'); I = F.compare_inference(T, T); assert I.same_conclusion.all() and I.same_p.all() and len(I) == 7
    C = pd.DataFrame(dict(outcome=[F.EQUAL] * 3)); assert F.verdict(C, I, {'rows': True}) == dict(stop=False, reasons=[], repeat='exact reproduction', outcomes={F.EQUAL: 3}, same_p_values=True)
    U = T.copy(); U.loc[0, 'p'] += 1 / 64; J = F.compare_inference(U, T); assert J.same_conclusion.all() and not J.same_p[0] and not F.verdict(C, J, {})['stop']      # another p, same reading: reported, no stop
    for col, i, v in (('p', 0, .03), ('p_two_sided', 3, .01), ('median', 0, .1), ('harm', 0, True), ('practical_threshold_met', 0, True), ('significant_holm', 2, True)):
        U = T.astype(object).copy(); U.loc[i, col] = v; J = F.compare_inference(U, T); assert not J.same_conclusion[i] and J.same_conclusion.sum() == 6 and F.verdict(C, J, {})['stop'], col
    assert F.verdict(pd.DataFrame(dict(outcome=[F.EQUAL, F.INSIDE])), I, {})['repeat'].endswith('not exact') and F.verdict(pd.DataFrame(dict(outcome=[F.EQUAL, F.OUTSIDE])), I, {})['stop'] and F.verdict(C, I, {'rows': False})['stop']
    assert F.compare_tables(T, T, ['test']) == [] ; U = T.copy(); U.loc[2, 'hl'] += 1e-6; assert [(x['row'][:2], x['column']) for x in F.compare_tables(U, T, ['test'])] == [('S2', 'hl')]
    a, b = (pd.DataFrame(dict(k=['a'], v=[v])) for v in ("{'CIC': 0.1, 'x': -2e-05}", "{'CIC': 0.10000000000000002, 'x': -2e-05}")); assert F.compare_tables(a, b, ['k']) == [] and len(F.compare_tables(a, b.replace("2e-05", "3e-05", regex=True), ['k'])) == 1
    a, b = (pd.DataFrame(dict(k=['a'], v=[v])) for v in ('real only', 'both')); assert len(F.compare_tables(a, b, ['k'])) == 1 and len(F.compare_tables(a.assign(v=[None]), b, ['k'])) == 1 and F.compare_tables(a.assign(v=[np.nan]), b.assign(v=[np.nan]), ['k']) == []


def test_rows():
    w = world(); S, fam, plan = w['S'], w['fam'], w['plan']; bad = lambda S, p=plan: [x['check'] for x in F.row_checks(S, fam, p) if not x['ok']]; assert bad(S) == [], bad(S)
    def put(i, j): Z = S.copy(); Z.loc[i, 'row'] = Z.loc[j, 'row']; return Z
    b = lambda s, q=0: S.index[(S.stream == s) & (S.family == 'benign') & (S.window == 5)][q]
    assert bad(put(b(0), b(0, 1))) == ['no row number twice inside a stream'] and bad(put(b(0), b(1))) == ['no row number in two streams']
    assert bad(put(S.index[S.stream < 0][0], b(1))) == ['calibration rows are in no stream']
    a = S.index[(S.stream == 2) & (S.window == 12) & (S.family != 'benign')][0]; assert 'classes in the index equal the classes in the data' in bad(put(a, b(2)))
    q = copy.deepcopy(plan); q[0][10][0] = q[1][11][0]; assert bad(S, q) == ['control rows are in no stream and are used once']
    # the shares of notebook 42, with its own formula
    h = w['H'].copy(); ev = S[(S.stream == 0) & (S.window >= 0)]; warm = S[(S.stream == 0) & (S.window < 0)]; h[ev.row.to_numpy()[:600]] = h[warm.row.to_numpy()[0]]
    o = F.content_overlap(S, h, 0); assert o['eval_rows_seen_in_warmup'] == pd.Series(h[ev.row]).isin(pd.unique(h[warm.row])).mean() == 600 / 60_000 and abs(o['eval_rows_repeating_an_earlier_vector'] - 599 / 60_000) < 1e-12


def test_missing_values():
    w = world(); S, X = w['S'], w['X'].copy(); g = S[S.stream == 0]; warm, late = g.row[g.window < 0].to_numpy(), g.row[g.window == 25].to_numpy()
    X[warm, 0] = np.nan; X[warm[:6_000], 1] = 0; X[warm[6_000:], 1] = 5; X[late[:7], 1] = np.nan; X[late[:3], 0] = np.nan
    names = list('abcdef'); T, wrong = F.missing_values(S, X, 0, w['plan'][0], names); assert wrong == []; q = T.set_index('feature')
    assert q.loc['a', 'filled_from'] == 'no value in the warm-up' and q.loc['a', 'warmup_values'] == 0 and q.loc['a', 'filled_with_0'] == q.loc['a', 'missing'] >= 11_003
    assert q.loc['b', 'filled_from'] == 'median of the warm-up is 0' and q.loc['b', 'filled_with_0'] == q.loc['b', 'missing'] and q.loc['b', 'missing_drift'] >= 7
    assert (q.loc[list('cdef'), 'filled_with_0'] == 0).all() and q.missing.sum() == sum(int(np.isnan(X[np.asarray(r)]).sum()) for r in (g.row, S.row[S.stream < 0], np.concatenate(list(w['plan'][0].values()))))
    Z = F.missing_summary(T.assign(dataset='d')).iloc[0]; assert Z.features_without_any_warmup_value == 1 and Z.features_with_median_0 == 1 and Z.missing_cells == Z.cells_filled_with_0_no_warmup_value + Z.cells_filled_with_0_median_is_0 + Z.cells_filled_with_a_median_not_0
    keep = F.warmup_medians, F.fill
    F.warmup_medians = lambda x: np.zeros(x.shape[1], np.float32); assert len(F.missing_values(S, X, 0, None, names)[1]) >= 4                 # the error that was found before notebook 45
    F.warmup_medians = keep[0]; F.fill = lambda x, m: np.nan_to_num(x); assert any('filled with something else' in v for v in F.missing_values(S, X, 0, None, names)[1]); F.fill = keep[1]


def test_no_future_data():
    w = world(); a = (w['S'], w['X'], w['fam'], w['H']); R = {'d': [w['old0'], w['old1']]}
    n = [len(r['trig']['T1']['purchases']) for r in R['d']]; fake = copy.deepcopy(R); fake['d'][n.index(min(n))]['trig']['T1']['purchases'] = []
    c = F.choose_future_streams(fake); assert c['purchases'][1] == n.index(max(n)) and c['none'][1] == n.index(min(n))
    for t in F.FUTURE:
        r = F.future_test(*a, 0, 1, t, *w['new0'], seed=SEED, rf_kw=RF); assert all(x['ok'] for x in r['rows']) and len(r['rows']) == 10 and sum(x['changed_later'] for x in r['rows']) >= 8, r
    # a trigger and a model that look ahead must be caught
    keep = runner.run_trigger, runner.warmup_medians
    def ahead(ref, windows, tau, *b, **k): return keep[0](ref, [*windows[1:], windows[-1]], tau, *b, **k)
    runner.run_trigger = ahead
    try:
        new, win = F.repeat_stream(*a, 0, w['plan'][0], seed=SEED, rf_kw=RF); r = F.future_test(*a, 0, 1, 14, new, win, seed=SEED, rf_kw=RF); assert not all(x['ok'] for x in r['rows'])
    finally: runner.run_trigger = keep[0]
    P = runner.run_policy
    def leak(policy, Xw, yw, det0, warm_X, warm_y, **k):          # the warm-up model has seen the last window
        return P(policy, Xw, yw, runner.Detector(np.concatenate([warm_X, Xw[-1]]), np.concatenate([warm_y, yw[-1]]), k['rf_kw'], med=k['med']), warm_X, warm_y, **k)
    runner.run_policy = leak
    try:
        new, win = F.repeat_stream(*a, 0, w['plan'][0], seed=SEED, rf_kw=RF); r = F.future_test(*a, 0, 1, 14, new, win, seed=SEED, rf_kw=RF); assert not next(x for x in r['rows'] if x['run'] == 'T1:frozen')['ok']
    finally: runner.run_policy = P


def test_tables():
    w = world(); R = {'d': [w['new0'][0], w['new1'][0]]}; T = F.window_table({('d', s): w[f'new{s}'][1] for s in (0, 1)}); assert len(T) == 2 * 11 * 30 and (T[['tp', 'fp', 'fn', 'tn']].sum(axis=1) == 2_000).all()
    Z = F.score_table(R); assert len(Z) == 2 * 3 * 30 and Z.alarm.sum() == sum(len(v['fires']) for r in R['d'] for v in r['trig'].values()) and len(F.threshold_table(R)) == 6


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'): f(); print('ok', n, flush=True)
    print('all tests passed')
