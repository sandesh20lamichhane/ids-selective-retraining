"""Tests for src/paper2/main47.py (notebook 47). Run: python tests/test_main47.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from src.paper2 import main47 as Q
from src.paper2.triggers import per_feature_ks, run_trigger

rng = np.random.default_rng(0)


def test_ks_equals_frozen_function():
    for _ in range(20):
        a = np.round(rng.normal(size=(500, 6)), 1); b = np.round(rng.normal(rng.random(), 1, (200, 6)), 1)
        a[:, 0] = b[:, 0] = 3.0; a[:, 1] = 1.0
        assert np.array_equal(Q.ks_sorted(Q.sort_cols(a), Q.sort_cols(b)), per_feature_ks(a, b))


def test_replay_equals_frozen_trigger():
    n_fires = 0
    for i in range(15):
        ref = rng.normal(size=(800, 5)); W = [rng.normal(0.25 * (t > 9) * rng.random(), 1, (200, 5)) for t in range(30)]
        R = Q.Replay(Q.sort_cols(ref), [Q.sort_cols(w) for w in W])
        for k in (1, 2):
            tau = 0.075
            a, b = R.run(tau, k), run_trigger(ref, W, tau, 'T1', k_persist=k, n_purchases=5, last_purchase_window=28)
            assert a['fires'] == b['fires'] and a['purchases'] == b['purchases'] and np.array_equal(a['scores'], b['scores'])
            n_fires += len(a['fires'])
    assert n_fires > 20


def test_categories():
    s = np.full(30, 0.10); s[3] = 0.12
    assert Q.category(s, 0.2, [], []) == 'score'
    x = s.copy(); x[12] = 0.25; assert Q.category(x, 0.2, [], []) == 'persistence'
    x = s.copy(); x[12:14] = 0.15; assert Q.category(x, 0.2, [], []) == 'threshold'
    x = s.copy(); x[12] = x[14] = 0.15; assert Q.category(x, 0.2, [], []) == 'score'
    x = s.copy(); x[19:21] = 0.15; assert Q.category(x, 0.2, [], []) == 'score'      # one window in each event
    x = s.copy(); x[3] = 0.3; assert Q.category(x, 0.4, [], []) == 'score'
    assert Q.category(s, 0.2, [29], []) == 'late' and Q.category(s, 0.2, [12], [12]) == 'active'


def test_single_feature_signal():
    r = np.full((30, 3), 0.1); c = r.copy()
    r[11:13, 0] = 0.3                       # real only, two in a row
    r[14:16, 1] = 0.3; c[14:16, 1] = 0.3    # both: not specific
    r[12, 2] = 0.3                          # one window only
    c[22:24, 2] = 0.3                       # control only, event B
    assert Q.single_feature_signal(r, c, Q.EVENTS['A']) == (1, 0)
    assert Q.single_feature_signal(r, c, Q.EVENTS['B']) == (0, 1)


def test_persistence_accounting():
    rows = []
    for s, (r1, c1, q1) in enumerate([(True, False, 0), (True, True, 2), (False, True, 0), (False, False, 1)]):
        for k in (2, 1):
            for e in 'AB':
                on = k == 1 and e == 'A'
                rows.append(dict(dataset='d', stream=s, multiplier=1.0, persistence=k, event=e, real=on and r1, alarm_in_degraded=on and r1 and s == 0,
                                 control=on and c1, quiet_fires=q1 if on else 0))
    P = pd.DataFrame(rows); g = Q.persistence_gain(P)
    assert (g['real_gained'], g['control_gained'], g['real_gained_specific'], g['real_gained_also_control'],
            g['control_gained_only'], g['extra_quiet_fires']) == (2, 2, 1, 1, 1, 3)
    assert g['extra_quiet_fires_per_100'] == 7.5 and g['reading'].startswith('no evidence')
    T = Q.persistence_table(P).set_index('persistence')
    assert T.loc[1, 'real'] == 2 and T.loc[1, 'real_only'] == 1 and T.loc[2, 'real'] == 0 and T.loc[1, 'events'] == 8
    assert T.loc[1, 'missed'] == 6 and T.loc[1, 'alarm_in_degraded'] == 1


def test_prevalence_reading():
    mk = lambda tau, d: dict(tau=tau, fixed_scores=[0.1] * 10 + [d] * 20, purchases=[])
    T, C = Q.prevalence_table({('d', 0): {.02: mk(.2, .11), .05: mk(.22, .12), .1: mk(.25, .13)},
                               ('d', 1): {.02: mk(.2, .11), .05: mk(.2, .15), .1: mk(.21, .19)}}, {('d', 0)})
    assert C.reading.tolist() == ['threshold kept pace', 'score gained on the threshold'] and len(T) == 6
    assert abs(T.headroom.iloc[0] - .09) < 1e-12


def test_episodes():
    rec = [1.0] * 30
    for t in (0, 10, 11, 12, 20, 29): rec[t] = 0.5
    assert Q.episodes(rec) == [(0, 0), (10, 12), (20, 20), (29, 29)]
    E, T = Q.episode_table({'d': [dict(stream=0, purchases=[14], frozen_recall=rec), dict(stream=1, purchases=[], frozen_recall=rec)]})
    assert E[E.stream == 0].answered.tolist() == [True, True, False, False] and E.delay.iloc[1] == 4
    assert T.degraded_without_later_purchase.tolist() == [2, 6] and T.longest_episode.tolist() == [3, 3]


def test_dilution():
    c = np.full((30, 40), 0.1); r = c.copy(); r[12:14, 0] = 0.9; r[12:14, 1:] = 0.09     # one strong feature, mean flat-ish
    r[12:14, 5:] = 0.07
    D = Q.dilution_table({'d': [dict(stream=0, purchases=[], ks_real=r, ks_control=c)]})
    T, reading = Q.dilution_summary(D)
    assert T.net['max'] == 1 and T.net['mean'] == 0 and reading == 'dilution supported'
    assert abs(Q.summaries(r)['max'][12] - .9) < 1e-12


if __name__ == '__main__':
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(); n += 1; print('ok', k)
    print(f'{n} tests passed')
