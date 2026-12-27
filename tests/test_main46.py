"""Tests for src/paper2/main46.py (notebook 46 helpers). Run: python tests/test_main46.py"""
import sys
from fractions import Fraction
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from fake_streams import make
from src.paper2 import main46 as R
from src.paper2.runner import assemble

X, F, S = make(0, short_b3=1_511)


def test_rule_drops_only_the_short_stream():
    ex, T, kept = R.prevalence_plan(S, F)
    assert kept == [0, 1, 2, 4], kept
    bad = T[~T.fits]
    assert len(bad) == 1 and bad.iloc[0].family == 'b3' and bad.iloc[0].rows_available == 1_511 and bad.iloc[0].level == 0.10
    assert 3 not in ex[0.10] and 3 in ex[0.02]


def test_failed_stream_takes_nothing_and_no_reuse():
    ex, T, kept = R.prevalence_plan(S, F)
    used = set(S.row.tolist())
    allr = np.concatenate([r for s in ex[0.10].values() for r in s.values() if len(r)])
    assert len(set(allr.tolist())) == len(allr) and not (set(allr.tolist()) & used)
    # seen family: 4 kept streams x 10 quiet windows x 100 extra rows
    assert int((F[allr] == 'seen').sum()) == 4 * 1_000


def test_stream_at_levels():
    ex, T, kept = R.prevalence_plan(S, F)
    for s in (0, 4):
        _, spare = R.benign_slice(S, F, s)
        A5, rows5 = R.stream_at(S, X, F, s, 0.05, ex, spare)
        A0 = assemble(S, X, F, s)
        assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(A5['Xw'], A0['Xw']))
        ss = S[S.stream == s]
        assert all(np.array_equal(rows5[t], ss[ss.window == t].row.to_numpy()) for t in range(30))
        for p, n_att in ((0.02, 40), (0.10, 200)):
            A, rows = R.stream_at(S, X, F, s, p, ex, spare)
            assert all(len(w) == 2_000 for w in A['Xw']) and all(int(y.sum()) == n_att for y in A['yw'])
            # attack rows keep the window's family; the 2% benign extras come from the stream's own slice
            for t in range(30):
                fam_t = set(F[rows[t]]) - {'benign'}
                assert fam_t == set(ss[ss.window == t].family) - {'benign'}
            if p == 0.02:
                extra_b = set(np.concatenate(rows).tolist()) - set(ss.row.tolist())
                assert extra_b <= set(spare[:1_800].tolist()) and len(extra_b) == 1_800
            np.testing.assert_array_equal(A['warm_X'], A0['warm_X'])


def test_counts_recovered_exactly():
    rec = dict(all_miss_per_1k_attack=1e3 * 123 / 3000, all_fa_per_10k_benign=1e4 * 457 / 57000, all_num=10 * 123 + 457)
    assert R.counts_from_rates(rec, 3000, 57000) == (123, 457)
    rec['all_num'] += 1
    try:
        R.counts_from_rates(rec, 3000, 57000); raise SystemExit('mismatch not caught')
    except AssertionError:
        pass


def test_costs_and_reading():
    mk = lambda num, fn, fp: dict(all_num=num, all_n=60_000, all_fn=fn, all_fp=fp)
    Rr = {f'd{i}': [dict(policies={'T1:periodic': mk(10 * (5 + i) + 7, 5 + i, 7), 'T1:triggered': mk(10 * 5 + 7, 5, 7)})]
          for i in range(8)}
    d, base = R.h1_diffs(Rr)
    assert d['d3'] == Fraction(30, 60_000)
    d1, _ = R.h1_diffs(Rr, fn_weight=1); d100, _ = R.h1_diffs(Rr, fn_weight=100)
    assert d1['d3'] == Fraction(3, 60_000) and d100['d3'] == Fraction(300, 60_000)
    row = R.h1_row('x', d, base)
    assert row['m'] == 7 and row['p'] == 2 ** -7 and row['reading'].startswith('differs')
    zero = {k: Fraction(0) for k in d}
    row0 = R.h1_row('z', zero, base)
    assert row0['p'] == 1.0 and row0['reading'] == 'consistent with notebook 45'


if __name__ == '__main__':
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(); n += 1; print('ok', k)
    print(f'{n} tests passed')
