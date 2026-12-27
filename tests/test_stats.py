"""Checks for src/paper2/stats.py (run: python -m pytest tests/test_stats.py, or python tests/test_stats.py)."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paper2.stats import _null_cdf, cost_differences, hodges_lehmann_exact, signed_rank_exact  # noqa: E402


def test_signed_rank_matches_scipy_without_ties():
    rng = np.random.default_rng(0)
    for _ in range(300):
        d = rng.normal(0.3, 1, 8)
        for a in ('greater', 'less', 'two-sided'):
            assert abs(signed_rank_exact(d, a)['p'] - wilcoxon(d, alternative=a, method='exact').pvalue) < 1e-12


def test_zero_rule_and_floor():
    r = signed_rank_exact([1, 1, 2, 0, -1, 3, 0, 2])
    assert r['n'] == 8 and r['m'] == 6 and r['n_zero'] == 2 and r['p_floor'] == 1 / 64
    assert signed_rank_exact([0, 0, 0])['p'] == 1.0
    assert signed_rank_exact([])['p'] is None


def test_floors_by_direction():
    # Sandesh's review check: all-positive data reach exactly the floor, which is doubled for two-sided tests
    for m in (8, 7, 6, 5, 0):
        d = [1] * m + [0] * (8 - m)
        for alt, mult in (('greater', 1), ('two-sided', 2)):
            r = signed_rank_exact(d, alternative=alt)
            expected = min(1, mult / 2 ** m)
            assert r['p_floor'] == expected and r['p'] == expected, (m, alt, r)


def test_float_ties_preserved():
    # Sandesh's review example: dataset totals 1, 2, 3, 4, -5, 5, 6, 7 must give p = 11/256 (W+ = 30.5)
    triggered = np.full((8, 5), 10, dtype=np.int64)
    triggered[:, 0] = [10, 10, 10, 10, 23, 5, 10, 10]
    periodic = triggered.copy(); periodic[:, 0] += [1, 2, 3, 4, -5, 5, 6, 7]
    early = (periodic / 60000 - triggered / 60000).mean(axis=1)          # divide first (float noise)
    exact = cost_differences({i: [int(x) for x in periodic[i]] for i in range(8)},
                             {i: [int(x) for x in triggered[i]] for i in range(8)})
    nums = (periodic - triggered).sum(axis=1)
    for d in (list(exact.values()), [int(x) for x in nums], nums / 300000, early):
        r = signed_rank_exact(d)
        assert r['p'] == 11 / 256 and r['w_plus'] == 30.5, r


def test_nonfinite_rejected():
    for bad in ([1, 2, np.nan], [1, np.inf]):
        try:
            signed_rank_exact(bad)
        except ValueError:
            continue
        raise AssertionError('non-finite input reached the test')
    try:
        hodges_lehmann_exact([1.0, np.nan])
    except ValueError:
        pass
    else:
        raise AssertionError('non-finite input reached the HL interval')


def test_hl_keeps_zeros():
    r = hodges_lehmann_exact([1] * 5 + [0] * 3)
    assert r['n'] == 8 and r['ci'] is not None and abs(r['reference_coverage'] - 0.9609375) < 1e-12
    assert signed_rank_exact([1] * 5 + [0] * 3, 'two-sided')['p_floor'] == 0.0625


def test_critical_values_match_tables():
    # two-sided 0.05 critical values of the signed-rank statistic: n=6 -> 0, n=8 -> 3, n=10 -> 8
    for n, t in ((6, 0), (8, 3), (10, 8)):
        c = _null_cdf(n)
        assert c[t] <= 0.025 < c[t + 1]


def test_hl_ci_unavailable_for_small_n():
    assert hodges_lehmann_exact(np.arange(5.0))['ci'] is None
    assert hodges_lehmann_exact(np.arange(6.0))['ci'] is not None


def test_hl_ci_equals_test_inversion():
    # the CI is the set of shifts mu that the exact two-sided test does not reject at level 1 - coverage
    rng = np.random.default_rng(1)
    for _ in range(100):
        d = rng.normal(0.5, 1, 8)
        r = hodges_lehmann_exact(d); lo, hi = r['ci']; alpha = 1 - r['reference_coverage']
        for mu in np.linspace(d.min() - 1, d.max() + 1, 300):
            if min(abs(mu - lo), abs(mu - hi)) < 1e-9:
                continue
            accepted = wilcoxon(d - mu, alternative='two-sided', method='exact').pvalue > alpha + 1e-9
            assert accepted == (lo < mu < hi)


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f(); print('ok', name)
