"""Checks for src/paper2/stats.py (run: python -m pytest tests/test_stats.py, or python tests/test_stats.py)."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paper2.stats import _null_cdf, hodges_lehmann_exact, signed_rank_exact  # noqa: E402


def test_signed_rank_matches_scipy_without_ties():
    rng = np.random.default_rng(0)
    for _ in range(300):
        d = rng.normal(0.3, 1, 8)
        for a in ('greater', 'less', 'two-sided'):
            assert abs(signed_rank_exact(d, a)['p'] - wilcoxon(d, alternative=a, method='exact').pvalue) < 1e-12


def test_zero_rule_and_floor():
    r = signed_rank_exact([1, 1, 2, 0, -1, 3, 0, 2])
    assert r['n_nonzero'] == 6 and r['n_zero'] == 2 and r['p_floor'] == 1 / 64
    assert signed_rank_exact([0, 0, 0])['p'] == 1.0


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
        r = hodges_lehmann_exact(d); lo, hi = r['ci']; alpha = 1 - r['coverage']
        for mu in np.linspace(d.min() - 1, d.max() + 1, 300):
            if min(abs(mu - lo), abs(mu - hi)) < 1e-9:
                continue
            accepted = wilcoxon(d - mu, alternative='two-sided', method='exact').pvalue > alpha + 1e-9
            assert accepted == (lo < mu < hi)


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f(); print('ok', name)
