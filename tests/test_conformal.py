import numpy as np

from cascade_shift.cascade.conformal import crc_threshold, missed_fix_rate


def test_threshold_respects_adjusted_risk():
    rng = np.random.default_rng(0)
    s, l, v = rng.integers(0, 2, 400), rng.integers(0, 2, 400), rng.random(400)
    for eps in (0.02, 0.05, 0.1):
        t = crc_threshold(s, l, v, eps)
        assert (len(v) * missed_fix_rate(s, l, v, t) + 1) / (len(v) + 1) <= eps
        # the next larger achievable threshold would break the bound (t is the largest valid one)
        higher = np.sort(v[v > t])
        if len(higher):
            assert (len(v) * missed_fix_rate(s, l, v, higher[0]) + 1) / (len(v) + 1) > eps


def test_tiny_budget_escalates_everything():
    assert crc_threshold([0, 0], [1, 1], [0.1, 0.2], eps=0.2) == -np.inf


def test_coverage_on_fresh_data():
    rng = np.random.default_rng(1)
    risks = []
    for _ in range(300):
        s, l, v = rng.integers(0, 2, 200), rng.integers(0, 2, 200), rng.random(200)
        t = crc_threshold(s[:100], l[:100], v[:100], 0.1)
        risks.append(missed_fix_rate(s[100:], l[100:], v[100:], t))
    assert np.mean(risks) <= 0.1 + 0.01
