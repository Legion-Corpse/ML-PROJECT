import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from cascade_shift.cascade import metrics as M
from cascade_shift.cascade import simulate as S
from cascade_shift.synthetic import SyntheticShift, sample


def _random_set(n=400, seed=0):
    rng = np.random.default_rng(seed)
    s = (rng.random(n) < 0.5).astype(int)
    l = np.where(s == 1, rng.random(n) < 0.9, rng.random(n) < 0.5).astype(int)
    v = rng.normal(size=n) + 1.5 * (l - s)  # informative but imperfect escalation score
    return s, l, v


@pytest.fixture(scope="module")
def shifted():
    """Probe fitted on source, applied to a source test set and a strongly shifted target set."""
    train = sample(4000, 0.0, seed=1)
    probe = LogisticRegression(max_iter=2000).fit(train["h"], train["s"])

    def score(d):
        return d["s"], d["l"], 1 - probe.predict_proba(d["h"])[:, 1]

    calib = score(sample(3000, 0.0, seed=2))
    t_s = S.best_threshold(*calib, lam=0.2)
    return score(sample(3000, 0.0, seed=3)), score(sample(3000, 1.0, seed=4)), t_s


# ---------------------------------------------------------------- simulate


def test_frontier_endpoints_and_oracle_dominance():
    s, l, v = _random_set()
    r, a = S.frontier(s, l, v)
    assert a[0] == pytest.approx(s.mean()) and a[-1] == pytest.approx(l.mean())
    _, a_orc = S.oracle_frontier(s, l)
    assert np.all(a_orc >= a - 1e-12)
    # oracle formula: a_s + min(r, p01) - max(0, r - (1 - p10)) at the realised grid
    p01, p10 = np.mean((s == 0) & (l == 1)), np.mean((s == 1) & (l == 0))
    assert np.allclose(a_orc, s.mean() + np.minimum(r, p01) - np.maximum(0, r - (1 - p10)))


def test_best_threshold_matches_brute_force():
    for seed in range(5):
        s, l, v = _random_set(n=200, seed=seed)
        v = np.round(v, 1)  # create ties
        for lam in (0.0, 0.1, 0.3, 0.7):
            t = S.best_threshold(s, l, v, lam)
            cands = np.concatenate([[-np.inf, np.inf], np.unique(v)])
            brute = max(S.utility(s, l, v, c, lam) for c in cands)
            assert S.utility(s, l, v, t, lam) == pytest.approx(brute)


def test_trivial_thresholds_reproduce_reference_policies():
    s, l, v = _random_set()
    lam = 0.2
    triv, orc = S.utility_refs(s, l, lam)
    assert triv == pytest.approx(max(S.utility(s, l, v, np.inf, lam), S.utility(s, l, v, -np.inf, lam)))
    assert S.u_star(s, l, v, lam, crossfit=False) <= orc + 1e-12
    assert S.u_star(s, l, l - s, lam, crossfit=False) == pytest.approx(orc)  # oracle score attains U_orc


def test_budget_threshold_hits_budget():
    v = np.random.default_rng(0).normal(size=10_000)
    for b in (0.2, 0.4):
        assert S.escalation_rate(v, S.budget_threshold(v, b)) == pytest.approx(b, abs=1e-3)
    assert S.escalation_rate(v, S.budget_threshold(v, 0)) == 0
    assert S.escalation_rate(v, S.budget_threshold(v, 1)) == 1


def test_crossfit_is_not_above_insample():
    s, l, v = _random_set(n=600)
    assert S.u_star(s, l, v, 0.2, crossfit=True) <= S.u_star(s, l, v, 0.2) + 1e-12


def test_ttr_nonnegative_but_heldout_adaptation_gain_can_be_negative():
    # two queries: (s, l, v) = (0, 1, 0.9) and (1, 0, 0.1); thresholds learned on one fail on the other
    s, l, v = np.array([0, 1]), np.array([1, 0]), np.array([0.9, 0.1])
    assert M.ttr(s, l, v, np.inf, 0.2) >= 0
    assert S.adaptation_gain(s, l, v, np.inf, 0.2, n_repeats=1) < 0


# ---------------------------------------------------------------- frontier metrics


def test_nrq_is_one_for_oracle_and_near_zero_for_random():
    s, l, _ = _random_set(n=5000)
    assert M.nrq(s, l, l - s) == pytest.approx(1.0)
    noise = np.random.default_rng(1).normal(size=len(s))
    assert abs(M.nrq(s, l, noise)) < 0.1


def test_apgr_nan_without_gap_and_fda_zero_on_same_set():
    s, l, v = _random_set()
    assert np.isnan(M.apgr(s, s, v))
    assert M.fda((s, l, v), (s, l, v)) == 0.0


# ---------------------------------------------------------------- decomposition


@pytest.mark.parametrize("order", ["shapley", "source", "target"])
def test_decomposition_is_exact(shifted, order):
    src, tgt, t_s = shifted
    d = M.decompose(src, tgt, t_s, lam=0.2, order=order)
    assert d.residual == pytest.approx(0.0, abs=1e-12)
    assert d.cap_complementarity + d.ranking == pytest.approx(d.routing_gain_change, abs=1e-12)
    assert d.total == pytest.approx(d.cap_marginal + d.cap_complementarity + d.ranking + d.transport, abs=1e-12)


def test_decomposition_on_same_distribution_is_zero():
    s, l, v = _random_set()
    d = M.decompose((s, l, v), (s, l, v), t_src=0.0, lam=0.2)
    for x in (d.total, d.cap_marginal, d.cap_complementarity, d.ranking, d.transport):
        assert x == pytest.approx(0.0, abs=1e-12)


def test_shift_hurts_ranking_and_capability_in_synthetic_world(shifted):
    src, tgt, t_s = shifted
    d = M.decompose(src, tgt, t_s, lam=0.2)
    assert d.total > 0
    assert d.cap_marginal > 0  # target queries are harder
    assert d.eta_tgt < d.eta_src  # rotated difficulty direction: probe ranks worse
    assert M.auroc(tgt[0], -tgt[2]) < M.auroc(src[0], -src[2])


def test_no_headroom_gives_nan_split():
    s = np.ones(50, dtype=int)
    l = np.ones(50, dtype=int)
    v = np.linspace(0, 1, 50)
    d = M.decompose((s, l, v), (s, l, v), 0.5, lam=0.2)
    assert np.isnan(d.ranking) and np.isnan(d.cap_complementarity) and d.routing_gain_change == 0


# ---------------------------------------------------------------- probe metrics, SRE, bootstrap


def test_ece_and_brier():
    y = np.array([1, 0, 1, 0])
    assert M.ece(y, np.array([1.0, 0.0, 1.0, 0.0])) == 0.0
    assert M.ece(y, np.full(4, 0.5)) == pytest.approx(0.0)
    assert M.ece(np.ones(4), np.full(4, 0.5)) == pytest.approx(0.5)
    assert M.brier(y, np.full(4, 0.5)) == pytest.approx(0.25)


def test_escalation_prf():
    s = np.array([0, 0, 1, 1, 0])
    l = np.array([1, 1, 1, 0, 0])
    v = np.array([0.9, 0.1, 0.8, 0.0, 0.0])
    prf = M.escalation_prf(s, l, v, t=0.5)
    assert prf["precision"] == pytest.approx(0.5) and prf["recall"] == pytest.approx(0.5)
    zero = M.escalation_prf(s, l, np.array([0.0, 0.0, 0.9, 0.0, 0.0]), t=0.5)  # escalates only a non-fixable query
    assert zero["precision"] == 0 and zero["recall"] == 0 and zero["f1"] == 0
    assert np.isnan(M.escalation_prf(s, l, v, t=1.0)["f1"])  # no escalations: precision undefined


def test_sre_safe_for_good_probe_and_not_for_trivial_one():
    s, l, v = _random_set(n=3000)
    t = S.best_threshold(s, l, v, 0.2)
    assert M.sre_safe(s, l, v, t, 0.2, n_boot=200)
    assert not M.sre_safe(s, l, v, np.inf, 0.2, n_boot=200)  # never-escalate has margin <= 0


def test_bootstrap_ci_brackets_point():
    x = np.random.default_rng(0).normal(size=500)
    point, lo, hi = M.bootstrap_ci(np.mean, x, n_boot=300)
    assert lo < point < hi


def test_synthetic_sampler_is_deterministic():
    a, b = sample(100, 0.5, seed=7), sample(100, 0.5, seed=7)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert sample(1000, 1.0, seed=0, cfg=SyntheticShift())["domain"].all()


def test_cv_auroc_probe_recovers_signal_and_handles_constant_labels():
    from cascade_shift.probes.linear import cv_auroc

    d = sample(2000, 0.0, seed=5)
    ceiling = M.auroc(d["s"], -d["difficulty"])  # noiseless latent difficulty: an upper bound
    probe = cv_auroc(d["h"], d["s"], pca_dim=16)
    assert 0.65 < probe < ceiling
    assert np.isnan(cv_auroc(d["h"], np.zeros(len(d["s"]))))
