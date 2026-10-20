import numpy as np

from cascade_shift.cascade.simulate import best_threshold
from cascade_shift.probes.linear import (
    HELPS,
    HURTS,
    escalation_score,
    fit_logreg,
    outcome_class,
    probe_labels,
    select_C,
    standardise,
)


def _data(n=600, d=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    s = (X[:, 0] + 0.5 * rng.normal(size=n) > 0).astype(int)
    l = np.where(s == 1, (rng.random(n) > 0.1).astype(int), (X[:, 1] > 0).astype(int))
    return X, s, l


def test_outcome_class_indices():
    assert outcome_class([1, 1, 0, 0], [1, 0, 1, 0]).tolist() == [0, HURTS, HELPS, 3]


def test_standardise_uses_train_rows_only():
    X = np.array([[0.0], [2.0], [100.0]])
    Z = standardise(X, np.array([True, True, False]))
    assert np.allclose(Z[:2, 0], [-1, 1]) and np.isclose(Z[2, 0], 99)


def test_correctness_probe_ranks_errors():
    X, s, l = _data()
    Z = standardise(X, np.ones(len(X), bool))
    C, model, losses = select_C(Z[:400], s[:400], Z[400:], s[400:])
    assert len(losses) == 6 and min(losses) == losses[[1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0].index(C)]
    v = escalation_score(model, Z[400:], "correctness")
    assert v[s[400:] == 0].mean() > v[s[400:] == 1].mean()


def test_benefit_score_with_missing_class_is_p01():
    X, s, l = _data()
    l = np.where(s == 1, 1, l)  # no (1, 0) outcomes: the harmful class is absent from training
    y = probe_labels(s, l, "benefit")
    assert HURTS not in set(y)
    model = fit_logreg(X, y, 1.0)
    v = escalation_score(model, X, "benefit")
    p = model.predict_proba(X)
    assert np.allclose(v, p[:, list(model.classes_).index(HELPS)])


def test_weighted_threshold_matches_duplication():
    rng = np.random.default_rng(3)
    s, l, v = rng.integers(0, 2, 200), rng.integers(0, 2, 200), rng.random(200)
    assert best_threshold(s, l, v, 0.2, w=np.ones(200)) == best_threshold(s, l, v, 0.2)
    w = rng.integers(1, 4, 200)
    rep = np.repeat(np.arange(200), w)
    assert best_threshold(s, l, v, 0.2, w=w) == best_threshold(s[rep], l[rep], v[rep], 0.2)
