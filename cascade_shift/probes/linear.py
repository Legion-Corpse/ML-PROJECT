"""Linear probes on hidden-state features (methodology C.3, D.3).

Correctness probe: binary logistic regression for P(s = 1 | z); escalation score v = 1 - P(s = 1 | z).
Benefit probe: four-class logistic regression over the joint outcome (s, l); v = p01 - p10.
Features are standardised with probe-train statistics; C is chosen by probe-validation log-loss.
"""

from __future__ import annotations

import copy
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from cascade_shift.cascade.metrics import auroc
from cascade_shift.config import POOLINGS  # noqa: F401  (feature axis 2; re-exported for the scripts)

C_GRID: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
# joint-outcome classes, indexed by outcome_class
OUTCOMES: tuple[tuple[int, int], ...] = ((1, 1), (1, 0), (0, 1), (0, 0))
HELPS, HURTS = 2, 1


def outcome_class(s, l) -> np.ndarray:
    """Index into OUTCOMES: 0 = (1,1), 1 = (1,0), 2 = (0,1), 3 = (0,0)."""
    s, l = np.asarray(s).astype(int), np.asarray(l).astype(int)
    return np.where(s == 1, np.where(l == 1, 0, 1), np.where(l == 1, 2, 3))


def make_probe(C: float = 1.0, pca_dim: int | None = None, seed: int = 0) -> Pipeline:
    steps = [StandardScaler()]
    if pca_dim:
        steps.append(PCA(n_components=pca_dim, random_state=seed))
    steps.append(LogisticRegression(C=C, max_iter=2000))
    return make_pipeline(*steps)


def cv_auroc(X, y, folds: int = 5, C: float = 1.0, pca_dim: int | None = 64, seed: int = 0) -> float:
    """Out-of-fold AUROC of a correctness probe (pilot gate G3)."""
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).astype(int)
    if y.min() == y.max():
        return float("nan")
    pca_dim = min(pca_dim, X.shape[1], int(len(y) * (folds - 1) / folds) - 1) if pca_dim else None
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        probe = make_probe(C, pca_dim, seed).fit(X[tr], y[tr])
        oof[te] = probe.predict_proba(X[te])[:, 1]
    return auroc(y, oof)


def standardise(X: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Standardise columns with the mean and standard deviation of the `train` rows only (B.4 step 10)."""
    mu = X[train].mean(0)
    sd = X[train].std(0)
    return ((X - mu) / np.where(sd > 0, sd, 1)).astype(np.float32)


def fit_logreg(Z, y, C: float, sample_weight=None) -> LogisticRegression:
    """L2 logistic regression on already standardised features (multinomial when y has > 2 classes)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return LogisticRegression(C=C, max_iter=1000, tol=1e-4).fit(Z, y, sample_weight=sample_weight)


def class_proba(model: LogisticRegression, Z, n_classes: int) -> np.ndarray:
    """Probabilities for classes 0..n_classes-1; a class absent from training gets probability zero."""
    p = np.zeros((len(Z), n_classes))
    p[:, model.classes_.astype(int)] = model.predict_proba(Z)
    return p


def escalation_score(model: LogisticRegression, Z, target: str) -> np.ndarray:
    """v(x): 1 - P(s=1) for the correctness probe, p01 - p10 for the benefit probe."""
    if target == "correctness":
        return 1.0 - class_proba(model, Z, 2)[:, 1]
    if target == "benefit":
        p = class_proba(model, Z, 4)
        return p[:, HELPS] - p[:, HURTS]
    raise ValueError(f"unknown target {target!r}")


def probe_labels(s, l, target: str) -> np.ndarray:
    return np.asarray(s).astype(int) if target == "correctness" else outcome_class(s, l)


def select_C(Z_tr, y_tr, Z_val, y_val, grid=C_GRID) -> tuple[float, LogisticRegression, list[float]]:
    """C with the lowest probe-validation log-loss (methodology D.3); returns (C, model, losses)."""
    n_classes = int(max(y_tr.max(), y_val.max())) + 1
    best, losses = None, []
    # the grid is fitted as a regularisation path, each fit warm-started from the previous (stronger
    # penalty) solution: the problem is convex, so this changes the run time, not the optimum
    path = LogisticRegression(max_iter=1000, tol=1e-4, warm_start=True)
    for C in sorted(grid):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            path.set_params(C=C).fit(Z_tr, y_tr)
        p = np.clip(class_proba(path, Z_val, n_classes), 1e-12, 1)
        loss = log_loss(y_val, p / p.sum(1, keepdims=True), labels=list(range(n_classes)))
        losses.append(loss)
        if best is None or loss < best[2]:
            best = (C, copy.deepcopy(path), loss)
    return best[0], best[1], losses
