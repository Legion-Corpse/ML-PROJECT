"""Linear probes on hidden-state features (METHODOLOGY §3).

Phase 0 provides the correctness probe and a cross-validated AUROC used by the pilot gate G3.
The benefit (joint-outcome) probe and the layer x pooling sweep are added in Phase 3.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from cascade_shift.cascade.metrics import auroc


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
