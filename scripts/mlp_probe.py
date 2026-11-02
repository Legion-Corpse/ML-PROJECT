"""One-hidden-layer MLP probes (extended scope) and their routing under shift.

    python scripts/mlp_probe.py --analysis runs/analysis --features-root runs/small --out results

For each family and target (correctness, benefit) an MLP with 256 ReLU units is trained on the same
layer and pooling as the selected linear probe, on standardised probe-train features. The L2 penalty is
chosen from {1e-4, 1e-3, 1e-2, 1e-1} by probe-validation log-loss; training uses Adam with early
stopping on an internal 10% split. The MLP and linear scores are then compared on the drawn mixtures
(seeds 0-4, alpha in {0, 0.1, ..., 1}, headline lambda). Writes `mlp_selection.csv` and `mlp_points.csv`.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier

from cascade_shift.analysis import HEADLINE_LAMBDA, load_family, router_points, source_mask
from cascade_shift.cascade.metrics import auroc
from cascade_shift.config import PAIRS
from cascade_shift.io import load_all_features
from cascade_shift.probes.linear import HELPS, HURTS, POOLINGS, probe_labels, standardise

ALPHA_GRID = (1e-4, 1e-3, 1e-2, 1e-1)


def mlp_score(model, Z, target):
    p = np.zeros((len(Z), 2 if target == "correctness" else 4))
    p[:, model.classes_.astype(int)] = model.predict_proba(Z)
    return 1 - p[:, 1] if target == "correctness" else p[:, HELPS] - p[:, HURTS]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", type=Path, required=True)
    ap.add_argument("--features-root", type=Path, required=True)
    ap.add_argument("--pair", choices=sorted(PAIRS), default="qwen05")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    lam = HEADLINE_LAMBDA
    sel_rows, points = [], []
    for fam in ("A", "B"):
        df, V, head = load_family(args.analysis, fam)
        S, L = df["s"].to_numpy(), df["l"].to_numpy()
        feats, _ = load_all_features(args.features_root, args.pair, df["qid"])
        tr, va = source_mask(df, fam, "probe_train"), source_mask(df, fam, "probe_val")
        scores = {}
        for target in ("correctness", "benefit"):
            h = head.loc[target]
            Z = standardise(feats[:, int(h.layer_idx), POOLINGS.index(h.pooling), :].astype(np.float32), tr)
            y = probe_labels(S, L, target)
            best = None
            for a in ALPHA_GRID:
                m = MLPClassifier((256,), alpha=a, early_stopping=True, validation_fraction=0.1, max_iter=200,
                                  random_state=0)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    m.fit(Z[tr], y[tr])
                n_cls = 2 if target == "correctness" else 4
                p = np.zeros((va.sum(), n_cls))
                p[:, m.classes_.astype(int)] = m.predict_proba(Z[va])
                p = np.clip(p, 1e-12, 1)
                loss = log_loss(y[va], p / p.sum(1, keepdims=True), labels=list(range(n_cls)))
                if best is None or loss < best[1]:
                    best = (a, loss, m)
            v = mlp_score(best[2], Z, target)
            own = (1 - S[va]) if target == "correctness" else (y[va] == HELPS).astype(int)
            sel_rows.append(dict(family=fam, target=target, layer=int(h.layer), pooling=h.pooling, alpha_l2=best[0],
                                 val_logloss=best[1], val_auroc_own=auroc(own, v[va]),
                                 linear_val_auroc_own=float(h.val_auroc_own)))
            scores[f"mlp-{target}"] = v
            scores[f"linear-{target}"] = V[target]
            print(sel_rows[-1], flush=True)
        del feats
        for router, v in scores.items():
            points += router_points(df, fam, router, v, lam)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sel_rows).to_csv(args.out / "mlp_selection.csv", index=False)
    pd.DataFrame(points).to_csv(args.out / "mlp_points.csv", index=False)


if __name__ == "__main__":
    main()
