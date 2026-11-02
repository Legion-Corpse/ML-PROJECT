"""Train correctness and benefit probes for every layer x pooling, per family, and score every row.

    python scripts/train_probes.py --outcomes runs/analysis/outcomes.parquet \
        --features-root runs/small --out runs/analysis

Family A probes train on TriviaQA probe-train, Family B probes on the PopQA source probe-train.
C is chosen by probe-validation log-loss; the headline configuration per target is the one with the
highest probe-validation AUROC for its own positive class (methodology D.3). Writes
`probe_selection.csv` (all configurations) and `scores_{A,B}.parquet` (v for every row and configuration).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cascade_shift.analysis import family_mask, source_mask
from cascade_shift.cascade.metrics import auroc
from cascade_shift.config import PAIRS
from cascade_shift.io import load_all_features
from cascade_shift.probes.linear import HELPS, POOLINGS, escalation_score, probe_labels, select_C, standardise

TARGETS = ("correctness", "benefit")


def run_config(Z, s, l, tr, va, li, layer, pi, target):
    y = probe_labels(s, l, target)
    C, model, losses = select_C(Z[tr], y[tr], Z[va], y[va])
    v = escalation_score(model, Z, target)
    own = (1 - s[va]) if target == "correctness" else (y[va] == HELPS).astype(int)
    helps = (y[va] == HELPS).astype(int) if target == "benefit" else probe_labels(s[va], l[va], "benefit") == HELPS
    row = dict(layer=int(layer), layer_idx=li, pooling=POOLINGS[pi], target=target, C=C, val_logloss=min(losses),
               val_auroc_own=auroc(own, v[va]), val_auroc_helps=auroc(np.asarray(helps).astype(int), v[va]))
    return row, v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outcomes", type=Path, required=True)
    ap.add_argument("--features-root", type=Path, required=True)
    ap.add_argument("--pair", choices=sorted(PAIRS), default="qwen05")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--families", nargs="+", default=["A", "B"], help="run families in separate processes")
    args = ap.parse_args()

    df = pd.read_parquet(args.outcomes)
    rows = []
    for fam in args.families:
        fm = family_mask(df, fam)
        sub = df[fm].reset_index(drop=True)
        X, layers = load_all_features(args.features_root, args.pair, sub["qid"])  # this family's rows only
        print(f"family {fam}: features {X.shape} {X.dtype}, layers {list(layers)}", flush=True)
        tr = source_mask(sub, fam, "probe_train")
        va = source_mask(sub, fam, "probe_val")
        s, l = sub["s"].to_numpy(), sub["l"].to_numpy()
        scores = {"qid": sub["qid"].to_numpy()}
        for li, layer in enumerate(layers):
            for pi in range(len(POOLINGS)):
                t0 = time.time()
                Z = standardise(X[:, li, pi, :].astype(np.float32), tr)
                for row, v in (run_config(Z, s, l, tr, va, li, layer, pi, t) for t in TARGETS):
                    rows.append(dict(family=fam, **row))
                    scores[f"{row['target']}_L{layer}_{row['pooling']}"] = v.astype(np.float32)
                    print(f"{fam} L{layer:2d} {POOLINGS[pi]:11s} {row['target']:11s} C={row['C']:g} "
                          f"logloss={row['val_logloss']:.4f} auroc_own={row['val_auroc_own']:.3f} "
                          f"auroc_helps={row['val_auroc_helps']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(scores).to_parquet(args.out / f"scores_{fam}.parquet", index=False)
    sel = pd.DataFrame(rows)
    sel["headline"] = False
    for (fam, tgt), g in sel.groupby(["family", "target"]):
        sel.loc[g["val_auroc_own"].idxmax(), "headline"] = True
    name = "probe_selection.csv" if args.families == ["A", "B"] else f"probe_selection_{''.join(args.families)}.csv"
    sel.to_csv(args.out / name, index=False)
    print(sel[sel.headline].to_string(index=False))


if __name__ == "__main__":
    main()
