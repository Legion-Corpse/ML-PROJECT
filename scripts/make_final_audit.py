"""Stratified sample of answers for the final grader audit (replaces the "label every flagged answer" plan).

    python -P scripts/make_final_audit.py --questions run/questions_v2.parquet \
        --small-root <dir with full/> --large-root <dir with full/> --out docs/final_audit_sheet.csv

Strata: dataset x model x {flagged, unflagged}. "Flagged" answers are those where the exact and containment rules
disagree or that are accepted only through a relaxation. Sampling uses NON-TEST rows only, so labelling never
exposes a test outcome. The sheet carries each stratum's population size so `audit_grader.py` can weight.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cascade_shift.io import load_role, merge_generations


def build_sheet(df: pd.DataFrame, per_flagged: int, per_unflagged: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for role in ("small", "large"):
        d = df[df["split"] != "test"]
        for (ds, flagged), g in d.groupby(["dataset", d[f"ambiguous_{role}"].astype(bool)]):
            n = min(per_flagged if flagged else per_unflagged, len(g))
            pick = g.iloc[rng.choice(len(g), size=n, replace=False)]
            rows.append(pd.DataFrame({
                "dataset": ds, "role": role, "stratum": "flagged" if flagged else "unflagged",
                "stratum_size": len(g), "n_sampled": n, "qid": pick["qid"].to_numpy(),
                "question": pick["question"].to_numpy(),
                "gold_answers": [" | ".join(map(str, list(a)[:8])) for a in pick["answers"]],
                "prediction": pick[f"pred_{role}"].to_numpy(),
                "auto_correct": pick[f"correct_{role}"].astype(int).to_numpy(),
                "relaxed": pick[f"relaxed_{role}"].astype(bool).to_numpy(),
            }))
    sheet = pd.concat(rows, ignore_index=True)
    sheet = sheet.iloc[rng.permutation(len(sheet))].reset_index(drop=True)  # shuffle: no anchoring on strata
    sheet.insert(0, "id", np.arange(1, len(sheet) + 1))
    sheet["manual_correct"] = ""
    return sheet


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--small-root", type=Path, required=True)
    ap.add_argument("--large-root", type=Path, required=True)
    ap.add_argument("--pair", default="qwen05")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-flagged", type=int, default=40)
    ap.add_argument("--per-unflagged", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261020)
    args = ap.parse_args()
    q = pd.read_parquet(args.questions)
    df = merge_generations(q, load_role(args.small_root / "full", args.pair, "small"),
                           load_role(args.large_root / "full", args.pair, "large"))
    sheet = build_sheet(df, args.per_flagged, args.per_unflagged, args.seed)
    sheet.to_csv(args.out, index=False)
    print(sheet.groupby(["role", "dataset", "stratum"]).agg(sampled=("id", "size"), population=("stratum_size", "first"))
          .to_string())
    print(f"{len(sheet)} rows -> {args.out}")


if __name__ == "__main__":
    main()
