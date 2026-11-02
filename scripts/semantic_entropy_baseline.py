"""Semantic-entropy baseline: score the small model's sampled answers and evaluate them as a router.

    python scripts/semantic_entropy_baseline.py --analysis runs/analysis --samples-root runs/ext --out results

Each calibration or test question has five answers sampled at temperature 0.5 (scripts/sample_answers.py).
The escalation score is their discrete semantic entropy (cascade_shift/semantic_entropy.py). It is
compared with the selected probes and the log-probability baselines on the drawn mixtures (seeds 0-4,
headline lambda). Writes `se_scores.csv` and `se_points.csv`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cascade_shift.analysis import HEADLINE_LAMBDA, load_family, router_points
from cascade_shift.semantic_entropy import semantic_entropy


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", type=Path, required=True)
    ap.add_argument("--samples-root", type=Path, required=True)
    ap.add_argument("--pair", default="qwen05")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    files = sorted((args.samples_root / "raw" / args.pair / "samples").glob("*/shard_*.parquet"))
    samples = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    samples["semantic_entropy"] = samples["samples"].map(lambda xs: semantic_entropy(list(xs)))
    se = samples.set_index("qid")["semantic_entropy"]
    points = []
    for fam in ("A", "B"):
        df, V, _ = load_family(args.analysis, fam)
        # rows without samples (probe-train, probe-validation, label pools) are never used by router_points
        v = df["qid"].map(se).to_numpy(float)
        v = np.where(np.isfinite(v), v, np.nan)
        for router, score in (("semantic_entropy", v), ("benefit", V["benefit"]), ("correctness", V["correctness"]),
                              ("logprob_mean", V["logprob_mean"]), ("logprob_min", V["logprob_min"])):
            points += router_points(df, fam, router, score, HEADLINE_LAMBDA)
    args.out.mkdir(parents=True, exist_ok=True)
    samples[["qid", "semantic_entropy"]].to_csv(args.out / "se_scores.csv", index=False)
    pd.DataFrame(points).to_csv(args.out / "se_points.csv", index=False)


if __name__ == "__main__":
    main()
