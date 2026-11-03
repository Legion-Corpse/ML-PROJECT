"""Join both models' generations onto the question table, grade them, and write one outcome table.

    python scripts/build_outcomes.py --questions runs/questions_v2.parquet \
        --small-root runs/small --large-root runs/large --out runs/analysis/outcomes.parquet

Columns: question metadata (dataset, band, split, relation, popularity), s and l (refined grader),
s_em and l_em (exact match only, for the sensitivity check), the small model's log-probability
baselines and the answer lengths. Rows follow the question table's order.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cascade_shift.config import PAIRS
from cascade_shift.io import load_role, merge_generations


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--small-root", type=Path, required=True)
    ap.add_argument("--large-root", type=Path, required=True)
    ap.add_argument("--pair", choices=sorted(PAIRS), default="qwen05")
    ap.add_argument("--large-pair", choices=sorted(PAIRS), default=None,
                    help="take the large model's answers from another pair (mixed-family cascades)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import pandas as pd

    q = pd.read_parquet(args.questions)
    m = merge_generations(q, load_role(args.small_root, args.pair, "small"), load_role(args.large_root, args.large_pair or args.pair, "large"))
    if len(m) != len(q):
        raise SystemExit(f"{len(q) - len(m)} questions lack a small or large answer")
    out = pd.DataFrame({
        "qid": m["qid"], "dataset": m["dataset"], "band": m["band"], "split": m["split"],
        "relation": m["relation"], "popularity": m["popularity"],
        "s": m["correct_small"], "l": m["correct_large"],
        "s_em": m["em_small"].astype(int), "l_em": m["em_large"].astype(int),
        "mean_logprob": m["mean_logprob_small"], "min_logprob": m["min_logprob_small"],
        "empty_small": m["empty_small"], "n_ans_small": m["n_answer_tokens_small"],
        "n_ans_large": m["n_answer_tokens_large"],
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    print(f"{len(out)} rows -> {args.out}")
    print(out.groupby(["dataset", "band"], dropna=False)[["s", "l"]].count().rename(columns={"s": "n"})["n"].to_string())


if __name__ == "__main__":
    main()
