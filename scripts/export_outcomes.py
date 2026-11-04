"""Graded outcome table from committed files only (no GPU, no generation outputs).

    python scripts/build_questions.py --out runs/questions_v2.parquet
    python scripts/export_outcomes.py --questions runs/questions_v2.parquet --out results/outcomes.csv.gz

The answers of both models are in `data/judge_items.csv.gz`; each is graded against the full alias list
of the question table, exactly as `build_outcomes.py` does, and the LLM judge's verdicts are added from
`results/judge/judge_verdicts.csv.gz`. Columns: qid, dataset, band, split, relation, popularity, s, l
(rule grader), s_em, l_em (exact match only), s_judge, l_judge (judge, P(correct) > 0.5). The test-split
accuracies reproduce the capability table of the results document exactly.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cascade_shift.grading import grade

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--items", type=Path, default=ROOT / "data" / "judge_items.csv.gz")
    ap.add_argument("--judge", type=Path, default=ROOT / "results" / "judge" / "judge_verdicts.csv.gz")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    q = pd.read_parquet(args.questions)
    items = pd.read_csv(args.items, keep_default_na=False)
    out = q[["qid", "dataset", "band", "split", "relation", "popularity"]].copy()
    for role, col in (("small", "s"), ("large", "l")):
        pred = q["qid"].map(items[items["role"] == role].set_index("qid")["pred"])
        if pred.isna().any():
            raise SystemExit(f"{int(pred.isna().sum())} questions lack a {role}-model answer")
        g = [grade(p, list(a), qq) for p, a, qq in zip(pred, q["answers"], q["question"], strict=True)]
        out[col] = [int(x["correct"]) for x in g]
        out[f"{col}_em"] = [int(x["em"]) for x in g]
    judge = pd.read_csv(args.judge).pivot(index="qid", columns="role", values="p_correct")
    out["s_judge"] = (out["qid"].map(judge["small"]) > 0.5).astype(int)
    out["l_judge"] = (out["qid"].map(judge["large"]) > 0.5).astype(int)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, compression="gzip")
    test = out[out["split"] == "test"]
    print(f"{len(out)} rows -> {args.out}")
    print(test.groupby(["dataset", "band"], dropna=False)[["s", "l"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
