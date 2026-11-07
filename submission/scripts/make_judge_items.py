"""Write the items the LLM judge grades: every answer of both models (question, references, prediction).

    python submission/scripts/make_judge_items.py --questions runs/questions.parquet --small-root runs/small \
        --large-root runs/large --out data/judge_items.csv.gz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cascade_shift.config import PAIRS
from cascade_shift.io import load_role


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--small-root", type=Path, required=True)
    ap.add_argument("--large-root", type=Path, required=True)
    ap.add_argument("--pair", choices=sorted(PAIRS), default="qwen05")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    q = pd.read_parquet(args.questions)[["qid", "question", "answers"]]
    parts = []
    for role, root in (("small", args.small_root), ("large", args.large_root)):
        g = load_role(root, args.pair, role)[["qid", "pred"]].merge(q, on="qid", validate="one_to_one")
        g["golds"] = g["answers"].map(lambda a: " | ".join(str(x).replace("|", "/") for x in list(a)[:10]))
        g["role"] = role
        parts.append(g[["qid", "role", "question", "golds", "pred"]])
    items = pd.concat(parts, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    items.to_csv(args.out, index=False, compression="gzip")
    print(f"{len(items)} items -> {args.out}")


if __name__ == "__main__":
    main()
