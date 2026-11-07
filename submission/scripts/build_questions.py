"""Download the five datasets, assign splits, and write the canonical questions.parquet.

    python submission/scripts/build_questions.py --out runs/questions.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cascade_shift.config import DATA_SEED
from cascade_shift.data.loaders import load_dataset_frame
from cascade_shift.data.splits import assign_splits, resplit_popqa_source


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=DATA_SEED)
    args = ap.parse_args()

    frames = []
    for name in ("triviaqa", "nq_open", "sciq", "hotpotqa", "popqa"):
        df = load_dataset_frame(name)
        print(f"loaded {name:9s} {len(df):7d} rows  splits={df['orig_split'].value_counts().to_dict()}")
        print(f"   example: {df.iloc[0]['question']!r} -> {df.iloc[0]['answers'][:3]}")
        frames.append(df)

    import pandas as pd

    # v1 split (as used for the pilots and the generation run), then the Family B source re-split (v2)
    questions = resplit_popqa_source(assign_splits(pd.concat(frames, ignore_index=True), seed=args.seed), seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    questions.to_parquet(args.out, index=False)

    summary = questions.groupby(["dataset", "band", "split"], dropna=False).size().rename("n")
    print(summary.to_string())
    print(f"total {len(questions)} questions, pilot {int(questions['pilot'].sum())} -> {args.out}")


if __name__ == "__main__":
    main()
