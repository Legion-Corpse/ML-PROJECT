"""Apply the Family B source re-split (v2) to an existing v1 question table.

    python scripts/resplit_questions.py --in run/questions.parquet --out run/questions_v2.parquet

The generation runs are keyed by question id, so they pair with either table; only `split` differs, and only
for the PopQA source rows.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cascade_shift.data.splits import resplit_popqa_source


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    v1 = pd.read_parquet(args.inp)
    v2 = resplit_popqa_source(v1)
    v2.to_parquet(args.out, index=False)
    sel = (v2.dataset == "popqa") & (v2.band == "source")
    print("PopQA source split sizes, v1 -> v2:")
    print(pd.concat([v1[sel].split.value_counts().rename("v1"), v2[sel].split.value_counts().rename("v2")], axis=1).to_string())
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
