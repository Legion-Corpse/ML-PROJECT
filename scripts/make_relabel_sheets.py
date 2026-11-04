"""Blind labelling sheets for the grader audit, one per annotator.

    python scripts/make_relabel_sheets.py --annotators Sankalp Aditya Abhyuday Shaurya --out docs/audit_relabel

Every row of the audit sample (`docs/final_audit_sheet.csv`, 896 answers) is assigned to `--per-row`
different annotators (default 2, so that inter-annotator agreement can be reported), with the load balanced
across annotators. A sheet shows only the question, the gold answers and the prediction, in its own random
order: no dataset, stratum, grader verdict or earlier label. The annotator fills `correct` with 1 or 0 and
may leave a short `note`. Merge the filled sheets with `scripts/merge_relabels.py`.

Labelling rule (also written to INSTRUCTIONS.md): 1 if the prediction states a correct answer to the
question, using the gold answers as the main reference and general knowledge for equivalent names, spellings
and forms; 0 if it is wrong, names several different answers, only restates the question, or is coarser than
the gold answer (for example a country when the gold is a city).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INSTRUCTIONS = """# Grader audit: labelling instructions

Open the sheet with your name, fill the `correct` column for every row and save it as CSV (same file name).

- **1** if the prediction states a correct answer to the question. The gold answers are the main reference;
  use general knowledge for equivalent names, spellings, abbreviations and singular/plural forms. Harmless
  extra words are fine ("It was in 1969" for 1969).
- **0** if the prediction is wrong, names several different answers, only restates the question, or is
  coarser than the gold answer (a country when the gold is a city, "rock" when the gold is "punk rock").
- Use `note` for anything you were unsure about; such rows are easy to find at adjudication.

Do not look at other annotators' sheets or at the grader's verdicts before you finish.
"""


def assign(n_rows: int, annotators: list[str], per_row: int, seed: int) -> dict[str, np.ndarray]:
    """Row positions for each annotator: every row goes to `per_row` distinct annotators, loads differ by at most 1."""
    if not 1 <= per_row <= len(annotators):
        raise ValueError("per_row must be between 1 and the number of annotators")
    rng = np.random.default_rng(seed)
    rows = {a: [] for a in annotators}
    load = dict.fromkeys(annotators, 0)
    for i in rng.permutation(n_rows):
        order = sorted(annotators, key=lambda a: (load[a], rng.random()))
        for a in order[:per_row]:
            rows[a].append(int(i))
            load[a] += 1
    return {a: np.array(sorted(r)) for a, r in rows.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", type=Path, default=ROOT / "docs" / "final_audit_sheet.csv")
    ap.add_argument("--annotators", nargs="+", required=True)
    ap.add_argument("--per-row", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261104)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if len(set(args.annotators)) != len(args.annotators):
        raise SystemExit("annotator names must be distinct")
    sheet = pd.read_csv(args.sheet, keep_default_na=False)
    blind = sheet[["id", "question", "gold_answers", "prediction"]].assign(correct="", note="")
    args.out.mkdir(parents=True, exist_ok=True)
    for k, (name, rows) in enumerate(assign(len(sheet), args.annotators, args.per_row, args.seed).items()):
        part = blind.iloc[rows].sample(frac=1, random_state=args.seed + k)
        part.to_csv(args.out / f"{name}.csv", index=False)
        print(f"{name}: {len(part)} rows -> {args.out / f'{name}.csv'}")
    (args.out / "INSTRUCTIONS.md").write_text(INSTRUCTIONS)


if __name__ == "__main__":
    main()
