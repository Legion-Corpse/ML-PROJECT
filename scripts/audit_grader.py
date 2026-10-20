"""Estimate grader error rates from the labelled stratified audit sheet.

    python scripts/audit_grader.py --labels docs/final_audit_labels.csv

Rows are weighted by stratum_size / n_sampled. Intervals are Wilson intervals at the Kish effective sample size,
an approximation. Reported: precision of the flagged acceptances, false-positive rate among unflagged accepted
answers, false-negative rate among rejected answers (the grader's under-crediting), and accuracy by the grader
against the labels. Strata are dataset x model x {flagged, unflagged}.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd


def weighted_rate(x: pd.Series, w: pd.Series) -> tuple[float, float, float, float]:
    """(rate, low, high, effective n) of a 0/1 variable under weights, Wilson interval at n_eff."""
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan"), 0.0
    p = float(np.average(x, weights=w))
    n_eff = float(w.sum() ** 2 / (w ** 2).sum())
    z = 1.96
    den = 1 + z * z / n_eff
    centre = (p + z * z / (2 * n_eff)) / den
    half = z * math.sqrt(p * (1 - p) / n_eff + z * z / (4 * n_eff ** 2)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half), n_eff


def summarise(d: pd.DataFrame) -> dict[str, tuple]:
    w = d["w"]
    flagged = d[d.stratum == "flagged"]
    acc_unflagged = d[(d.stratum == "unflagged") & (d.auto_correct == 1)]
    rejected = d[d.auto_correct == 0]
    out = {
        "precision of flagged acceptances": weighted_rate(flagged.manual_correct, flagged.w),
        "false positives among unflagged accepted": weighted_rate(1 - acc_unflagged.manual_correct, acc_unflagged.w),
        "false negatives among rejected": weighted_rate(rejected.manual_correct, rejected.w),
        "agreement grader vs labels": weighted_rate((d.auto_correct == d.manual_correct).astype(int), w),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, required=True)
    args = ap.parse_args()
    d = pd.read_csv(args.labels)
    d["manual_correct"] = pd.to_numeric(d["manual_correct"], errors="raise").astype(int)
    d["w"] = d["stratum_size"] / d["n_sampled"]
    print(f"{len(d)} labelled rows; weighted to {int(d.drop_duplicates(['dataset', 'role', 'stratum']).stratum_size.sum())} answers\n")

    def show(title: str, frame: pd.DataFrame) -> None:
        print(f"== {title} (n = {len(frame)})")
        for name, (p, lo, hi, ne) in summarise(frame).items():
            print(f"   {name:44s} {p:6.1%}  [{lo:6.1%}, {hi:6.1%}]  n_eff {ne:6.0f}")

    show("all strata", d)
    for role, g in d.groupby("role"):
        show(f"model {role}", g)
    for ds, g in d.groupby("dataset"):
        show(f"dataset {ds}", g)


if __name__ == "__main__":
    main()
