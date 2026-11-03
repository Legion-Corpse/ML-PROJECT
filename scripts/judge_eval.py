"""Validate the LLM judge against the audit labels and build a judge-graded outcome table.

    python scripts/judge_eval.py --judge-root runs/ext/judge/Llama-3.1-8B-Instruct \
        --labels docs/final_audit_labels.csv --outcomes runs/analysis/outcomes.parquet --out runs/analysis_judge

Prints the weighted agreement of the rule grader and of the judge (P(correct) > 0.5) with the audit labels,
overall and per dataset, and writes `outcomes.parquet` in which s and l are the judge's verdicts (the rule
grades are kept as s_rule and l_rule), so every analysis script can be re-run under judge grading.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from audit_grader import weighted_rate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge-root", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--outcomes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    j = pd.concat([pd.read_parquet(f) for f in sorted(args.judge_root.glob("shard_*.parquet"))], ignore_index=True)
    j["judge"] = (j["p_correct"] > 0.5).astype(int)
    lab = pd.read_csv(args.labels)
    lab["w"] = lab["stratum_size"] / lab["n_sampled"]
    lab = lab.merge(j[["qid", "role", "judge"]], on=["qid", "role"], how="left", validate="one_to_one")
    if lab["judge"].isna().any():
        raise SystemExit(f"{int(lab['judge'].isna().sum())} audit rows have no judge verdict")
    rows = []
    for name, g in [("all", lab)] + list(lab.groupby("dataset")):
        for grader, col in (("rule grader", "auto_correct"), ("LLM judge", "judge")):
            p, lo, hi, ne = weighted_rate((g[col] == g["manual_correct"]).astype(int), g["w"])
            rows.append(dict(subset=name, grader=grader, agreement=p, lo=lo, hi=hi, n_eff=ne))
    rep = pd.DataFrame(rows)
    print(rep.round(3).to_string(index=False))
    out = pd.read_parquet(args.outcomes)
    piv = j.pivot(index="qid", columns="role", values="judge")
    out = out.rename(columns={"s": "s_rule", "l": "l_rule"})
    out["s"] = out["qid"].map(piv["small"]).astype(int)
    out["l"] = out["qid"].map(piv["large"]).astype(int)
    args.out.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out / "outcomes.parquet", index=False)
    rep.to_csv(args.out / "judge_agreement.csv", index=False)
    print("rule vs judge disagreement:", f"small {(out.s != out.s_rule).mean():.3f}, large {(out.l != out.l_rule).mean():.3f}")


if __name__ == "__main__":
    main()
