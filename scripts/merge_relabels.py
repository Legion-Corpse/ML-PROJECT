"""Merge the filled blind sheets into audit labels; report inter-annotator agreement and the audit results.

    python scripts/merge_relabels.py --sheets docs/audit_relabel/*.csv --out docs/final_audit_labels.csv

1. Inter-annotator agreement: raw agreement and Cohen's kappa on the rows labelled by two annotators.
2. Disagreements are written to `adjudication.csv` next to the sheets, with every annotator's label and note
   and an empty `final` column. Fill it and run the command again; until then the merge stops.
3. The labels are written in the schema of `docs/final_audit_labels.csv`, so `scripts/audit_grader.py` and
   `scripts/judge_eval.py` read them unchanged, and the grader's and the LLM judge's weighted agreement with
   the labels is printed (overall, per model and per dataset).
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _audit_grader():
    spec = importlib.util.spec_from_file_location("audit_grader", ROOT / "scripts" / "audit_grader.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["audit_grader"] = mod
    spec.loader.exec_module(mod)
    return mod


def read_sheets(paths: list[Path]) -> pd.DataFrame:
    parts = []
    for p in paths:
        d = pd.read_csv(p, keep_default_na=False)
        c = pd.to_numeric(d["correct"].astype(str).str.strip(), errors="coerce")
        if c.isna().any() or not c.isin([0, 1]).all():
            bad = d.loc[c.isna() | ~c.isin([0, 1]), "id"].tolist()
            raise SystemExit(f"{p.name}: 'correct' must be 0 or 1 on every row (ids {bad[:10]}{' ...' if len(bad) > 10 else ''})")
        parts.append(pd.DataFrame({"id": d["id"], "annotator": p.stem, "label": c.astype(int), "note": d["note"]}))
    return pd.concat(parts, ignore_index=True)


def cohen_kappa(a: pd.Series, b: pd.Series) -> float:
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def pair_table(long: pd.DataFrame) -> pd.DataFrame:
    """One row per id labelled twice: the two labels in annotator-name order."""
    g = long.sort_values(["id", "annotator"]).groupby("id")
    two = g.filter(lambda d: len(d) == 2).sort_values(["id", "annotator"])
    first, second = two.groupby("id").nth(0).set_index("id"), two.groupby("id").nth(1).set_index("id")
    return pd.DataFrame({"a": first["label"], "b": second["label"]})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheets", type=Path, nargs="+", required=True)
    ap.add_argument("--audit-sheet", type=Path, default=ROOT / "docs" / "final_audit_sheet.csv")
    ap.add_argument("--judge", type=Path, default=ROOT / "results" / "judge" / "judge_verdicts.csv.gz")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sheets = [p for p in args.sheets if p.name != "adjudication.csv"]
    long = read_sheets(sheets)
    audit = pd.read_csv(args.audit_sheet, keep_default_na=False)
    missing = set(audit["id"]) - set(long["id"])
    if missing:
        raise SystemExit(f"{len(missing)} audit rows have no label yet")

    pairs = pair_table(long)
    if len(pairs):
        print(f"inter-annotator agreement on {len(pairs)} doubly labelled rows: "
              f"{(pairs.a == pairs.b).mean():.1%}, Cohen's kappa {cohen_kappa(pairs.a, pairs.b):.3f}")

    votes = long.groupby("id")["label"].agg(["mean", "size"])
    split = votes.index[(votes["mean"] > 0) & (votes["mean"] < 1)]
    final = (votes["mean"] >= 0.5).astype(int)
    adj_path = sheets[0].parent / "adjudication.csv"
    if len(split):
        if adj_path.exists():
            adj = pd.read_csv(adj_path, keep_default_na=False)
            f = pd.to_numeric(adj["final"].astype(str).str.strip(), errors="coerce")
            if f.isna().any() or not set(split) <= set(adj["id"]):
                raise SystemExit(f"fill 'final' (0/1) for every row of {adj_path}, then run again")
            final.loc[adj["id"]] = f.astype(int).to_numpy()
        else:
            wide = long[long["id"].isin(split)].pivot(index="id", columns="annotator", values=["label", "note"])
            wide.columns = [f"{v}_{a}" for v, a in wide.columns]
            out = audit.set_index("id").loc[split, ["question", "gold_answers", "prediction"]].join(wide)
            out.assign(final="").reset_index().to_csv(adj_path, index=False)
            raise SystemExit(f"{len(split)} disagreements written to {adj_path}: fill 'final', then run again")

    labels = audit.drop(columns=["manual_correct"], errors="ignore").copy()
    labels["manual_correct"] = labels["id"].map(final).astype(int)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(args.out, index=False)
    print(f"{len(labels)} labels -> {args.out}\n")

    ag = _audit_grader()
    d = labels.assign(w=labels["stratum_size"] / labels["n_sampled"])
    judge = pd.read_csv(args.judge)
    d = d.merge(judge, on=["qid", "role"], how="left", validate="one_to_one")
    d["judge"] = (d["p_correct"] > 0.5).astype(int)
    rows = []
    for name, g in [("all", d)] + [(f"model {k}", v) for k, v in d.groupby("role")] + list(d.groupby("dataset")):
        for grader, col in (("rule grader", "auto_correct"), ("LLM judge", "judge")):
            p, lo, hi, ne = ag.weighted_rate((g[col].astype(int) == g["manual_correct"]).astype(int), g["w"])
            rows.append(dict(subset=name, grader=grader, agreement=round(p, 3), lo=round(lo, 3), hi=round(hi, 3),
                             n_eff=round(ne)))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
