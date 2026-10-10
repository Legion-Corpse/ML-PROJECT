"""Pilot gate report (METHODOLOGY §10).

    python scripts/pilot_report.py --questions runs/questions.parquet --root runs/pilot --pair qwen

Prints per-dataset accuracy and headroom, gates G2 (headroom) and G3 (probe AUROC), feature health,
and a throughput extrapolation to the full run. Writes `audit.csv` for the manual grader check;
fill its `manual_correct` column with 1/0 and rerun with `--audit audit.csv` to get gate G1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cascade_shift.cascade.metrics import auroc
from cascade_shift.config import FAMILY_A_SOURCE, POOLINGS
from cascade_shift.io import load_features, load_role, merge_generations, timing_path
from cascade_shift.probes.linear import cv_auroc

G1_MIN_AGREEMENT = 0.95
G2_MIN_P01 = 0.10
G2_MIN_GAP = 0.10
G3_MIN_AUROC = 0.75
AUDIT_PER_DATASET = 50


def headroom_table(df: pd.DataFrame) -> pd.DataFrame:
    def stats(g):
        s, l = g["correct_small"], g["correct_large"]
        return pd.Series({
            "n": len(g), "acc_small": s.mean(), "acc_large": l.mean(), "gap": l.mean() - s.mean(),
            "p01": ((s == 0) & (l == 1)).mean(), "p10": ((s == 1) & (l == 0)).mean(),
            "ambiguous_small": g["ambiguous_small"].mean(), "empty_small": g["empty_small"].mean(),
            "answer_tokens_small": g["n_answer_tokens_small"].mean(),
        })

    keys = df["dataset"] + np.where(df["band"].notna(), "/" + df["band"].fillna(""), "")
    return pd.DataFrame({k: stats(g) for k, g in df.groupby(keys)}).T


def probe_table(df: pd.DataFrame, root: Path, pair: str) -> pd.DataFrame:
    qids, feats, layers = load_features(root, pair, FAMILY_A_SOURCE)
    pos = pd.Series(np.arange(len(qids)), index=qids)
    sub = df[df["dataset"] == FAMILY_A_SOURCE]
    X = feats[pos.loc[sub["qid"]].to_numpy()]
    y = sub["correct_small"].to_numpy()
    rows = [{"feature": "mean_logprob (baseline)", "auroc": auroc(y, sub["mean_logprob_small"].fillna(-99))}]
    for j, layer in enumerate(layers):
        for k, pooling in enumerate(POOLINGS):
            rows.append({"feature": f"layer {int(layer):2d} / {pooling}",
                         "auroc": cv_auroc(X[:, j, k].astype(np.float32), y)})
    return pd.DataFrame(rows).sort_values("auroc", ascending=False)


def throughput(root: Path, pair: str, questions: pd.DataFrame) -> dict:
    out = {}
    for role in ("small", "large"):
        path = timing_path(root, pair, role)
        if not path.exists():
            continue
        recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        n = sum(r["n"] for r in recs)
        secs = sum(r["seconds_generate"] + r["seconds_features"] for r in recs)
        out[role] = {"pilot_questions": n, "sec_per_question": secs / n,
                     "full_run_hours": secs / n * len(questions) / 3600, "gpus": recs[-1]["gpus"]}
    return out


def audit_sheet(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for dataset, g in df.groupby("dataset"):
        idx = rng.choice(len(g), size=min(AUDIT_PER_DATASET, len(g)), replace=False)
        for n, i in enumerate(idx):
            r = g.iloc[i]
            role = "small" if n % 2 == 0 else "large"
            rows.append({"dataset": dataset, "qid": r["qid"], "role": role, "question": r["question"],
                         "gold_answers": " | ".join(list(r["answers"])[:10]),
                         "prediction": r[f"pred_{role}"], "auto_correct": int(r[f"correct_{role}"]),
                         "manual_correct": ""})
    return pd.DataFrame(rows)


def audit_agreement(path: Path) -> dict:
    a = pd.read_csv(path, dtype={"manual_correct": str})
    a = a[a["manual_correct"].notna() & (a["manual_correct"].str.strip() != "")]
    manual = a["manual_correct"].str.strip().str.lower().map({"1": 1, "0": 0, "y": 1, "n": 0, "true": 1, "false": 0})
    agree = manual == a["auto_correct"]
    return {"labelled": int(len(a)), "agreement": float(agree.mean()) if len(a) else float("nan"),
            "by_dataset": agree.groupby(a["dataset"]).mean().round(3).to_dict()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--pair", default="qwen")
    ap.add_argument("--audit", type=Path, default=None, help="filled audit.csv for gate G1")
    args = ap.parse_args()

    questions = pd.read_parquet(args.questions)
    df = merge_generations(questions, load_role(args.root, args.pair, "small"),
                           load_role(args.root, args.pair, "large"))
    pd.set_option("display.width", 200)

    print("=== Accuracy and headroom (small = s, large = l; p01 = escalation helps) ===")
    head = headroom_table(df)
    print(head.round(3).to_string())

    print("\n=== Probe AUROC for small-model correctness on TriviaQA (5-fold CV, PCA-64 + logistic) ===")
    probes = probe_table(df, args.root, args.pair)
    print(probes.round(3).head(10).to_string(index=False))

    nonfinite = float(df["nonfinite_small"].mean())
    tp = throughput(args.root, args.pair, questions)
    print("\n=== Throughput (extrapolated to all", len(questions), "questions) ===")
    print(json.dumps(tp, indent=2))

    gates = {}
    for key in (FAMILY_A_SOURCE, "popqa/source"):
        if key in head.index:
            r = head.loc[key]
            gates[f"G2 headroom [{key}]"] = {
                "pass": bool(r["p01"] >= G2_MIN_P01 and r["gap"] >= G2_MIN_GAP),
                "p01": round(float(r["p01"]), 3), "gap": round(float(r["gap"]), 3)}
    best = probes[~probes["feature"].str.startswith("mean_logprob")].iloc[0]
    gates["G3 probe"] = {"pass": bool(best["auroc"] >= G3_MIN_AUROC), "best": best["feature"],
                         "auroc": round(float(best["auroc"]), 3)}
    gates["features finite"] = {"pass": nonfinite == 0.0, "nonfinite_rate": nonfinite}
    if args.audit:
        g1 = audit_agreement(args.audit)
        gates["G1 grader"] = {"pass": bool(g1["agreement"] >= G1_MIN_AGREEMENT), **g1}
    else:
        sheet = audit_sheet(df)
        sheet_path = args.root / "audit.csv"
        sheet.to_csv(sheet_path, index=False)
        gates["G1 grader"] = {"pass": None, "todo": f"fill manual_correct in {sheet_path}, rerun with --audit"}

    print("\n=== GATES ===")
    for name, g in gates.items():
        status = {True: "PASS", False: "FAIL", None: "TODO"}[g["pass"]]
        print(f"{status:4s}  {name}: {json.dumps({k: v for k, v in g.items() if k != 'pass'})}")
    (args.root / "pilot_summary.json").write_text(json.dumps(
        {"gates": gates, "headroom": head.round(4).to_dict(orient="index"),
         "probes": probes.round(4).to_dict(orient="records"), "throughput": tp}, indent=2, default=str))
    print(f"\nwrote {args.root / 'pilot_summary.json'}")


if __name__ == "__main__":
    main()
