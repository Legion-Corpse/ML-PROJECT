"""Integrity check of a downloaded generation run (e.g. from `kaggle kernels output`).

    python -P scripts/verify_run.py --root <dir containing full/ and run/> --pair qwen05 --role small

`-P` keeps the current directory off the import path, which matters for downloaded (untrusted) folders.
Accuracy is shown for non-test splits only. Checks: question-table hash against the manifest, one answer per question, shard counts, and for the small
role the stored features (shape, layers, row alignment, finiteness). Prints accuracy per dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cascade_shift.config import PAIRS, SHARD_SIZE
from cascade_shift.grading import _legacy_correct, grade
from cascade_shift.io import load_features, load_role


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--pair", choices=sorted(PAIRS), required=True)
    ap.add_argument("--role", choices=["small", "large"], required=True)
    args = ap.parse_args()
    full, pair = args.root / "full", PAIRS[args.pair]
    ok = True

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= bool(cond)
        print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))

    qpath = args.root / "run" / "questions.parquet"
    q = pd.read_parquet(qpath)
    manifests = sorted(full.glob("manifest_*.json"))
    if manifests:
        man = json.loads(manifests[0].read_text())
        check("question table hash matches the manifest",
              hashlib.sha256(qpath.read_bytes()).hexdigest() == man["questions"]["sha256"])
        check("manifest models match the pair", (man["small_model"], man["large_model"]) == (pair.small, pair.large))
    else:
        print("WARN no manifest found")
    df = load_role(full, args.pair, args.role)
    check("one answer per question", len(df) == len(q), f"{len(df)} answers for {len(q)} questions")
    check("qids unique and equal to the question table", df.qid.is_unique and set(df.qid) == set(q.qid))
    for ds, n in q.groupby("dataset").size().items():
        shards = len(list((full / "raw" / args.pair / args.role / ds).glob("shard_*.parquet")))
        check(f"{ds}: {n} rows in {shards} shards", shards == math.ceil(n / SHARD_SIZE))
    print(f"     empty answers: {int((df.n_answer_tokens == 0).sum())}; mean answer tokens "
          f"{df.n_answer_tokens.mean():.2f}; answers at the 32-token cap: {int((df.n_answer_tokens >= 32).sum())}")

    if args.role == "small":
        bad_align = bad_rows = rows = 0
        for ds in sorted(q.dataset.unique()):
            qids, feats, layers = load_features(full, args.pair, ds)
            order = pd.concat([pd.read_parquet(f, columns=["qid"]) for f in
                               sorted((full / "raw" / args.pair / "small" / ds).glob("shard_*.parquet"))]).qid.to_numpy()
            bad_align += int((qids != order).sum())
            check(f"{ds}: features {feats.shape[1:]} {feats.dtype}, layers match",
                  feats.shape[1:] == (len(pair.small_layers), 3, feats.shape[3]) and feats.dtype == np.float16
                  and [int(x) for x in layers] == list(pair.small_layers))
            bad_rows += int((~np.isfinite(feats.astype(np.float32)).all(axis=(1, 2, 3))).sum())
            rows += len(qids)
        check("features aligned with the answers, one row each", rows == len(df) and bad_align == 0)
        check("features all finite", bad_rows == 0, f"{bad_rows} bad rows")
        check("no NaN log-probabilities", int(df.mean_logprob.isna().sum()) == 0)

    # Accuracy is reported on non-test splits only: the methodology forbids test outcomes from informing any choice.
    m = q[q.split != "test"].merge(df[["qid", "pred"]], on="qid")
    res = [grade(p, list(a), qq) for p, a, qq in zip(m.pred, m.answers, m.question)]
    m["correct"], m["relaxed"] = [r["correct"] for r in res], [r["relaxed"] for r in res]
    m["legacy"] = [_legacy_correct(p, list(a)) for p, a in zip(m.pred, m.answers)]
    print(f"\n{args.role}-model accuracy on NON-TEST splits (refined grader | previous grader | share of relaxed acceptances):")
    for ds, g in m.groupby("dataset"):
        print(f"     {ds:9s} n={len(g):6d}  {g.correct.mean():.3f} | {g.legacy.mean():.3f} | relaxed {g.relaxed.mean():.4f}")
    print("\nOVERALL:", "ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
