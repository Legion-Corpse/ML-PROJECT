"""Sampled answers of the small model for the semantic-entropy baseline (sharded and resumable).

    python scripts/sample_answers.py --questions runs/questions.parquet --root runs/full --pair qwen05

Only the rows a baseline needs are sampled: source calibration and every test split (thresholds are
tuned on the former, mixtures are drawn from the latter). Writes raw/<pair>/samples/<dataset>/shard_*.parquet
with one list of answers per question.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cascade_shift.config import PAIRS, SHARD_SIZE
from cascade_shift.generation.generate import generate_samples
from cascade_shift.generation.models import load_model
from cascade_shift.generation.prompts import render_prompt
from cascade_shift.io import write_parquet_atomic


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--pair", choices=sorted(PAIRS), default="qwen05")
    ap.add_argument("--splits", nargs="+", default=["calib", "test"])
    ap.add_argument("--n-samples", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="max questions per dataset (debugging)")
    args = ap.parse_args()

    q = pd.read_parquet(args.questions)
    q = q[q["split"].isin(args.splits)]
    model = tokenizer = None
    for dataset in sorted(q["dataset"].unique()):
        rows = q[q["dataset"] == dataset].sort_values("qid", kind="stable")
        if args.limit:
            rows = rows.head(args.limit)
        for shard in range(int(np.ceil(len(rows) / SHARD_SIZE))):
            path = Path(args.root) / "raw" / args.pair / "samples" / dataset / f"shard_{shard:04d}.parquet"
            if path.exists():
                print(f"skip {path} (exists)")
                continue
            if model is None:
                model, tokenizer = load_model(PAIRS[args.pair].small, "small")
            chunk = rows.iloc[shard * SHARD_SIZE:(shard + 1) * SHARD_SIZE]
            t0 = time.time()
            prompts = [render_prompt(tokenizer, x) for x in chunk["question"]]
            samples = generate_samples(model, tokenizer, prompts, args.n_samples, args.temperature,
                                       args.batch_size, seed=shard)
            write_parquet_atomic(pd.DataFrame({"qid": chunk["qid"].to_numpy(), "samples": samples}), path)
            print(f"{dataset} shard {shard}: {len(chunk)} questions in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
