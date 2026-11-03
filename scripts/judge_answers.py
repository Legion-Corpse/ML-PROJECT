"""LLM-judge verdicts for graded answers (GPU; sharded and resumable).

    python scripts/judge_answers.py --items data/judge_items.csv.gz --root runs/ext

`items` has one row per (question, model): qid, role, question, golds (" | "-joined), pred. Writes
judge/<model-name>/shard_*.parquet with the judge's probability that the answer is correct.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cascade_shift.generation.judge import judge_prompt, judge_yes_probability
from cascade_shift.generation.models import load_model
from cascade_shift.io import write_parquet_atomic

SHARD = 5000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="first N items only (debugging)")
    args = ap.parse_args()
    items = pd.read_csv(args.items, keep_default_na=False)
    if args.limit:
        items = items.head(args.limit)
    out_dir = args.root / "judge" / args.model.split("/")[-1]
    model = tok = None
    for shard in range(int(np.ceil(len(items) / SHARD))):
        path = out_dir / f"shard_{shard:04d}.parquet"
        if path.exists():
            print(f"skip {path} (exists)")
            continue
        if model is None:
            model, tok = load_model(args.model, "large")
        chunk = items.iloc[shard * SHARD:(shard + 1) * SHARD]
        t0 = time.time()
        prompts = [judge_prompt(tok, q, g.split(" | "), p) for q, g, p in zip(chunk["question"], chunk["golds"], chunk["pred"])]
        p_yes = judge_yes_probability(model, tok, prompts, args.batch_size)
        write_parquet_atomic(pd.DataFrame({"qid": chunk["qid"].to_numpy(), "role": chunk["role"].to_numpy(),
                                           "p_correct": p_yes}), path)
        print(f"shard {shard}: {len(chunk)} items in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
