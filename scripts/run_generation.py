"""Generate answers for one model role, sharded and resumable.

    # small model: answers + hidden-state features
    python scripts/run_generation.py --questions runs/questions.parquet --root runs/pilot \
        --pair qwen --role small --pilot
    # large model: answers only
    python scripts/run_generation.py --questions runs/questions.parquet --root runs/pilot \
        --pair qwen --role large --pilot

Existing shards are skipped, so a run that dies can be restarted with the same command.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cascade_shift.config import MAX_NEW_TOKENS, PAIRS, SHARD_SIZE
from cascade_shift.generation.features import extract_features
from cascade_shift.generation.generate import generate_answers
from cascade_shift.generation.models import load_model
from cascade_shift.generation.prompts import render_prompt
from cascade_shift.io import append_jsonl, feature_path, raw_path, save_npz_atomic, timing_path, write_parquet_atomic


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True, help="output root for this run")
    ap.add_argument("--pair", choices=sorted(PAIRS), default="qwen")
    ap.add_argument("--role", choices=["small", "large"], required=True)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--pilot", action="store_true", help="only the fixed pilot subset")
    ap.add_argument("--limit", type=int, default=None, help="max questions per dataset (debugging)")
    ap.add_argument("--shard-size", type=int, default=SHARD_SIZE)
    ap.add_argument("--batch-size", type=int, default=None, help="default 64 small / 32 large")
    ap.add_argument("--feature-batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--dtype", default="float16", help="T4 has no bf16: keep float16")
    args = ap.parse_args()

    pair = PAIRS[args.pair]
    model_id = pair.small if args.role == "small" else pair.large
    batch_size = args.batch_size or (64 if args.role == "small" else 32)

    questions = pd.read_parquet(args.questions)
    if args.pilot:
        questions = questions[questions["pilot"]]
    datasets = args.datasets or sorted(questions["dataset"].unique())

    model = tokenizer = None
    for dataset in datasets:
        rows = questions[questions["dataset"] == dataset].sort_values("qid", kind="stable")
        if args.limit:
            rows = rows.head(args.limit)
        n_shards = int(np.ceil(len(rows) / args.shard_size))
        for shard in range(n_shards):
            out_path = raw_path(args.root, args.pair, args.role, dataset, shard)
            if out_path.exists():
                print(f"skip {out_path} (exists)")
                continue
            if model is None:
                print(f"loading {model_id} ...")
                model, tokenizer = load_model(model_id, args.role, dtype=args.dtype)
            chunk = rows.iloc[shard * args.shard_size : (shard + 1) * args.shard_size]

            t0 = time.time()
            prompts = [render_prompt(tokenizer, q) for q in chunk["question"]]
            gens = generate_answers(model, tokenizer, prompts, batch_size, args.max_new_tokens)
            t_gen = time.time() - t0

            out = pd.DataFrame({
                "qid": chunk["qid"].to_numpy(),
                "dataset": dataset,
                "pred": [g["pred"] for g in gens],
                "raw_gen": [g["raw_gen"] for g in gens],
                "n_prompt_tokens": [len(g["prompt_ids"]) for g in gens],
                "n_answer_tokens": [len(g["answer_ids"]) for g in gens],
            })
            t_feat = 0.0
            if args.role == "small":
                t1 = time.time()
                feats, stats = extract_features(
                    model, [g["prompt_ids"] for g in gens], [g["answer_ids"] for g in gens],
                    pair.small_layers, args.feature_batch_size, tokenizer.pad_token_id,
                )
                t_feat = time.time() - t1
                out["answer_ids"] = [g["answer_ids"] for g in gens]
                for k in ("mean_logprob", "min_logprob", "first_logprob", "empty", "nonfinite"):
                    out[k] = stats[k]
                save_npz_atomic(feature_path(args.root, args.pair, dataset, shard),
                                qids=out["qid"].to_numpy().astype(str), feats=feats,
                                layers=np.asarray(pair.small_layers))
            write_parquet_atomic(out, out_path)

            import torch
            import transformers

            append_jsonl(timing_path(args.root, args.pair, args.role), {
                "dataset": dataset, "shard": shard, "n": len(chunk), "model": model_id,
                "seconds_generate": round(t_gen, 2), "seconds_features": round(t_feat, 2),
                "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                "torch": torch.__version__, "transformers": transformers.__version__,
            })
            print(f"{dataset} shard {shard}: {len(chunk)} q, gen {t_gen:.0f}s, feat {t_feat:.0f}s "
                  f"| e.g. {chunk['question'].iloc[0]!r} -> {gens[0]['pred']!r}")


if __name__ == "__main__":
    main()
