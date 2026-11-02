"""On-disk layout (PROJECT_PLAN §3 data contract).

<root>/raw/<pair>/<role>/<dataset>/shard_XXXX.parquet   per-role generations
<root>/features/<pair>/<dataset>/shard_XXXX.npz         small-model features (qids, feats, layers)
<root>/timing/<pair>_<role>.jsonl                        per-shard timings
A shard's parquet is written last, so its presence marks the shard (and its features) complete.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from cascade_shift.grading import grade


def raw_path(root, pair: str, role: str, dataset: str, shard: int) -> Path:
    return Path(root) / "raw" / pair / role / dataset / f"shard_{shard:04d}.parquet"


def feature_path(root, pair: str, dataset: str, shard: int) -> Path:
    return Path(root) / "features" / pair / dataset / f"shard_{shard:04d}.npz"


def timing_path(root, pair: str, role: str) -> Path:
    return Path(root) / "timing" / f"{pair}_{role}.jsonl"


def write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def save_npz_atomic(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def load_role(root, pair: str, role: str) -> pd.DataFrame:
    files = sorted((Path(root) / "raw" / pair / role).glob("*/shard_*.parquet"))
    files = [f for f in files if ".tmp" not in f.name]
    if not files:
        raise FileNotFoundError(f"no {role} shards under {Path(root) / 'raw' / pair / role}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def load_features(root, pair: str, dataset: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(qids, feats [N, L, 3, d] float16, layers) for one dataset, concatenated over shards."""
    files = sorted((Path(root) / "features" / pair / dataset).glob("shard_*.npz"))
    files = [f for f in files if ".tmp" not in f.name]
    if not files:
        raise FileNotFoundError(f"no feature shards for {pair}/{dataset}")
    parts = [np.load(f) for f in files]
    return (np.concatenate([p["qids"] for p in parts]),
            np.concatenate([p["feats"] for p in parts]),
            parts[0]["layers"])


def load_all_features(root, pair: str, qids: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Features [N, L, 3, d] float16 aligned with `qids` (dataset = qid prefix), and the stored layers.

    The output is preallocated and filled one shard at a time, so peak memory is the output plus a shard.
    """
    pos = {q: i for i, q in enumerate(qids.tolist())}
    out, layers, filled = None, None, 0
    for ds in sorted(qids.str.split(":").str[0].unique()):
        files = sorted((Path(root) / "features" / pair / ds).glob("shard_*.npz"))
        files = [f for f in files if ".tmp" not in f.name]
        if not files:
            raise FileNotFoundError(f"no feature shards for {pair}/{ds}")
        for f in files:
            with np.load(f) as part:
                feats, layers = part["feats"], part["layers"]
                if out is None:
                    out = np.empty((len(qids),) + feats.shape[1:], dtype=feats.dtype)
                idx = [pos.get(q, -1) for q in part["qids"].tolist()]
                keep = np.array([i >= 0 for i in idx])
                out[np.array(idx)[keep]] = feats[keep]
                filled += int(keep.sum())
    if filled != len(qids):
        raise ValueError(f"features found for {filled} of {len(qids)} questions")
    return out, layers


def merge_generations(questions: pd.DataFrame, small: pd.DataFrame, large: pd.DataFrame) -> pd.DataFrame:
    """Join small and large generations onto the question table and grade both (inner join on qid)."""
    def graded(df: pd.DataFrame, role: str) -> pd.DataFrame:
        g = df.merge(questions[["qid", "answers", "question"]], on="qid", how="left")
        res = pd.DataFrame([grade(p, a, q) for p, a, q in zip(g["pred"], g["answers"], g["question"])],
                           index=g.index)
        g = g.drop(columns=["answers", "dataset", "question"], errors="ignore").join(res)
        g["correct"] = g["correct"].astype(int)
        return g.rename(columns={c: f"{c}_{role}" for c in g.columns if c != "qid"})

    return (questions.merge(graded(small, "small"), on="qid", how="inner")
                     .merge(graded(large, "large"), on="qid", how="inner"))
