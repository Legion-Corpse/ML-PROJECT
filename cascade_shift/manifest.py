"""Run manifest: everything needed to reproduce a generation run (METHODOLOGY A, B.1)."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import pandas as pd

from cascade_shift import config, grading
from cascade_shift.generation.prompts import FEWSHOT, SYSTEM_PROMPT

_PACKAGES = ("numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "torch", "transformers", "tokenizers",
             "accelerate", "datasets", "huggingface-hub")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"python": platform.python_version()}
    for name in _PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - not a git checkout, or git missing
        return None


def _hub_revisions(pair: config.ModelPair) -> dict:
    """Resolved commit hashes of the models and datasets on the Hugging Face hub (needs internet)."""
    from huggingface_hub import HfApi

    api, out = HfApi(), {"models": {}, "datasets": {}}
    for role, model_id in (("small", pair.small), ("large", pair.large)):
        try:
            out["models"][model_id] = api.model_info(model_id).sha
        except Exception as e:  # noqa: BLE001
            out["models"][model_id] = f"unavailable: {type(e).__name__}"
    for name, (path, cfg) in config.DATASET_SOURCES.items():
        try:
            out["datasets"][name] = {"path": path, "config": cfg, "revision": api.dataset_info(path).sha}
        except Exception as e:  # noqa: BLE001
            out["datasets"][name] = {"path": path, "config": cfg, "revision": f"unavailable: {type(e).__name__}"}
    return out


def _shard_counts(root: Path, pair: str) -> dict:
    counts = {}
    for role in ("small", "large"):
        files = [f for f in sorted((root / "raw" / pair / role).glob("*/shard_*.parquet")) if ".tmp" not in f.name]
        rows = sum(len(pd.read_parquet(f, columns=["qid"])) for f in files)
        counts[role] = {"shards": len(files), "rows": rows}
    return counts


def collect_manifest(root, questions_path, pair_name: str, dtype: str = "float16", fetch_hub: bool = True) -> dict:
    root, questions_path = Path(root), Path(questions_path)
    pair = config.PAIRS[pair_name]
    questions = pd.read_parquet(questions_path)
    try:
        import torch

        gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001
        gpus = []
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project_git_commit": _git_commit(),
        "pair": pair_name,
        "small_model": pair.small, "large_model": pair.large, "small_layers": list(pair.small_layers),
        "dtype": dtype, "gpus": gpus,
        "generation": {"decoding": "greedy", "max_new_tokens": config.MAX_NEW_TOKENS, "repetition_penalty": 1.0,
                       "shard_size": config.SHARD_SIZE, "system_prompt": SYSTEM_PROMPT,
                       "fewshot": [list(x) for x in FEWSHOT]},
        "grader": {"max_extra_words": grading.MAX_EXTRA_WORDS},
        "seeds": {"data_seed": config.DATA_SEED, "run_seeds": list(config.SEEDS)},
        "questions": {
            "file": questions_path.name, "sha256": _sha256(questions_path), "rows": int(len(questions)),
            "rows_by_dataset": {k: int(v) for k, v in questions.groupby("dataset").size().items()},
            "rows_by_split": {k: int(v) for k, v in questions.groupby("split").size().items()},
            "pilot_rows": int(questions["pilot"].sum()),
        },
        "shards": _shard_counts(root, pair_name),
        "libraries": _versions(),
    }
    if fetch_hub:
        manifest["hub_revisions"] = _hub_revisions(pair)
    return manifest


def write_manifest(root, questions_path, pair_name: str, dtype: str = "float16", fetch_hub: bool = True) -> Path:
    path = Path(root) / f"manifest_{pair_name}.json"
    path.write_text(json.dumps(collect_manifest(root, questions_path, pair_name, dtype, fetch_hub), indent=2))
    return path
