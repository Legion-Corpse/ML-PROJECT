"""Project-wide constants. Values marked pre-registered are fixed by docs/METHODOLOGY.md."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ModelPair:
    name: str
    small: str
    large: str
    # Indices into the HF `hidden_states` tuple: entry 0 is the embedding output, entry i is the
    # output of decoder layer i, and the last entry is after the final norm (transformers 4.x and 5.x).
    small_layers: tuple[int, ...]


PAIRS: dict[str, ModelPair] = {
    "qwen": ModelPair(
        name="qwen",
        small="Qwen/Qwen2.5-1.5B-Instruct",
        large="Qwen/Qwen2.5-7B-Instruct",
        small_layers=(4, 8, 12, 16, 20, 24, 28),
    ),
    # G2 fallback (methodology D.5): Qwen2.5-0.5B has 24 layers, width 896; 7 evenly spaced layers.
    "qwen05": ModelPair(
        name="qwen05",
        small="Qwen/Qwen2.5-0.5B-Instruct",
        large="Qwen/Qwen2.5-7B-Instruct",
        small_layers=(4, 7, 11, 14, 17, 21, 24),
    ),
    "llama": ModelPair(
        name="llama",
        small="meta-llama/Llama-3.2-1B-Instruct",
        large="meta-llama/Llama-3.1-8B-Instruct",
        small_layers=(2, 4, 6, 8, 10, 12, 14, 16),
    ),
}

POOLINGS: tuple[str, ...] = ("prompt_last", "answer_last", "answer_mean")

# Generation (METHODOLOGY §8)
MAX_NEW_TOKENS = 32
SHARD_SIZE = 2000

# Hugging Face sources: (path, config name). Patch here if a hub ID moves.
DATASET_SOURCES: dict[str, tuple[str, str | None]] = {
    "triviaqa": ("mandarjoshi/trivia_qa", "rc.nocontext"),
    "nq_open": ("google-research-datasets/nq_open", "nq_open"),
    "sciq": ("allenai/sciq", None),
    "hotpotqa": ("hotpotqa/hotpot_qa", "distractor"),
    "popqa": ("akariasai/PopQA", None),
}
DATASETS: tuple[str, ...] = tuple(DATASET_SOURCES)

FAMILY_A_SOURCE = "triviaqa"
FAMILY_A_TARGETS: tuple[str, ...] = ("nq_open", "sciq", "hotpotqa")
# G1 fallback (final grader audit, docs/PILOT_LOG.md): SciQ agreement 82.8% < 90%, so SciQ is exploratory only.
# FAMILY_A_TARGETS still drives split construction, which keeps the question table unchanged.
FAMILY_A_CONFIRMATORY_TARGETS: tuple[str, ...] = ("nq_open", "hotpotqa")
EXPLORATORY_TARGETS: tuple[str, ...] = ("sciq",)
FAMILY_B_DATASET = "popqa"
POPQA_BANDS: tuple[str, ...] = ("source", "T1", "T2", "T3")


@dataclass(frozen=True)
class SplitSizes:
    """Split sizes (METHODOLOGY §2). Tests pass smaller values."""

    triviaqa_probe_train: int = 16_000
    triviaqa_probe_val: int = 4_000
    triviaqa_calib: int = 5_000
    triviaqa_test: int = 5_000
    target_total: int = 5_000  # per Family A target dataset
    target_label_pool: int = 1_000
    popqa_source_frac: float = 0.40
    popqa_probe_train: int = 3_000
    popqa_probe_val: int = 500
    popqa_calib: int = 1_000
    popqa_band_label_pool: int = 500
    # Family B source re-split (v2): the de-duplicated PopQA source has 5,118 rows, so the v1 sizes left only
    # 618 test questions, fewer than the 1,200-query mixtures and the streams need. Test is the remainder (1,818).
    popqa_v2_probe_train: int = 2_200
    popqa_v2_probe_val: int = 400
    popqa_v2_calib: int = 700
    pilot_per_dataset: int = 500


SPLIT_SIZES = SplitSizes()

# Shift protocol (pre-registered)
ALPHA_GRID = np.round(np.linspace(0.0, 1.0, 11), 2)
MIXTURE_SIZE = {"A": 3_000, "B": 1_200}

# Operating points (pre-registered)
HEADLINE_LAMBDA = 0.2
LAMBDA_GRID: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.5)
BUDGETS: tuple[float, ...] = (0.2, 0.4)

# RQ3 (pre-registered)
LABEL_BUDGETS: tuple[int, ...] = (10, 25, 50, 100, 250, 500, 1000)
LABEL_DRAWS = 20

# Statistics
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
N_BOOTSTRAP = 1000
FRONTIER_GRID = np.linspace(0.0, 1.0, 1001)  # metric integration; plots use 101 points
DATA_SEED = 20261005
