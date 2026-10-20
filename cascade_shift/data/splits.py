"""Deterministic splits, PopQA popularity bands, pilot subset, and mixture shifts (METHODOLOGY §2).

Output of `assign_splits` (the canonical `questions.parquet`) adds:
  family  "A" (TriviaQA source + targets) or "B" (PopQA)
  role    "source" or "target"
  band    PopQA band ("source", "T1", "T2", "T3"); None for Family A
  split   probe_train | probe_val | calib | test | label_pool
  pilot   True for the fixed pilot subset (`pilot_per_dataset` rows per dataset), drawn only from
          probe_train and label_pool rows so pilot decisions never see calibration or test outcomes
Rows not selected for any split are dropped, so only selected questions are ever generated.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence

import numpy as np
import pandas as pd

from cascade_shift.config import (
    DATA_SEED,
    FAMILY_A_SOURCE,
    FAMILY_A_TARGETS,
    FAMILY_B_DATASET,
    SPLIT_SIZES,
    SplitSizes,
)
from cascade_shift.generation.prompts import FEWSHOT
from cascade_shift.grading import normalize_answer


def _rng(seed: int, *keys: str) -> np.random.Generator:
    return np.random.default_rng([seed, *(zlib.crc32(k.encode()) for k in keys)])


# When a question occurs in several datasets it is kept only in the first of these.
DEDUP_PRIORITY = ("triviaqa", "popqa", "nq_open", "sciq", "hotpotqa")


def dedup_questions(raw: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate questions (within and across datasets) and any question matching a few-shot exemplar."""
    rank = raw["dataset"].map({d: i for i, d in enumerate(DEDUP_PRIORITY)}).fillna(len(DEDUP_PRIORITY))
    order = np.lexsort((np.arange(len(raw)), rank.to_numpy()))
    ordered = raw.iloc[order]
    norm = ordered["question"].map(normalize_answer)
    exemplars = {normalize_answer(q) for q, _ in FEWSHOT}
    keep = ~norm.isin(exemplars) & ~norm.duplicated()
    return ordered[keep.to_numpy()].sort_index().reset_index(drop=True)


def _label(df: pd.DataFrame, rng: np.random.Generator, sizes: list[tuple[str, int | None]]) -> pd.DataFrame:
    """Shuffle `df` and assign consecutive blocks to splits; a size of None takes the remainder."""
    df = df.iloc[rng.permutation(len(df))].copy()
    labels = np.full(len(df), None, dtype=object)
    start = 0
    for name, size in sizes:
        stop = len(df) if size is None else start + size
        if stop > len(df):
            raise ValueError(f"need {stop} rows for split {name!r}, have {len(df)}")
        labels[start:stop] = name
        start = stop
    df["split"] = labels
    return df[df["split"].notna()]


def assign_splits(raw: pd.DataFrame, sizes: SplitSizes = SPLIT_SIZES, seed: int = DATA_SEED) -> pd.DataFrame:
    raw = dedup_questions(raw.sort_values("qid", kind="stable").reset_index(drop=True))
    parts = []

    tqa = raw[raw["dataset"] == FAMILY_A_SOURCE]
    parts.append(_label(tqa[tqa["orig_split"] == "train"], _rng(seed, FAMILY_A_SOURCE, "train"), [
        ("probe_train", sizes.triviaqa_probe_train),
        ("probe_val", sizes.triviaqa_probe_val),
        ("calib", sizes.triviaqa_calib),
    ]))
    parts.append(_label(tqa[tqa["orig_split"] == "validation"], _rng(seed, FAMILY_A_SOURCE, "validation"),
                        [("test", sizes.triviaqa_test)]))
    for p in parts:
        p["family"], p["role"], p["band"] = "A", "source", None

    for name in FAMILY_A_TARGETS:
        df = raw[raw["dataset"] == name]
        total = min(sizes.target_total, len(df))
        part = _label(df, _rng(seed, name), [
            ("label_pool", sizes.target_label_pool),
            ("test", total - sizes.target_label_pool),
        ])
        part["family"], part["role"], part["band"] = "A", "target", None
        parts.append(part)

    pop = raw[raw["dataset"] == FAMILY_B_DATASET]
    if len(pop):
        pop = pop.sort_values(["popularity", "qid"], ascending=[False, True], kind="stable")
        n_src = int(round(sizes.popqa_source_frac * len(pop)))
        src = _label(pop.iloc[:n_src], _rng(seed, FAMILY_B_DATASET, "source"), [
            ("probe_train", sizes.popqa_probe_train),
            ("probe_val", sizes.popqa_probe_val),
            ("calib", sizes.popqa_calib),
            ("test", None),
        ])
        src["family"], src["role"], src["band"] = "B", "source", "source"
        parts.append(src)
        for band, idx in zip(("T1", "T2", "T3"), np.array_split(np.arange(n_src, len(pop)), 3)):
            part = _label(pop.iloc[idx], _rng(seed, FAMILY_B_DATASET, band), [
                ("label_pool", sizes.popqa_band_label_pool),
                ("test", None),
            ])
            part["family"], part["role"], part["band"] = "B", "target", band
            parts.append(part)

    out = pd.concat(parts, ignore_index=True)
    out["pilot"] = False
    eligible = out[out["split"].isin(["probe_train", "label_pool"])]
    for name, df in eligible.groupby("dataset"):
        k = min(sizes.pilot_per_dataset, len(df))
        chosen = _rng(seed, name, "pilot").choice(df.index.to_numpy(), size=k, replace=False)
        out.loc[chosen, "pilot"] = True
    return out.sort_values(["dataset", "qid"], kind="stable").reset_index(drop=True)


def build_mixtures(
    source_ids: Sequence[str],
    target_ids: Sequence[str],
    alphas: Sequence[float],
    n: int,
    seed: int,
) -> dict[float, np.ndarray]:
    """Nested mixtures P_alpha = (1-alpha) P_S + alpha P_T of fixed size n.

    One permutation of each pool is drawn per seed and every alpha takes a prefix of it, so
    neighbouring alphas share queries (common random numbers reduce variance across the sweep).
    """
    rng = np.random.default_rng(seed)
    src = rng.permutation(np.asarray(source_ids))
    tgt = rng.permutation(np.asarray(target_ids))
    out = {}
    for a in alphas:
        n_t = int(round(float(a) * n))
        n_s = n - n_t
        if n_s > len(src) or n_t > len(tgt):
            raise ValueError(f"alpha={a}: need {n_s} source / {n_t} target, have {len(src)} / {len(tgt)}")
        out[float(a)] = np.concatenate([src[:n_s], tgt[:n_t]])
    return out


def resplit_popqa_source(q: pd.DataFrame, sizes: SplitSizes = SPLIT_SIZES, seed: int = DATA_SEED) -> pd.DataFrame:
    """Family B source re-split (v2), applied to the output of `assign_splits` (v1).

    Only the PopQA source rows change. Pilot rows stay in probe_train (so no pilot outcome can reach
    calibration or test); the remaining rows are shuffled with a seeded generator that never looks at an
    outcome and allocated to probe_train, probe_val and calib in the sizes of `SplitSizes.popqa_v2_*`; the
    rest is test. Every other row, and every column except `split`, is unchanged.
    """
    out = q.copy()
    mask = (out["dataset"] == FAMILY_B_DATASET) & (out["band"] == "source")
    src = out[mask]
    pilot = src[src["pilot"]]
    if not (pilot["split"] == "probe_train").all():
        raise ValueError("pilot rows of the PopQA source must be probe_train rows")
    rest = src[~src["pilot"]].sort_values("qid", kind="stable")
    n_tr = sizes.popqa_v2_probe_train - len(pilot)
    cuts = np.cumsum([n_tr, sizes.popqa_v2_probe_val, sizes.popqa_v2_calib])
    if n_tr < 0 or cuts[-1] >= len(rest) + 1:
        raise ValueError(f"PopQA source has {len(src)} rows ({len(pilot)} pilot); too few for the v2 sizes")
    order = rest.index.to_numpy()[_rng(seed, FAMILY_B_DATASET, "resplit").permutation(len(rest))]
    new = pd.Series("test", index=src.index, dtype=object)
    new[pilot.index] = "probe_train"
    new[order[:cuts[0]]] = "probe_train"
    new[order[cuts[0]:cuts[1]]] = "probe_val"
    new[order[cuts[1]:cuts[2]]] = "calib"
    out.loc[mask, "split"] = new
    return out
