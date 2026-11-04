"""Shared selectors for the two shift families (methodology B.2, D.1).

Family A: TriviaQA source, NQ-Open / HotpotQA targets (SciQ exploratory).
Family B: PopQA source band, popularity bands T1 > T2 > T3 as targets.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from cascade_shift.config import (
    ALPHA_GRID,
    BUDGETS,
    EXPLORATORY_TARGETS,
    FAMILY_A_CONFIRMATORY_TARGETS,
    FAMILY_A_SOURCE,
    FAMILY_B_DATASET,
    HEADLINE_LAMBDA,
    LAMBDA_GRID,
    MIXTURE_SIZE,
    POPQA_BANDS,
    SEEDS,
    SPLIT_SIZES,
)

# Every grid below is the pre-registered one from config.py, re-exported for the analysis scripts.
# adapt_n is the RQ3 adaptation sample; at alpha = 1 it is the whole target label pool.
FAMILIES: dict[str, dict] = {
    "A": {"targets": FAMILY_A_CONFIRMATORY_TARGETS + EXPLORATORY_TARGETS, "mix_n": MIXTURE_SIZE["A"],
          "adapt_n": SPLIT_SIZES.target_label_pool},
    "B": {"targets": POPQA_BANDS[1:], "mix_n": MIXTURE_SIZE["B"], "adapt_n": SPLIT_SIZES.popqa_band_label_pool},
}
ALPHAS: tuple[float, ...] = tuple(float(a) for a in ALPHA_GRID)
LAMBDAS: tuple[float, ...] = LAMBDA_GRID
__all__ = ["ALPHAS", "BUDGETS", "FAMILIES", "HEADLINE_LAMBDA", "LAMBDAS", "SEEDS", "family_mask", "is_exploratory",
           "load_family", "mixture", "mixture_orders", "rng_for", "router_points", "source_mask", "target_mask"]


def rng_for(*keys) -> np.random.Generator:
    """Generator seeded by a string key, so paired analyses (R0-R6, streams) draw the same samples."""
    return np.random.default_rng(zlib.crc32("/".join(map(str, keys)).encode()))


def family_mask(df: pd.DataFrame, family: str) -> np.ndarray:
    if family == "A":
        return (df["dataset"] != FAMILY_B_DATASET).to_numpy()
    return (df["dataset"] == FAMILY_B_DATASET).to_numpy()


def source_mask(df: pd.DataFrame, family: str, split: str) -> np.ndarray:
    if family == "A":
        m = df["dataset"] == FAMILY_A_SOURCE
    else:
        m = (df["dataset"] == FAMILY_B_DATASET) & (df["band"] == "source")
    return (m & (df["split"] == split)).to_numpy()


def target_mask(df: pd.DataFrame, family: str, target: str, split: str) -> np.ndarray:
    if family == "A":
        m = df["dataset"] == target
    else:
        m = (df["dataset"] == FAMILY_B_DATASET) & (df["band"] == target)
    return (m & (df["split"] == split)).to_numpy()


def is_exploratory(target: str) -> bool:
    return target in EXPLORATORY_TARGETS


def load_family(analysis: Path, fam: str):
    """Outcomes joined to the family's probe scores; escalation scores per router; headline probe rows."""
    out = pd.read_parquet(analysis / "outcomes.parquet")
    sel = pd.read_csv(analysis / "probe_selection.csv")
    sc = pd.read_parquet(analysis / f"scores_{fam}.parquet")
    df = out.merge(sc, on="qid", how="inner", validate="one_to_one")
    head = sel[(sel.family == fam) & sel.headline].set_index("target")
    v = {}
    for t in ("benefit", "correctness"):
        v[t] = df[f"{t}_L{int(head.loc[t, 'layer'])}_{head.loc[t, 'pooling']}"].to_numpy(float)
    big = 1e6  # an empty answer has no log-probability: it gets the maximum escalation score (C.2)
    for name, col in (("logprob_mean", "mean_logprob"), ("logprob_min", "min_logprob")):
        x = -df[col].to_numpy(float)
        v[name] = np.where(np.isfinite(x) & ~df["empty_small"].to_numpy(), x, big)
    return df, v, head


def mixture_orders(df, fam, target, variant, seed):
    """Positions of source-test and target-test rows, in the order mixtures take prefixes of them."""
    rng = np.random.default_rng(seed)
    src = np.flatnonzero(source_mask(df, fam, "test"))
    tgt = np.flatnonzero(target_mask(df, fam, target, "test"))
    src = rng.permutation(src)
    if variant == "drawn":
        tgt = rng.permutation(tgt)
    else:  # relation-stratified: weighted sampling without replacement towards the source relation mix
        p_src = df["relation"].iloc[src].value_counts(normalize=True)
        p_tgt = df["relation"].iloc[tgt].value_counts(normalize=True)
        w = (df["relation"].iloc[tgt].map(p_src).fillna(0) / df["relation"].iloc[tgt].map(p_tgt)).to_numpy()
        key = np.where(w > 0, rng.random(len(tgt)) ** (1 / np.where(w > 0, w, 1)), -1.0)
        tgt = tgt[np.argsort(-key, kind="stable")]
    return src, tgt


def mixture(src, tgt, alpha, n, seed):
    n_t = int(round(alpha * n))
    idx = np.concatenate([src[: n - n_t], tgt[:n_t]])
    # a fixed random order breaks exact score ties (methodology C.6)
    return idx[np.random.default_rng(10_000 + seed).permutation(len(idx))], n - n_t


def router_points(df: pd.DataFrame, fam: str, router: str, v: np.ndarray, lam: float, s_col: str = "s",
                  l_col: str = "l") -> list[dict]:
    """Shift metrics of one escalation score on the drawn mixtures (every target, seed and severity):
    threshold tuned on the source calibration split, evaluated at the headline price."""
    from cascade_shift.cascade.metrics import auroc, decompose, nrq
    from cascade_shift.cascade.simulate import best_threshold, u_star, utility, utility_refs
    from cascade_shift.probes.linear import outcome_class

    S, L = df[s_col].to_numpy(), df[l_col].to_numpy()
    cal = source_mask(df, fam, "calib")
    t_s = best_threshold(S[cal], L[cal], v[cal], lam)
    n = FAMILIES[fam]["mix_n"]
    rows = []
    for tgt in FAMILIES[fam]["targets"]:
        for seed in SEEDS:
            src, tg = mixture_orders(df, fam, tgt, "drawn", seed)
            i0, _ = mixture(src, tg, 0.0, n, seed)
            for a in ALPHAS:
                idx, _ = mixture(src, tg, a, n, seed)
                s, l, vv = S[idx], L[idx], v[idx]
                o = outcome_class(s, l)
                d = decompose((S[i0], L[i0], v[i0]), (s, l, vv), t_s, lam)
                u = utility(s, l, vv, t_s, lam)
                rows.append(dict(family=fam, target=tgt, router=router, seed=seed, alpha=a,
                                 auroc_err=auroc(1 - s, vv), auroc_helps=auroc((o == 2).astype(int), vv),
                                 nrq=nrq(s, l, vv), u=u, r=float(np.mean(vv > t_s)), ttr=u_star(s, l, vv, lam) - u,
                                 sre_margin=u - utility_refs(s, l, lam)[0], loss=d.total, d_cap=d.cap_marginal,
                                 d_head=d.cap_complementarity, d_eff=d.ranking, d_trans=d.transport))
    return rows
