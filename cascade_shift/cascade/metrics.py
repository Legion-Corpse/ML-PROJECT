"""Evaluation metrics (METHODOLOGY §4-5).

Frontier metrics (NRQ, APGR, FDA) are threshold-free; TTR, budget drift and the SRE evaluate a
specific threshold policy; `decompose` splits the deployed loss into four additive terms.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from cascade_shift.cascade.simulate import (
    _arrays,
    escalation_rate,
    frontier,
    oracle_frontier,
    random_frontier,
    u_star,
    utility,
    utility_refs,
)
from cascade_shift.config import FRONTIER_GRID

_EPS = 1e-9


def trapezoid(y, x) -> float:
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))


# ---------------------------------------------------------------- RQ1: frontier deformation


def nrq(s, l, v, grid=FRONTIER_GRID) -> float:
    """Normalised Routing Quality: 0 = random routing, 1 = oracle (nan if the oracle has no headroom)."""
    r, a = frontier(s, l, v, grid)
    _, a_orc = oracle_frontier(s, l, grid)
    a_rand = random_frontier(s, l, r)
    den = trapezoid(a_orc - a_rand, r)
    return trapezoid(a - a_rand, r) / den if den > _EPS else float("nan")


def apgr(s, l, v, grid=FRONTIER_GRID, min_gap: float = 0.03) -> float:
    """RouteLLM's Average Performance Gap Recovered (nan when the two models are within `min_gap`)."""
    s, l, v = _arrays(s, l, v)
    gap = l.mean() - s.mean()
    if abs(gap) < min_gap:
        return float("nan")
    r, a = frontier(s, l, v, grid)
    return trapezoid((a - s.mean()) / gap, r)


def fda(src, tgt, grid=FRONTIER_GRID, r_max: float = 1.0) -> float:
    """Frontier Deformation Area: integral over r <= r_max of A_source(r) - A_target(r).

    `src` and `tgt` are (s, l, v) tuples. Positive means the frontier degraded.
    """
    grid = np.asarray(grid)
    grid = grid[grid <= r_max + 1e-12]
    r, a0 = frontier(*src, grid)
    _, a1 = frontier(*tgt, grid)
    return trapezoid(a0 - a1, grid)


# ---------------------------------------------------------------- threshold transfer


def ttr(s, l, v, t: float, lam: float, **ustar_kw) -> float:
    """Threshold Transfer Regret: U*_lambda - U_lambda(t) on this set."""
    return u_star(s, l, v, lam, **ustar_kw) - utility(s, l, v, t, lam)


def budget_drift(v_target, t: float, budget: float) -> float:
    return escalation_rate(v_target, t) - budget


def score_shift(v_source, v_target) -> float:
    """Two-sample KS statistic between source and target escalation-score distributions."""
    return float(ks_2samp(np.asarray(v_source), np.asarray(v_target)).statistic)


# ---------------------------------------------------------------- RQ2: decomposition


@dataclass
class Decomposition:
    total: float
    cap_marginal: float
    cap_complementarity: float
    ranking: float
    transport: float
    routing_gain_change: float
    u_star_src: float
    u_star_tgt: float
    headroom_src: float
    headroom_tgt: float
    eta_src: float
    eta_tgt: float

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def residual(self) -> float:
        return self.total - (self.cap_marginal + self.routing_gain_change + self.transport)


def decompose(src, tgt, t_src: float, lam: float, order: str = "shapley", **ustar_kw) -> Decomposition:
    """Exact four-term split of L = U(t_src; source) - U(t_src; target) (METHODOLOGY §5).

    L = cap_marginal + cap_complementarity + ranking + transport, where
    cap_complementarity + ranking = routing_gain_change. The product split needs positive headroom
    on both sides; otherwise those two terms are nan and only routing_gain_change is reported.
    `order` is "shapley" (headline), "source" or "target".
    """
    s0, l0, v0 = _arrays(*src)
    s1, l1, v1 = _arrays(*tgt)
    us0 = u_star(s0, l0, v0, lam, **ustar_kw)
    us1 = u_star(s1, l1, v1, lam, **ustar_kw)
    triv0, orc0 = utility_refs(s0, l0, lam)
    triv1, orc1 = utility_refs(s1, l1, lam)
    u0 = utility(s0, l0, v0, t_src, lam)
    u1 = utility(s1, l1, v1, t_src, lam)

    h0, h1 = orc0 - triv0, orc1 - triv1
    g0, g1 = us0 - triv0, us1 - triv1
    if h0 > _EPS and h1 > _EPS:
        e0, e1 = g0 / h0, g1 / h1
        if order == "shapley":
            comp, rank = (h0 - h1) * (e0 + e1) / 2, (h0 + h1) * (e0 - e1) / 2
        elif order == "source":
            comp, rank = (h0 - h1) * e0, h1 * (e0 - e1)
        elif order == "target":
            comp, rank = (h0 - h1) * e1, h0 * (e0 - e1)
        else:
            raise ValueError(f"unknown order {order!r}")
    else:
        e0 = e1 = comp = rank = float("nan")

    return Decomposition(
        total=u0 - u1,
        cap_marginal=triv0 - triv1,
        cap_complementarity=comp,
        ranking=rank,
        transport=(us1 - u1) - (us0 - u0),
        routing_gain_change=g0 - g1,
        u_star_src=us0, u_star_tgt=us1,
        headroom_src=h0, headroom_tgt=h1,
        eta_src=e0, eta_tgt=e1,
    )


# ---------------------------------------------------------------- probe-only view


def auroc(y, score) -> float:
    y = np.asarray(y)
    return float(roc_auc_score(y, score)) if 0 < y.mean() < 1 else float("nan")


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def ece(y, p, n_bins: int = 15) -> float:
    """Expected calibration error with equal-width bins."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def escalation_prf(s, l, v, t: float) -> dict[str, float]:
    """Precision / recall / F1 of the escalation decision, positive class = escalation helps (s=0, l=1)."""
    s, l, v = _arrays(s, l, v)
    esc = v > t
    pos = (s == 0) & (l == 1)
    tp = float(np.sum(esc & pos))
    prec = tp / esc.sum() if esc.sum() else float("nan")
    rec = tp / pos.sum() if pos.sum() else float("nan")
    if np.isnan(prec) or np.isnan(rec):
        f1 = float("nan")
    else:
        f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}


# ---------------------------------------------------------------- uncertainty


def bootstrap_ci(
    stat: Callable[..., float],
    *arrays,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Paired percentile bootstrap over queries: (point estimate, lower, upper)."""
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    rng = np.random.default_rng(seed)
    point = stat(*arrays)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        draws[b] = stat(*(a[idx] for a in arrays))
    lo, hi = np.nanquantile(draws, [(1 - level) / 2, (1 + level) / 2])
    return float(point), float(lo), float(hi)


def sre_margin(s, l, v, t: float, lam: float) -> float:
    """U_lambda(t) - U_triv: positive means the policy beats both trivial policies (and random routing)."""
    return utility(s, l, v, t, lam) - utility_refs(s, l, lam)[0]


def sre_safe(s, l, v, t: float, lam: float, n_boot: int = 1000, seed: int = 0) -> bool:
    """SRE membership: the 95% lower confidence bound of the margin is above zero."""
    _, lo, _ = bootstrap_ci(lambda a, b, c: sre_margin(a, b, c, t, lam), s, l, v, n_boot=n_boot, seed=seed)
    return lo > 0
