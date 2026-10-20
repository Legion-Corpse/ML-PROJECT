"""Offline cascade simulation (METHODOLOGY §1, §4.1).

Inputs everywhere are per-query arrays over one evaluation set:
  s  small-model correctness in {0, 1}
  l  large-model correctness in {0, 1}
  v  escalation score (higher = escalate); the policy pi_t escalates iff v > t
"""

from __future__ import annotations

import numpy as np

from cascade_shift.config import FRONTIER_GRID


def _arrays(s, l, v=None):
    s = np.asarray(s, dtype=float)
    l = np.asarray(l, dtype=float)
    if s.shape != l.shape or s.ndim != 1:
        raise ValueError("s and l must be 1-D arrays of equal length")
    if v is None:
        return s, l
    v = np.asarray(v, dtype=float)
    if v.shape != s.shape:
        raise ValueError("v must match s and l")
    return s, l, v


def outcomes(s, l, v, t: float) -> np.ndarray:
    s, l, v = _arrays(s, l, v)
    return np.where(v > t, l, s)


def accuracy(s, l, v, t: float) -> float:
    return float(outcomes(s, l, v, t).mean())


def escalation_rate(v, t: float) -> float:
    return float((np.asarray(v, dtype=float) > t).mean())


def utility(s, l, v, t: float, lam: float) -> float:
    """U_lambda(t) = A(t) - lambda * r(t)."""
    return accuracy(s, l, v, t) - lam * escalation_rate(v, t)


def _topk_accuracy(s, l, v) -> np.ndarray:
    """Accuracy when escalating the top-k queries by v, for k = 0..n (ties broken by input order)."""
    order = np.argsort(-v, kind="stable")
    cum = np.concatenate([[0.0], np.cumsum((l - s)[order])])
    return (s.sum() + cum) / len(s)


def frontier(s, l, v, grid=FRONTIER_GRID) -> tuple[np.ndarray, np.ndarray]:
    """Threshold-free frontier A(r): accuracy when escalating the top-r fraction by v.

    Returns (r_eff, A) where r_eff = k/n is the escalation rate actually realised on the grid.
    """
    s, l, v = _arrays(s, l, v)
    n = len(s)
    k = np.rint(np.asarray(grid) * n).astype(int)
    return k / n, _topk_accuracy(s, l, v)[k]


def oracle_frontier(s, l, grid=FRONTIER_GRID) -> tuple[np.ndarray, np.ndarray]:
    """Oracle router: escalate where the large model fixes an error first, harmful escalations last."""
    s, l = _arrays(s, l)
    return frontier(s, l, l - s, grid)


def random_frontier(s, l, r) -> np.ndarray:
    s, l = _arrays(s, l)
    return s.mean() + np.asarray(r) * (l.mean() - s.mean())


def best_threshold(s, l, v, lam: float, w=None) -> float:
    """Threshold maximising U_lambda on this set (optionally with per-query weights `w`).

    Only cut points between distinct score values are achievable; the returned threshold is the
    midpoint of the chosen gap (+inf = never escalate, -inf = always escalate). Ties in utility go to
    the smaller escalation rate.
    """
    s, l, v = _arrays(s, l, v)
    n = len(s)
    order = np.argsort(-v, kind="stable")
    vs = v[order]
    if w is None:
        u = _topk_accuracy(s, l, v) - lam * np.arange(n + 1) / n
    else:
        w = np.asarray(w, dtype=float)[order]
        cum = np.concatenate([[0.0], np.cumsum(w * (l - s)[order])])
        u = (np.sum(w * s[order]) + cum - lam * np.concatenate([[0.0], np.cumsum(w)])) / w.sum()
    valid = np.ones(n + 1, dtype=bool)
    valid[1:n] = vs[:-1] > vs[1:]
    k = int(np.flatnonzero(valid)[np.argmax(u[valid])])
    if k == 0:
        return np.inf
    if k == n:
        return -np.inf
    return float((vs[k - 1] + vs[k]) / 2)


def budget_threshold(v, budget: float) -> float:
    """Threshold escalating (approximately) a `budget` fraction of the given scores."""
    if budget <= 0:
        return np.inf
    if budget >= 1:
        return -np.inf
    return float(np.quantile(np.asarray(v, dtype=float), 1 - budget))


def u_star(s, l, v, lam: float, crossfit: bool = False, n_repeats: int = 5, seed: int = 0) -> float:
    """Reference utility of a re-tuned threshold on this set.

    Default: the empirical maximum over all achievable cuts (a descriptive upper benchmark; never
    below the utility of any fixed threshold, so TTR >= 0). With `crossfit`, the held-out utility of a
    threshold *learned* on one random half and evaluated on the other (both directions, averaged over
    `n_repeats` splits): the performance of a finite-sample adaptation procedure, which can fall below
    a frozen threshold. Use `adaptation_gain` for that contrast.
    """
    s, l, v = _arrays(s, l, v)
    if not crossfit:
        return utility(s, l, v, best_threshold(s, l, v, lam), lam)
    n = len(s)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_repeats):
        perm = rng.permutation(n)
        a, b = perm[: n // 2], perm[n // 2 :]
        t_a = best_threshold(s[a], l[a], v[a], lam)
        t_b = best_threshold(s[b], l[b], v[b], lam)
        u_b = utility(s[b], l[b], v[b], t_a, lam)
        u_a = utility(s[a], l[a], v[a], t_b, lam)
        vals.append((len(b) * u_b + len(a) * u_a) / n)
    return float(np.mean(vals))


def utility_refs(s, l, lam: float) -> tuple[float, float]:
    """(U_triv, U_orc): best trivial policy and oracle router utility."""
    s, l = _arrays(s, l)
    a_s, a_l = s.mean(), l.mean()
    p01 = np.mean((s == 0) & (l == 1))
    return float(max(a_s, a_l - lam)), float(a_s + max(0.0, 1.0 - lam) * p01)


def adaptation_gain(s, l, v, t_frozen: float, lam: float, n_repeats: int = 5, seed: int = 0) -> float:
    """Held-out gain of re-tuning the threshold on this set over keeping `t_frozen` (either sign)."""
    return u_star(s, l, v, lam, crossfit=True, n_repeats=n_repeats, seed=seed) - utility(s, l, v, t_frozen, lam)
