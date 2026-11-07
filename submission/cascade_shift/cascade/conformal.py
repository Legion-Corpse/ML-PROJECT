"""Conformal risk control of the missed-fix rate (recalibration arm R6).

A missed fix is a query the large model would fix (s = 0, l = 1) that the threshold keeps on the small model. The
largest t with (n * R_n(t) + 1) / (n + 1) <= eps keeps the expected missed-fix rate at most eps."""

from __future__ import annotations

import numpy as np


def missed_fix_rate(s, l, v, t: float) -> float:
    s, l, v = (np.asarray(x, dtype=float) for x in (s, l, v))
    return float(np.mean((s == 0) & (l == 1) & (v <= t)))


def crc_threshold(s, l, v, eps: float) -> float:
    """Largest threshold whose conformally adjusted missed-fix rate is at most eps (-inf: escalate all)."""
    s, l, v = (np.asarray(x, dtype=float) for x in (s, l, v))
    n = len(v)
    if n == 0:
        return -np.inf
    fix = ((s == 0) & (l == 1)).astype(float)
    order = np.argsort(v, kind="stable")
    vs, cum = v[order], np.cumsum(fix[order])  # cum[j]: missed fixes when t = vs[j] (ties resolved below)
    best = -np.inf
    for j in range(n):
        if j + 1 < n and vs[j + 1] == vs[j]:
            continue  # a threshold at a tied value keeps all of the tied queries
        if (cum[j] + 1) / (n + 1) <= eps:
            best = vs[j]
        else:
            break
    return float(best)
