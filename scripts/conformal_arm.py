"""Recalibration arm R6: conformal risk control of the missed-fix rate (methodology C.9, stretch goal).

    python scripts/conformal_arm.py --analysis runs/analysis --out results

Uses the same adaptation samples and label draws as recalibration.py (benefit probe, headline lambda).
The target rate eps is the source threshold's missed-fix rate on the calibration split, so R6 carries the
source cascade's guarantee ("no more fixable errors left unescalated than at the source") to the shifted
traffic, using only the k labelled queries. Writes `crc.csv`.
"""

from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from cascade_shift.analysis import (
    ALPHAS,
    FAMILIES,
    HEADLINE_LAMBDA,
    SEEDS,
    load_family,
    mixture,
    mixture_orders,
    source_mask,
    target_mask,
)
from cascade_shift.cascade.conformal import crc_threshold, missed_fix_rate
from cascade_shift.cascade.simulate import best_threshold, u_star, utility

BUDGETS_K = (10, 25, 50, 100, 250, 500, 1000)
N_DRAWS = 20


def rng_for(*keys) -> np.random.Generator:  # identical to recalibration.py, so the draws are paired
    return np.random.default_rng(zlib.crc32("/".join(map(str, keys)).encode()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    lam, rows = HEADLINE_LAMBDA, []
    for fam in ("A", "B"):
        df, V, _ = load_family(args.analysis, fam)
        S, L, v = df["s"].to_numpy(), df["l"].to_numpy(), V["benefit"]
        cal = np.flatnonzero(source_mask(df, fam, "calib"))
        t_s = best_threshold(S[cal], L[cal], v[cal], lam)
        eps = missed_fix_rate(S[cal], L[cal], v[cal], t_s)
        n, n_ad = FAMILIES[fam]["mix_n"], FAMILIES[fam]["adapt_n"]
        for target in FAMILIES[fam]["targets"]:
            pool = np.flatnonzero(target_mask(df, fam, target, "label_pool"))
            for seed in SEEDS:
                src, tgt = mixture_orders(df, fam, target, "drawn", seed)
                for a in ALPHAS:
                    ev, _ = mixture(src, tgt, a, n, seed)
                    rng = rng_for(fam, target, seed, a)
                    n_t = int(round(a * n_ad))
                    ad = np.concatenate([rng.choice(cal, n_ad - n_t, replace=False), rng.choice(pool, n_t, replace=False)])
                    se, le, ve = S[ev], L[ev], v[ev]
                    base = dict(family=fam, target=target, seed=seed, alpha=a, eps=eps, u_max=u_star(se, le, ve, lam),
                                u_r0=utility(se, le, ve, t_s, lam), risk_r0=missed_fix_rate(se, le, ve, t_s))
                    for k in BUDGETS_K:
                        if k > n_ad:
                            continue
                        for d in range(N_DRAWS):
                            lab = ad[rng_for(fam, target, seed, a, "benefit", k, d).choice(n_ad, k, replace=False)]
                            t = crc_threshold(S[lab], L[lab], v[lab], eps)
                            rows.append(dict(base, arm="R6", k=k, draw=d, u=utility(se, le, ve, t, lam),
                                             r=float(np.mean(ve > t)), risk=missed_fix_rate(se, le, ve, t)))
            print("done", fam, target, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "crc.csv", index=False)


if __name__ == "__main__":
    main()
