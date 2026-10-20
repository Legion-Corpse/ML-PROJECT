"""Static RQ1/RQ2 sweeps: routing curves, NRQ, FDA, TTR, AG, the loss decomposition and the SRE.

    python scripts/static_analysis.py --analysis runs/analysis --out results

Routers: the headline benefit and correctness probes (chosen on probe-validation, see
train_probes.py) and the two log-probability baselines. Thresholds are tuned on the source calibration
split only. Mixtures P_alpha (methodology C.7) are drawn for seeds 0-4; Family B is run as drawn and
relation-stratified. Writes `static_points.csv` (every seed, severity, router and lambda),
`static_boot.csv` (seed 0 bootstrap intervals) and `curves.csv` (routing curves for the figures).
"""

from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from cascade_shift.analysis import (
    ALPHAS,
    BUDGETS,
    FAMILIES,
    HEADLINE_LAMBDA,
    LAMBDAS,
    SEEDS,
    load_family,
    mixture,
    mixture_orders,
    source_mask,
)
from cascade_shift.cascade.metrics import apgr, auroc, decompose, ece, escalation_prf, nrq, score_shift, trapezoid
from cascade_shift.cascade.simulate import (
    best_threshold,
    budget_threshold,
    escalation_rate,
    frontier,
    oracle_frontier,
    u_star,
    utility,
    utility_refs,
)
from cascade_shift.config import FRONTIER_GRID
from cascade_shift.probes.linear import outcome_class

ROUTERS = ("benefit", "correctness", "logprob_mean", "logprob_min")
BOOT_ROUTERS = ("benefit", "correctness", "logprob_mean")
CURVE_GRID = np.linspace(0, 1, 101)


def ece_signed(y, v, n_bins: int = 15) -> float:
    """ECE of v against realised l - s on [-1, 1] (benefit probe, methodology E.1)."""
    return ece((np.asarray(y) + 1) / 2, (np.clip(v, -1, 1) + 1) / 2, n_bins)


def pair_auroc(o, v, pos, neg):
    m = (o == pos) | (o == neg)
    return auroc((o[m] == pos).astype(int), v[m]) if m.any() else float("nan")


def curve_parts(a0, a1):
    d = a0 - a1
    return (trapezoid(d, FRONTIER_GRID), trapezoid(np.maximum(d, 0), FRONTIER_GRID),
            trapezoid(np.maximum(-d, 0), FRONTIER_GRID), trapezoid(d[FRONTIER_GRID <= 0.5], FRONTIER_GRID[FRONTIER_GRID <= 0.5]))


def point_rows(key, s, l, v, ref, t_s, t_b, v_cal):
    s0, l0, v0 = ref
    o = outcome_class(s, l)
    _, a = frontier(s, l, v)
    _, a0 = frontier(s0, l0, v0)
    fda_all, fda_loss, fda_gain, fda_half = curve_parts(a0, a)
    nrq0, nrq1 = nrq(s0, l0, v0), nrq(s, l, v)
    base = dict(**key, n=len(s), a_s=s.mean(), a_l=l.mean(), p01=np.mean(o == 2), p10=np.mean(o == 1),
                auroc_err=auroc(1 - s, v), auroc_helps=auroc((o == 2).astype(int), v),
                auroc_helps_hurts=pair_auroc(o, v, 2, 1), auroc_helps_11=pair_auroc(o, v, 2, 0),
                auroc_helps_00=pair_auroc(o, v, 2, 3), nrq=nrq1, dnrq=nrq0 - nrq1, apgr=apgr(s, l, v),
                fda=fda_all, fda_loss=fda_loss, fda_gain=fda_gain, fda_half=fda_half,
                score_ks=score_shift(v_cal, v),
                ece=(ece_signed(l - s, v) if key["router"] == "benefit" else
                     ece(s, 1 - v) if key["router"] == "correctness" else np.nan))
    for b in BUDGETS:
        base[f"budget_drift_{b}"] = escalation_rate(v, t_b[b]) - b
    rows = []
    for lam in LAMBDAS:
        t = t_s[lam]
        d = decompose((s0, l0, v0), (s, l, v), t, lam)
        triv, orc = utility_refs(s, l, lam)
        u_max = u_star(s, l, v, lam)
        u_cf = u_star(s, l, v, lam, crossfit=True, seed=key["seed"])
        u_t = utility(s, l, v, t, lam)
        prf = escalation_prf(s, l, v, t)
        esc = v > t
        rows.append(dict(base, lam=lam, t_s=t, r=esc.mean(), acc=np.where(esc, l, s).mean(), u=u_t,
                         u_max=u_max, u_cf=u_cf, u_triv=triv, u_orc=orc, ttr=u_max - u_t, ag=u_cf - u_t,
                         headroom=orc - triv, q=u_max - triv, eta=(u_max - triv) / (orc - triv) if orc - triv > 1e-9 else np.nan,
                         sre_margin=u_t - triv, precision=prf["precision"], recall=prf["recall"], f1=prf["f1"],
                         harmful=np.mean(o[esc] == 1) if esc.any() else np.nan,
                         loss=d.total, d_cap=d.cap_marginal, d_head=d.cap_complementarity, d_eff=d.ranking,
                         d_trans=d.transport, d_route=d.routing_gain_change))
    return rows


def boot_stats(s, l, v, ref, t_s, seed):
    """Statistics re-computed in every bootstrap resample (headline lambda, plus the SRE margin at every lambda)."""
    s0, l0, v0 = ref
    lam = HEADLINE_LAMBDA
    t = t_s[lam]
    d = decompose((s0, l0, v0), (s, l, v), t, lam)
    _, a = frontier(s, l, v)
    _, a0 = frontier(s0, l0, v0)
    out = dict(u=utility(s, l, v, t, lam), ttr=u_star(s, l, v, lam) - utility(s, l, v, t, lam),
               ag=u_star(s, l, v, lam, crossfit=True, n_repeats=2, seed=seed) - utility(s, l, v, t, lam),
               loss=d.total, d_cap=d.cap_marginal, d_head=d.cap_complementarity, d_eff=d.ranking, d_trans=d.transport,
               d_route=d.routing_gain_change, fda=trapezoid(a0 - a, FRONTIER_GRID), nrq=nrq(s, l, v))
    for lm in LAMBDAS:
        out[f"sre_{lm}"] = utility(s, l, v, t_s[lm], lm) - utility_refs(s, l, lm)[0]
    return out


def run_target(analysis, fam, target, variant, n_boot, em=False):
    df, V, head = load_family(analysis, fam)
    S, L = (df["s_em"].to_numpy(), df["l_em"].to_numpy()) if em else (df["s"].to_numpy(), df["l"].to_numpy())
    cal = source_mask(df, fam, "calib")
    n = FAMILIES[fam]["mix_n"]
    rows, boots, curves = [], [], []
    for seed in SEEDS:
        src, tgt = mixture_orders(df, fam, target, variant, seed)
        mixes = {a: mixture(src, tgt, a, n, seed) for a in ALPHAS}
        for router in ROUTERS:
            v_all = V[router]
            t_s = {lam: best_threshold(S[cal], L[cal], v_all[cal], lam) for lam in LAMBDAS}
            t_b = {b: budget_threshold(v_all[cal], b) for b in BUDGETS}
            i0 = mixes[0.0][0]
            ref = (S[i0], L[i0], v_all[i0])
            for a in ALPHAS:
                idx, n_s = mixes[a]
                key = dict(family=fam, target=target, variant=variant, seed=seed, alpha=a, router=router)
                rows += point_rows(key, S[idx], L[idx], v_all[idx], ref, t_s, t_b, v_all[cal])
                if seed == 0 and variant == "drawn":
                    r, acc = frontier(S[idx], L[idx], v_all[idx], CURVE_GRID)
                    _, orc = oracle_frontier(S[idx], L[idx], CURVE_GRID)
                    curves += [dict(family=fam, target=target, alpha=a, router=router, r=ri, acc=ai, oracle=oi,
                                    random=S[idx].mean() + ri * (L[idx].mean() - S[idx].mean()))
                               for ri, ai, oi in zip(r, acc, orc)]
                if seed == 0 and n_boot and router in BOOT_ROUTERS:
                    rng = np.random.default_rng(zlib.crc32(f"{fam}/{target}/{variant}/{router}/{a}".encode()))
                    draws = []
                    for _ in range(n_boot):
                        # stratified: keep the exact source / target counts; alpha = 0 resampled independently
                        is_src = np.isin(idx, src[:n_s])
                        bi = np.concatenate([rng.choice(idx[is_src], is_src.sum()), rng.choice(idx[~is_src], (~is_src).sum())])
                        b0 = rng.choice(i0, len(i0))
                        draws.append(boot_stats(S[bi], L[bi], v_all[bi], (S[b0], L[b0], v_all[b0]), t_s, seed))
                    dr = pd.DataFrame(draws)
                    for col in dr:
                        lo, hi = np.nanquantile(dr[col], [0.025, 0.975])
                        boots.append(dict(family=fam, target=target, variant=variant, alpha=a, router=router,
                                          stat=col, lo=lo, hi=hi))
    return rows, boots, curves


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--em", action="store_true", help="exact-match-only grades (sensitivity check)")
    args = ap.parse_args()
    jobs = [("A", t, "drawn") for t in FAMILIES["A"]["targets"]]
    jobs += [("B", t, v) for t in FAMILIES["B"]["targets"] for v in ("drawn", "relstrat")]
    res = Parallel(n_jobs=args.jobs, verbose=10)(delayed(run_target)(args.analysis, *j, args.n_boot, args.em) for j in jobs)
    args.out.mkdir(parents=True, exist_ok=True)
    sfx = "_em" if args.em else ""
    pd.DataFrame([r for x in res for r in x[0]]).to_csv(args.out / f"static_points{sfx}.csv", index=False)
    if args.n_boot:
        pd.DataFrame([r for x in res for r in x[1]]).to_csv(args.out / f"static_boot{sfx}.csv", index=False)
    pd.DataFrame([r for x in res for r in x[2]]).to_csv(args.out / f"curves{sfx}.csv", index=False)


if __name__ == "__main__":
    main()
