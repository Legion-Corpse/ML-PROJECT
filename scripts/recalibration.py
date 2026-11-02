"""RQ3 recalibration arms R0-R5 (methodology C.9) and the measured severity S(alpha) (C.7).

    python scripts/recalibration.py --analysis runs/analysis --features-root runs/small --out results

For every family, target, severity and seed (drawn mixtures, headline lambda), an adaptation sample is
drawn from the source calibration split and the target label pool in proportions (1 - alpha, alpha).
Arms: R0 frozen; R1 quantile-preserve; R2 importance-weighted re-tune; R3 threshold re-tune
(adaptation-only and pooled); R4 isotonic benefit recalibration; R5 probe refit (benefit probe,
every severity and budget, on the seeds given by --r5-seeds).
Writes `recal.csv` (one row per arm, k and draw) and `severity.csv`; per-target parts in `recal_parts/`.
"""

from __future__ import annotations

import argparse
import copy
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cascade_shift.analysis import (
    ALPHAS,
    FAMILIES,
    HEADLINE_LAMBDA,
    SEEDS,
    family_mask,
    load_family,
    mixture,
    mixture_orders,
    source_mask,
    target_mask,
)
from cascade_shift.cascade.metrics import auroc
from cascade_shift.cascade.simulate import best_threshold, budget_threshold, u_star, utility, utility_refs
from cascade_shift.config import PAIRS
from cascade_shift.io import load_all_features
from cascade_shift.probes.linear import POOLINGS, escalation_score, fit_logreg, probe_labels, standardise

BUDGETS_K = (10, 25, 50, 100, 250, 500, 1000)
N_DRAWS = 20
ROUTERS = ("benefit", "correctness")
R5_SEEDS = (0,)  # probe refits are the expensive arm: one mixture seed, every severity and budget


def rng_for(*keys) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32("/".join(map(str, keys)).encode()))


def domain_proba(Xa, Xb, seed: int) -> np.ndarray:
    """Cross-fitted P(D = 1 | x) for the rows of [Xa (D=0); Xb (D=1)], PCA-50 + logistic inside folds."""
    X = np.concatenate([Xa, Xb]).astype(np.float32)
    y = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))].astype(int)
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        m = make_pipeline(StandardScaler(), PCA(50, random_state=seed), LogisticRegression(max_iter=1000)).fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    return p


def isotonic_threshold_rule(v_fit, y_fit, w_fit, lam):
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(v_fit, y_fit, sample_weight=w_fit)
    return lambda v: iso.predict(v) > lam


def u_rule(s, l, esc, lam):
    return float(np.where(esc, l, s).mean() - lam * esc.mean())


def pooled_weights(n_cal, n_tgt):
    return n_cal / n_tgt if n_tgt else 0.0


def run_target(analysis, features_root, pair, fam, target, seeds=SEEDS, n_draws=N_DRAWS, r5_seeds=R5_SEEDS,
               r5_draws=N_DRAWS, r5_alphas=ALPHAS):
    lam = HEADLINE_LAMBDA
    df, V, head = load_family(analysis, fam)
    S, L = df["s"].to_numpy(), df["l"].to_numpy()
    cal = np.flatnonzero(source_mask(df, fam, "calib"))
    pool = np.flatnonzero(target_mask(df, fam, target, "label_pool"))
    n, n_ad = FAMILIES[fam]["mix_n"], FAMILIES[fam]["adapt_n"]
    out = pd.read_parquet(analysis / "outcomes.parquet")
    fm = family_mask(out, fam)
    assert (out["qid"][fm].to_numpy() == df["qid"].to_numpy()).all()
    feats, _ = load_all_features(features_root, pair, df["qid"])
    Z = {}
    for router in ROUTERS:
        li = int(head.loc[router, "layer_idx"])
        pi = POOLINGS.index(head.loc[router, "pooling"])
        Z[router] = standardise(feats[:, li, pi, :].astype(np.float32), source_mask(df, fam, "probe_train"))
    del feats
    tr = np.flatnonzero(source_mask(df, fam, "probe_train"))
    base_model = fit_logreg(Z["benefit"][tr], probe_labels(S[tr], L[tr], "benefit"), float(head.loc["benefit", "C"]))
    rows, sev = [], []
    for seed in seeds:
        src, tgt = mixture_orders(df, fam, target, "drawn", seed)
        for a in ALPHAS:
            ev, _ = mixture(src, tgt, a, n, seed)
            rng = rng_for(fam, target, seed, a)
            n_t = int(round(a * n_ad))
            ad = np.concatenate([rng.choice(cal, n_ad - n_t, replace=False), rng.choice(pool, n_t, replace=False)])
            ad_is_tgt = np.r_[np.zeros(n_ad - n_t, bool), np.ones(n_t, bool)]
            if seed == 0:
                p = domain_proba(Z["benefit"][cal], Z["benefit"][ev], seed)
                sev.append(dict(family=fam, target=target, alpha=a, severity_auroc=auroc(np.r_[np.zeros(len(cal)), np.ones(len(ev))], p)))
            for router in ROUTERS:
                v = V[router]
                se, le, ve = S[ev], L[ev], v[ev]
                u_max = u_star(se, le, ve, lam)
                t_s = best_threshold(S[cal], L[cal], v[cal], lam)
                u0 = utility(se, le, ve, t_s, lam)
                base = dict(family=fam, target=target, seed=seed, alpha=a, router=router, u_max=u_max, u_r0=u0,
                            u_triv=utility_refs(se, le, lam)[0])
                rows.append(dict(base, arm="R0", k=0, draw=0, new_labels=0, u=u0))
                r_s = float((v[cal] > t_s).mean())
                rows.append(dict(base, arm="R1", k=0, draw=0, new_labels=0, u=utility(se, le, ve, budget_threshold(v[ad], r_s), lam)))
                # R2: density-ratio weights on the calibration split, cross-fitted domain classifier
                p = domain_proba(Z[router][cal], Z[router][ad], seed)[: len(cal)]
                w = np.clip(p, 1e-6, 1 - 1e-6)
                w = w / (1 - w) * len(cal) / n_ad
                w = np.minimum(w, np.quantile(w, 0.99))
                t2 = best_threshold(S[cal], L[cal], v[cal], lam, w=w)
                rows.append(dict(base, arm="R2", k=0, draw=0, new_labels=0, u=utility(se, le, ve, t2, lam),
                                 ess=float(w.sum() ** 2 / (w ** 2).sum())))
                for k in BUDGETS_K:
                    if k > n_ad:
                        continue
                    for d in range(n_draws):
                        pick = rng_for(fam, target, seed, a, router, k, d).choice(n_ad, k, replace=False)
                        lab, lab_t = ad[pick], ad[pick][ad_is_tgt[pick]]
                        nt = len(lab_t)
                        meta = dict(base, k=k, draw=d, new_labels=nt)
                        t3 = best_threshold(S[lab], L[lab], v[lab], lam)
                        rows.append(dict(meta, arm="R3-adapt", u=utility(se, le, ve, t3, lam)))
                        pool_idx = np.r_[cal, lab_t]
                        pw = np.r_[np.ones(len(cal)), np.full(nt, pooled_weights(len(cal), nt))]
                        t3p = best_threshold(S[pool_idx], L[pool_idx], v[pool_idx], lam, w=pw)
                        rows.append(dict(meta, arm="R3-pooled", u=utility(se, le, ve, t3p, lam)))
                        rule = isotonic_threshold_rule(v[pool_idx], (L - S)[pool_idx], pw, lam)
                        rows.append(dict(meta, arm="R4", u=u_rule(se, le, rule(ve), lam)))
                if router == "benefit" and seed in r5_seeds and any(abs(a - x) < 1e-9 for x in r5_alphas):
                    rows += r5(S, L, Z[router], base_model, tr, fam, target, seed, a, cal, ad, ad_is_tgt, ev, lam, base, r5_draws)
    return rows, sev


def r5(S, L, Z, base_model, tr, fam, target, seed, a, cal, ad, ad_is_tgt, ev, lam, base, n_draws):
    """R5: refit the benefit probe on probe-train + a fit half; tune t on held-out calibration data."""
    rows = []
    for k in BUDGETS_K:
        if k > len(ad):
            continue
        for d in range(n_draws):
            rng = rng_for("R5", fam, target, seed, a, k, d)
            pick = rng.choice(len(ad), k, replace=False)
            fit, calh = pick[: (k + 1) // 2], pick[(k + 1) // 2:]
            fit_rows = ad[fit]
            X = np.r_[tr, fit_rows]
            y = probe_labels(S[X], L[X], "benefit")
            model = refit_from(base_model, Z[X], y)
            counts = np.bincount(y, minlength=4)
            cal_keep = np.setdiff1d(cal, fit_rows)
            ch_t = ad[calh][ad_is_tgt[calh]]
            thr_idx = np.r_[cal_keep, ch_t]
            w = np.r_[np.ones(len(cal_keep)), np.full(len(ch_t), pooled_weights(len(cal_keep), len(ch_t)))]
            v_thr = escalation_score(model, Z[thr_idx], "benefit")
            t = best_threshold(S[thr_idx], L[thr_idx], v_thr, lam, w=w)
            v_ev = escalation_score(model, Z[ev], "benefit")
            rows.append(dict(base, arm="R5", k=k, draw=d, new_labels=int(ad_is_tgt[pick].sum()),
                             u=utility(S[ev], L[ev], v_ev, t, lam), class_counts="/".join(map(str, counts))))
    return rows


def refit_from(base, Z, y):
    """Refit `base` on (Z, y) starting from its coefficients (same convex objective, fewer iterations)."""
    m = copy.deepcopy(base)
    if set(np.unique(y)) != set(m.classes_):
        return fit_logreg(Z, y, m.C)
    m.set_params(warm_start=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return m.fit(Z, y)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", type=Path, required=True)
    ap.add_argument("--features-root", type=Path, required=True)
    ap.add_argument("--pair", choices=sorted(PAIRS), default="qwen05")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--targets", nargs="+", help="subset of targets (smoke tests)")
    ap.add_argument("--draws", type=int, default=N_DRAWS)
    ap.add_argument("--r5-seeds", type=int, nargs="*", default=list(R5_SEEDS), help="seeds that also run R5")
    ap.add_argument("--r5-draws", type=int, default=N_DRAWS, help="label draws per budget for R5")
    ap.add_argument("--r5-alphas", type=float, nargs="+", default=list(ALPHAS), help="severities that run R5")
    args = ap.parse_args()
    targets = [("A", t) for t in FAMILIES["A"]["targets"]] + [("B", t) for t in FAMILIES["B"]["targets"]]
    targets = [j for j in targets if not args.targets or j[1] in args.targets]
    # one job per target and seed, each saved as it finishes, so an interrupted run resumes where it stopped
    parts = args.out / "recal_parts"
    parts.mkdir(parents=True, exist_ok=True)
    jobs = [(f, t, s) for f, t in targets for s in args.seeds if not (parts / f"{t}_seed{s}.csv").exists()]
    Parallel(n_jobs=args.jobs, verbose=10)(
        delayed(run_part)(args, f, t, s, parts) for f, t, s in sorted(jobs, key=lambda j: j[2] not in args.r5_seeds))
    recal = pd.concat([pd.read_csv(parts / f"{t}_seed{s}.csv") for _, t in targets for s in args.seeds])
    recal.to_csv(args.out / "recal.csv", index=False)
    sev = [pd.read_csv(parts / f"{t}_severity.csv") for _, t in targets if (parts / f"{t}_severity.csv").exists()]
    if sev:
        pd.concat(sev).to_csv(args.out / "severity.csv", index=False)


def run_part(args, fam: str, target: str, seed: int, parts: Path) -> None:
    rows, sev = run_target(args.analysis, args.features_root, args.pair, fam, target, (seed,), args.draws,
                           tuple(args.r5_seeds), args.r5_draws, tuple(args.r5_alphas))
    if sev:
        pd.DataFrame(sev).to_csv(parts / f"{target}_severity.csv", index=False)
    pd.DataFrame(rows).to_csv(parts / f"{target}_seed{seed}.csv", index=False)

if __name__ == "__main__":
    main()
