"""Summary tables computed from the committed analysis outputs (no generation runs needed).

    python scripts/summary_tables.py --results results

1. `ttr_predictors.csv`: what predicts threshold transfer regret. Spearman correlation between the excess
   TTR, TTR(alpha) - TTR(0), and three label-free or probe-level diagnostics: the probe's calibration error
   (ECE), the drop in its "escalation helps" AUROC and the KS shift of its scores. Drawn mixtures of the
   confirmatory targets, alpha = 0.1-1, mean over the five mixture seeds (n = 50 points per router).
2. `decomposition_by_lambda.csv`: the loss decomposition at full shift for every price lambda (benefit probe,
   mean of five seeds; Family A drawn, Family B relation-stratified), with the source escalation rate and the
   share of the loss in each term.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from cascade_shift.analysis import HEADLINE_LAMBDA
from cascade_shift.config import FAMILY_A_CONFIRMATORY_TARGETS, POPQA_BANDS

CONFIRMATORY = {"A": FAMILY_A_CONFIRMATORY_TARGETS, "B": POPQA_BANDS[1:]}
TERMS = ("d_cap", "d_head", "d_eff", "d_trans")


def confirmatory(p: pd.DataFrame) -> pd.DataFrame:
    keep = pd.Series(False, index=p.index)
    for fam, targets in CONFIRMATORY.items():
        keep |= (p["family"] == fam) & p["target"].isin(targets)
    return p[keep]


def ttr_predictors(p: pd.DataFrame) -> pd.DataFrame:
    p = confirmatory(p[(p["lam"] == HEADLINE_LAMBDA) & (p["variant"] == "drawn")])
    m = p.groupby(["router", "family", "target", "alpha"])[["ttr", "ece", "auroc_helps", "score_ks"]].mean().reset_index()
    base = m[m["alpha"] == 0].set_index(["router", "family", "target"])
    m = m.join(base[["ttr", "auroc_helps"]].add_suffix("_0"), on=["router", "family", "target"])
    m = m[m["alpha"] > 0].assign(excess_ttr=lambda d: d["ttr"] - d["ttr_0"],
                                 auroc_drop=lambda d: d["auroc_helps_0"] - d["auroc_helps"])
    rows = []
    for router, g in m.groupby("router"):
        for name, col in (("calibration error (ECE)", "ece"), ("drop in 'helps' AUROC", "auroc_drop"),
                          ("score shift (KS)", "score_ks")):
            if g[col].notna().sum() > 2:
                rows.append(dict(router=router, predictor=name, spearman_rho=spearmanr(g[col], g["excess_ttr"]).statistic,
                                 n=int(g[col].notna().sum())))
    return pd.DataFrame(rows)


def decomposition_by_lambda(p: pd.DataFrame) -> pd.DataFrame:
    p = confirmatory(p[(p["router"] == "benefit")])
    p = p[((p["family"] == "A") & (p["variant"] == "drawn")) | ((p["family"] == "B") & (p["variant"] == "relstrat"))]
    r0 = p[p["alpha"] == 0].groupby(["family", "target", "lam"])["r"].mean().rename("r_source")
    d = p[p["alpha"] == 1].groupby(["family", "target", "lam"])[["loss", *TERMS, "ttr"]].mean().join(r0)
    for t in TERMS:
        d[f"{t}_share"] = d[t] / d["loss"]
    return d.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args()
    p = pd.read_csv(args.results / "static_points.csv")
    pred = ttr_predictors(p)
    pred.to_csv(args.results / "ttr_predictors.csv", index=False)
    print(pred.round(3).to_string(index=False))
    dec = decomposition_by_lambda(p)
    dec.to_csv(args.results / "decomposition_by_lambda.csv", index=False)
    show = dec[["family", "target", "lam", "r_source", "loss", "d_cap_share", "d_trans_share"]]
    print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
