"""Probe design factors under shift (hypotheses H3, H4): every layer x pooling x target configuration.

    python scripts/config_sweep.py --analysis runs/analysis --out results

For each configuration the source threshold is tuned on the calibration split and the routing metrics
are computed on the alpha = 0 and alpha = 1 mixtures of every target (drawn variant, seeds 0-4,
headline lambda). Writes `config_sweep.csv`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cascade_shift.analysis import FAMILIES, HEADLINE_LAMBDA, SEEDS, load_family, mixture, mixture_orders, source_mask
from cascade_shift.cascade.metrics import auroc, nrq
from cascade_shift.cascade.simulate import best_threshold, u_star, utility, utility_refs
from cascade_shift.probes.linear import outcome_class


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    lam = HEADLINE_LAMBDA
    sel = pd.read_csv(args.analysis / "probe_selection.csv")
    rows = []
    for fam in ("A", "B"):
        df, _, _ = load_family(args.analysis, fam)
        S, L = df["s"].to_numpy(), df["l"].to_numpy()
        cal = source_mask(df, fam, "calib")
        n = FAMILIES[fam]["mix_n"]
        for _, c in sel[sel.family == fam].iterrows():
            v = df[f"{c.target}_L{c.layer}_{c.pooling}"].to_numpy(float)
            t_s = best_threshold(S[cal], L[cal], v[cal], lam)
            for tgt in FAMILIES[fam]["targets"]:
                for seed in SEEDS:
                    src, tg = mixture_orders(df, fam, tgt, "drawn", seed)
                    for a in (0.0, 1.0):
                        idx, _ = mixture(src, tg, a, n, seed)
                        s, l, vv = S[idx], L[idx], v[idx]
                        o = outcome_class(s, l)
                        triv, orc = utility_refs(s, l, lam)
                        u_max, u = u_star(s, l, vv, lam), utility(s, l, vv, t_s, lam)
                        rows.append(dict(family=fam, target=tgt, probe=c.target, layer=c.layer, pooling=c.pooling,
                                         seed=seed, alpha=a, val_auroc=c.val_auroc_own, nrq=nrq(s, l, vv),
                                         auroc_helps=auroc((o == 2).astype(int), vv), u=u, u_max=u_max, ttr=u_max - u,
                                         eta=(u_max - triv) / (orc - triv) if orc - triv > 1e-9 else np.nan,
                                         margin=u - triv))
        print("done", fam, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "config_sweep.csv", index=False)


if __name__ == "__main__":
    main()
