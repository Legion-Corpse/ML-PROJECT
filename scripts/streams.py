"""Streaming drift detection and recalibration (methodology C.10, E.3; hypothesis H6).

    python scripts/streams.py --analysis runs/analysis --out results

1. Calibrate the detectors per family on source-only streams resampled from the calibration split
   (no labels): KS level and CUSUM threshold h (kappa = 0.5) each get half of the false-alarm budget of
   one alarm per 10,000 queries; the combination is then checked against the full budget.
2. Validate the false-alarm rate on no-drift streams that use every source-test query once (20 orders).
3. Run abrupt, gradual and recurring streams (20 orders each) under the frozen threshold, scheduled
   recalibration (M in {500, 1000}, k in {25, 100}) and drift-triggered recalibration (k in {25, 100}),
   each with R3 (threshold re-tune on the k labels) or R4 (isotonic benefit map, pooled with the
   calibration split). Regret is measured against the empirical-maximum threshold of the static
   mixture at the nearest grid severity (seed 0).
Writes `stream_detectors.csv`, `stream_runs.csv` and `stream_curves.csv`.
"""

from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from cascade_shift.analysis import ALPHAS, FAMILIES, HEADLINE_LAMBDA, load_family, mixture, mixture_orders, source_mask, target_mask
from cascade_shift.cascade.simulate import best_threshold
from cascade_shift.streams import (
    DetectorConfig,
    build_stream,
    false_alarm_rate,
    outcome_false_alarm_rate,
    per_query_utility,
    run_policy,
    schedule,
)

N_ORDERS = 20
KAPPA = 0.5
KS_LEVELS = (0.1, 0.05, 0.02, 1e-2, 5e-3, 2e-3, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8)
H_GRID = tuple(range(4, 41, 2))
BUDGET = 1.0  # alarms per 10,000 queries
SCHEDULES = {
    "A": {"length": 7000, "abrupt-0.5": dict(kind="abrupt", onset=3000, alpha1=0.5),
          "abrupt-1": dict(kind="abrupt", onset=3000, alpha1=1.0),
          "gradual": dict(kind="gradual", onset=2000, end=6000),
          "recurring": dict(kind="recurring", onset=1000, period=1000)},
    "B": {"length": 3000, "abrupt-1": dict(kind="abrupt", onset=1000, alpha1=1.0),
          "gradual": dict(kind="gradual", onset=400, end=1800),
          "recurring": dict(kind="recurring", onset=500, period=500)},
}
POLICIES = [{"name": "frozen", "kind": "frozen"}]
for M in (500, 1000):
    for k in (25, 100):
        for m in ("R3", "R4"):
            POLICIES.append({"name": f"scheduled-M{M}-k{k}-{m}", "kind": "scheduled", "M": M, "k": k, "method": m})
for k in (25, 100):
    for m in ("R3", "R4"):
        POLICIES.append({"name": f"triggered-k{k}-{m}", "kind": "triggered", "k": k, "method": m})
# outcome-aware monitoring: a label for every `every`-th query feeds the outcome monitor (h calibrated per family)
OUTCOME_KAPPA = 0.05
OUTCOME_H_GRID = tuple(np.arange(1.0, 20.01, 0.5))
OUTCOME_POLICIES = [{"name": f"outcome-e{e}-k{k}-R3", "kind": "outcome", "every": e, "k": k, "method": "R3"}
                    for e in (20, 50) for k in (25, 100)]
OUTCOME_POLICIES += [{"name": f"hybrid-e{e}-k100-R3", "kind": "hybrid", "every": e, "k": 100, "method": "R3"}
                     for e in (20, 50)]


def rng_for(*keys) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32("/".join(map(str, keys)).encode()))


def calibrate(fam: str, cal_scores: np.ndarray) -> tuple[DetectorConfig, list[dict]]:
    """Most sensitive KS level and CUSUM h whose false-alarm rate is at most half the budget each."""
    rows, half = [], BUDGET / 2
    ks_level = KS_LEVELS[-1]
    for lv in KS_LEVELS:
        a, e = false_alarm_rate(cal_scores, DetectorConfig(lv, KAPPA, 1e9, True, False), 100, rng_for("ks", fam, lv))
        rows.append(dict(family=fam, detector="KS", param=lv, alarms=a, exposure=e, per_10k=1e4 * a / e))
        if 1e4 * a / e <= half:
            ks_level = lv
            break
    h = H_GRID[-1]
    for hh in H_GRID:
        a, e = false_alarm_rate(cal_scores, DetectorConfig(0.0, KAPPA, hh, False, True), 100, rng_for("cusum", fam, hh))
        rows.append(dict(family=fam, detector="CUSUM", param=hh, alarms=a, exposure=e, per_10k=1e4 * a / e))
        if 1e4 * a / e <= half:
            h = hh
            break
    cfg = DetectorConfig(ks_level, KAPPA, h)
    a, e = false_alarm_rate(cal_scores, cfg, 100, rng_for("both", fam))
    rows.append(dict(family=fam, detector="KS+CUSUM (calibration)", param=f"level={ks_level:g}, h={h}", alarms=a,
                     exposure=e, per_10k=1e4 * a / e))
    return cfg, rows


def validate(fam, df, V, cfg, cal_scores) -> dict:
    """Alarms per 10,000 queries on no-drift streams that use every source-test query once."""
    S, L = df["s"].to_numpy(), df["l"].to_numpy()
    src = np.flatnonzero(source_mask(df, fam, "test"))
    v = V["benefit"]
    alarms, exposure, per_order = 0, 0, []
    for o in range(N_ORDERS):
        rows = rng_for("nodrift", fam, o).permutation(src)
        res = run_policy(S[rows], L[rows], v[rows], np.zeros(len(rows), bool), HEADLINE_LAMBDA, 0.0,
                         {"kind": "triggered", "k": 100, "method": "R3"}, None, cfg, cal_scores)
        alarms += len(res["alarms"])
        exposure += len(rows)
        per_order.append(len(res["alarms"]))
    return dict(family=fam, detector="KS+CUSUM (no-drift validation)", param=f"{N_ORDERS} orders of {len(src)}",
                alarms=alarms, exposure=exposure, per_10k=1e4 * alarms / exposure,
                orders_with_alarm=int(np.sum(np.array(per_order) > 0)))


def calibrate_outcome(fam: str, s, l, v, t_s: float) -> tuple[dict, list[dict]]:
    """Smallest CUSUM threshold h per sampling rate whose false-alarm rate is within the budget."""
    hs, rows = {}, []
    for every in sorted({p["every"] for p in OUTCOME_POLICIES}):
        for h in OUTCOME_H_GRID:
            a, e = outcome_false_alarm_rate(s, l, v, t_s, HEADLINE_LAMBDA, every, OUTCOME_KAPPA, h, 100,
                                            rng_for("outcome", fam, every, h))
            if 1e4 * a / e <= BUDGET:
                hs[every] = float(h)
                rows.append(dict(family=fam, detector=f"outcome monitor (1 label per {every})",
                                 param=f"kappa={OUTCOME_KAPPA}, h={h:g}", alarms=a, exposure=e, per_10k=1e4 * a / e))
                break
    return hs, rows


def run_target(analysis: Path, fam: str, target: str, cfg: DetectorConfig, policies: list[dict]) -> tuple[list, list]:
    lam = HEADLINE_LAMBDA
    df, V, _ = load_family(analysis, fam)
    S, L, v = df["s"].to_numpy(), df["l"].to_numpy(), V["benefit"]
    cal = np.flatnonzero(source_mask(df, fam, "calib"))
    t_s = best_threshold(S[cal], L[cal], v[cal], lam)
    cal_t = (S[cal], L[cal], v[cal])
    src_pool = np.flatnonzero(source_mask(df, fam, "test"))
    tgt_pool = np.flatnonzero(target_mask(df, fam, target, "test"))
    # oracle reference thresholds: empirical maximum on the static seed-0 mixture at each grid severity
    msrc, mtgt = mixture_orders(df, fam, target, "drawn", 0)
    t_ref = {}
    for a in ALPHAS:
        idx, _ = mixture(msrc, mtgt, a, FAMILIES[fam]["mix_n"], 0)
        t_ref[a] = best_threshold(S[idx], L[idx], v[idx], lam)
    runs, curves = [], []
    length = SCHEDULES[fam]["length"]
    for sname, spec in SCHEDULES[fam].items():
        if sname == "length":
            continue
        alpha = schedule(spec["kind"], length, spec["onset"], spec.get("end"), spec.get("alpha1", 1.0), spec.get("period"))
        cum = {p["name"]: np.zeros(length // 100) for p in policies}
        for o in range(N_ORDERS):
            rows, is_t = build_stream(src_pool, tgt_pool, alpha, rng_for("stream", fam, target, sname, o))
            s, l, vv = S[rows], L[rows], v[rows]
            grid_a = np.round(alpha * 10) / 10
            ref_t = np.array([t_ref[round(float(a), 1)] for a in grid_a])
            u_ref = per_query_utility(s, l, vv > ref_t, lam)
            for p in policies:
                res = run_policy(s, l, vv, is_t, lam, t_s, p, cal_t, cfg, v[cal])
                reg = np.cumsum(u_ref - res["u"])
                onset = spec["onset"]
                first_after = [a for a in res["alarms"] if a >= onset]
                runs.append(dict(family=fam, target=target, schedule=sname, order=o, policy=p["name"],
                                 kind=p["kind"], k=p.get("k", 0), method=p.get("method", ""), M=p.get("M", 0),
                                 every=p.get("every", 0),
                                 regret=reg[-1], regret_after_onset=reg[-1] - (reg[onset - 1] if onset else 0.0),
                                 utility=res["u"].mean(), labels=int(res["labels"].sum()),
                                 target_labels=int(res["target_labels"].sum()), updates=len(res["updates"]),
                                 alarms=len(res["alarms"]), alarms_before_onset=sum(a < onset for a in res["alarms"]),
                                 delay=(first_after[0] - onset) if first_after else np.nan))
                cum[p["name"]] += reg[99::100] / N_ORDERS
        for name, c in cum.items():
            curves += [dict(family=fam, target=target, schedule=sname, policy=name, step=100 * (j + 1), regret=r)
                       for j, r in enumerate(c)]
    return runs, curves


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--outcome-only", action="store_true",
                    help="run only the frozen, outcome-monitor and hybrid policies; files get an _outcome suffix")
    args = ap.parse_args()
    det_rows, cfgs, pols = [], {}, {}
    for fam in ("A", "B"):
        df, V, _ = load_family(args.analysis, fam)
        cal = source_mask(df, fam, "calib")
        cal_scores = V["benefit"][cal]
        cfg, rows = calibrate(fam, cal_scores)
        rows.append(validate(fam, df, V, cfg, cal_scores))
        s, l, v = df["s"].to_numpy()[cal], df["l"].to_numpy()[cal], cal_scores
        hs, orows = calibrate_outcome(fam, s, l, v, best_threshold(s, l, v, HEADLINE_LAMBDA))
        rows += orows
        det_rows += rows
        cfgs[fam] = cfg
        outcome = [dict(p, kappa=OUTCOME_KAPPA, h=hs[p["every"]]) for p in OUTCOME_POLICIES]
        pols[fam] = (POLICIES[:1] + outcome) if args.outcome_only else (POLICIES + outcome)
        print(pd.DataFrame(rows).to_string(index=False), flush=True)
    jobs = [(fam, t) for fam in ("A", "B") for t in FAMILIES[fam]["targets"]]
    res = Parallel(n_jobs=args.jobs, verbose=10)(
        delayed(run_target)(args.analysis, f, t, cfgs[f], pols[f]) for f, t in jobs)
    args.out.mkdir(parents=True, exist_ok=True)
    sfx = "_outcome" if args.outcome_only else ""
    pd.DataFrame(det_rows).to_csv(args.out / f"stream_detectors{sfx}.csv", index=False)
    pd.DataFrame([r for x in res for r in x[0]]).to_csv(args.out / f"stream_runs{sfx}.csv", index=False)
    pd.DataFrame([r for x in res for r in x[1]]).to_csv(args.out / f"stream_curves{sfx}.csv", index=False)


if __name__ == "__main__":
    main()
