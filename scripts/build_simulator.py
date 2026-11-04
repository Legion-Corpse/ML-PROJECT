"""Interactive shift simulator: one self-contained HTML page built from the committed analysis outputs.

    python scripts/build_simulator.py

Reads results/*.csv, results/outcomes.csv.gz and data/judge_items.csv.gz, and writes demo/simulator.html,
which opens offline in any browser (no server, no network, no installs). The page is demo/template.html
with the extracted numbers inlined as JSON. Every number on the page is computed here, the same way as in
the final report: routing curves for mixture seed 0, metrics as the mean of the five mixture seeds at the
headline price, recovery as in Fig. 4 and the stream regret as in Table V of the report.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cascade_shift.analysis import HEADLINE_LAMBDA
from cascade_shift.config import FAMILY_A_CONFIRMATORY_TARGETS, POPQA_BANDS

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TARGETS = {  # confirmatory targets only; SciQ is exploratory
    "nq_open": dict(label="NQ-Open", family="A", note="search-engine questions"),
    "hotpotqa": dict(label="HotpotQA", family="A", note="multi-step questions"),
    "T1": dict(label="PopQA T1", family="B", note="less popular entities"),
    "T2": dict(label="PopQA T2", family="B", note="rarer entities"),
    "T3": dict(label="PopQA T3", family="B", note="rarest entities"),
}
ROUTERS = ("benefit", "correctness")
CONFIRMATORY = {"A": list(FAMILY_A_CONFIRMATORY_TARGETS), "B": list(POPQA_BANDS[1:])}
STREAM_POLICIES = {"frozen": "frozen", "scheduled-M1000-k100-R3": "scheduled",
                   "triggered-k100-R3": "triggered", "hybrid-e20-k100-R3": "hybrid"}
STREAM_SCHEDULES = ("abrupt-1", "gradual", "recurring")
# hand-picked test questions (TriviaQA) on which the rule grader, exact match and the LLM judge all agree
EXAMPLES = {
    "11": ["triviaqa:sfq_17020", "triviaqa:qg_2166", "triviaqa:qw_14324", "triviaqa:qf_1308", "triviaqa:odql_12424",
           "triviaqa:odql_2653"],
    "01": ["triviaqa:qg_4615", "triviaqa:sfq_1293", "triviaqa:sfq_13946", "triviaqa:qw_11908", "triviaqa:sfq_17324",
           "triviaqa:bb_7795"],
    "00": ["triviaqa:sfq_9657", "triviaqa:sfq_4284", "triviaqa:wh_495", "triviaqa:qw_7468", "triviaqa:qw_13131",
           "triviaqa:odql_981"],
    "10": ["triviaqa:qw_7873", "triviaqa:sfq_2213", "triviaqa:bb_6382", "triviaqa:qg_1362", "triviaqa:sfq_19279",
           "triviaqa:tc_133"],
}


def num(x, nd: int = 6):
    """Rounded for the page; curves use 4 decimals, displayed metrics 6 so that rounding once more on the page
    matches the report."""
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def curves() -> dict:
    c = pd.read_csv(RES / "curves.csv")
    out = {}
    for t in TARGETS:
        d = c[c.target == t]
        per_alpha = []
        for a in sorted(d.alpha.unique()):
            e = d[d.alpha == a]
            b = e[e.router == "benefit"].sort_values("r")
            row = {"oracle": [num(v, 4) for v in b.oracle], "random": [num(v, 4) for v in b.random]}
            for router in ROUTERS:
                row[router] = [num(v, 4) for v in e[e.router == router].sort_values("r").acc]
            per_alpha.append(row)
        out[t] = per_alpha
    return out


def points() -> dict:
    p = pd.read_csv(RES / "static_points.csv")
    p = p[(p.lam == HEADLINE_LAMBDA) & (p.variant == "drawn") & p.router.isin(ROUTERS) & p.target.isin(list(TARGETS))]
    cols = ["auroc_helps", "auroc_err", "ttr", "nrq", "fda", "r", "acc", "u", "u_max"]
    mean = p.groupby(["target", "router", "alpha"])[cols].mean()
    seed0 = p[p.seed == 0].set_index(["target", "router", "alpha"])[["r", "acc"]]
    out = {}
    for t in TARGETS:
        out[t] = {}
        for router in ROUTERS:
            rows = []
            for a in sorted(p.alpha.unique()):
                m, s = mean.loc[(t, router, a)], seed0.loc[(t, router, a)]
                rows.append({**{k: num(m[k]) for k in cols}, "r0": num(s["r"]), "acc0": num(s["acc"])})
            out[t][router] = rows
    return out


def routers_at_source() -> dict:
    p = pd.read_csv(RES / "static_points.csv")
    p = p[(p.lam == HEADLINE_LAMBDA) & (p.variant == "drawn") & (p.alpha == 0) & p.router.isin(ROUTERS)]
    g = p.groupby(["family", "router"])[["auroc_err", "auroc_helps", "nrq"]].mean()
    return {f: {r: {k: num(g.loc[(f, r), k]) for k in g.columns} for r in ROUTERS} for f in ("A", "B")}


def decomposition() -> list:
    d = pd.read_csv(RES / "decomposition_by_lambda.csv")
    keep = ["target", "lam", "loss", "d_cap", "d_head", "d_eff", "d_trans", "r_source"]
    return [{k: (row[k] if k == "target" else num(row[k])) for k in keep} for _, row in d.iterrows()]


def recovery() -> dict:
    r = pd.read_csv(RES / "recal.csv")
    r = r[(r.router == "benefit") & r.target.isin(list(TARGETS)) & r.alpha.isin([0.6, 1.0])]
    den = r.u_max - r.u_r0
    r = r.assign(rho=(r.u - r.u_r0) / den.where(den >= 0.005))
    out = {}
    for (t, a), d in r.groupby(["target", "alpha"]):
        arms = {}
        for arm in ("R3-adapt", "R3-pooled", "R5"):
            g = d[d.arm == arm].groupby("k").rho.mean()
            arms[arm] = {int(k): num(v) for k, v in g.items() if np.isfinite(v)}
        flat = {arm: num(d[d.arm == arm].rho.mean()) for arm in ("R1", "R2")}
        out.setdefault(t, {})[f"{a:.1f}"] = {"arms": arms, **flat}
    return out


def streams() -> dict:
    runs = pd.concat([pd.read_csv(RES / "stream_runs.csv"), pd.read_csv(RES / "stream_runs_outcome.csv")])
    cur = pd.concat([pd.read_csv(RES / "stream_curves.csv"), pd.read_csv(RES / "stream_curves_outcome.csv")])
    out = {}
    for fam, targets in CONFIRMATORY.items():
        out[fam] = {}
        for sch in STREAM_SCHEDULES:
            ru = runs[(runs.family == fam) & runs.target.isin(targets) & (runs.schedule == sch)]
            cu = cur[(cur.family == fam) & cur.target.isin(targets) & (cur.schedule == sch)]
            entry = {"policies": {}}
            for pol, key in STREAM_POLICIES.items():
                c = cu[cu.policy == pol].groupby("step").regret.mean()  # mean over targets of 20-order means
                rr = ru[ru.policy == pol]
                entry["steps"] = [int(s) for s in c.index]
                entry["policies"][key] = {"regret": [round(float(v), 2) for v in c], "total": num(rr.regret.mean()),
                                          "labels": num(rr.labels.mean())}
            delay = ru[ru.policy == "triggered-k100-R3"].delay
            entry["median_delay"] = num(delay.median())
            entry["detected"] = num(delay.notna().mean())
            out[fam][sch] = entry
    return out


def outcome_shares() -> dict:
    o = pd.read_csv(RES / "outcomes.csv.gz")
    o = o[o.split == "test"]
    o = o.assign(group=np.where(o.dataset == "popqa", "popqa_" + o.band.fillna(""), o.dataset))
    out = {}
    for g in ("triviaqa", "nq_open", "hotpotqa", "popqa_source", "popqa_T1", "popqa_T2", "popqa_T3"):
        d = o[o.group == g]
        out[g] = {"n": int(len(d)), **{f"{s}{l}": num(((d.s == s) & (d.l == l)).mean()) for s in (0, 1) for l in (0, 1)}}
    return out


def gold(golds: str) -> str:
    """The first gold alias, in title case when TriviaQA writes it in capitals."""
    first = golds.split(" | ")[0].strip()
    return first.title() if first.isupper() else first


def examples() -> dict:
    j = pd.read_csv(ROOT / "data" / "judge_items.csv.gz")
    o = pd.read_csv(RES / "outcomes.csv.gz").set_index("qid")
    q = j.drop_duplicates("qid").set_index("qid")
    pred = j.pivot_table(index="qid", columns="role", values="pred", aggfunc="first")
    out = {}
    for cls, ids in EXAMPLES.items():
        rows = []
        for qid in ids:
            s, l = int(o.at[qid, "s"]), int(o.at[qid, "l"])
            agree = s == o.at[qid, "s_em"] == o.at[qid, "s_judge"] and l == o.at[qid, "l_em"] == o.at[qid, "l_judge"]
            assert f"{s}{l}" == cls and agree, qid
            rows.append({"q": " ".join(str(q.at[qid, "question"]).replace('""', '"').split()).strip('"'),
                         "gold": gold(str(q.at[qid, "golds"])),
                         "small": str(pred.at[qid, "small"]), "large": str(pred.at[qid, "large"])})
        out[cls] = rows
    return out


def main() -> None:
    data = {"lam": HEADLINE_LAMBDA, "targets": TARGETS, "curves": curves(), "points": points(),
            "routers": routers_at_source(), "decomp": decomposition(), "recovery": recovery(),
            "streams": streams(), "shares": outcome_shares(), "examples": examples()}
    blob = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    html = (ROOT / "demo" / "template.html").read_text().replace("/*__DATA__*/null", blob)
    out = ROOT / "demo" / "simulator.html"
    out.write_text(html)
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
