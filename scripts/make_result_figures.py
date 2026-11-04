"""Figures for the results document (PNG, 200 dpi) from the analysis outputs.

    python scripts/make_result_figures.py --analysis results --results results --out docs/figures

Every input is committed under results/ (probe_selection.csv, outcomes.csv.gz and the analysis CSVs), so
the figures can be regenerated without the generation runs. `--analysis runs/analysis` also works.

With --paper, the four figures of the final report are written as vector PDFs to <out>/paper/, drawn at the
IEEE two-column text width with 8 pt text and without the overall title (the caption carries it).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
ROUTER_COLOR = {"benefit": SERIES[0], "correctness": SERIES[1], "logprob_mean": SERIES[2]}
ROUTER_LABEL = {"benefit": "Benefit probe", "correctness": "Correctness probe", "logprob_mean": "Mean log-prob"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIVERGE = LinearSegmentedColormap.from_list("div", ["#c0392b", "#e88a80", "#f0efec", "#86b6ef", "#1c5cab"])
TARGET_LABEL = {"nq_open": "NQ-Open", "hotpotqa": "HotpotQA", "sciq": "SciQ (exploratory)",
                "T1": "PopQA T1", "T2": "PopQA T2", "T3": "PopQA T3"}
TARGETS = ["nq_open", "hotpotqa", "T1", "T2", "T3", "sciq"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
    "axes.facecolor": "white", "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2,
})


PAPER = {"on": False, "width": 7.0}  # inches; IEEEtran two-column text width is 7.16 in


def save(fig, out: Path, name: str):
    if PAPER["on"]:
        if fig._suptitle is not None:  # the overall title moves to the LaTeX caption
            fig._suptitle.remove()
            fig._suptitle = None
        axes = fig.get_axes()
        if len(axes) == 1:
            axes[0].set_title("")
        w, h = fig.get_size_inches()
        anchors = [leg.get_bbox_to_anchor().transformed(fig.transFigure.inverted()) for leg in fig.legends]
        new_h = h * PAPER["width"] / w * PAPER.get("stretch", {}).get(name, 1.0)
        fig.set_size_inches(PAPER["width"], new_h)
        for leg, bb in zip(fig.legends, anchors):  # keep each figure legend's offset in inches, not in figure fraction
            leg.set_bbox_to_anchor((bb.x0, bb.y0 * h / new_h), transform=fig.transFigure)
        out = out / "paper"
        out.mkdir(parents=True, exist_ok=True)
        name = Path(name).with_suffix(".pdf").name
    fig.savefig(out / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / name)


def fig_probe_auroc(analysis: Path, out: Path):
    sel = pd.read_csv(analysis / "probe_selection.csv")
    pools = ["prompt_last", "answer_last", "answer_mean"]
    plabel = ["prompt\n(pre-gen.)", "last answer\ntoken", "answer\nmean"]
    fig, axes = plt.subplots(1, 4, figsize=(9.2, 3.2), constrained_layout=True)
    panels = [("A", "correctness", "TriviaQA: correctness"), ("A", "benefit", "TriviaQA: benefit"),
              ("B", "correctness", "PopQA: correctness"), ("B", "benefit", "PopQA: benefit")]
    for ax, (fam, tgt, title) in zip(axes, panels):
        g = sel[(sel.family == fam) & (sel.target == tgt)]
        m = g.pivot(index="layer", columns="pooling", values="val_auroc_own")[pools]
        ax.imshow(m.to_numpy(), cmap=BLUES, aspect="auto", vmin=m.to_numpy().min() - 0.02, vmax=m.to_numpy().max())
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                val = m.iat[i, j]
                dark = val > (m.to_numpy().min() + m.to_numpy().max()) / 2
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=7.5, color="white" if dark else INK)
        h = g[g.headline].iloc[0]
        hi, hj = list(m.index).index(h.layer), pools.index(h.pooling)
        ax.add_patch(plt.Rectangle((hj - 0.5, hi - 0.5), 1, 1, fill=False, ec=INK, lw=2))
        ax.set_xticks(range(3), plabel, fontsize=7)
        ax.set_yticks(range(len(m.index)), m.index)
        ax.set_ylabel("layer" if ax is axes[0] else "")
        ax.set_title(title)
        ax.grid(False)
    fig.suptitle("Probe-validation AUROC by layer and pooling (outlined: selected configuration)", fontsize=9.5, color=INK)
    save(fig, out, "res_fig1_probe_auroc.png")


def fig_headroom(analysis: Path, out: Path):
    o = (pd.read_parquet(analysis / "outcomes.parquet") if (analysis / "outcomes.parquet").exists()
         else pd.read_csv(analysis / "outcomes.csv.gz"))
    o = o[o.split == "test"].copy()
    o["group"] = np.where(o.dataset == "popqa", "PopQA " + o.band.fillna(""), o.dataset)
    order = ["triviaqa", "nq_open", "hotpotqa", "sciq", "PopQA source", "PopQA T1", "PopQA T2", "PopQA T3"]
    lab = {"triviaqa": "TriviaQA", "nq_open": "NQ-Open", "hotpotqa": "HotpotQA", "sciq": "SciQ"}
    g = o.groupby("group").apply(lambda d: pd.Series({
        "Small model": d.s.mean(), "Large model": d.l.mean(),
        "Escalation fixes (p01)": ((d.s == 0) & (d.l == 1)).mean(),
        "Escalation breaks (p10)": ((d.s == 1) & (d.l == 0)).mean()})).loc[order]
    fig, ax = plt.subplots(figsize=(8.6, 3.1), constrained_layout=True)
    x = np.arange(len(g))
    w = 0.2
    for k, col in enumerate(g.columns):
        ax.bar(x + (k - 1.5) * w, g[col], w * 0.92, color=SERIES[k], label=col)
    ax.set_xticks(x, [lab.get(i, i) for i in g.index])
    ax.set_ylabel("fraction of test questions")
    ax.legend(ncol=4, loc="upper right")
    ax.set_ylim(0, max(0.7, g.to_numpy().max() * 1.15))
    ax.grid(axis="x", visible=False)
    ax.set_title("Accuracy of each model and the paired outcomes that decide the value of escalation")
    save(fig, out, "res_fig2_headroom.png")


def fig_curves(results: Path, out: Path):
    c = pd.read_csv(results / "curves.csv")
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.6), constrained_layout=True, sharex=True)
    for ax, tgt in zip(axes.flat, TARGETS):
        d = c[c.target == tgt]
        for a, ls in ((0.0, "--"), (1.0, "-")):
            e = d[(d.alpha == a) & (d.router == "benefit")]
            if a == 1.0:
                ax.plot(e.r, e.oracle, color=MUTED, lw=1.2, label="Oracle (α = 1)")
                ax.plot(e.r, e.random, color=MUTED, lw=1.2, ls=":", label="Random (α = 1)")
            for router in ("benefit", "correctness"):
                e = d[(d.alpha == a) & (d.router == router)]
                ax.plot(e.r, e.acc, color=ROUTER_COLOR[router], ls=ls,
                        label=f"{ROUTER_LABEL[router]} (α = {a:g})")
        ax.set_title(TARGET_LABEL[tgt])
        ax.set_xlim(0, 1)
    for ax in axes[1]:
        ax.set_xlabel("escalation rate r")
    for ax in axes[:, 0]:
        ax.set_ylabel("cascade accuracy A(r)")
    h, lbl = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lbl, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("Routing curves on the source mixture (α = 0, dashed) and the pure target (α = 1, solid), seed 0",
                 fontsize=9.5, color=INK)
    save(fig, out, "res_fig3_routing_curves.png")


def fig_vs_alpha(results: Path, out: Path, col: str, ylabel: str, title: str, name: str):
    p = pd.read_csv(results / "static_points.csv")
    p = p[(p.lam == 0.2) & (p.variant == "drawn")]
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.2), constrained_layout=True, sharex=True)
    for ax, tgt in zip(axes.flat, TARGETS):
        for router in ("benefit", "correctness", "logprob_mean"):
            g = p[(p.target == tgt) & (p.router == router)].groupby("alpha")[col]
            m, lo, hi = g.mean(), g.min(), g.max()
            ax.fill_between(m.index, lo, hi, color=ROUTER_COLOR[router], alpha=0.15, lw=0)
            ax.plot(m.index, m, color=ROUTER_COLOR[router], marker="o", ms=3.5, label=ROUTER_LABEL[router])
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_title(TARGET_LABEL[tgt])
    for ax in axes[1]:
        ax.set_xlabel("shift severity α")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    h, lbl = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lbl, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle(title, fontsize=9.5, color=INK)
    save(fig, out, name)


def fig_decomposition(results: Path, out: Path):
    p = pd.read_csv(results / "static_points.csv")
    p = p[(p.lam == 0.2) & (p.router == "benefit") & (p.alpha == 1.0)]
    rows = [(t, v) for t in TARGETS for v in ("drawn", "relstrat") if not (t in ("nq_open", "hotpotqa", "sciq") and v == "relstrat")]
    terms = [("d_cap", "Capability"), ("d_head", "Headroom"), ("d_eff", "Routing efficiency"), ("d_trans", "Threshold transport")]
    vals = pd.DataFrame([p[(p.target == t) & (p.variant == v)][[k for k, _ in terms] + ["loss"]].mean() for t, v in rows])
    labels = [TARGET_LABEL[t].replace(" (exploratory)", "*") + ("\nrel.-strat." if v == "relstrat" else "") for t, v in rows]
    fig, ax = plt.subplots(figsize=(9.2, 3.4), constrained_layout=True)
    x = np.arange(len(rows))
    pos, neg = np.zeros(len(rows)), np.zeros(len(rows))
    for k, (col, name) in enumerate(terms):
        v = vals[col].fillna(0).to_numpy()
        bottom = np.where(v >= 0, pos, neg)
        ax.bar(x, v, 0.6, bottom=bottom, color=SERIES[k], label=name, edgecolor="white", linewidth=1)
        pos, neg = pos + np.maximum(v, 0), neg + np.minimum(v, 0)
    ax.scatter(x, vals["loss"], marker="D", s=28, color=INK, zorder=5, label="Total deployed loss L")
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xticks(x, labels, fontsize=7.5)
    ax.set_ylabel("utility lost (λ = 0.2)")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.grid(axis="x", visible=False)
    ax.set_title("Decomposition of the deployed loss at α = 1, benefit probe (mean of 5 seeds; Shapley split)")
    save(fig, out, "res_fig6_decomposition.png")


def fig_sre(results: Path, out: Path):
    b = pd.read_csv(results / "static_boot.csv")
    p = pd.read_csv(results / "static_points.csv")
    b = b[(b.router == "benefit") & (b.variant == "drawn") & b.stat.str.startswith("sre_")]
    p = p[(p.router == "benefit") & (p.variant == "drawn") & (p.seed == 0)]
    lams = sorted(p.lam.unique())
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 4.6), constrained_layout=True)
    lim = np.nanmax(np.abs(p.sre_margin))
    for ax, tgt in zip(axes.flat, TARGETS):
        m = p[p.target == tgt].pivot(index="lam", columns="alpha", values="sre_margin").loc[lams]
        lcb = b[b.target == tgt].assign(lam=lambda d: d.stat.str[4:].astype(float)).pivot(index="lam", columns="alpha", values="lo").loc[lams]
        im = ax.imshow(m.to_numpy(), cmap=DIVERGE, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto", origin="lower")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                if lcb.iat[i, j] > 0:
                    ax.text(j, i, "●", ha="center", va="center", fontsize=6, color=INK)
        ax.set_xticks(range(0, 11, 2), [f"{a:.1f}" for a in m.columns[::2]])
        ax.set_yticks(range(len(lams)), [f"{x:g}" for x in lams])
        ax.set_title(TARGET_LABEL[tgt])
        ax.grid(False)
    for ax in axes[1]:
        ax.set_xlabel("shift severity α")
    for ax in axes[:, 0]:
        ax.set_ylabel("escalation price λ")
    fig.colorbar(im, ax=axes, shrink=0.8, label="U(t_S) − U_triv (seed 0)")
    fig.suptitle("Safe Routing Envelope, frozen benefit threshold (● = 95% lower bound above zero)", fontsize=9.5, color=INK)
    save(fig, out, "res_fig7_sre.png")


def fig_recovery(results: Path, out: Path):
    r = pd.read_csv(results / "recal.csv")
    r = r[r.router == "benefit"]
    targets = [t for t in TARGETS if t != "sciq"]  # SciQ: no material transport loss to recover
    fig, axes = plt.subplots(2, 5, figsize=(10.5, 4.8), constrained_layout=True, sharex=True, sharey=True)
    for row, alpha in enumerate((0.6, 1.0)):
        for ax, tgt in zip(axes[row], targets):
            recovery_panel(ax, r[(r.alpha == alpha) & (r.target == tgt)])
            ax.set_title(f"{TARGET_LABEL[tgt]}, α = {alpha:g}")
    for ax in axes[1]:
        ax.set_xlabel("label budget k")
    for ax in axes[:, 0]:
        ax.set_ylabel("recovery fraction ρ")
    h, lbl = axes[1, 0].get_legend_handles_labels()
    fig.legend(h, lbl, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Recovery of the transport loss by recalibration arm, benefit probe (R0–R4: 5 seeds × 20 label draws; R5: seed 0, 5 draws; grey line: 90%)",
                 fontsize=9.5, color=INK)
    save(fig, out, "res_fig8_recovery.png")


def recovery_panel(ax, d):
    """Mean recovery fraction by label budget for one target and severity."""
    arms = [("R3-adapt", "R3 re-tune (adaptation only)", SERIES[0]),
            ("R3-pooled", "R3 re-tune (pooled; R4 isotonic coincides)", SERIES[1]), ("R5", "R5 probe refit", SERIES[6])]
    den = (d.u_max - d.u_r0)
    d = d.assign(rho=(d.u - d.u_r0) / den.where(den >= 0.005))
    for arm, name, col in arms:
        g = d[d.arm == arm].groupby("k").rho.mean()
        if len(g):
            ax.plot(g.index, g, marker="o", ms=3.5, color=col, label=name)
    for arm, name, ls in (("R1", "R1 quantile-preserve (0 labels)", ":"), ("R2", "R2 importance weights (0 labels)", "--")):
        v = d[d.arm == arm].rho.mean()
        if np.isfinite(v):
            ax.axhline(v, color=INK2, ls=ls, lw=1.2, label=name)
    ax.axhline(0.9, color=AXIS, lw=1)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xscale("log")
    ax.set_ylim(-0.6, 1.25)


STREAM_POLICIES = [("frozen", "Frozen threshold", MUTED, "-"),
                   ("scheduled-M1000-k100-R3", "Scheduled (every 1,000, k = 100)", SERIES[1], "-"),
                   ("triggered-k100-R3", "Drift-triggered (k = 100)", SERIES[0], "-"),
                   ("triggered-k25-R3", "Drift-triggered (k = 25)", SERIES[0], "--")]


def fig_stream_regret(results: Path, out: Path):
    c = pd.read_csv(results / "stream_curves.csv")
    panels = [("A", "nq_open", "abrupt-1"), ("A", "nq_open", "gradual"), ("A", "nq_open", "recurring"),
              ("B", "T1", "abrupt-1"), ("B", "T1", "gradual"), ("B", "T1", "recurring")]
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.2), constrained_layout=True)
    for ax, (fam, tgt, sch) in zip(axes.flat, panels):
        d = c[(c.family == fam) & (c.target == tgt) & (c.schedule == sch)]
        for pol, name, col, ls in STREAM_POLICIES:
            e = d[d.policy == pol]
            ax.plot(e.step, e.regret, color=col, ls=ls, label=name)
        ax.set_title(f"{TARGET_LABEL[tgt]}, {sch.replace('-1', ' (α → 1)')}")
        ax.axhline(0, color=AXIS, lw=0.8)
    for ax in axes[1]:
        ax.set_xlabel("stream step")
    for ax in axes[:, 0]:
        ax.set_ylabel("cumulative regret (utility)")
    h, lbl = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lbl, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Cumulative regret against the oracle threshold on streams (mean of 20 orders, R3 recalibration)",
                 fontsize=9.5, color=INK)
    save(fig, out, "res_fig9_stream_regret.png")


def fig_stream_pareto(results: Path, out: Path):
    r = pd.read_csv(results / "stream_runs.csv")
    r = r[(r.target != "sciq") & (r.method != "R4")]
    g = r.groupby(["family", "schedule", "kind", "policy"])[["regret", "labels"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), constrained_layout=True)
    marker = {"abrupt-0.5": "o", "abrupt-1": "s", "gradual": "^", "recurring": "D"}
    color = {"frozen": MUTED, "scheduled": SERIES[1], "triggered": SERIES[0]}
    for ax, fam in zip(axes, ("A", "B")):
        d = g[g.family == fam]
        for _, row in d.iterrows():
            ax.scatter(row.labels, row.regret, s=30, marker=marker[row.schedule], color=color[row.kind],
                       edgecolor="white", linewidth=0.6, zorder=3)
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlabel("labels requested per stream")
        ax.set_title({"A": "Domain shift (NQ-Open, HotpotQA)", "B": "Popularity shift (PopQA T1–T3)"}[fam])
    axes[0].set_ylabel("cumulative regret (utility)")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls="", marker="o", color=c, label=k) for k, c in color.items()]
    hs += [Line2D([], [], ls="", marker=m, color=INK2, label=s) for s, m in marker.items()]
    fig.legend(handles=hs, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Regret against labels used, by policy and stream (mean over targets and 20 orders; R3 recalibration)",
                 fontsize=9.5, color=INK)
    save(fig, out, "res_fig10_stream_pareto.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--analysis", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--paper", action="store_true", help="vector figures for the IEEE-format final report")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.paper:
        PAPER["on"] = True
        PAPER["stretch"] = {"res_fig3_routing_curves.png": 0.95, "res_fig8_recovery.png": 1.0,
                            "res_fig9_stream_regret.png": 0.88, "res_fig6_decomposition.png": 0.9}
        plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42,  # TrueType: IEEE PDF checks reject Type 3 fonts
                             "font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7.5,
                             "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
        fig_curves(args.results, args.out)
        fig_decomposition(args.results, args.out)
        fig_recovery(args.results, args.out)
        fig_stream_regret(args.results, args.out)
        return
    fig_probe_auroc(args.analysis, args.out)
    fig_headroom(args.analysis, args.out)
    if (args.results / "curves.csv").exists():
        fig_curves(args.results, args.out)
        fig_vs_alpha(args.results, args.out, "ttr", "TTR (utility, λ = 0.2)",
                     "Threshold transfer regret vs severity (mean of 5 seeds; band: seed range)", "res_fig4_ttr.png")
        fig_vs_alpha(args.results, args.out, "nrq", "NRQ (0 = random, 1 = oracle)",
                     "Normalised routing quality vs severity (mean of 5 seeds; band: seed range)", "res_fig5_nrq.png")
        fig_decomposition(args.results, args.out)
        fig_sre(args.results, args.out)
    if (args.results / "stream_curves.csv").exists():
        fig_stream_regret(args.results, args.out)
        fig_stream_pareto(args.results, args.out)
    if (args.results / "recal.csv").exists():
        fig_recovery(args.results, args.out)


if __name__ == "__main__":
    main()
