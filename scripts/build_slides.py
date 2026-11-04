"""Build the final presentation (docs/presentation.pptx) from the result figures.

    python scripts/build_slides.py
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

FIG = Path("docs/figures")
OUT = Path("docs/presentation.pptx")
INK, MUTED, ACCENT, RULE = RGBColor(0x1A, 0x1A, 0x1A), RGBColor(0x55, 0x55, 0x55), RGBColor(0x1C, 0x5C, 0xAB), RGBColor(0xDD, 0xDD, 0xDD)
TITLE = "Hidden-State Cascade Stability Under Query Distribution Shift"
TEAM = [("Sankalp Arya", "240905578"), ("Aditya Chetan Thakar", "240905588"),
        ("Abhyuday Gupta", "240905576"), ("Shaurya Jain", "240905598")]

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = prs.slide_width, prs.slide_height


def text(slide, x, y, w, h, paras, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT, space=6):
    """paras: list of str or (str, dict) with keys size, bold, color, level."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, p in enumerate(paras):
        s, o = (p, {}) if isinstance(p, str) else p
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(space)
        level = o.get("level", 0)
        run = para.add_run()
        run.text = ("•  " if o.get("bullet", level == 1) else "") + s
        run.font.size = Pt(o.get("size", size - 2 * level))
        run.font.bold = o.get("bold", bold)
        run.font.color.rgb = o.get("color", color)
        if level:
            para.level = level
    return tb


def header(slide, title, kicker=None):
    if kicker:
        text(slide, Inches(0.6), Inches(0.3), Inches(12), Inches(0.4), [kicker], size=13, color=ACCENT, bold=True)
    text(slide, Inches(0.6), Inches(0.6), Inches(12.2), Inches(0.9), [title], size=28, bold=True)
    line = slide.shapes.add_connector(1, Inches(0.6), Inches(1.45), W - Inches(0.6), Inches(1.45))
    line.line.color.rgb = RULE
    line.line.width = Pt(1.25)


def picture(slide, name, x, y, w=None, h=None):
    return slide.shapes.add_picture(str(FIG / name), x, y, width=w, height=h)


def bullets(slide, items, x=Inches(0.6), y=Inches(1.7), w=Inches(12.1), h=Inches(5.3), size=19):
    text(slide, x, y, w, h, [(s, {"bullet": True}) if isinstance(s, str) else s for s in items], size=size, space=10)


def table(slide, rows, x, y, w, col_w=None, size=13, row_h=Inches(0.38)):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), x, y, w, row_h * len(rows))
    tbl = shape.table
    if col_w:
        for j, cw in enumerate(col_w):
            tbl.columns[j].width = Emu(int(w * cw))
    for i, r in enumerate(rows):
        for j, val in enumerate(r):
            cell = tbl.cell(i, j)
            cell.text = str(val)
            para = cell.text_frame.paragraphs[0]
            para.font.size = Pt(size)
            para.font.bold = i == 0
            para.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if i == 0 else INK
            cell.fill.solid()
            cell.fill.fore_color.rgb = ACCENT if i == 0 else (RGBColor(0xF3, 0xF6, 0xFA) if i % 2 else RGBColor(0xFF, 0xFF, 0xFF))
    return tbl


def slide_title():
    s = prs.slides.add_slide(BLANK)
    band = s.shapes.add_shape(1, 0, 0, W, Inches(0.25))
    band.fill.solid()
    band.fill.fore_color.rgb = ACCENT
    band.line.fill.background()
    text(s, Inches(0.8), Inches(1.6), Inches(11.7), Inches(1.6), [TITLE], size=38, bold=True)
    text(s, Inches(0.8), Inches(3.0), Inches(11.7), Inches(0.9),
         ["Frontier deformation, threshold transfer regret and drift-triggered recalibration "
          "in open-weight language model cascades"], size=20, color=MUTED)
    names = [(f"{n}  ({r})", {"size": 18}) for n, r in TEAM]
    text(s, Inches(0.8), Inches(4.5), Inches(8), Inches(2.2), names, size=18, space=4)


def slide_bullets(title, items, kicker=None, size=19):
    s = prs.slides.add_slide(BLANK)
    header(s, title, kicker)
    bullets(s, items, size=size)
    return s


def slide_figure(title, fig, items, kicker=None, fig_w=Inches(8.2), size=16):
    s = prs.slides.add_slide(BLANK)
    header(s, title, kicker)
    pic = picture(s, fig, Inches(0.5), Inches(1.65), w=fig_w)
    if pic.height > Inches(5.6):  # keep tall figures on the slide
        ratio = Inches(5.6) / pic.height
        pic.height, pic.width = Inches(5.6), int(pic.width * ratio)
    x = pic.left + pic.width + Inches(0.3)
    bullets(s, items, x=x, y=Inches(1.75), w=W - x - Inches(0.5), h=Inches(5.4), size=size)
    return s


# ---------------------------------------------------------------- slides

slide_title()

slide_bullets("A small model answers; a probe decides when to escalate", [
    "Two-model cascade: a small model answers every query; a linear probe reads its hidden states and "
    "escalates the query to a large model when the score exceeds a threshold.",
    "The threshold is fitted once, on the traffic seen during development.",
    "Deployment traffic drifts: new question styles, less familiar topics.",
    "Question: what happens to cost and accuracy when the frozen threshold meets shifted traffic, "
    "why, and how cheaply can it be repaired?",
], kicker="MOTIVATION")

slide_bullets("Research gap and research questions", [
    "Hidden-state probes are judged by their own AUROC and calibration under shift; cascades are judged "
    "by cost–quality curves on fixed benchmarks.",
    "Missing: how a cascade's accuracy–cost behaviour degrades along a controlled shift, where the loss "
    "comes from, and what recalibration costs.",
    ("RQ1  How does the routing curve deform as shift grows?", {"bold": True}),
    ("RQ2  How much of the loss is model capability, headroom, probe ranking, or threshold transport?", {"bold": True}),
    ("RQ3  How many labels do recalibration strategies need to recover the loss?", {"bold": True}),
], kicker="PROBLEM")

s = prs.slides.add_slide(BLANK)
header(s, "System under study", "METHOD")
picture(s, "fig1_cascade_asrun.png", Inches(0.6), Inches(1.7), w=Inches(7.6))
bullets(s, [
    "Qwen2.5-0.5B → Qwen2.5-7B (main); Llama-3.2-1B → Llama-3.1-8B and Qwen-0.5B → Llama-8B (replications).",
    "Hidden states at 7 layers × 3 poolings, including the prompt state before any answer is generated.",
    "Two probe targets: correctness of the small model, and the benefit of escalating (both models' outcomes).",
    "Utility U = accuracy − λ × escalation rate, λ = 0.2.",
], x=Inches(8.5), y=Inches(1.75), w=Inches(4.4), size=16)

slide_figure("Controlled shift: mixtures with exactly known severity", "fig2_evaluation.png", [
    "57,794 closed-book questions, every one answered once by both models (3.1 GPU-hours).",
    "Domain shift: TriviaQA → NQ-Open, HotpotQA.",
    "Popularity shift: popular PopQA entities → three less popular bands.",
    "Mixtures P_α = (1 − α) source + α target, α = 0 … 1, five seeds.",
    "Thresholds and probe choices use source data only.",
], kicker="METHOD", fig_w=Inches(7.6))

slide_figure("The large model's advantage shrinks on the targets", "res_fig2_headroom.png", [
    "TriviaQA: escalation fixes 41% of questions and breaks 2%.",
    "NQ-Open / HotpotQA: the gap falls from 0.39 to 0.14 / 0.09.",
    "PopQA: the gap vanishes as entities get obscure (0.145 → 0.002).",
    "T3's higher small-model accuracy comes from easy question types, handled by a relation-stratified control.",
], kicker="RESULTS · CAPABILITY", fig_w=Inches(8.4))

s = prs.slides.add_slide(BLANK)
header(s, "A good error detector is not a good router", "RESULTS · PROBES")
table(s, [["Router (TriviaQA source)", "AUROC: small model wrong", "AUROC: escalation helps", "Routing quality (NRQ)"],
          ["Benefit probe", "0.58", "0.68", "0.34"],
          ["Correctness probe", "0.85", "0.48", "−0.03"],
          ["Mean log-probability", "0.79", "0.50", "0.02"],
          ["Semantic entropy (5 samples)", "0.77", "0.52", "0.04"],
          ["MLP benefit probe", "0.59", "0.66", "0.31"]],
      Inches(0.6), Inches(1.8), Inches(12.1), col_w=[0.34, 0.22, 0.22, 0.22], size=15, row_h=Inches(0.45))
bullets(s, [
    "Most of the small model's errors are questions the large model also fails, so an error detector "
    "spends escalations where they gain nothing.",
    "Only the probe trained on both models' outcomes routes well; NRQ 0 = random routing, 1 = oracle.",
], y=Inches(4.75), h=Inches(2.4), size=17)

slide_figure("RQ1: routing curves drop more than AUROC suggests", "res_fig3_routing_curves.png", [
    "Domain shift costs about 0.25 accuracy across all escalation rates.",
    "Mostly a downward shift of the whole curve: both models get worse.",
    "Probe ordering also flattens (NRQ halves) but stays better than random.",
    "\"Helps\" AUROC moves only 0.68 → 0.55–0.60.",
], kicker="RESULTS · RQ1", fig_w=Inches(8.0))

slide_figure("RQ2: where the deployed utility goes", "res_fig6_decomposition.png", [
    "Domain shift (λ = 0.2): 70–85% is capability, beyond any router's reach.",
    "Threshold transport is the largest recoverable term, and grows to 23–37% of the loss at λ = 0.3–0.5.",
    "Popularity shift: the loss spreads over all four terms.",
    "Calibration error of the benefit probe predicts transport (ρ = 0.88).",
], kicker="RESULTS · RQ2", fig_w=Inches(8.4))

slide_figure("Threshold regret grows before AUROC notices", "res_fig4_ttr.png", [
    "Up to α = 0.4, AUROC changes by ≤ 0.025 while regret already triples.",
    "Corner policies (escalate everything / nothing) look stable but never route.",
    "Safe region of the frozen cascade: up to α = 0.6–0.7 (domain), 0.2–0.3 (popularity).",
], kicker="RESULTS · RQ2", fig_w=Inches(8.0))

slide_figure("RQ3: a few target labels repair the threshold", "res_fig8_recovery.png", [
    "Re-tuning on target labels recovers 67–88% of the loss with 10 labels; 90% with 25–250.",
    "Pooling with source labels helps at moderate shift, caps recovery at full shift.",
    "Label-free fixes fail: holding the escalation rate fixed makes things worse.",
    "Refitting the probe pays off only at moderate shift with ~500 labels.",
    "Conformal risk control guarantees recall, not utility.",
], kicker="RESULTS · RQ3", fig_w=Inches(8.2), size=15)

slide_figure("RQ3 in deployment: when to pay for labels", "res_fig9_stream_regret.png", [
    "Score-triggered recalibration matches a fixed schedule with a third of the labels on domain shift.",
    "Popularity shift barely moves the scores: score detectors miss 35–60% of shifts.",
    "Adding a sparse sample of labelled outcomes detects 92–100%, but slowly.",
    "A small fixed label schedule is the safest insurance.",
], kicker="RESULTS · RQ3", fig_w=Inches(8.2))

s = prs.slides.add_slide(BLANK)
header(s, "The findings replicate across model pairs", "REPLICATION")
table(s, [["", "Qwen 0.5B → 7B", "Llama 1B → 8B", "Qwen 0.5B → Llama 8B"],
          ["Best router at the source", "benefit probe", "benefit probe", "benefit probe"],
          ["Source NRQ, benefit / correctness (TriviaQA)", "0.34 / −0.03", "0.37 / 0.30", "0.33 / 0.15"],
          ["Capability share of the domain-shift loss", "70–85%", "80–87%", "82–100%"],
          ["Transport term, NQ-Open / HotpotQA", "0.036 / 0.088", "0.041 / 0.084", "0.015 / 0.087"],
          ["Labels for 90% recovery (re-tuning)", "25–250 (5 of 5 targets)", "25–250 (3 of 5)", "25–250 (4 of 5)"]],
      Inches(0.6), Inches(1.8), Inches(12.1), col_w=[0.37, 0.21, 0.21, 0.21], size=15, row_h=Inches(0.48))
bullets(s, [
    "Where pairs differ, the joint-outcome mechanism explains it: Llama-1B fails fewer questions together "
    "with its large model, so its correctness probe routes better on TriviaQA.",
], y=Inches(5.1), h=Inches(1.8), size=17)

s = prs.slides.add_slide(BLANK)
header(s, "Hypotheses", "INFERENCE")
table(s, [["Hypothesis", "Verdict"],
          ["H1  Popularity shift → capability/headroom; domain shift → efficiency/transport", "Not supported (reversed in part)"],
          ["H2  AUROC under-predicts loss; regret grows while AUROC is flat", "Supported"],
          ["H3  Middle layers and post-generation states transport better", "Partly supported"],
          ["H4  The benefit probe has lower threshold regret than the correctness probe", "Supported"],
          ["H5  Label-free arms recover much; re-tuning reaches 90% at ≤ 100 labels", "Partly supported"],
          ["H6  Drift-triggered recalibration matches a schedule with fewer labels", "Domain shift only"]],
      Inches(0.6), Inches(1.8), Inches(12.1), col_w=[0.68, 0.32], size=15, row_h=Inches(0.55))

slide_bullets("Conclusions", [
    "Evaluate a cascade by its routing curve and deployed utility, not by probe AUROC.",
    "Train the probe on the joint outcome of both models: the benefit of escalating.",
    "Most of the loss under shift is model capability; the recoverable part is mostly the threshold, and grows with the price of escalation.",
    "Maintain the threshold, not the probe: 25–250 target labels recover 90% of the recoverable loss.",
    "Monitor scores and a small sample of outcomes, and keep a small scheduled label budget as insurance.",
], kicker="INFERENCE")

slide_bullets("Limitations and future work", [
    "Closed-book short-answer QA only; three model pairs from two families.",
    "Rule grading under-credits paraphrases, an LLM judge over-credits coarse answers; the audit lies between. "
    "Conclusions hold under both, but the domain-shift transport loss ranges 0.01–0.09.",
    "Detectors raised slightly more false alarms on test traffic than budgeted.",
    "Next: other tasks and long-form answers, faster outcome monitoring, larger small models.",
], kicker="OUTLOOK")

s = prs.slides.add_slide(BLANK)
text(s, Inches(0.8), Inches(2.7), Inches(11.7), Inches(1.2), ["Thank you"], size=44, bold=True, align=PP_ALIGN.CENTER)
text(s, Inches(0.8), Inches(3.8), Inches(11.7), Inches(0.8), ["Questions?"], size=24, color=MUTED, align=PP_ALIGN.CENTER)

prs.save(OUT)
print("wrote", OUT, len(prs.slides), "slides")
