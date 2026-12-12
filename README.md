# Hidden-State Cascade Stability Under Query Distribution Shift

Frontier deformation, threshold transfer regret, and drift-triggered recalibration in open-weight language model cascades.

Sankalp Arya · Aditya Chetan Thakar · Abhyuday Gupta · Shaurya Jain

**Read first:** the final report, [`docs/final_report.pdf`](docs/final_report.pdf) (IEEE conference format; LaTeX source [`docs/final_report.tex`](docs/final_report.tex)) · full results in [`docs/results_document.md`](docs/results_document.md) · the project explained from the basics in [`docs/project_explained.md`](docs/project_explained.md)

**Interactive demo:** open [`demo/simulator.html`](demo/simulator.html) in any browser. It works offline and shows the cascade on real questions, the routing curve falling as the shift grows, the loss decomposition, threshold recovery against the label budget, and the live-stream policies, all computed from `results/`. The presenter script, split among the four of us, is [`docs/demo_script.md`](docs/demo_script.md).

## Overview

The system under study is a two-model LLM cascade:

1. A **small open-weight model** answers the query.
2. A **lightweight probe** reads the small model's hidden activations and estimates whether escalating would help.
3. An **escalation threshold** on the probe score decides whether to call a **larger model** instead.

The threshold is calibrated on a source query distribution. The project measures what happens to the cascade once deployment traffic drifts away from it, using source/target mixtures of exactly controlled severity for a domain shift (TriviaQA → NQ-Open, HotpotQA) and a popularity shift (popular → obscure PopQA entities). Both models answered all 57,794 questions once; every analysis runs offline on those answers and the small model's hidden states.

## Research questions

- **RQ1, frontier stability:** How does the full accuracy–cost routing curve change as query shift increases, beyond AUROC or accuracy at a single operating point?
- **RQ2, failure attribution:** How much of the deployed loss comes from model capability, routing headroom, the probe's routing efficiency, and transport error of the source-calibrated threshold?
- **RQ3, recovery efficiency:** How many target labels do recalibration strategies need to recover the loss of a frozen threshold, statically and on live streams?

## Key findings (Qwen2.5-0.5B → Qwen2.5-7B; replicated on Llama-3.2-1B → Llama-3.1-8B and Qwen2.5-0.5B → Llama-3.1-8B)

- **A good error detector is not a good router.** The hidden-state correctness probe detects the small model's errors best (AUROC 0.85) but routes no better than random (NRQ −0.03); a probe trained on the *joint* outcome of both models routes well (NRQ 0.34 TriviaQA, 0.47 PopQA).
- **Routing curves drop while AUROC stays flat.** Full domain shift lowers the routing curve by about 0.25 accuracy at every escalation rate; up to α = 0.4 the probe's AUROC moves by at most 0.025 while threshold regret triples.
- **Where the loss goes.** An exact four-term identity attributes 72–87% of the domain-shift loss to capability (λ = 0.2, mean of five seeds). The largest recoverable term is the transported threshold, and its share grows to 23–37% as escalation becomes more selective (λ = 0.3–0.5).
- **A few labels repair the threshold.** Re-tuning on 25–250 target labels recovers 90% of the recoverable loss; label-free fixes do not, and refitting the probe helps only at moderate shift.
- **When to pay for labels.** Score-triggered recalibration matches a fixed schedule with a third of the labels on domain shift, but popularity shift barely moves the scores; outcome-aware monitoring and a small scheduled label budget cover that case.

![Routing curves on the source mixture and the pure target](docs/figures/res_fig3_routing_curves.png)

The figure shows the routing curves (cascade accuracy against escalation rate) before shift (dashed) and at full shift (solid). On the shifted data both probes end up close to random routing, which is the gap the rest of the project tries to explain and repair.

## Measures

- **Normalised Routing Quality (NRQ):** area of the routing curve between random routing (0) and the oracle (1).
- **Frontier Deformation Area (FDA):** area between the source and the shifted routing curve.
- **Threshold Transfer Regret (TTR):** utility lost purely by carrying the source threshold into the shifted setting; its held-out counterpart AG confirms it is not small-sample optimism.
- **Safe Routing Envelope (SRE):** the severities and prices at which the frozen cascade still significantly beats both trivial policies.

Full definitions, including the exact RQ2 decomposition, are in [`docs/methodology_document.md`](docs/methodology_document.md).

## Reproducing the results

```bash
pip install -e "./submission[dev]"   # core analysis dependencies, pytest and ruff
pytest                       # offline; the generation tests run when torch and transformers are installed
```

**Every table and figure from the committed outputs** (no GPU, no downloads):

```bash
pip install -e "./submission[report]"
python submission/scripts/make_result_figures.py --analysis results --results results --out docs/figures
python submission/scripts/make_result_figures.py --analysis results --results results --out docs/figures --paper
python submission/scripts/summary_tables.py --results results
```

**The final report** (needs a TeX distribution with the IEEEtran class, e.g. TeX Live with `texlive-publishers`):

```bash
cd docs && latexmk -pdf final_report.tex
```

**The interactive demo** (from the committed outputs; rewrites `demo/simulator.html`):

```bash
python submission/scripts/build_simulator.py
```

**The question table and the graded outcomes from the public datasets** (the rebuilt table has the same 57,794 questions and splits as the generation run, and the graded outcomes reproduce the capability table exactly):

```bash
pip install -e "./submission[gen]"
python submission/scripts/build_questions.py --out runs/questions_v2.parquet
python submission/scripts/export_outcomes.py --questions runs/questions_v2.parquet --out results/outcomes.csv.gz
python submission/scripts/dedup_audit.py --questions runs/questions_v2.parquet --out results/dedup_audit.csv
```

**The full pipeline** (generation needs a GPU and runs on Kaggle): open `submission/notebooks/kaggle_full_run.ipynb` on Kaggle (GPU T4 ×2, internet on) and use *Save & Run All* once with `ROLE = "small"` and once with `ROLE = "large"`; then run `build_outcomes.py`, `train_probes.py`, `static_analysis.py`, `recalibration.py`, `conformal_arm.py` and `streams.py` on the downloaded outputs (each script's docstring gives its command line).

## Repository layout

```
submission/               all code used for the research (installable package, pipeline scripts, Kaggle notebooks)
  pyproject.toml         package metadata and dependency groups (gen, report, dev)
  cascade_shift/
    config.py              model pairs, layers, split sizes, pre-registered grids (single source for every script)
    analysis.py            family selectors, nested mixtures, keyed random streams, shared router evaluation
    grading.py             answer normalisation + alias matching
    manifest.py            run manifest (revisions, versions, prompt, seeds)
    io.py                  shard layout, atomic writes, merging + grading generations
    synthetic.py           synthetic cascade data with controllable shift (tests)
    streams.py             prequential streams, drift detectors, outcome monitor, recalibration rules
    semantic_entropy.py    semantic-entropy baseline score
    data/loaders.py        5 QA datasets -> one schema
    data/splits.py         splits, PopQA popularity bands, pilot subset, mixture shifts
    generation/            prompts, model loading, greedy generation, hidden-state features, LLM judge
    cascade/simulate.py    cascade policies, utility, frontiers, threshold selection
    cascade/metrics.py     NRQ, APGR, FDA, TTR, SRE, RQ2 decomposition, probe metrics, bootstrap
    cascade/conformal.py   conformal risk control of the missed-fix rate
    probes/linear.py       correctness and benefit probes
  scripts/
    build_questions.py     download datasets and write questions.parquet
    run_generation.py      sharded, resumable generation for one model role
    pilot_report.py        pilot gates G1-G3, throughput, audit sheet
    write_manifest.py      write the run manifest
    verify_run.py          integrity check of a downloaded generation run
    dedup_audit.py         near-duplicate and shared-entity audit of the question table
    make_final_audit.py    stratified grader-audit sheet (non-test rows)
    audit_grader.py        weighted grader error rates from the labelled audit sheet
    build_outcomes.py      graded outcome table from both generation runs
    export_outcomes.py     graded outcome table from the committed answers (results/outcomes.csv.gz)
    train_probes.py        correctness and benefit probes for every layer x pooling
    static_analysis.py     RQ1/RQ2 sweeps: routing curves, NRQ, FDA, TTR, decomposition, SRE
    config_sweep.py        probe design factors under shift (H3, H4)
    recalibration.py       RQ3 recalibration arms R0-R5 and measured severity
    conformal_arm.py       recalibration arm R6: conformal risk control
    streams.py             prequential streams: scheduled vs drift-triggered recalibration (H6)
    mlp_probe.py           one-hidden-layer MLP probes compared with the linear probes
    sample_answers.py      sampled answers of the small model (GPU; semantic-entropy baseline)
    semantic_entropy_baseline.py  semantic entropy as an escalation score
    make_judge_items.py    answers to be graded by the LLM judge (data/judge_items.csv.gz)
    judge_answers.py       LLM-judge verdicts (GPU)
    judge_eval.py          judge vs audit labels; judge-graded outcome table
    summary_tables.py      TTR predictors and the decomposition across prices
    make_result_figures.py figures for the results document
    build_docx.py          Markdown -> .docx (then PDF via LibreOffice) for the methodology and results documents
    build_simulator.py     the interactive demo page from the committed outputs
  notebooks/
    kaggle_pilot.ipynb            the pilot run on Kaggle (2xT4)
    kaggle_pilot_fallback.ipynb   the same pilot with the Qwen2.5-0.5B fallback
    kaggle_full_run.ipynb         full generation (run twice: small, then large)
    kaggle_extension.ipynb        sampled answers, the Llama replication and the LLM judge
demo/
  simulator.html         interactive demo (self-contained, opens offline)
  template.html          page template that build_simulator.py fills with the data
tests/                   pytest suite (no GPU or downloads needed)
results/                 analysis outputs behind every table and figure (llama/, mixed/: other pairs; judge/: judge grading)
data/                    judge_items.csv.gz: every answer of both models
docs/
  final_report.{tex,bib,pdf}         Final report (IEEE conference format)
  project_explained.md                The project explained from the basics: motivation, findings, novelty
  demo_script.md                      Presenter script for the interactive demo, split among the team
  results_document.{md,docx,pdf}      Results, discussion and inference
  methodology_document.{md,docx,pdf}  Submitted methodology (authoritative spec)
  literature_review.pdf               Literature survey (15 papers) and research gap
  METHODOLOGY_CHANGES.md              Deviations from the submitted methodology
  PILOT_LOG.md                        Pilot results, gate decisions and the grader audit
  pilot_audit_labels.csv, final_audit_sheet.csv, final_audit_labels.csv   Grader audit
  figures/                            Architecture and result figures (paper/: vector versions used in the final report)
```
