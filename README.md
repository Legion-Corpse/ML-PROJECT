# Hidden-State Cascade Stability Under Query Distribution Shift

Frontier deformation, threshold transfer regret, and drift-triggered recalibration in open-weight language model cascades.

## Overview

The system under study is a two-model LLM cascade:

1. A **small open-weight model** answers the query.
2. A **lightweight probe** reads the small model's hidden activations and estimates whether that answer is correct.
3. An **escalation threshold** on the probe score decides whether to call a **larger model** instead.

The threshold is calibrated on a source query distribution. The project studies what happens to the cascade once deployment traffic drifts away from that distribution.

## Research questions

- **RQ1, frontier stability under shift:** How does the full accuracy-cost frontier of the cascade change as query shift increases, beyond AUROC or accuracy at a single operating point?
- **RQ2, failure attribution:** Is the degradation driven by changes in small/large model capability, by loss of probe ranking quality, by score miscalibration, or by transport error in the source-calibrated threshold?
- **RQ3, recovery efficiency:** When a frozen threshold becomes unreliable, how many target labels do scheduled or drift-triggered recalibration need to recover a useful routing region, compared with leaving the threshold frozen?

## Proposed measures

- **Frontier Deformation Area (FDA):** how far the shifted cost-accuracy curve departs from its source-calibrated counterpart.
- **Threshold Transfer Regret (TTR):** accuracy lost purely by carrying the source threshold into the shifted setting.
- **Safe Routing Envelope (SRE):** the shift severities and cost budgets within which the cascade still beats trivial always-escalate / never-escalate policies (equivalently, random routing at equal cost).

Full definitions, including NRQ and the exact RQ2 decomposition, are in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Repository layout

```
cascade_shift/
  config.py              model pairs, layers, split sizes, pre-registered grids
  grading.py             answer normalisation + alias matching
  manifest.py            run manifest (revisions, versions, prompt, seeds)
  io.py                  shard layout, atomic writes, merging + grading generations
  synthetic.py           synthetic cascade data with controllable shift (tests, early analysis)
  data/loaders.py        5 QA datasets -> one schema
  data/splits.py         splits, PopQA popularity bands, pilot subset, mixture shifts
  generation/            prompts, model loading, greedy generation, hidden-state features
  cascade/simulate.py    cascade policies, utility, frontiers, threshold selection
  cascade/metrics.py     NRQ, APGR, FDA, TTR, SRE, RQ2 decomposition, probe metrics, bootstrap
  probes/linear.py       logistic probes (extended in Phase 3)
scripts/
  build_questions.py     download datasets and write questions.parquet
  run_generation.py      sharded, resumable generation for one model role
  pilot_report.py        pilot gates G1-G3, throughput, manual audit sheet
  write_manifest.py      write the run manifest
  verify_run.py          integrity check of a downloaded generation run
  resplit_questions.py   apply the PopQA source re-split to an existing questions.parquet (v1 -> v2)
  make_final_audit.py    stratified grader-audit sheet (non-test rows, verdict hidden)
  audit_grader.py        weighted grader error rates from the labelled audit sheet
  build_outcomes.py      graded outcome table from both runs
  train_probes.py        correctness and benefit probes for every layer x pooling
  static_analysis.py     RQ1/RQ2 sweeps: routing curves, NRQ, FDA, TTR, decomposition, SRE
  config_sweep.py        probe design factors under shift (H3, H4)
  recalibration.py       RQ3 recalibration arms R0-R5 and measured severity
  streams.py             prequential streams: scheduled vs drift-triggered recalibration (H6)
  mlp_probe.py           one-hidden-layer MLP probes compared with the linear probes
  sample_answers.py      sampled answers of the small model (GPU; semantic-entropy baseline)
  semantic_entropy_baseline.py  semantic entropy as an escalation score
  conformal_arm.py       recalibration arm R6: conformal risk control of the missed-fix rate
  make_judge_items.py    answers to be graded by the LLM judge (data/judge_items.csv.gz)
  judge_answers.py       LLM-judge verdicts (GPU)
  judge_eval.py          judge vs audit labels; judge-graded outcome table
  make_result_figures.py figures for the results document
  build_docx.py          Markdown -> submission .docx
notebooks/
  kaggle_pilot.ipynb     the pilot run on Kaggle (2xT4)
  kaggle_pilot_fallback.ipynb  the same pilot with the Qwen2.5-0.5B fallback
  kaggle_full_run.ipynb  full generation (run twice: small, then large)
  kaggle_extension.ipynb sampled answers and the Llama replication runs
tests/                   pytest suite (no GPU or downloads needed)
results/                 analysis outputs behind the results document (llama/, mixed/: other pairs)
data/                    judge_items.csv.gz: answers for the LLM judge
docs/
  literature_review.pdf            Literature survey (15 papers) and research gap
  literature_review_addendum.md    Corrections, missing related work, revised D.2 text
  methodology_document.{md,docx,pdf}  Submitted methodology (authoritative spec)
  results_document.{md,docx,pdf}      Results, discussion and inference
  METHODOLOGY.md                   Earlier working spec (superseded where they differ)
  PILOT_LOG.md                     Pilot results and gate decisions
  METHODOLOGY_CHANGES.md           Deviations from the submitted methodology
  pilot_audit_labels.csv           Pilot-1 grader audit labels
  final_audit_sheet.csv            Final grader audit sample (896 rows)
  final_audit_labels.csv           Final grader audit labels
  figures/                         Architecture figures
  PROJECT_PLAN.md                  Scope, Kaggle compute plan, phases, next steps
```

Start with [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md).

## Running

```bash
pip install -e ".[dev]"      # core analysis deps + pytest
pytest                       # runs fully offline; model tests use a tiny random Llama
```

Generation needs a GPU and runs on Kaggle: open `notebooks/kaggle_pilot.ipynb` there (GPU T4 x2, internet on) and use *Save & Run All*.
