# Deviations from the submitted methodology

`methodology_document.{md,docx,pdf}` is the submitted proposal and has **not** been edited since submission. This file lists where the implementation now differs from it, and why. Each item is also a fallback or provision that the proposal itself allows.

## 1. Main pair is Qwen2.5-0.5B → 7B, not 1.5B → 7B

- **Why:** the 1.5B pilot failed gate G2 on the PopQA source (p01 0.084, gap 0.065). Section D.5 specifies Qwen2.5-0.5B-Instruct as the fallback, and the 0.5B pilot passed G2 on both sources and G3 (`docs/PILOT_LOG.md`).
- **Effect on the text of the proposal:** every statement that names the small model or its dimensions refers to 1.5B: Section A (stage table, Figure 1), B.3 (hidden-state table), C.1, C.3 ($d = 1{,}536$) and D.4.
- **Actual values for the full run:** hidden width 896; 24 layers, of which the 7 stored are $\{4, 7, 11, 14, 17, 21, 24\}$; $7 \times 3 \times 896$ fp16 values = 37,632 bytes per question, about 2.2 GB for 57,794 questions; probe feature dimension $d = 896$. The large model is unchanged (Qwen2.5-7B-Instruct).
- **Compute:** measured about 2.8 GPU-hours for the full pool (0.5 h small, 2.2 h large), against the 7 GPU-hours planned.

## 2. Grader refinement (the D.5 G1 fallback: "refine normalisation and alias handling")

The pilot-1 grader audit (95.2% agreement, SciQ 88%, 12 false negatives, 0 false positives; single-pass labels, see `docs/PILOT_LOG.md`) led to these changes in `submission/cascade_shift/grading.py`. Section C.1 of the proposal describes the previous version.

| Change | Fixes (audited examples) |
|---|---|
| Canonical form for matching: number words 0–20 to digits; one leading possessive (`his`, `her`, …) stripped when a word remains; plural folding for words of more than 3 letters not ending in `ss`, `us`, `is` and containing no digit | `7` for `seven`; `Son` for `His son`; `reactants` for `reactant` |
| Words that restate the question do not count towards the five-extra-word limit | `Muscles are attached to bones by tendons.`; `Edward I of Portugal was the son of King John I of Portugal.` |
| New list rule: a comma, semicolon, `&` or `and` list is correct only if every item exactly matches an alias | `Jamie Dornan, Dakota Johnson` |
| **Stricter than before:** `and`, `&` and `+` now count as list markers that reject a containment match | `Paris and London` for `Paris`, which the previous version accepted |

Not fixed, because no safe rule exists: paraphrases and coarser answers (`Catholic` for `Catholic Church`, `Consumers` for `heterotrophs`, `About 2-3 liters` for `~2500 ml/day`), and one gold-label error. They are recorded as expected failures in `tests/test_grading.py`.

- **Effect on the audited sample:** 6 of the 12 false negatives are fixed, giving 244/250 = 97.6% agreement and SciQ 92%. These figures are optimistic: the same rows motivated the changes, so the final audit on fresh rows is the real test.
- **Audit scope:** answers accepted only through a relaxation are flagged `relaxed` and `ambiguous`. The final grader audit (Section D.2) therefore covers every answer on which the exact and containment rules disagree **and** every relaxed answer, a superset of what the proposal states.
- **Offline:** grading is applied after generation, so the stored raw answers can be regraded at any time without touching a GPU.

## 3. Run manifest implemented

`submission/cascade_shift/manifest.py` and `submission/scripts/write_manifest.py` write the manifest that Section A describes: model and dataset revisions (hub commit hashes), library versions, dtype, GPU names, prompt text, seeds, row counts and the SHA-256 of the question table.

## 4. Pilot 1 used the earlier row selection

See `docs/PILOT_LOG.md`: pilot 1 drew its rows from every split, which Section D.5 does not allow. The fallback decision was triggered by that sample. Pilot 2 follows the protocol, and the choice of pair rests on pilot 2.

## 5. PopQA source re-split (question table v2)

- **Why:** after de-duplication PopQA has 12,794 questions, not about 14,000, so the source-test pool held 618 questions. Family B mixtures (1,200 queries) and streams need more source-test queries than that.
- **What changed:** only the 5,118 PopQA *source* rows are re-assigned (`resplit_popqa_source` in `submission/cascade_shift/data/splits.py`, run by `submission/scripts/build_questions.py`). New sizes: probe-train **2,200**, probe-validation **400**, calibration **700**, test **1,818** (before: 3,000 / 500 / 1,000 / 618). The pilot rows stay in probe-train; the other rows are shuffled with the data seed. Every other row, including the PopQA target bands, keeps its v1 split.
- **Outcome-blind:** the re-split uses only row ids and the seed. It was decided from the row counts in the build log, before any analysis, and no model answer or grade was read to choose it.
- **Table hashes:** v1 (used by generation and recorded in the run manifests) starts `3ec7c7fd633793a7`; v2 (used by every analysis) starts `7f717cb57e4fe5f9`. Both have the same 57,794 qids, so the stored answers and features join to v2 unchanged; `submission/scripts/verify_run.py` should be run against v1, because it checks the manifest hash.
- **Effect on the text of the proposal:** the PopQA split sizes in Section B.2 are superseded by the numbers above.

## 6. Final grader audit is a stratified sample, not every flagged answer

- **Why:** Section D.2 says to hand-label every flagged answer. On non-test rows of the full run 1,679 answers are flagged (2,702 distinct rows over the whole pool), which is not feasible.
- **What was done:** `submission/scripts/make_final_audit.py` drew, per dataset × model, up to 40 flagged and 60 unflagged answers from **non-test rows only** (896 rows, seed 20261020), in shuffled order and with the grader's verdict hidden. `submission/scripts/audit_grader.py` weights each row by stratum size / rows sampled and reports Wilson intervals at the Kish effective sample size.
- **Labels:** assigned in a single pass, blind to the grader's verdict. This is not an independent audit; see `docs/PILOT_LOG.md`.

## 7. SciQ is exploratory only (the D.5 G1 fallback: "drop SciQ if below 90%")

- **Why:** on the final audit SciQ agreement is **82.8%** (Wilson 75.6–88.2%), so the whole interval is under the 90% line set in Section D.5. Almost every error is a false negative: correct paraphrases, synonyms and word forms that no safe rule can credit.
- **What changed:** the confirmatory Family A targets are NQ-Open and HotpotQA (`FAMILY_A_CONFIRMATORY_TARGETS` in `submission/cascade_shift/config.py`). SciQ answers are still generated and stored. SciQ results may be reported, labelled exploratory, with the grader's measured under-crediting stated next to them. The split construction is unchanged, so the question table does not change.
- **Not done:** the grader was not refined again. Every change suggested by these rows would be tuned on the same rows that measure it, and no fresh audit is planned.

## 8. Analysis as run (results document)

`docs/results_document.md` reports the analysis below. Everything not listed here follows the submitted methodology.

- **Probe fitting.** The C grid is fitted as a warm-started regularisation path (strong to weak penalty). The objective is convex, so this changes only the run time. The 5-seed probe fitting of Section D.2 is not repeated: L-BFGS on a fixed training set is deterministic, so seeds would not change the probe.
- **RQ3 scope.** R0–R4 use all five mixture seeds with 20 label draws per budget. R5 (probe refit, warm-started from the source probe) uses seed 0 at $\alpha \in \{0.2, 0.4, 0.6, 0.8, 1\}$ with 5 draws per budget, because every draw refits a 4-class probe. R5's two-level bootstrap is not computed. R6 (conformal risk control) controls the missed-fix rate $1[s=0, l=1, v \le t]$, which is monotone in the threshold, at the source threshold's own rate on the calibration split, using the same label draws as R3 (`submission/scripts/conformal_arm.py`, `results/crc.csv`).
- **Bootstrap.** Each severity is resampled independently, so intervals on differences between severities (FDA, the decomposition) are conservative rather than paired.
- **Streams (C.10).** As specified, except that the detector false-alarm rate realised on test-split traffic (1.1–2 per 10,000 queries) exceeds the 1-per-10,000 budget met on the calibration-split resamples used for calibration. The KS level grid is {0.1, 0.05, 0.02, 0.01, ...} and the CUSUM threshold grid {4, 6, ..., 40} with allowance 0.5.
- **Extended scope run.** One-hidden-layer MLP probe (256 units, sklearn MLPClassifier, L2 from {1e-4, 1e-3, 1e-2, 1e-1} by probe-validation log-loss); semantic entropy from 5 answers sampled at temperature 0.5, clustered with the grader's equivalence rules rather than an entailment model; the Llama-3.2-1B → Llama-3.1-8B replication (all static analyses with 200 bootstrap resamples, and R0–R4 on seed 0); recurring streams.
- **Additions beyond the methodology.** An outcome-aware stream monitor (two one-sided CUSUMs on the net gain of escalation of a sparse labelled sample, calibrated to the same false-alarm budget; `results/stream_*_outcome.csv`) and a mixed-family cascade, Qwen2.5-0.5B → Llama-3.1-8B, built from the existing answers (`results/mixed/`). An LLM-judge grader (Llama-3.1-8B-Instruct; `submission/scripts/judge_answers.py`, `submission/scripts/judge_eval.py`, task `judge` in `submission/notebooks/kaggle_extension.ipynb`, items in `data/judge_items.csv.gz`) graded all 115,588 answers of the Qwen pair. It agrees with the audit labels on 97.6% overall and 88.8% on SciQ, which therefore stays exploratory; the static analysis was re-run under judge grading with the same probes (`results/judge/`).
- **Outputs.** `results/` holds every table behind the document: `probe_selection.csv` (train_probes.py); `static_points.csv`, `static_points_em.csv`, `static_boot.csv`, `curves.csv` (static_analysis.py); `config_sweep.csv` (config_sweep.py); `recal.csv`, `severity.csv` (recalibration.py); `stream_*.csv` (streams.py); `se_*.csv` (semantic_entropy_baseline.py); `mlp_*.csv` (mlp_probe.py); and `results/llama/` for the replication. The figures come from `submission/scripts/make_result_figures.py`.
