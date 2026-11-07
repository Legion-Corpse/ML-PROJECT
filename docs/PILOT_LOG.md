# Pilot log

Gate decisions are recorded here before full generation, as methodology Section D.5 requires. Pilot rows come only from probe-train and label-pool splits (500 per dataset); on PopQA this leaves small samples per band.

## Pilot 1: Qwen2.5-1.5B-Instruct → Qwen2.5-7B-Instruct (2026-10-20)

Kaggle 2 × T4, 2,500 pilot questions, 57,900 questions in the full pool.

| Dataset | n | acc small | acc large | gap | p01 | p10 |
|---|---:|---:|---:|---:|---:|---:|
| TriviaQA | 500 | 0.378 | 0.554 | 0.176 | 0.210 | 0.034 |
| SciQ | 500 | 0.442 | 0.574 | 0.132 | 0.192 | 0.060 |
| NQ-Open | 500 | 0.106 | 0.188 | 0.082 | 0.108 | 0.026 |
| HotpotQA | 500 | 0.128 | 0.194 | 0.066 | 0.092 | 0.026 |
| PopQA source | 214 | 0.154 | 0.220 | 0.065 | 0.084 | 0.019 |
| PopQA T1 | 85 | 0.071 | 0.118 | 0.047 | 0.047 | 0.000 |
| PopQA T2 | 103 | 0.058 | 0.078 | 0.019 | 0.029 | 0.010 |
| PopQA T3 | 98 | 0.143 | 0.112 | −0.031 | 0.051 | 0.082 |

Probe AUROC for small-model correctness on TriviaQA (5-fold CV, PCA-64 + logistic): best layer 12 / answer-last 0.845; layer 16 / answer-last 0.844; token log-probability baseline 0.822; best prompt-last (pre-generation) 0.776.

Throughput: small model 0.064 s/question (≈ 1.0 h for the full pool), large model 0.142 s/question (≈ 2.3 h); about 3.3 GPU-hours in total, against a planning estimate of 7.

| Gate | Result |
|---|---|
| G1 grader | **MARGINAL**: 238/250 = 95.2% agreement (Wilson 95% interval 91.8–97.2%) with labels from a single labelling pass, not an independent audit (see below); SciQ 88% is under the 90% fallback line |
| G2 headroom, TriviaQA | PASS (p01 0.21, gap 0.176) |
| G2 headroom, PopQA source | **FAIL** (p01 0.084, gap 0.065; n = 214, so intervals are wide) |
| G3 probe | PASS (0.845 ≥ 0.75) |
| Features finite | PASS (non-finite rate 0) |
| G4 shift present | not yet computed (needs the target-versus-source domain classifier) |

**Decision (pre-specified fallback, Section D.5):** run the pilot with Qwen2.5-0.5B-Instruct as the small model (`submission/notebooks/kaggle_pilot_fallback.ipynb`, pair `qwen05`).

**Rule for choosing the full-run pair, fixed before the fallback numbers are seen:**
1. If 0.5B → 7B passes G2 on both the TriviaQA and PopQA sources and passes G3, use it for the full run.
2. If it fails G3, keep 1.5B → 7B for the full run, report Family B as a documented low-headroom condition, and do not change the design afterwards.
3. If both pairs fail G2 on PopQA, keep the pair with the higher G3 AUROC and report the same limitation.

### G1 grader audit (pilot 1 sheet, 250 rows)

**Provenance and limits.** The `manual_correct` labels were assigned in a single pass. Each prediction was judged on whether it states a correct answer, with the gold aliases as the main reference and general knowledge for equivalences. This is not an independent audit, so the gate is provisional and the methodology's wording ("hand-labelled") is not met. Labels and notes are in [`pilot_audit_labels.csv`](pilot_audit_labels.csv), where `row` is the position in the original `audit.csv`. A second, independent check of the 12 disagreements and 11 borderline rows, about 5 minutes, would close most of the gap.

| | Agreement | Notes |
|---|---:|---|
| Overall | 238/250 = 95.2% (Wilson 91.8–97.2%) | the interval straddles the 95% criterion |
| TriviaQA | 100% | |
| HotpotQA, NQ-Open, PopQA | 96% each | |
| SciQ | **88%** | below the 90% fallback line |
| False positives | 0 | the grader never credited a wrong answer |
| False negatives | 12 (7 large, 5 small) | the only kind of error found |

Of the 12 false negatives: 4 are answers inside a sentence or list (the five-extra-word limit, or the comma rule), 3 are word-form or number mismatches (`7`/`seven`, `reactants`/`reactant`, `Son`/`His son`), 3 are synonyms or paraphrases of the gold, one is a gold alias gap (`Catholic` vs `Catholic Church`), and one is gold noise (`Gene therapy` marked wrong against gold `viral therapy`). Eleven further rows were marked incorrect but are arguably acceptable (coarser or less specific than the gold); if all were counted correct, agreement would be 227/250 = 90.8%. On this sample the grader under-credits: 18.8% accuracy by the grader against 23.6% by the labels, with the largest gap on SciQ (44% vs 56%).

**Decision (2026-10-20):** refine the grader as the D.5 fallback allows. The changes, their effect (6 of the 12 false negatives fixed; 244/250 = 97.6% on the same rows, SciQ 92%, which is optimistic because those rows motivated the changes) and one new strictness (`and`/`&`/`+` now reject a containment match) are listed in [`METHODOLOGY_CHANGES.md`](METHODOLOGY_CHANGES.md). The submitted methodology document was left unchanged. SciQ is kept; the final audit on fresh rows decides whether it stays.

**Deviation to disclose.** Pilot 1 appears to have run on the earlier question-selection code: its pool had 57,900 questions against 57,794 in pilot 2 (the cross-dataset de-duplication removed 106), and its PopQA source sample (214 rows) differs from pilot 2's (328). The earlier code drew pilot rows from every split, including calibration and test rows, whereas Section D.5 requires probe-train and label-pool rows only. The 1.5B pilot numbers above are therefore not strictly comparable with pilot 2, and the decision to run the fallback was triggered by a sample that did not meet the protocol. Pilot 2 follows the protocol.

## Pilot 2: Qwen2.5-0.5B-Instruct → Qwen2.5-7B-Instruct (2026-10-20)

Kaggle 2 × T4, 2,500 pilot questions, 57,794 questions in the full pool. Source: the executed notebook that Kaggle committed as `notebookfa373ef892.ipynb`.

| Dataset | n | acc small | acc large | gap | p01 | p10 |
|---|---:|---:|---:|---:|---:|---:|
| TriviaQA | 500 | 0.134 | 0.558 | 0.424 | 0.438 | 0.014 |
| SciQ | 500 | 0.206 | 0.508 | 0.302 | 0.334 | 0.032 |
| NQ-Open | 500 | 0.030 | 0.176 | 0.146 | 0.146 | 0.000 |
| HotpotQA | 500 | 0.060 | 0.152 | 0.092 | 0.110 | 0.018 |
| PopQA source | 328 | 0.098 | 0.241 | 0.143 | 0.159 | 0.015 |
| PopQA T1 | 59 | 0.017 | 0.119 | 0.102 | 0.102 | 0.000 |
| PopQA T2 | 55 | 0.091 | 0.145 | 0.055 | 0.073 | 0.018 |
| PopQA T3 | 58 | 0.155 | 0.207 | 0.052 | 0.086 | 0.034 |

Probe AUROC for small-model correctness on TriviaQA (5-fold CV, PCA-64 + logistic): best layer 11 / answer-last 0.780; layer 14 / answer-last 0.777; token log-probability baseline 0.783; best prompt-last (pre-generation) 0.726 (layer 24).

Throughput: small model 0.032 s/question (≈ 0.5 h for the full pool), large model 0.139 s/question (≈ 2.2 h); about 2.8 GPU-hours in total.

| Gate | Result |
|---|---|
| G1 grader | pilot 2's own audit sheet is unlabelled; the pilot 1 audit above applies to the same grader code, but 0.5B answers are longer (NQ-Open 7.8 answer tokens against 4.2 for 1.5B), so sentence-style answers that the grader under-credits may be more frequent |
| G2 headroom, TriviaQA | PASS (p01 0.438, gap 0.424) |
| G2 headroom, PopQA source | PASS (p01 0.159, gap 0.143; n = 328, so the gap's interval reaches down to about 0.10) |
| G3 probe | PASS (0.780 ≥ 0.75, margin 0.03) |
| Features finite | PASS |
| G4 shift present | not yet computed |

**Result under the pre-specified rule (rule 1 above):** both G2 checks and G3 pass, so the full run uses Qwen2.5-0.5B-Instruct → Qwen2.5-7B-Instruct (pair `qwen05`). **Confirmed (2026-10-20).** Grading is applied offline after generation, so the open G1 and grader-refinement questions did not block the GPU run.

**Findings to carry forward, not gate failures:**
- The hidden-state probe did not beat the token log-probability baseline on this pilot (0.780 against 0.783), whereas with 1.5B it did by 0.02 (0.845 against 0.822). The pilot probe uses 500 rows, 5-fold cross-validation and PCA-64; the full run trains on 16,000 rows with tuned regularisation, so this is only a pilot-scale signal. It does mean the probe-versus-confidence comparison is a result to report, not a premise.
- Headroom is much larger with the weaker small model (TriviaQA p01 0.44 against 0.21), and the PopQA T3 band no longer shows a negative gap (+0.05).
- The pre-generation prompt-state probe is clearly weaker than post-generation states in both pilots (0.726 and 0.776), in line with hypothesis H3.

## Full run: Qwen2.5-0.5B-Instruct → Qwen2.5-7B-Instruct

Notebook: `submission/notebooks/kaggle_full_run.ipynb`, run twice (`ROLE = "small"`, then `"large"`).

**Run 1 (`small`), Kaggle version 3 (2026-10-20): generation completed, version marked failed.** All 31 shards finished (57,794 answers, features stored) in 2,292 s (0.040 s/question including features), and the manifest was written. The version then failed in the last cell (health check) with `ModuleNotFoundError: No module named 'cascade_shift'`: the notebook kernel could not see the editable install made after it started, while the generation scripts, which run as separate processes, could. The cell was never executed before the run (it was only syntax-checked). Fixed: the cell now adds the repository to `sys.path`, cannot fail the run, reports `STATUS: COMPLETE` or `INCOMPLETE`, and was tested against fabricated outputs in three cases (complete, incomplete, missing). **Kaggle kept the output files of the failed version.** They were downloaded with `kaggle kernels output abhyudaygupta912/notebookfa373ef892 -p <dir>` (66 files, 2.1 GB) and verified with `submission/scripts/verify_run.py --role small`: the question-table hash matches the manifest; 57,794 answers, unique and equal to the question table; shard counts match; features have shape (N, 7, 3, 896), fp16, layers {4, 7, 11, 14, 17, 21, 24}, are row-aligned with the answers and all finite; no empty answers (mean 4.32 answer tokens); 207 answers (0.36%) reached the 32-token cap and may be truncated. Run 1 does not need repeating.

*Correction:* an earlier version of this paragraph quoted small-model accuracy over the whole pool, which includes the test splits. No decision used those numbers, but the methodology forbids test outcomes from informing choices, so they were removed. `submission/scripts/verify_run.py` and every summary below use non-test splits only (probe-train, probe-validation, calibration, label pool).

**Greedy decoding is not exactly repeatable across batch sizes.** The same 2,500 pilot questions, answered here in batches of 2,000 against batches of 500 in pilot 2, gave slightly different accuracies (TriviaQA 0.126 against 0.134, SciQ 0.200 against 0.206, HotpotQA 0.056 against 0.060, NQ-Open and PopQA source unchanged), which is ordinary fp16 behaviour. The stored answers are the record; nothing downstream assumes that a rerun would reproduce them.

**Run 2 (`large`): completed and verified.** It was run as a further version of `notebookfa373ef892`, so `kaggle kernels output` now returns the large-model files; the small-model files are only on Kaggle as the older Version 3 (this session holds a downloaded copy that disappears with the container). `submission/scripts/verify_run.py --role large` passes: 57,794 answers, question-table hash identical to the small run (the two tables are byte-identical), 31 shards, 2 empty answers, 17 answers at the 32-token cap; the manifest records the same model revisions. The health-check cell of the notebook ran and printed `STATUS: COMPLETE`. Generation took 8,797 s (2.44 h, 0.152 s/question), so the whole full run cost about 3.1 GPU-hours (0.64 h small + 2.44 h large), against 7 planned.

**Paired summary on non-test rows** (small = 0.5B, large = 7B; refined grader; p01 = escalation fixes an error, p10 = escalation breaks a correct answer; the 95% half-width of p01 is in brackets):

| Group | n | acc small | acc large | gap | p01 | p10 |
|---|---:|---:|---:|---:|---:|---:|
| TriviaQA | 25,000 | 0.154 | 0.545 | 0.391 | 0.410 (±0.006) | 0.019 |
| SciQ | 1,000 | 0.230 | 0.542 | 0.312 | 0.345 (±0.029) | 0.033 |
| NQ-Open | 1,000 | 0.042 | 0.183 | 0.141 | 0.148 (±0.022) | 0.007 |
| HotpotQA | 1,000 | 0.080 | 0.173 | 0.093 | 0.123 (±0.020) | 0.030 |
| PopQA source | 4,500 | 0.096 | 0.238 | 0.143 | 0.159 (±0.011) | 0.016 |
| PopQA T1 | 500 | 0.058 | 0.102 | 0.044 | 0.060 (±0.021) | 0.016 |
| PopQA T2 | 500 | 0.092 | 0.094 | 0.002 | 0.038 (±0.017) | 0.036 |
| PopQA T3 | 500 | 0.148 | 0.144 | −0.004 | 0.056 (±0.020) | 0.060 |

- **G2 re-check on the full source (non-test): PASS** for TriviaQA (gap 0.391, p01 0.410) and PopQA (gap 0.143, p01 0.159, 4,500 rows), so the pilot's marginal PopQA result was not a small-sample accident.
- **Family B targets have almost no headroom.** In bands T2 and T3 the large model is no better than the small one overall (gap about 0) and escalation breaks nearly as many answers as it fixes (p10 0.036 and 0.060). At λ = 0.2 the room left for any router, H = U_orc − U_triv, is only about 0.03, so the routing efficiency η and the Family B decomposition at high α will be noisy, and the Safe Routing Envelope for these targets may be empty. This is descriptive (label-pool rows), consistent with the capability and headroom story of H1, and not a reason to change the design.

**Final grader audit: sizing problem.** Every answer on which the rules disagree, or that is accepted only through a relaxation, is flagged: 1,523 small-model and 1,469 large-model answers (2,702 distinct rows, 4.7% of the pool); 614 of them are relaxed acceptances. All flagged answers are ones the grader marked **correct**, so the audit question is the precision of those acceptances. The methodology (Section D.2) says to hand-label every one of them, which is not feasible. *Resolved (2026-10-20):* a stratified sample of non-test rows was labelled instead; see "Final grader audit" below.


Recorded from the log:
- models: `Qwen/Qwen2.5-0.5B-Instruct` @ `7ae557604adf67be50417f59c2c2f167def9a775`, `Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c702b33eeacc393d103063234e8bc28`
- question table: 57,794 rows, SHA-256 starts `3ec7c7fd633793a7`
- Kaggle environment: Python 3.13, torch 2.11.0+cu128, transformers 5.16.1

**Split sizes differ from the methodology's text for PopQA.** After de-duplication PopQA has 12,794 questions, not about 14,000, so the source-test pool is **618** questions, not about 1,207, and each target band has 2,059 test questions, not about 2,353 (build log: source calibration 1,000, probe-train 3,000, probe-validation 500, test 618; bands: label pool 500, test 2,059 / 2,059 / 2,058). Family B mixtures of 1,200 queries and the Family B streams (1,000 to 1,100 source queries) need more source-test queries than exist, and `build_mixtures` would raise an error. Nothing has been analysed yet. Because generation covers every PopQA row, the source rows can be re-split offline without regenerating anything. *Resolved (2026-10-20):* the PopQA source rows were re-split to probe-train 2,200, probe-validation 400, calibration 700 and test 1,818, with pilot rows kept in probe-train and no outcome read (question table v2, SHA-256 starts `7f717cb57e4fe5f9`; details in [`METHODOLOGY_CHANGES.md`](METHODOLOGY_CHANGES.md), item 5). 1,818 source-test questions cover a 1,200-query mixture at every α.

## Final grader audit (stratified, non-test rows, 2026-10-20)

**Sample.** `submission/scripts/make_final_audit.py` drew up to 40 flagged and 60 unflagged answers for each dataset × model (fewer flagged where the stratum is smaller), from non-test rows only: 896 rows standing for 65,600 answers (1,679 flagged). The sheet hides the grader's verdict and shuffles the rows. Sheet: [`final_audit_sheet.csv`](final_audit_sheet.csv); labels: [`final_audit_labels.csv`](final_audit_labels.csv).

**Provenance and limits.** As in the pilot audit, the labels were assigned in a single pass, every row without seeing `auto_correct`, judging whether the prediction states a correct answer, with the gold aliases as the main reference and general knowledge for equivalences. Answers coarser than the gold were marked incorrect. The `borderline` column marks 48 rows marked incorrect that are arguably acceptable and 37 rows marked correct that are arguable. This is not an independent audit.

**Results** (`python scripts/audit_grader.py --labels docs/final_audit_labels.csv`; weighted, Wilson 95% intervals at the Kish effective n):

| | Agreement | Precision of flagged acceptances | False negatives among rejected | False positives among unflagged accepted |
|---|---:|---:|---:|---:|
| All | **96.1%** (92.6–98.0) | 91.8% (85.5–95.5) | 5.4% (2.8–10.3) | 0.0% (0–6.8) |
| Large model | 95.9% (90.2–98.3) | 97.0% (88.7–99.3) | 8.3% (3.6–18.1) | 0.0% |
| Small model | 96.4% (90.8–98.6) | 86.1% (75.7–92.4) | 3.8% (1.4–10.1) | 0.0% |
| TriviaQA | 96.6% (91.8–98.6) | 93.0% | 5.2% | 0.0% |
| NQ-Open | 95.9% (90.8–98.2) | 97.3% | 4.5% | 0.0% |
| HotpotQA | 93.2% (87.4–96.5) | 87.1% | 7.5% | 0.0% |
| PopQA | 97.1% (92.5–98.9) | **72.5%** (59.9–82.3) | 2.8% | 0.0% |
| SciQ | **82.8%** (75.6–88.2) | 98.9% | **28.0%** (19.3–38.9) | 0.0% |

Sensitivity to the borderline rows: counting the arguable-correct rows as wrong (strict) gives 96.4% overall and SciQ 89.6%; counting the arguable-wrong rows as correct (lenient) gives 93.1% overall and SciQ 68.7%. SciQ is under 90% in both.

**Decisions.**
- **G1 overall: PASS on the point estimate** (96.1% against the 95% criterion), with an interval that reaches down to 92.6%.
- **SciQ is dropped from the confirmatory analysis** (Section D.5 fallback "drop SciQ if below 90%"; the whole interval is under 90%). It stays in the data as an exploratory target; see [`METHODOLOGY_CHANGES.md`](METHODOLOGY_CHANGES.md), item 7. Of its 22 false negatives in the sample, 4 are word forms (`nucleus`/`nuclei`, `Allergy`/`allergies`, `Mollusca`/`mollusks`, a misspelt gold), 6 drop a word of a multi-word gold (`Exothermic` for `exothermic process`, `Direction` for `direction of force`) or list it differently (`Glucagon, insulin`), and 12 are synonyms or explanations (`Edema` for `swelling`, `Electricity` for `electrical energy`, `Newton's Third Law` for the gold `symmetry in forces`). SciQ golds are short phrases from a textbook passage, and the models answer in their own words.
- **The grader is not changed again.** A fix motivated by these rows would be measured on the same rows.

**Known biases to carry into the analysis.**
- **The grader under-credits.** Weighted accuracy from the labels exceeds the grader's in every dataset × model, by 1 to 8 points outside SciQ (HotpotQA large +7.9, NQ-Open large +6.5, the others +1.0 to +4.8) and by 12.5 (small) and 21.6 (large) points on SciQ. The bias is larger for the large model, so small-to-large gaps and p01 are understated, by different amounts per dataset. Because each sampled stratum is small, these are rough estimates. Analyses compare the same grader across shift levels, but the size of Δcap in RQ2 depends on the dataset mix, so this is reported as a limitation.
- **PopQA flagged acceptances are often wrong (72.5%).** Most false positives are a short alias inside a different entity (`football` in `American football`, the surname alias `Gray` in `George Gray`, `Bachchan` in `Ram Bachchan`) or a sentence that names the gold but asserts something false (`Mendoza is the capital of Argentina.`). Flagged answers are only 1.4% of PopQA non-test answers (134 of 9,600), so the effect on PopQA accuracy is under one point.
