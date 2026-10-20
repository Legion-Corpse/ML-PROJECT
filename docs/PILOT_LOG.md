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

**Decision (pre-specified fallback, Section D.5):** run the pilot with Qwen2.5-0.5B-Instruct as the small model (`notebooks/kaggle_pilot_fallback.ipynb`, pair `qwen05`).

**Rule for choosing the full-run pair, fixed before the fallback numbers are seen:**
1. If 0.5B → 7B passes G2 on both the TriviaQA and PopQA sources and passes G3, use it for the full run.
2. If it fails G3, keep 1.5B → 7B for the full run, report Family B as a documented low-headroom condition, and do not change the design afterwards.
3. If both pairs fail G2 on PopQA, keep the pair with the higher G3 AUROC and report the same limitation.

### G1 grader audit (pilot 1 sheet, 250 rows)

**Provenance and limits.** The `manual_correct` labels were assigned in a single pass. Each prediction was judged on whether it states a correct answer, with the gold aliases as the main reference and general knowledge for equivalences. This is not an independent audit, so the gate is provisional and the methodology's wording ("hand-labelled") is not met. Labels and notes are in [`pilot_audit_labels.csv`](pilot_audit_labels.csv), where `row` is the position in the original `audit.csv`. A human spot-check of the 12 disagreements and 11 borderline rows, about 5 minutes, would close most of the gap.

| | Agreement | Notes |
|---|---:|---|
| Overall | 238/250 = 95.2% (Wilson 91.8–97.2%) | the interval straddles the 95% criterion |
| TriviaQA | 100% | |
| HotpotQA, NQ-Open, PopQA | 96% each | |
| SciQ | **88%** | below the 90% fallback line |
| False positives | 0 | the grader never credited a wrong answer |
| False negatives | 12 (7 large, 5 small) | the only kind of error found |

Of the 12 false negatives: 4 are answers inside a sentence or list (the five-extra-word limit, or the comma rule), 3 are word-form or number mismatches (`7`/`seven`, `reactants`/`reactant`, `Son`/`His son`), 3 are synonyms or paraphrases of the gold, one is a gold alias gap (`Catholic` vs `Catholic Church`), and one is gold noise (`Gene therapy` marked wrong against gold `viral therapy`). Eleven further rows were marked incorrect but are arguably acceptable (coarser or less specific than the gold); if all were counted correct, agreement would be 227/250 = 90.8%. On this sample the grader under-credits: 18.8% accuracy by the grader against 23.6% by the labels, with the largest gap on SciQ (44% vs 56%).

**Not yet decided:** whether to refine the grader (Section D.5 fallback: normalisation and alias handling; drop SciQ if still below 90%). Candidate refinements that fix the observed errors without crediting wrong answers: number words to digits, plural folding, accepting a comma list when every item matches an alias, and a longer extra-word limit for sentence answers. Any change alters the grader description in Section C.1 of the methodology document, so it needs the user's decision first.

## Pilot 2: Qwen2.5-0.5B-Instruct → Qwen2.5-7B-Instruct

Pending.
