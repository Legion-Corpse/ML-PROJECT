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
| G1 grader | pending: manual audit sheet to be filled (250 rows) |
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

The G1 audit is completed first, because it can change the accuracies above (for example by revealing that the grader under-credits correct answers on NQ-Open and PopQA).

## Pilot 2: Qwen2.5-0.5B-Instruct → Qwen2.5-7B-Instruct

Pending.
