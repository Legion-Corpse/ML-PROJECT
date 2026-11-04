# Hidden-State Cascade Stability Under Query Distribution Shift: Frontier Deformation, Threshold Transfer Regret, and Drift-Triggered Recalibration in Open-Weight Language Model Cascades

**Results, Discussion and Inference**

Sankalp Arya (240905578) · Aditya Chetan Thakar (240905588) · Abhyuday Gupta (240905576) · Shaurya Jain (240905598)

---

## Objective

This document reports what the cascade study found, explains why each result arises, and states what the results mean for deploying hidden-state cascades under query shift. The system is a two-model cascade: a small model (Qwen2.5-0.5B-Instruct) answers every question, a linear probe reads its hidden states and assigns an escalation score, and a query whose score exceeds a threshold is sent to a large model (Qwen2.5-7B-Instruct). The threshold is fitted on a source distribution and then carried, unchanged, into mixtures $P_\alpha = (1-\alpha)P_S + \alpha P_T$ whose severity $\alpha$ is set exactly. The three research questions are answered in order:

- **RQ1 (frontier stability).** How does the accuracy–cost routing curve change as shift grows?
- **RQ2 (failure attribution).** How much of the deployed loss comes from model capability, routing headroom, probe routing efficiency and threshold transport?
- **RQ3 (recovery efficiency).** How many labels do recalibration strategies need to recover the loss of a frozen threshold?

Throughout, utility is $U_\lambda = A - \lambda r$ (accuracy minus $\lambda$ times the escalation rate), with the headline price $\lambda = 0.2$. A difference of 0.010 in utility is one accuracy point at equal cost.

---

## A. Experimental Results

### A.1 Experimental setup in brief

1. **Generation.** Both models answered all 57,794 closed-book questions once (greedy decoding, fp16, two T4 GPUs; 3.1 GPU-hours in total). The small model's hidden states were stored at 7 of its 24 layers (4, 7, 11, 14, 17, 21, 24) with three poolings: the last prompt token (a pre-generation state), the last answer token and the mean over answer tokens.
2. **Grading.** Answers were graded offline against the gold aliases with a rule-based grader (exact match, whole-word containment with guards against negations and lists). A stratified audit of 896 non-test answers showed 96.1% agreement between the grader and the audit labels (Wilson 95% interval 92.6–98.0%). SciQ alone reached only 82.8% (75.6–88.2%), below the 90% line fixed in advance, so SciQ is reported as an **exploratory** target and is excluded from the confirmatory conclusions. Every headline result was re-computed with exact-match-only grading and with an LLM judge (A.7).
3. **Probes.** For each family, a correctness probe (binary, $v = 1 - \hat P(s{=}1)$) and a benefit probe (four joint outcomes, $v = \hat p_{01} - \hat p_{10}$) were trained for all 21 layer × pooling configurations on the source probe-train split. The L2 strength was chosen by probe-validation log-loss, and the reported (headline) configuration is the one with the highest probe-validation AUROC for its own positive class. No calibration, test or target row was used for any choice.
4. **Shift.** Family A (domain shift): source TriviaQA, targets NQ-Open, HotpotQA and SciQ (exploratory), mixtures of 3,000 queries. Family B (popularity shift): source = the most popular 40% of PopQA, targets = three less popular bands T1 > T2 > T3, mixtures of 1,200 queries, each run as drawn and in a relation-stratified variant that matches the source mix of question types. Severities $\alpha \in \{0, 0.1, \dots, 1\}$, five mixture seeds.
5. **Data audit.** Questions were de-duplicated within and across datasets, and the retained questions were then audited for near-duplicates (token overlap ≥ 0.9) and shared PopQA subjects (`scripts/dedup_audit.py`, `results/dedup_audit.csv`). Only 2 of the 15,000 Family A target questions have a near-duplicate among the TriviaQA questions, and 14 of the 5,000 TriviaQA test questions one in a probe-training, validation or calibration split. No PopQA subject entity occurs both in the source band and in any target band, so every popularity shift is a shift to unseen entities; within the source band, 16% of test questions ask about a subject that a probe-training question asks about through a different relation.
6. **Thresholds and baselines.** Every router's threshold $t_S$ was tuned on the source calibration split only. The baselines are the mean and the minimum token log-probability of the small model's answer, random routing at equal cost, the two trivial policies (never or always escalate) and the oracle router.
7. **Additional routers and experiments.** A one-hidden-layer MLP probe and a semantic-entropy baseline (five sampled answers per question) were compared with the linear probes (A.3). Recalibration was tested both statically, at fixed label budgets and with conformal risk control (A.8), and on prequential streams with label-free and outcome-aware drift detectors (A.9). The whole pipeline was then replicated on a second model pair, Llama-3.2-1B → Llama-3.1-8B (A.10), and on a mixed-family cascade, Qwen2.5-0.5B → Llama-3.1-8B (A.11).
8. **Uncertainty.** Tables give the seed-0 estimate with a 95% percentile interval from 1,000 stratified bootstrap resamples; figures show the mean over five seeds with the seed range as a band. Each severity is resampled independently, so intervals on differences between severities are conservative. Every table and figure can be regenerated from the committed outputs in `results/` (`scripts/make_result_figures.py`, `scripts/summary_tables.py`).

### A.2 What the two models can do: capability and headroom

**Table 1.** Test-set outcomes. $a_s$, $a_L$: accuracy of the small and large model; $p_{01}$: fraction of questions that escalation fixes (small wrong, large right); $p_{10}$: fraction it breaks (small right, large wrong).

| Pool | $n$ | $a_s$ | $a_L$ | Gap | $p_{01}$ | $p_{10}$ |
|---|---:|---:|---:|---:|---:|---:|
| TriviaQA (source A) | 5,000 | 0.153 | 0.541 | 0.388 | 0.406 | 0.018 |
| NQ-Open | 4,000 | 0.053 | 0.193 | 0.140 | 0.155 | 0.015 |
| HotpotQA | 4,000 | 0.083 | 0.170 | 0.087 | 0.112 | 0.026 |
| SciQ (exploratory) | 4,000 | 0.253 | 0.558 | 0.305 | 0.339 | 0.034 |
| PopQA source (source B) | 1,818 | 0.096 | 0.240 | 0.145 | 0.159 | 0.014 |
| PopQA T1 | 2,059 | 0.051 | 0.094 | 0.043 | 0.055 | 0.012 |
| PopQA T2 | 2,059 | 0.069 | 0.084 | 0.015 | 0.041 | 0.026 |
| PopQA T3 | 2,058 | 0.156 | 0.158 | 0.002 | 0.057 | 0.055 |

![Accuracy of each model and the paired outcomes that decide the value of escalation.](figures/res_fig2_headroom.png)

*Why.* A 7B model stores far more facts than a 0.5B model, so on TriviaQA, whose questions are popular trivia, escalation fixes 41% of all questions and breaks only 2%. The targets remove this advantage in two different ways. NQ-Open and HotpotQA are harder for both models (real search queries and multi-hop questions), so the large model's lead shrinks from 0.39 to 0.14 and 0.09. In PopQA the large model's lead disappears as entity popularity falls (0.145 in the source, 0.002 in T3), because facts about rarely viewed entities are rare in pre-training text for any model size. T3's small-model accuracy (0.156) is higher than T1's (0.051) for a different reason: T3 contains many more "What sport does X play?" (12% vs 2% of T1) and "In what country is X?" (15% vs 4%) questions, which a small model answers correctly about half the time by guessing the most common answer. This relation-mix effect is why the relation-stratified variant is needed (A.5).

### A.3 Probe quality and comparison with baselines

![Probe-validation AUROC for every layer and pooling. The outlined cell is the configuration selected by the validation rule.](figures/res_fig1_probe_auroc.png)

**Table 2.** Selected probes and in-distribution comparison with the baselines (source test split). AUROC (error): ranking of small-model errors. AUROC (helps): ranking of the questions that escalation fixes against all others. NRQ: normalised routing quality of the whole routing curve (0 = random routing, 1 = oracle). Margin: utility of the tuned threshold minus the better trivial policy ($\lambda = 0.2$). NRQ and margin are measured on the seed-0 source mixture with 95% bootstrap intervals.

| Family | Router | Configuration | AUROC (error) | AUROC (helps) | NRQ [95% CI] | Margin |
|---|---|---|---:|---:|---:|---:|
| A (TriviaQA) | Benefit probe | layer 14, answer mean | 0.575 | **0.677** | **0.357** [0.318, 0.394] | **0.007** [0.003, 0.011] |
| | Correctness probe | layer 14, last answer token | **0.845** | 0.477 | −0.024 [−0.063, 0.018] | 0.003 [0.000, 0.007] |
| | Mean log-prob | — | 0.788 | 0.499 | 0.042 [0.002, 0.082] | 0.002 [0.000, 0.004] |
| | Min log-prob | — | 0.796 | 0.478 | −0.025 | 0.003 |
| B (PopQA) | Benefit probe | layer 11, prompt state | 0.334 | **0.750** | **0.483** [0.408, 0.556] | **0.035** [0.018, 0.053] |
| | Correctness probe | layer 11, answer mean | **0.932** | 0.353 | −0.218 [−0.299, −0.136] | 0.000 [0.000, 0.000] |
| | Mean log-prob | — | 0.837 | 0.426 | −0.119 [−0.205, −0.039] | −0.001 [−0.001, 0.000] |
| | Min log-prob | — | 0.898 | 0.385 | −0.180 | 0.000 |

**Metric-wise performance.**

- **Error detection (AUROC error).** The correctness probe is the best error detector in both families: 0.845 against 0.796 for the best log-probability baseline on TriviaQA, and 0.932 against 0.898 on PopQA. Hidden states therefore carry more information about the small model's correctness than its output probabilities, and the pilot gate (AUROC ≥ 0.75) is passed.
- **Routing value (AUROC helps, NRQ).** The ranking reverses for routing. The correctness probe and both log-probability scores rank the questions that escalation fixes *below* chance (AUROC 0.35–0.50) and give routing curves no better than, or worse than, random routing (NRQ from −0.22 to 0.04). Only the benefit probe routes well: NRQ 0.357 on TriviaQA and 0.483 on PopQA, so it captures roughly a third to a half of the area between random routing and the oracle.
- **Utility at the deployed threshold.** On PopQA the benefit probe is the only router that beats both trivial policies (margin 0.035 [0.018, 0.053], escalating 35% of traffic). Every other router's best threshold is "never escalate". On TriviaQA, where the large model is so much better that always escalating is already worth its price, all routers escalate 90–98% of queries and the benefit probe's gain over always escalating is small (0.007 [0.003, 0.011]).

*Why the two probe targets behave so differently.* An error detector puts at the top the questions the small model fails, and most of those are questions that **both** models fail ($p_{00} = 0.44$ on TriviaQA and 0.75 on PopQA, against $p_{01} = 0.41$ and 0.16). Escalating such a question costs the price $\lambda$ and gains nothing. The higher the correctness probe's error AUROC, the more confidently it places these hopeless questions first, which is why its "helps" AUROC falls as low as 0.35. The benefit probe is trained on the joint outcome, so it learns to separate "the large model will know this" from "nobody knows this". The prompt-state configuration winning on PopQA fits this: before generating, the model's representation of the question already encodes how familiar the entity is, which is what decides whether the large model knows the answer.

**Further probes and baselines.** Two more routers were evaluated on the same mixtures. A **one-hidden-layer MLP probe** (256 ReLU units, same layer and pooling as the linear probe, L2 penalty chosen by probe-validation log-loss, Adam with early stopping) tests whether a non-linear read-out of the hidden states helps. **Semantic entropy** tests the strongest output-only uncertainty signal: the small model answered every calibration and test question five more times by sampling (temperature 0.5), the answers were grouped by meaning with the grader's equivalence rules, and the entropy of the groups is the score.

**Table 2b.** All routers on the source mixture ($\alpha = 0$) and at full shift ($\alpha = 1$), mean over five seeds and the confirmatory targets ($\lambda = 0.2$). Margin: utility over the better trivial policy; r: share of traffic escalated at the source.

| | Router | AUROC error | AUROC helps | NRQ, α = 0 | Margin, α = 0 | r, α = 0 | NRQ, α = 1 | TTR, α = 1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | Benefit, linear | 0.577 | **0.680** | **0.343** | **0.007** | 0.90 | **0.151** | 0.067 |
|  | Benefit, MLP | 0.592 | 0.657 | 0.305 | 0.003 | 0.86 | 0.107 | **0.061** |
|  | Correctness, linear | 0.849 | 0.476 | −0.029 | 0.002 | 0.95 | −0.069 | 0.086 |
|  | Correctness, MLP | **0.851** | 0.488 | −0.003 | 0.002 | 0.93 | −0.034 | 0.086 |
|  | Semantic entropy | 0.771 | 0.517 | 0.041 | 0.000 | 1.00 | −0.089 | 0.087 |
|  | Mean log-prob | 0.791 | 0.502 | 0.022 | 0.002 | 0.98 | −0.034 | 0.082 |
| B | Benefit, linear | 0.339 | **0.755** | **0.470** | **0.030** | 0.35 | **0.253** | 0.040 |
|  | Benefit, MLP | 0.433 | 0.723 | 0.441 | 0.025 | 0.15 | 0.184 | 0.014 |
|  | Correctness, linear | **0.931** | 0.349 | −0.208 | 0.000 | 0.00 | −0.037 | 0.000 |
|  | Correctness, MLP | 0.910 | 0.372 | −0.174 | −0.005 | 0.03 | −0.083 | 0.004 |
|  | Semantic entropy | 0.838 | 0.470 | −0.004 | 0.000 | 0.00 | −0.029 | 0.000 |
|  | Mean log-prob | 0.835 | 0.423 | −0.122 | −0.001 | 0.00 | 0.098 | 0.002 |

- **The MLP does not improve on the linear probe.** It matches the linear correctness probe on TriviaQA but is worse on every routing measure, and on PopQA its validation AUROC is lower for both targets (0.888 vs 0.944 for correctness, 0.650 vs 0.734 for benefit). With 16,000 training questions (2,200 for PopQA) the extra capacity fits noise rather than signal, and its probabilities are less well calibrated (higher validation log-loss). Its lower TTR on PopQA comes from escalating less at the source (15% instead of 35%), so it has less to lose when the shift arrives, and also less to gain before it.
- **Semantic entropy is a decent error detector and a poor router.** Its error AUROC (0.77 and 0.84) is below the hidden-state correctness probe and close to the log-probability baselines, and its routing quality is about zero: its best threshold is a trivial policy at the source (escalate everything on TriviaQA, nothing on PopQA). Disagreement between samples measures how unsure the small model is, which, like every confidence signal tested here, says little about whether the large model will do better.

### A.4 RQ1: routing-curve deformation under shift

![Routing curves on the source mixture (dashed) and on the pure target (solid), with the oracle and random-routing references on the target.](figures/res_fig3_routing_curves.png)

**Table 3.** Routing-curve metrics on the pure target ($\alpha = 1$), seed 0 with 95% bootstrap intervals. FDA is the area between the source curve and the target curve (positive = degradation). ΔNRQ = NRQ($\alpha = 0$) − NRQ($\alpha = 1$).

| Target | Router | NRQ ($\alpha = 1$) | ΔNRQ | FDA | FDA on $r \le 0.5$ | AUROC (helps) |
|---|---|---:|---:|---:|---:|---:|
| NQ-Open | Benefit | 0.184 [0.131, 0.237] | 0.173 | 0.254 [0.238, 0.271] | 0.095 | 0.604 |
| | Correctness | −0.076 [−0.136, −0.018] | 0.052 | 0.224 [0.207, 0.243] | 0.079 | 0.447 |
| | Mean log-prob | −0.040 [−0.097, 0.019] | 0.082 | 0.230 [0.211, 0.248] | 0.080 | 0.464 |
| HotpotQA | Benefit | 0.106 [0.045, 0.167] | 0.251 | 0.253 [0.235, 0.272] | 0.088 | 0.553 |
| | Correctness | −0.076 [−0.135, −0.013] | 0.052 | 0.216 [0.197, 0.234] | 0.067 | 0.392 |
| | Mean log-prob | −0.045 [−0.108, 0.020] | 0.087 | 0.223 [0.205, 0.241] | 0.071 | 0.413 |
| PopQA T1 | Benefit | 0.179 [0.034, 0.326] | 0.304 | 0.131 [0.108, 0.156] | 0.053 | 0.574 |
| | Correctness | −0.128 [−0.272, 0.042] | −0.090 | 0.086 [0.064, 0.110] | 0.026 | 0.311 |
| | Mean log-prob | 0.037 [−0.098, 0.175] | −0.156 | 0.089 [0.067, 0.112] | 0.030 | 0.451 |
| PopQA T2 | Benefit | 0.253 [0.131, 0.373] | 0.230 | 0.114 [0.089, 0.139] | 0.043 | 0.608 |
| | Correctness | −0.030 [−0.177, 0.122] | −0.188 | 0.071 [0.045, 0.095] | 0.017 | 0.257 |
| | Mean log-prob | 0.130 [−0.004, 0.266] | −0.249 | 0.073 [0.049, 0.098] | 0.019 | 0.450 |
| PopQA T3 | Benefit | 0.290 [0.200, 0.386] | 0.193 | 0.024 [−0.005, 0.049] | −0.003 | 0.587 |
| | Correctness | 0.135 [0.037, 0.240] | −0.353 | −0.022 [−0.047, 0.008] | −0.028 | 0.341 |
| | Mean log-prob | 0.143 [0.042, 0.236] | −0.262 | −0.015 [−0.042, 0.014] | −0.025 | 0.463 |
| SciQ (expl.) | Benefit | 0.158 [0.121, 0.197] | 0.199 | −0.028 [−0.048, −0.008] | −0.024 | 0.584 |
| | Correctness | 0.200 [0.162, 0.238] | −0.224 | −0.082 [−0.105, −0.060] | −0.054 | 0.599 |

![Normalised routing quality against shift severity (mean of five seeds; band = seed range).](figures/res_fig5_nrq.png)

**Trends.**

1. **The curve drops much more than any ranking metric suggests.** On NQ-Open and HotpotQA the benefit probe's curve loses about 0.25 accuracy, averaged over all escalation rates (FDA). The confirmatory targets show only loss and no gain (the loss part of FDA equals the total), so the curve lies below the source curve at every escalation rate. Its "helps" AUROC falls only from 0.68 to 0.55–0.60.
2. **Most of the drop is a vertical shift, not a change of shape.** The source curves start at the small model's TriviaQA accuracy (0.155) and end at the large model's (0.541); the target curves run between 0.05 and 0.19. The routers that are no better than random (correctness, log-probability) have nearly the same FDA (0.22–0.23) as the benefit probe, because for them FDA is almost entirely this change of endpoints.
3. **Relative routing quality also degrades, but stays positive for the benefit probe.** Its NRQ falls from 0.357 to 0.184 (NQ-Open) and 0.106 (HotpotQA), and from 0.483 to 0.18–0.29 on the PopQA bands, yet stays above zero on every confirmatory target: it still routes better than random after full shift. The other routers stay near or below zero throughout.
4. **Popularity shift lowers both ends of the curve less, but the router has less to work with.** FDA on T1 and T2 is about half that of Family A, because the source curve itself spans a smaller range (0.096 to 0.240). On T3 FDA is close to zero, because the small model's accuracy rises (the relation-mix effect of A.2) while the large model's falls.

**Table 4.** Measured severity $S(\alpha)$: cross-validated AUROC of a domain classifier (PCA-50 of the selected benefit-probe features) separating the source calibration split from the mixture (seed 0). 0.5 means indistinguishable.

| $\alpha$ | NQ-Open | HotpotQA | SciQ (expl.) | PopQA T1 | PopQA T2 | PopQA T3 |
|---|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.485 | 0.485 | 0.485 | 0.508 | 0.508 | 0.508 |
| 0.5 | 0.732 | 0.702 | 0.742 | 0.542 | 0.593 | 0.654 |
| 1.0 | 0.981 | 0.909 | 0.990 | 0.656 | 0.740 | 0.830 |

The domain targets are almost perfectly separable from TriviaQA in the probe's feature space at $\alpha = 1$, while the popularity bands are only moderately separable (0.66–0.83). Every target clears the 0.6 threshold for "shift present" at $\alpha = 1$, and severity rises monotonically with $\alpha$, as the mixture construction guarantees. Popularity shift is therefore a weaker shift *in the features*, yet the losses it causes in the terms a router controls (headroom, routing efficiency and transport, together 0.06–0.08 at $\alpha = 1$) are comparable to those under domain shift (0.05–0.10, A.5). This combination is part of what makes it hard to detect.

*Why.* The routing curve is the accuracy of escalating the top-$r$ fraction of queries in score order. Its two endpoints are the two models' stand-alone accuracies, which depend only on the data, and its bow between them depends on how well the score orders the queries. Shift changes both. The endpoints move because the questions get harder, and the bow flattens because the probe was trained to recognise TriviaQA (or popular PopQA) questions that the large model knows: on new kinds of questions the features that signalled "the large model knows this" are partly absent. AUROC captures only the second effect and none of the first, which is why it understates what deployment loses.

### A.5 RQ2: where the deployed loss comes from

![Threshold transfer regret against shift severity (mean of five seeds; band = seed range).](figures/res_fig4_ttr.png)

**Table 5.** Decomposition of the deployed loss $L = U(t_S; P_0) - U(t_S; P_1)$ at $\alpha = 1$ for the benefit probe ($\lambda = 0.2$, Shapley split, seed 0, 95% bootstrap intervals). TTR: utility lost by keeping the source threshold instead of the best threshold on the same queries. AG: held-out gain of re-tuning on half of the target queries.

| Target | $L$ | Capability | Headroom | Routing efficiency | Transport | TTR | AG |
|---|---:|---:|---:|---:|---:|---:|---:|
| NQ-Open | 0.329 [0.307, 0.350] | 0.281 [0.262, 0.302] | 0.001 | 0.011 [0.000, 0.017] | 0.036 [0.026, 0.049] | 0.043 [0.035, 0.056] | 0.039 |
| HotpotQA | 0.349 [0.324, 0.372] | 0.247 [0.225, 0.267] | 0.002 | 0.011 [0.007, 0.017] | 0.088 [0.075, 0.102] | 0.095 [0.083, 0.108] | 0.095 |
| PopQA T1 | 0.114 [0.091, 0.141] | 0.041 [0.021, 0.061] | 0.014 [0.009, 0.023] | 0.025 [0.016, 0.036] | 0.035 [0.022, 0.043] | 0.038 [0.029, 0.047] | 0.038 |
| PopQA T2 | 0.093 [0.067, 0.119] | 0.018 [−0.006, 0.041] | 0.014 [0.009, 0.022] | 0.025 [0.017, 0.036] | 0.036 [0.022, 0.044] | 0.040 [0.030, 0.050] | 0.040 |
| PopQA T3 | 0.000 [−0.031, 0.029] | −0.071 [−0.096, −0.046] | 0.013 [0.008, 0.020] | 0.026 [0.016, 0.037] | 0.032 [0.020, 0.040] | 0.036 [0.027, 0.045] | 0.035 |
| SciQ (expl.) | −0.014 [−0.039, 0.012] | −0.014 | −0.002 | 0.007 | −0.005 | 0.002 | −0.001 |

![Decomposition of the deployed loss at full shift for the benefit probe, including the relation-stratified PopQA variants.](figures/res_fig6_decomposition.png)

**Table 6.** Relation-stratified control (Family B, benefit probe, $\alpha = 1$, mean of five seeds).

| Band | Variant | $a_s$ | $a_L$ | $L$ | Capability | Headroom | Routing eff. | Transport |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| T1 | as drawn | 0.052 | 0.093 | 0.110 | 0.044 | 0.012 | 0.022 | 0.032 |
| | relation-stratified | 0.047 | 0.085 | 0.112 | 0.049 | 0.013 | 0.020 | 0.030 |
| T2 | as drawn | 0.069 | 0.083 | 0.100 | 0.027 | 0.013 | 0.022 | 0.038 |
| | relation-stratified | 0.044 | 0.059 | 0.119 | 0.052 | 0.014 | 0.020 | 0.033 |
| T3 | as drawn | 0.157 | 0.162 | 0.011 | −0.061 | 0.011 | 0.023 | 0.037 |
| | relation-stratified | 0.083 | 0.091 | 0.090 | 0.013 | 0.014 | 0.020 | 0.043 |

**Trends.**

1. **Domain shift (Family A): capability dominates, transport is second.** On NQ-Open and HotpotQA, at the headline price, 70–85% of the loss is capability (seed 0; 72–87% as the mean of five seeds, Table 5b): the better of the two trivial policies is worth 0.25–0.28 less on the target. Threshold transport is the second term (0.036 and 0.088) and routing efficiency the third (0.011). Headroom barely changes.
2. **Popularity shift (Family B): the loss is spread across all four terms.** Once the relation mix is held fixed, capability is 0.013–0.052, routing efficiency 0.020, headroom 0.013–0.014 and transport 0.030–0.043: the four terms are of the same order. Capability and transport are the two largest; transport is the largest single term on T3, and on T2 as drawn.
3. **TTR grows steadily with severity for the benefit probe but is a step for the other routers.** For the benefit probe TTR rises roughly linearly from 0.004 at $\alpha = 0$ to 0.04 (and 0.09 on HotpotQA). For the correctness and log-probability routers on Family A, TTR stays at about zero up to $\alpha = 0.6$ and then jumps to 0.06–0.11. On Family B, their TTR is zero at every severity.
4. **TTR is real, not small-sample optimism.** The held-out adaptation gain AG, which re-tunes the threshold on one half of the target queries and evaluates on the other, recovers almost exactly the TTR (for example 0.095 vs 0.095 on HotpotQA). The loss is therefore available to a re-tuned threshold and is not an artefact of picking the best threshold on the evaluation set.
5. **The recoverable share grows with the price of escalation (Table 5b).** At low prices the source threshold escalates almost every TriviaQA query, so the deployed cascade is close to "always escalate" and its loss under shift is almost entirely the large model's lost advantage. As the price rises, escalation becomes selective and the source threshold has a real decision to transport: at $\lambda = 0.3$–0.5 capability falls to 52–65% of the domain-shift loss and transport rises to 23–37%. The more a cascade economises at the source, the more of its loss under shift sits in the threshold, which is the part that a few labels repair (A.8). In Family B the source threshold escalates 35% of queries at $\lambda = 0.2$ and under 10% at $\lambda \ge 0.3$, so the loss at high prices is small (0.015–0.068).
6. **The relation mix explains the T3 anomaly.** As drawn, T3 shows a *negative* capability term (the cascade's baseline gets better), because T3 is enriched in easy relation types. Matching the source relation mix removes this: the small model's T3 accuracy falls from 0.157 to 0.083, capability becomes positive (0.013), and the total loss rises from 0.011 to 0.090. The other three terms barely move.

**Table 5b.** The domain-shift decomposition across prices (benefit probe, $\alpha = 1$, mean of five seeds; `results/decomposition_by_lambda.csv`). $r_S$: share of source traffic the frozen threshold escalates.

| $\lambda$ | $r_S$ | $L$ NQ-Open | Capability share | Transport share | $L$ HotpotQA | Capability share | Transport share |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.99 | 0.350 | 99% | 0% | 0.371 | 100% | 0% |
| 0.1 | 0.97 | 0.349 | 100% | 2% | 0.370 | 96% | 6% |
| 0.2 | 0.90 | 0.335 | 87% | 11% | 0.357 | 72% | 25% |
| 0.3 | 0.74 | 0.292 | 65% | 23% | 0.303 | 52% | 37% |
| 0.5 | 0.29 | 0.165 | 63% | 24% | 0.135 | 52% | 31% |

*Why capability dominates domain shift.* At $\lambda = 0.2$ the trivial "always escalate" policy is worth $a_L - 0.2$. On TriviaQA this is 0.341; on NQ-Open it is −0.007, so the better trivial policy becomes "never escalate" (worth 0.052). No router can make the models know more, so this drop of about 0.29 is unrecoverable. It is the price of moving from questions both models are trained to answer to questions neither answers well.

*Why transport is the main recoverable term.* On TriviaQA the best policy at $\lambda = 0.2$ escalates almost everything, so the calibrated benefit threshold sits low and escalates about 90% of queries. On NQ-Open and HotpotQA escalation is no longer worth its price for most queries, but the threshold, which reads the probe's score, still escalates 84–85%. The probe's scores do fall on the target (the score distributions shift, KS = 0.21), just not by enough. The threshold therefore lands on a point of the curve that pays for escalations that do not help: precision drops from 0.43 to 0.17 (NQ-Open) and 0.12 (HotpotQA). HotpotQA's transport is larger because its large model has the smallest lead (0.087) and the highest break rate ($p_{10} = 0.026$), so each unnecessary escalation costs more.

*Why the correctness probe's TTR is a step and is zero on Family B.* At the source its tuned threshold is a near-corner policy: it escalates 95% of TriviaQA queries and 0% of PopQA queries. A corner policy cannot drift gradually. On Family A it keeps escalating almost everything until the target is so dominant that always escalating is no longer worth it ($\alpha \approx 0.7$), then the regret jumps to the full gap. On Family B it never escalates, which is exactly the best policy once the large model's advantage disappears, so its TTR is zero. Its utility, however, never exceeds the trivial policy either: it is safe only because it never routes.

### A.6 Safe Routing Envelope

![Safe Routing Envelope of the frozen benefit threshold: the colour is the margin over the better trivial policy (seed 0); a dot marks cells whose 95% lower bound is above zero.](figures/res_fig7_sre.png)

**Table 7.** Largest severity up to which every cell is safe ($\alpha_{\max}$), at the headline price $\lambda = 0.2$, by router. "None" means the source itself ($\alpha = 0$) is not safe.

| Target | Benefit probe | Correctness probe | Mean log-prob |
|---|---:|---:|---:|
| NQ-Open | 0.7 | none | 0.3 |
| HotpotQA | 0.6 | none | 0.5 |
| PopQA T1 | 0.2 | none | none |
| PopQA T2 | 0.2 | none | none |
| PopQA T3 | 0.3 | none | none |
| SciQ (expl.) | 1.0 | none | 0.0 |

*Why.* A frozen cascade is worth deploying only while it beats both trivial policies. On Family A the benefit probe stays safe up to 60–70% target traffic, but for an unflattering reason: at the source its threshold escalates about 90% of queries, so the cascade is close to "always escalate", which stays the better trivial policy until the target dominates the mix. Its small gain over that policy survives until always escalating stops being worth its price, and then the margin turns sharply negative. On Family B the cascade makes a real bet, escalating 35% of queries for a margin of 0.035. Popularity shift erodes exactly what that bet relies on, the large model's advantage on the escalated queries, so the margin crosses zero by $\alpha \approx 0.4$ and is only significantly positive up to 0.2–0.3. The correctness probe is never safe at $\lambda = 0.2$ because its best source policy is a trivial policy plus a negligible gain: it is never worse than trivial, but never significantly better. The envelope also depends strongly on the price: at $\lambda = 0.1$ the benefit probe is safe on the PopQA bands up to $\alpha = 0.6$, and at $\lambda = 0.3$ on NQ-Open up to 0.5 (Figure above).

### A.7 Probe design factors under shift and robustness checks

**Table 8.** Mean routing quality by probe representation (benefit probes, mean over targets and five seeds, $\lambda = 0.2$).

| Family | Factor | Level | NRQ ($\alpha = 0$) | NRQ ($\alpha = 1$) | ΔNRQ | TTR ($\alpha = 1$) |
|---|---|---|---:|---:|---:|---:|
| A | Pooling | prompt (pre-generation) | 0.275 | **0.142** | **0.133** | **0.066** |
| | | last answer token | 0.267 | 0.098 | 0.170 | 0.075 |
| | | answer mean | **0.289** | 0.118 | 0.171 | 0.073 |
| | Depth | early (4, 7) | 0.212 | 0.083 | 0.129 | 0.079 |
| | | middle (11–17) | **0.311** | **0.143** | 0.168 | **0.065** |
| | | late (21, 24) | 0.291 | 0.120 | 0.171 | 0.074 |
| B | Pooling | prompt (pre-generation) | **0.432** | 0.232 | 0.199 | **0.030** |
| | | last answer token | 0.394 | 0.271 | 0.123 | 0.038 |
| | | answer mean | 0.407 | 0.271 | 0.136 | 0.033 |
| | Depth | early (4, 7) | 0.359 | 0.226 | 0.133 | 0.037 |
| | | middle (11–17) | **0.438** | **0.278** | 0.160 | 0.033 |
| | | late (21, 24) | 0.422 | 0.261 | 0.161 | 0.031 |

- **Depth.** Middle layers (11–17) give the best routing curves both before and after shift in both families. The loss of routing quality (ΔNRQ) is similar for middle and late layers; middle layers stay ahead because they start higher.
- **Pooling.** On domain shift the pre-generation prompt state degrades least (ΔNRQ 0.133 vs 0.17) and ends with the best routing curve and the lowest TTR. On popularity shift the opposite holds: the prompt state starts best but loses most (ΔNRQ 0.199).
- **What predicts TTR.** Across severities and targets, the benefit probe's calibration error (ECE of $v$ against the realised $l - s$) predicts its excess TTR, TTR($\alpha$) − TTR(0), closely (Spearman ρ = 0.88, $n = 50$: confirmatory targets × ten severities, mean of five seeds; `results/ttr_predictors.csv`), and so does the drop in its "helps" AUROC (ρ = 0.78), while the score shift (KS) is a weaker predictor (ρ = 0.52). For the correctness probe, ECE does not predict TTR at all (ρ = 0.04): a probe can stay calibrated for small-model correctness while the value of escalation changes underneath it.
- **Budget mode.** A threshold calibrated to escalate 20% of source traffic escalates only 7–8% on NQ-Open and HotpotQA (benefit probe) and overspends by 9 points on SciQ, so fixed budgets are not kept under shift either.
- **Grader sensitivity.** With exact-match-only grading, every conclusion holds. For the benefit probe at $\alpha = 1$ (mean of five seeds), TTR changes by at most 0.003 (refined vs exact-match grading: NQ-Open 0.041 vs 0.043, HotpotQA 0.093 vs 0.091, PopQA bands 0.036–0.042 vs 0.033–0.042), and the capability-then-transport ordering of the Family A decomposition is unchanged.

**LLM-judge re-grading.** As a second grader, Llama-3.1-8B-Instruct, a model from a different family than both models of the pair, judged all 115,588 answers. It saw the question, the gold aliases and the answer, was told to credit paraphrases, synonyms and harmless extra detail, and its verdict is the probability of YES against NO for its first reply token. On the audit sample it agrees with the audit labels more often than the rule grader overall (97.6% [94.6, 99.0] against 96.1%) and on four of five datasets, but not on NQ-Open (92.6% against 95.9%). On SciQ it reaches 88.8% [82.4, 93.1], still below the 90% line fixed in advance, so SciQ remains exploratory.

**Table 8b.** Weighted accuracy estimates on the audit sample: rule grader, LLM judge and audit labels.

| Dataset | Model | Rule grader | LLM judge | Audit labels | Judge false positives |
|---|---|---:|---:|---:|---:|
| NQ-Open | large | 0.155 | 0.333 | 0.220 | 0.114 |
| HotpotQA | large | 0.163 | 0.277 | 0.242 | 0.035 |
| SciQ (expl.) | large | 0.583 | 0.875 | 0.799 | 0.077 |
| TriviaQA | large | 0.612 | 0.658 | 0.643 | 0.016 |
| PopQA | large | 0.122 | 0.136 | 0.154 | 0.000 |

On the domain targets and SciQ the two graders bracket the audit labels: the rule grader under-credits, the judge over-credits. On TriviaQA and PopQA both are within two points of them. Most of the judge's false positives are answers coarser than the gold ("1983" for "March 25, 1983", "Florida" for "South Florida"), which the audit counted as wrong, and a few are gold answers that have gone out of date. The bias is largest for the large model on NQ-Open and HotpotQA, exactly where the domain-shift losses were measured.

**Table 8c.** Headline results under the two graders (benefit probe unless stated, $\lambda = 0.2$, mean of five seeds; the probes are the same, only the grading of outcomes changes).

| Quantity | Grader | NQ-Open | HotpotQA | PopQA T1 | PopQA T2 | PopQA T3 |
|---|---|---:|---:|---:|---:|---:|
| NRQ at $\alpha = 1$ | rule | 0.187 | 0.115 | 0.221 | 0.288 | 0.250 |
| | judge | 0.222 | 0.114 | 0.147 | 0.174 | 0.234 |
| Capability term | rule | 0.289 | 0.256 | 0.044 | 0.027 | −0.061 |
| | judge | 0.192 | 0.214 | 0.045 | 0.032 | −0.062 |
| Transport term | rule | 0.037 | 0.089 | 0.032 | 0.038 | 0.037 |
| | judge | 0.009 | 0.042 | 0.024 | 0.030 | 0.034 |
| TTR | rule | 0.041 | 0.093 | 0.036 | 0.042 | 0.041 |
| | judge | 0.011 | 0.045 | 0.030 | 0.037 | 0.041 |

At the source, the benefit probe's NRQ is 0.349 (TriviaQA) and 0.381 (PopQA) under the judge, against −0.041 and −0.248 for the correctness probe, so the gap between the two probe targets is unchanged.

- **Robust to the grader:** the benefit probe routes far better than the correctness probe; capability is the largest term of the domain-shift loss; the popularity-shift results (where both graders agree with the audit at 97–98%) barely move.
- **Grader-dependent:** the *size* of the threshold transport loss on domain shift. A judge that credits the large model's coarser answers shrinks the large model's loss of advantage on NQ-Open and HotpotQA, so the frozen threshold, which keeps escalating, is less wrong: transport falls from 0.037 to 0.009 on NQ-Open and from 0.089 to 0.042 on HotpotQA. The audit labels lie between the two graders, so the true transport loss on domain shift lies between these values.

### A.8 RQ3: recovering the loss of a frozen threshold

For every target, severity and mixture seed, an adaptation sample (1,000 queries in Family A, 500 in Family B) was drawn from the source calibration split and the target label pool in proportions $(1-\alpha, \alpha)$, disjoint from the evaluation mixture. Arms R1 and R2 use it unlabelled. For arms R3–R5, $k$ of its queries have their outcomes revealed. R0–R4 were run for all five mixture seeds with 20 label draws per budget; R5, which refits the probe for every draw, was run on seed 0 at $\alpha \in \{0.2, 0.4, 0.6, 0.8, 1\}$ with 5 draws per budget. All arms use the benefit probe at $\lambda = 0.2$. The recovery fraction $\rho = (U_{\text{arm}} - U_{\text{R0}}) / (\hat U^{\max} - U_{\text{R0}})$ is 1 when an arm recovers the whole transport loss and is left undefined when that loss is below 0.005. This is why SciQ, which has no material loss, is not shown.

![Recovery of the transport loss by recalibration arm at moderate shift ($\alpha = 0.6$, top) and full shift (bottom); mean over seeds and label draws.](figures/res_fig8_recovery.png)

**Table 9.** Utility at full shift ($\alpha = 1$) by arm (mean over seeds and label draws), and the label budget at which adaptation-only re-tuning first reaches 90% mean recovery ($k_{90}$). All $k$ labels at $\alpha = 1$ are newly acquired target labels.

| Arm | NQ-Open | HotpotQA | PopQA T1 | PopQA T2 | PopQA T3 |
|---|---:|---:|---:|---:|---:|
| R0 frozen threshold | 0.014 | −0.009 | 0.017 | 0.027 | 0.116 |
| R1 quantile-preserve (0 labels) | 0.004 | −0.017 | 0.013 | 0.019 | 0.106 |
| R2 importance weights (0 labels) | 0.018 | 0.005 | 0.017 | 0.024 | 0.104 |
| R3 re-tune, adaptation only, $k = 25$ | 0.044 | 0.071 | 0.044 | 0.067 | 0.155 |
| R3 re-tune, adaptation only, $k = 100$ | 0.049 | 0.081 | 0.047 | 0.068 | 0.156 |
| R3 re-tune, pooled (= R4), $k = 100$ | 0.035 | 0.044 | 0.037 | 0.060 | 0.150 |
| R5 probe refit, $k = 100$ | 0.035 | 0.025 | 0.030 | 0.066 | 0.155 |
| R5 probe refit, $k = 500$ | 0.043 | 0.050 | 0.043 | 0.063 | 0.158 |
| Best threshold on the same queries ($\hat U^{\max}$) | 0.055 | 0.085 | 0.052 | 0.069 | 0.157 |
| $k_{90}$ of adaptation-only re-tuning | 250 (0.86 at 100) | 100 | 250 | 25 | 25 |

**Trends.**

1. **At full shift, a few target labels are enough.** Re-tuning the threshold on the labelled target queries alone recovers 67–88% of the transport loss with 10 labels and 74–96% with 25, reaching 90% mean recovery at 25–250 labels (100 or fewer on three of five targets). On HotpotQA, 100 labels take the cascade from a utility of −0.009 (worse than doing nothing) to 0.081, within 0.004 of the best threshold. The result is stable across mixture seeds: at 100 labels the per-seed recovery lies between 0.80 and 0.99.
2. **At moderate shift, small label budgets are unreliable on their own.** At $\alpha = 0.5$ the transport loss is only 0.012–0.025, and adaptation-only re-tuning with 10–25 labels often makes things worse (mean $\rho$ down to −1.05 on NQ-Open with 10 labels). Pooling the labels with the source calibration split (R3 pooled) is the better choice there, recovering 40–65% at $k = 25$ on the PopQA bands.
3. **Pooling helps at moderate shift but caps recovery at full shift.** At $\alpha = 1$, pooled re-tuning plateaus at roughly 40–90% recovery however many labels are added.
4. **R4 coincides with pooled R3.** The isotonic benefit map, thresholded at $\lambda$, gives the same recovery as pooled threshold re-tuning to within 0.01 at every budget.
5. **Label-free arms do not solve the problem.** Quantile preservation (R1) is no better than freezing, and usually worse, at every severity from 0.5 upwards ($\rho$ from 0.00 to −0.27). Importance weighting (R2) recovers 14–55% on the domain targets at moderate severities ($\alpha = 0.2$–0.6) and 12–14% at full shift, but little or nothing on the popularity bands, where it turns harmful at the highest severities (down to −0.60 on T3 at $\alpha = 0.9$).
6. **Refitting the probe pays off only at moderate shift with many labels.** At full shift R5 recovers 37–90% with 100–1,000 labels, below adaptation-only threshold re-tuning at every budget of 100 labels or more (at 100 labels 0.37–0.82 against 0.84–0.98). At $\alpha = 0.6$ the picture changes: with 500 labels R5 recovers 0.86–1.07 and is the best arm on every target, exceeding full recovery on NQ-Open because refitting can also improve the probe's ordering, which threshold arms cannot.
7. **Recalibration widens the safe region.** With 100 target labels, the re-tuned threshold's mean margin over both trivial policies stays positive up to $\alpha = 0.6$–0.8 on every confirmatory target, against a safe region of 0.2–0.7 for the frozen threshold (A.6). At full shift even the re-tuned cascade only matches the trivial policy, because escalation is then rarely worth its price.

**Conformal risk control (R6).** R6 gives the recalibrated threshold a finite-sample guarantee instead of maximising utility. Its loss is the *missed fix*, a query the large model would have fixed but that the threshold keeps on the small model, which can only grow as the threshold rises. From the $k$ labelled queries, R6 picks the highest threshold whose conformally adjusted missed-fix rate, $(k\hat R_k(t) + 1)/(k + 1)$, stays at or below the source threshold's own missed-fix rate on the calibration split ($\varepsilon = 0.013$ in Family A, $0.064$ in Family B). It uses the same label draws as the other arms.

| | $k = 25$ | $k = 100$ | $k = 250$ | $k = 500$ |
|---|---:|---:|---:|---:|
| Mean recovery at $\alpha = 1$, domain targets | −0.37 | −0.18 | −0.14 | −0.14 |
| Mean recovery at $\alpha = 1$, popularity bands | −0.86 | 0.63 | 0.89 | 1.00 |
| Achieved missed-fix rate minus $\varepsilon$, all targets ($\alpha = 1$) | −0.030 | −0.015 | −0.011 | −0.010 |

The guarantee holds: averaged over label draws, the achieved missed-fix rate is at or below its target in every setting but three, which exceed it by at most 0.004. Individual draws exceed it 10–15% of the time, as expected for a guarantee on the expected rate rather than on every draw. Utility depends on the shift. With few labels the bound cannot be met (it needs about $1/\varepsilon$ labels, about 75 in Family A and 15 in Family B), so R6 escalates everything. On domain shift, the source threshold escalated about 90% of traffic and missed almost no fixes, so preserving that missed-fix rate keeps escalation near 90% even after escalation stopped paying: R6 never recovers the loss. On popularity shift, fixable errors become rare (T1–T3 $p_{01}$ = 0.04–0.06), so the same guarantee allows the threshold to rise, and with 250–500 labels R6 recovers 89–100% of the loss, as much as threshold re-tuning. A risk guarantee on the large model's *recall* is therefore not a utility guarantee. It coincides with good utility only when the shift reduces the number of errors escalation could fix.

*Why re-tuning needs so few labels at full shift.* After full shift, escalation is rarely worth its price, so the best threshold lies near "escalate only the few queries with the highest benefit score". Locating that point is a one-dimensional search over a monotone ordering that the probe still gets roughly right (NRQ > 0, A.4), and a handful of labels shows that most escalations no longer pay. At moderate shift the loss is small and the best threshold depends on a fine balance between source and target queries, so the noise in 10–25 labels exceeds the signal; the source calibration data then acts as a stabilising prior.

*Why pooling caps recovery at full shift.* Pooled re-tuning gives the labelled target queries the same total weight as the source calibration split. It therefore optimises the threshold for a half-shifted distribution, which is right at $\alpha = 0.5$ and wrong at $\alpha = 1$. The weighting, not the number of labels, limits it.

*Why R4 equals pooled R3.* For a fixed score ordering and a linear utility, thresholding the isotonic regression of $l - s$ on $v$ at $\lambda$ picks the cut that maximises the pooled utility. The two rules differ only through tied scores and through how scores outside the fitted range are clipped, so R4 repairs what threshold re-tuning repairs and no more.

*Why the label-free arms fail.* R1 keeps the source escalation rate, about 90% in Family A and 35% in Family B. Under shift the right rate *falls*, so holding it fixed adds unnecessary escalations. R2 can only re-weight source calibration queries, whose outcomes come from the source distribution. It helps on the domain targets, where the domain classifier separates the distributions well (severity 0.91–0.98) and the re-weighted source queries resemble the target, but popularity bands are only moderately separable (0.66–0.83), so the weights are noisy and the threshold moves in the wrong direction as often as the right one. Neither arm can know that the large model's advantage has collapsed, because that information is only in labels.

*Why refitting the probe helps only sometimes.* R5 adds at most 500 target queries (half of the budget) to 16,000 source training queries (2,200 in Family B), so the refitted probe's ordering changes only a little, and its threshold is tuned on pooled data with the same half-shifted weighting as R3 pooled. At full shift that weighting is wrong and the small ordering gain cannot make up for it. At moderate shift the weighting is about right, so the ordering gain shows: on NQ-Open, the target whose questions differ most from the source, 500 labels give the refitted probe enough target examples to rank them better than the source probe did.

### A.9 RQ3 in deployment: scheduled versus drift-triggered recalibration

The static arms above assume that someone knows when the shift happened. In deployment, traffic arrives one query at a time and a policy must decide when to pay for labels. Streams were therefore built from the test pools: in Family A, 7,000 queries with an abrupt change at step 3,000 (to $\alpha = 0.5$ or $\alpha = 1$), a gradual ramp from step 2,000 to 6,000, or a recurring pattern that switches between source and target every 1,000 queries; in Family B, 3,000 queries with the change at step 1,000 (abrupt), a ramp from 400 to 1,800 (gradual) or a switch every 500 (recurring). Each stream was run in 20 random orders and evaluated prequentially: every query is answered under the threshold in force when it arrives, and its label can only be used afterwards. Three policies were compared, all using the benefit probe at $\lambda = 0.2$:

- **Frozen:** keep $t_S$.
- **Scheduled:** after every $M \in \{500, 1000\}$ queries, request labels for the next $k \in \{25, 100\}$ queries and re-tune the threshold on them (R3), or recalibrate with the isotonic map pooled with the calibration split (R4).
- **Drift-triggered:** a two-sample KS test (every 50 queries, window 500) and a two-sided CUSUM monitor the score stream; an alarm requests labels for the next $k$ queries, after which the threshold is recalibrated as above and the detectors restart from a new reference window.

**Detector calibration.** The KS level and the CUSUM threshold were set on source-only streams resampled from the calibration split (one million queries per setting, no labels), each allowed half of a false-alarm budget of one alarm per 10,000 queries. The selected settings (KS level 0.02, CUSUM $h = 10$ in Family A and $h = 12$ in Family B, allowance $\kappa = 0.5$) produced 0.79 and 0.69 alarms per 10,000 queries on those streams. On no-drift streams built from the source *test* pool the realised rate was slightly higher, 1.2 (Family A) and 1.1 (Family B) alarms per 10,000 queries, and before the change point of the drift streams it was about 2 per 10,000. The test-split scores are not distributed exactly like the calibration-split scores, and the KS test, which compares 500 recent scores with the whole calibration split, is sensitive enough to notice.

![Cumulative regret over the stream for the frozen threshold, scheduled recalibration and drift-triggered recalibration.](figures/res_fig9_stream_regret.png)

**Table 10.** Stream results (mean over 20 orders and the confirmatory targets of each family; R3 recalibration unless stated). Regret is the cumulative utility lost against the best threshold for the current severity; labels are requested per stream.

| Family | Stream | Policy | Regret | Labels | Shift detected | Median delay |
|---|---|---|---:|---:|---:|---:|
| A | abrupt, $\alpha \to 1$ | frozen | 272.0 | 0 | — | — |
| | | scheduled ($M = 1000$, $k = 100$) | 45.1 | 600 | — | — |
| | | drift-triggered ($k = 100$) | **41.2** | **190** | 100% | 123 |
| | | drift-triggered ($k = 25$) | 60.3 | 46 | 100% | 117 |
| | abrupt, $\alpha \to 0.5$ | frozen | 75.4 | 0 | — | — |
| | | scheduled ($M = 1000$, $k = 100$, R4) | 31.8 | 600 | — | — |
| | | drift-triggered ($k = 100$, R4) | **31.4** | **185** | 98% | 299 |
| | gradual | frozen | 159.5 | 0 | — | — |
| | | scheduled ($M = 1000$, $k = 100$) | **40.3** | 600 | — | — |
| | | drift-triggered ($k = 100$) | 51.3 | **285** | 100% | 1,024 |
| | recurring | frozen | 208.7 | 0 | — | — |
| | | scheduled ($M = 1000$, $k = 100$) | **86.5** | 600 | — | — |
| | | drift-triggered ($k = 100$) | 139.4 | 600 | 100% | 113 |
| B | abrupt, $\alpha \to 1$ | frozen | 81.6 | 0 | — | — |
| | | scheduled ($M = 1000$, $k = 100$) | **10.0** | 200 | — | — |
| | | scheduled ($M = 1000$, $k = 25$) | 14.2 | 50 | — | — |
| | | drift-triggered ($k = 100$) | 53.9 | 73 | 65% | 749 |
| | gradual | frozen | 69.3 | 0 | — | — |
| | | scheduled ($M = 1000$, $k = 100$) | **16.5** | 200 | — | — |
| | | drift-triggered ($k = 100$) | 56.7 | 55 | 55% | 1,899 |
| | recurring | frozen | 62.9 | 0 | — | — |
| | | scheduled ($M = 500$, $k = 100$) | **24.7** | 500 | — | — |
| | | drift-triggered ($k = 100$) | 60.4 | 43 | 40% | 1,449 |

![Regret against the number of labels requested, for every policy and stream type.](figures/res_fig10_stream_pareto.png)

**Trends.**

1. **Recalibrating with 100 labels per update always beats freezing.** Every such policy cuts the frozen threshold's regret on every abrupt and gradual stream, by up to 85% (Family A, abrupt shift to the target: 272 → 41). With only 25 labels, re-tuning on the labels alone after a half change is *worse* than freezing (regret 103–111 vs 75), the same small-budget instability seen in the static analysis (A.8).
2. **On domain shift, drift-triggered recalibration matches the scheduled policy with about a third of the labels.** After an abrupt change it reaches the same or lower regret (41.2 vs 45.1; 31.4 vs 31.8) with 185–190 labels instead of 600, because it pays for labels only when the score distribution moves. Both detectors fire within about 120 queries of a full change and within about 300 of a half change.
3. **On gradual shift the trigger is late but still cheap.** The detectors fire about 1,000 queries into the ramp, when about a quarter of the traffic is target queries. Regret is somewhat higher than scheduled recalibration (51 vs 40) with half the labels.
4. **On recurring shift the trigger chases the switches.** Every switch causes an alarm, a label request and an update tuned to the regime that is about to end. Regret (139) is higher than scheduled recalibration (87) for the same labels.
5. **On popularity shift the detectors are largely blind.** Only 40–65% of the shifts are detected, with median delays of 750–1,900 queries, so drift-triggered regret (54–60) stays close to frozen (63–82), while a schedule that labels 50–500 queries per stream recovers most of the loss (regret 10–28).
6. **The recalibration rule matters as in the static analysis.** Re-tuning on the new labels alone (R3) is best after a full change; pooling them with the calibration split (R4) is best after a half change, where the target is only half of the traffic.

*Why the detectors work on domain shift and fail on popularity shift.* Score monitoring can only detect a change in the scores. On the domain targets the benefit probe's score distribution moves clearly (KS statistic 0.21 between source and target scores, A.5). On the popularity bands it hardly moves (KS 0.06–0.07): the probe gives obscure-entity questions much the same scores, but the large model's chance of answering them collapses. That change lives in the outcomes, which a label-free detector cannot see. This is the blind spot of score monitoring, and the streams measure how often it occurs: here, on every popularity stream.

*Why scheduled labels are cheap insurance.* A schedule that labels 25–100 queries every 500–1,000 queries spends 2.5–20% of traffic on labels, independent of whether anything changed. When nothing changes this is waste; when the shift is invisible to the scores it is the only thing that recovers the loss. The aliasing visible in Family B's recurring stream (with $M = 1000$ and switches every 500, the labelled windows always fall in source blocks, so the policy never sees the target and regret stays at 59–67) shows that a schedule must not be in phase with the traffic pattern.


**Outcome-aware monitoring.** To close the blind spot, a second detector watches outcomes instead of scores. One query in every 20 (or 50) is labelled, and two one-sided CUSUM statistics track the net gain of escalation, $g = l - s - \lambda$: one accumulates escalated queries that do not pay ($g < 0$), the other non-escalated queries that would have paid ($g > 0$). No reference distribution is needed, because the break-even point of escalation is $\lambda$ itself. The CUSUM threshold was calibrated, as before, to at most one false alarm per 10,000 queries on source-only streams resampled from the labelled calibration split ($h = 2$–2.5 with allowance 0.05). The monitor was run alone and together with the score detectors (*hybrid*: an alarm from either triggers recalibration).

**Table 10b.** Outcome-aware policies (R3 recalibration with $k = 100$ labels per update; regret and labels per stream, mean over 20 orders and the confirmatory targets).

| Family | Stream | Score-triggered | Outcome monitor, 1 in 20 | Hybrid, 1 in 50 | Hybrid, 1 in 20 | Scheduled ($M = 1000$) |
|---|---|---:|---:|---:|---:|---:|
| A | abrupt, $\alpha \to 1$ | 41 (190) | 73 (495) | **38** (361) | 40 (578) | 45 (600) |
| | abrupt, $\alpha \to 0.5$ | 54 (185) | 60 (445) | 48 (373) | 49 (628) | **41** (600) |
| | gradual | 51 (285) | 84 (471) | 49 (446) | **38** (668) | 40 (600) |
| | recurring | 139 (600) | 247 (675) | 146 (743) | 148 (963) | **86** (600) |
| B | abrupt, $\alpha \to 1$ | 54 (73) | 58 (224) | 50 (145) | 43 (251) | **10** (200) |
| | gradual | 57 (55) | 53 (212) | 53 (127) | 44 (237) | **17** (200) |
| | recurring | 60 (43) | 56 (199) | 59 (117) | 56 (220) | 59 (200) |

Shift detection rates on popularity shift rise from 65% (scores only) to 77% (outcome monitor) and 95% (hybrid, 1 in 20) for abrupt changes, and from 55% to 70% and 92% for gradual ones, but the outcome monitor alone needs a median of 700–3,200 queries to fire.

- **The outcome monitor sees what score monitoring cannot, but slowly.** A labelled query carries one of three gains ($-1.2$, $-0.2$ or $+0.8$ at $\lambda = 0.2$), so a shift of a few hundredths in the mean gain needs dozens of labelled queries to stand out from the noise. With one label in 20 queries that means many hundreds of queries, by which time a schedule has already re-tuned.
- **Combining the two signals gives the best label-free trigger.** The hybrid policy detects 92–100% of all abrupt and gradual shifts and reaches the lowest regret of any triggered policy on all five abrupt and gradual streams, but it pays for its monitoring sample in labels.
- **A plain schedule remains the safest choice on popularity shift.** Re-tuning on 100 consecutive labels every 1,000 queries keeps regret at 10–17, because the bottleneck is detecting the shift quickly, and a schedule does not need to detect it at all.

### A.10 Replication on a second model pair: Llama-3.2-1B → Llama-3.1-8B

The whole pipeline was repeated, unchanged, with Llama-3.2-1B-Instruct as the small model and Llama-3.1-8B-Instruct as the large one: the same questions, prompt, decoding, grader, splits, selection rules, mixtures and metrics. Hidden states were stored at 8 of the small model's 16 layers ($\{2, 4, \dots, 16\}$, width 2,048), and probes were selected by the same probe-validation rule. The pair is stronger than the Qwen pair (TriviaQA accuracy 0.367 and 0.699, against 0.153 and 0.541), and fewer questions are failed by both models (28% of TriviaQA, against 44%).

**Table 11.** Llama pair: selected probes, routing at the source, and the loss at full shift ($\alpha = 1$; seed 0 with 95% bootstrap intervals from 200 resamples; $\lambda = 0.2$).

| | TriviaQA → NQ-Open | TriviaQA → HotpotQA | PopQA → T1 | PopQA → T2 | PopQA → T3 |
|---|---:|---:|---:|---:|---:|
| Benefit probe (selected) | layer 8, answer mean | | layer 14, prompt state | | |
| NRQ at the source: benefit / correctness / mean log-prob | 0.366 / 0.296 / 0.283 | | 0.331 / 0.089 / 0.107 | | |
| NRQ at $\alpha = 1$, benefit | 0.085 [0.026, 0.133] | 0.070 [0.001, 0.142] | 0.296 [0.203, 0.385] | 0.223 [0.112, 0.316] | 0.109 [0.005, 0.229] |
| Deployed loss $L$, benefit | 0.437 | 0.498 | 0.180 | 0.205 | 0.170 |
| Capability term | 0.381 | 0.396 | 0.129 | 0.119 | 0.059 |
| Transport term, benefit | 0.041 [0.026, 0.053] | 0.084 [0.071, 0.095] | 0.012 [0.002, 0.024] | 0.038 [0.024, 0.048] | 0.062 [0.044, 0.071] |
| TTR, benefit | **0.046** | **0.090** | **0.015** | **0.041** | **0.065** |
| TTR, correctness probe | 0.056 | 0.103 | 0.069 | 0.116 | 0.124 |
| TTR, mean log-prob | 0.051 | 0.094 | 0.057 | 0.101 | 0.129 |
| Safe up to $\alpha$ (benefit / correctness / log-prob) | 0.6 / 0.6 / 0.6 | 0.5 / 0.5 / 0.5 | 0.4 / 0.0 / none | 0.2 / 0.0 / 0.0 | 0.2 / 0.0 / none |
| $k_{90}$ of adaptation-only re-tuning | > 1,000 (0.86) | 100 | > 500 (0.84) | 250 | 25 |

**What replicates.**

1. **The benefit probe is the best router, before and after shift.** It has the highest source NRQ in both families and the lowest TTR on every confirmatory target. The selection rule again picks a middle layer, and again the pre-generation prompt state for the popularity family.
2. **The loss accounting has the same shape.** On domain shift, capability is 80–87% of the loss and transport is the largest term a router can recover (0.041 and 0.084, against 0.036 and 0.088 for Qwen).
3. **Threshold re-tuning on a few target labels is again the efficient repair.** It reaches 90% recovery at 25–250 labels on three of five targets. Pooled re-tuning again plateaus well below full recovery, and the label-free arms are again unreliable (from −2.2 to +0.9 recovery).
4. **Measured severity behaves the same way.** Domain targets are almost perfectly separable at $\alpha = 1$ (0.91–0.97); popularity bands only moderately (0.75–0.88).

**What differs, and why.**

1. **Llama's correctness probe routes reasonably on TriviaQA.** Its source NRQ is 0.296, against −0.024 for the Qwen correctness probe. With a stronger small model, fewer of its errors are questions both models fail (28% of TriviaQA, against 44% for Qwen), so error detection and escalation benefit are better aligned. On PopQA, where both models still fail 59–85% of questions, the Llama correctness probe routes poorly again (0.089). The gap between the two probe targets therefore grows with the share of questions both models fail, as the joint-outcome explanation predicts.
2. **On popularity shift, transport now separates the routers.** Llama's correctness probe escalates part of the PopQA source traffic, unlike Qwen's, which never escalated there. It therefore has something to lose under shift, and its TTR (0.069–0.124) is two to five times the benefit probe's (0.015–0.065). The corner-policy effect that hid this in the Qwen pair (A.5) disappears.
3. **Capability dominates the popularity loss as well.** With a stronger source pair, the large model's advantage on the source is larger (0.194 against 0.145), so losing it along the popularity bands costs more, and capability becomes the largest term in both families.


### A.11 A mixed-family cascade: Qwen2.5-0.5B → Llama-3.1-8B

Because every model answered every question, a cascade across families needs no new generation: the Qwen2.5-0.5B answers and hidden states were paired with the Llama-3.1-8B answers, the benefit probe was retrained on the new joint outcome (the correctness probe is unchanged, since it only concerns the small model), and the full static analysis and the recalibration arms (seed 0) were repeated.

**Table 12.** Mixed-family pair ($\lambda = 0.2$, mean of five seeds; recovery from seed 0).

| | NQ-Open | HotpotQA | PopQA T1 | PopQA T2 | PopQA T3 |
|---|---:|---:|---:|---:|---:|
| Escalation fixes at the source, $p_{01}$ | 0.553 | 0.553 | 0.309 | 0.309 | 0.309 |
| NRQ at the source: benefit / correctness | 0.33 / 0.15 | 0.33 / 0.15 | 0.39 / −0.02 | 0.39 / −0.02 | 0.39 / −0.02 |
| NRQ at $\alpha = 1$: benefit / correctness | 0.14 / 0.03 | 0.12 / −0.02 | 0.28 / −0.13 | 0.18 / −0.13 | 0.13 / 0.25 |
| Loss $L$ / capability term (benefit) | 0.441 / 0.442 | 0.499 / 0.411 | 0.208 / 0.137 | 0.244 / 0.121 | 0.219 / 0.033 |
| Transport term: benefit / correctness | 0.015 / 0.006 | 0.087 / 0.092 | 0.055 / 0.060 | 0.093 / 0.127 | 0.156 / 0.195 |
| Recovery of R3 (adaptation only) at $k = 100$ | 0.79 | 0.93 | 0.86 | 0.94 | 0.99 |

- **The benefit probe transfers across families.** Reading Qwen's hidden states, it predicts when Llama-8B will fix Qwen's error almost as well as it predicts this for Qwen-7B (validation AUROC 0.65 and 0.69, against 0.67 and 0.73 for the same-family pair), and it is again the best router at the source on every target.
- **The loss accounting has the same shape, with more transport on popularity shift.** On domain shift the capability term is again most of the loss (82–100%). On popularity shift the source escalates 88% of traffic, because Llama-8B fixes 31% of the popular-entity questions, so the frozen threshold keeps paying for escalations when the advantage collapses on obscure entities: the transport term (0.055–0.156) is up to four times larger than for the Qwen pair.
- **The repair is the same.** Re-tuning the threshold on the target labels recovers 79–99% of the transport loss with 100 labels, and 90% at 25–250 labels on four of the five targets.

---

## B. Discussion

### B.1 Explaining the main trends

1. **A good error detector is not a good router.** This is the most consistent result of the study. Hidden-state correctness probes beat output log-probabilities at detecting the small model's mistakes (AUROC 0.85 vs 0.80; 0.93 vs 0.90), yet route no better than random. The reason is the joint outcome. In both families most small-model errors are questions the large model also fails, so an error detector concentrates escalations where they are wasted. The benefit probe, which learns the joint outcome directly, is the only router with positive routing quality on every confirmatory target and the only one with a safe region on every confirmatory target. For cascades the training target matters more than the representation.
2. **Under shift, the deployed loss is mostly a loss of model value, and the recoverable part is mostly transport.** On domain shift, the capability term dominates because the large model's advantage collapses on harder question types. No routing change can recover it; it determines whether a cascade is worth running at all. Of the part a router could influence, threshold transport is the largest (0.036–0.088) and routing efficiency a distant second (0.011). The probe still orders queries better than random after shift. Its threshold, however, is tied to the source's economics, where escalating almost everything was right.
3. **Popularity shift is subtler but no less harmful to the router.** The losses are smaller in absolute terms because the source itself is harder, but they are spread over all four terms rather than concentrated in capability. As entities become less popular, both models fail together more often ($p_{00}$ rises from 0.75 to 0.79–0.89), which removes headroom. The probe's sense of what the large model knows, learned on popular entities, degrades, which lowers routing efficiency. And the threshold, set where escalating 35% of popular-entity questions paid off, overspends on obscure ones.
4. **Ranking metrics hide the threshold problem.** Up to $\alpha = 0.4$ the benefit probe's "helps" AUROC changes by at most 0.025 (on Family A it even rises slightly), while its TTR already rises from 0.004 to 0.011–0.016. An evaluation that tracked AUROC alone would declare the probe robust in exactly the range where the deployed threshold starts to lose utility.
5. **Label-free monitoring sees only what moves the scores.** The KS and CUSUM detectors catch every domain shift within about 120 queries, so drift-triggered recalibration can match a fixed schedule with a third of the labels. They miss 35–60% of popularity shifts, which change the large model's success rate on the escalated queries without moving the probe's scores. Monitoring the score stream is therefore a cheap first line of defence, not a complete one. Adding a sparse sample of labelled outcomes closes most of the detection gap (92–100% of shifts detected), but the outcome signal is noisy and slow, so on popularity shift a fixed label schedule still recovers more.
6. **Corner policies look robust but are not useful.** Routers whose tuned threshold sits at "escalate almost everything" or "escalate nothing" show zero TTR until the trivial policy itself flips, then a step. They are never significantly better than trivial, so their apparent stability is the stability of not routing.

### B.2 Why the benefit probe performed better

- **It optimises the quantity that utility depends on.** Escalation changes utility by $l - s - \lambda$, and the benefit score estimates $\mathbb{E}[l - s \mid \mathbf{z}]$ directly. The correctness probe estimates $1 - \mathbb{E}[s \mid \mathbf{z}]$, which ignores $l$ entirely.
- **Its decision rule has an interpretable fixed point.** "Escalate if expected benefit exceeds $\lambda$" needs no tuning when the probe is calibrated. Its calibration error is the best single predictor of its transport loss, so its failure mode is diagnosable.
- **It uses the pre-generation state where that state is informative.** On PopQA the selected benefit probe reads the prompt state, which encodes entity familiarity before any answer is generated. This also means the routing decision could in principle be made before the small model answers.

### B.3 Strengths of the study

- **Controlled severity.** Mixtures turn two benchmarks into a dose–response curve with exactly known severity, and nested mixtures share queries across severities, so trends are smooth (narrow seed bands in the TTR and NRQ figures).
- **An exact accounting of the loss.** The four terms sum to the deployed loss by construction, so "where did the utility go" has a quantitative answer rather than a qualitative one.
- **Strict separation of tuning and evaluation.** Every probe, layer, pooling, L2 strength and threshold was chosen on source probe-validation or calibration data by rules fixed in advance. No test or target outcome informed any choice.
- **Robustness checks.** The headline results hold under exact-match-only grading, across five mixture seeds, and under the relation-stratified control. The held-out adaptation gain confirms that TTR is real.
- **Replication across model families.** The main findings (the benefit probe routes best, capability dominates, transport is the main recoverable term, a few target labels repair the threshold) hold for Llama-3.2-1B → Llama-3.1-8B and for the mixed-family cascade Qwen2.5-0.5B → Llama-3.1-8B, and where the pairs differ the difference follows from the joint-outcome mechanism (A.10, A.11).
- **Deployment realism.** Besides static mixtures, recalibration was evaluated on prequential streams with abrupt, gradual and recurring shifts, with detectors calibrated to a false-alarm budget before any target stream was generated.
- **Low cost and full reproducibility.** One generation pass (3.1 GPU-hours) supports every analysis offline; all choices are seeded. The question table rebuilds from the public datasets with the same 57,794 questions and splits, the graded outcomes reproduce Table 1 exactly from the committed answers, and every table and figure regenerates from `results/`.

### B.4 Weaknesses and limitations

- **Small-model capacity.** The 0.5B model is weak (accuracy 0.05–0.25), so at the headline price the source threshold escalates 90% of TriviaQA queries and most of the deployed loss comes from the large model's advantage collapsing rather than from the router. The price sweep (Table 5b) shows the router-controlled share rising to about a third once escalation is selective; a larger small model would shift the balance further.
- **Grader under-crediting.** The audit shows the grader misses some correct paraphrases (false-negative rate 5.4% overall, higher for the large model and for SciQ). This understates both models' accuracy and the gap between them, by amounts that differ across datasets. An LLM judge errs the other way, crediting coarser answers, and the audit labels lie between the two graders. The qualitative conclusions hold under both, but the size of the domain-shift transport loss does not: it is 0.037–0.089 under the rule grader and 0.009–0.042 under the judge (A.7).
- **Accounting, not causation.** The decomposition attributes the loss to terms but does not prove what caused each one. In particular, routing efficiency depends on the mix of joint outcomes as well as on the probe's ordering.
- **Three model pairs, one task.** The results come from two same-family pairs (Qwen2.5, Llama-3) and one mixed-family pair, all on closed-book short-answer QA; other tasks or long-form answers may behave differently.
- **Detector false alarms above budget.** The detectors were calibrated to one false alarm per 10,000 queries on calibration-split resamples, but on test-split traffic they raised 1.1–2 per 10,000, because the two splits' score distributions differ slightly.
- **Limited tuning of the extra probes.** The MLP probe used one architecture and a four-value penalty grid, and semantic entropy used five samples with a lexical equivalence rule rather than an entailment model; stronger versions might narrow their gap to the linear probes.
- **Benchmark exposure.** Public benchmarks may overlap the models' pre-training data, which can affect absolute accuracies and the size of shifts between datasets.

---

## C. Inference

### C.1 Conclusions for each research question

- **RQ1 (frontier stability).** The routing curve of a hidden-state cascade deforms substantially under both kinds of shift: about 0.25 accuracy averaged over all escalation rates for domain shift and 0.11–0.13 for popularity shift (T1, T2). Most of the deformation is a downward shift of the whole curve caused by the two models' lower accuracy. The rest is a flattening of the probe's ordering (NRQ halves). Single-point metrics and AUROC both understate this. The Llama pair shows the same collapse on domain shift (NRQ 0.37 → 0.07–0.09); on popularity shift its routing quality falls less (0.33 → 0.11–0.30).
- **RQ2 (failure attribution).** Capability is the largest term under domain shift (70–85% of the loss at $\lambda = 0.2$ in seed 0, 72–87% over five seeds; 52–65% at $\lambda = 0.3$–0.5, where transport takes 23–37%). Threshold transport is the largest term a router can recover (0.036–0.088 under the rule grader, 0.009–0.042 under an LLM judge that credits coarser answers) and grows steadily with severity. Under popularity shift, once the relation mix is controlled, the loss splits across all four terms, with capability and transport the largest. Score miscalibration of the benefit probe predicts transport closely (ρ = 0.88). The correctness probe's calibration does not, because it measures the wrong quantity. With the stronger Llama pair, capability dominates both families and transport remains the largest recoverable term.
- **RQ3 (recovery efficiency).** The transport loss is cheap to recover once labels are available. Re-tuning the threshold on target labels alone recovers about 70–90% of it with 10–25 labels and 90% with 25–250 at full shift. At moderate shift, pooling a few target labels with the source calibration data is more reliable. Label-free recalibration does not substitute for labels: keeping the escalation rate fixed makes things worse, and importance weighting recovers at most about a seventh at full shift. Refitting the probe recovers less than moving the threshold at full shift and pays off only at moderate shift with several hundred labels. Conformal risk control certifies the source's missed-fix rate on the target but recovers utility only where the shift makes fixable errors rare. In a live stream, drift-triggered recalibration matches a fixed schedule with about a third of the labels when the shift moves the probe's scores (domain shift), but misses most popularity shifts, which leave the scores almost unchanged; monitoring a sparse sample of outcomes as well catches nearly all of them, though too slowly to beat a fixed schedule there.

### C.2 Status of the hypotheses

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1: popularity shift → capability and headroom; domain shift → routing efficiency and transport | **Not supported** (reversed in part) | Domain shift is dominated by capability; for Qwen, popularity shift spreads the loss over all four terms, with capability and transport the largest (A.5); for Llama, capability dominates both (A.10) |
| H2: AUROC under-predicts loss; TTR grows where the AUROC change is not significant | **Supported** | "Helps" AUROC changes ≤ 0.025 up to $\alpha = 0.4$ while TTR rises from 0.004 to 0.011–0.016 (B.1) |
| H3: middle-layer, answer-mean probes lose less; post-generation states transport better than the prompt state | **Partly supported** | Middle layers best before and after shift; the prompt state transports *best* on domain shift and worst on popularity shift (A.7) |
| H4: at comparable AUROC the benefit probe has lower TTR than the correctness probe | **Supported** | Qwen: TTR 0.043 vs 0.061 (NQ-Open), 0.095 vs 0.116 (HotpotQA); on PopQA the Qwen correctness probe has zero TTR only because it never escalates (A.5). Llama: lower TTR on every confirmatory target, 0.015–0.065 vs 0.069–0.124 on PopQA (A.10) |
| H5: label-free arms recover much of TTR; threshold re-tuning reaches 90% recovery at $k \le 100$; probe refitting needs far more labels | **Partly supported** | Label-free arms recover little (R1 negative, R2 at most 14% at full shift). Adaptation-only re-tuning reaches 90% at $k \le 100$ on three of five targets (25–250 overall). Probe refitting never reaches 90% at full shift within 1,000 labels, but matches or beats re-tuning at moderate shift with 500 labels (A.8) |
| H6: drift-triggered recalibration matches the regret of scheduled recalibration with fewer labels | **Supported on domain shift, not on popularity shift** | Abrupt domain shift: regret 41 vs 45 with 190 vs 600 labels. Popularity shift: score detectors find only 40–65% of shifts (regret 54–60 vs 10–25 for a schedule); adding outcome monitoring raises detection to 92–95% but regret only to 43–44 (A.9) |

### C.3 Link back to the research gap

The gap this project addresses is that uncertainty signals, including hidden-state probes, are usually judged by their own ranking and calibration under shift. Cascades and routers are judged by cost–quality curves on fixed benchmarks, and no study measured how a hidden-state cascade's accuracy–cost behaviour changes along a controlled shift, attributed the deployed loss to its sources, and compared what recalibration costs. The results show why this joint view is necessary:

1. **Probe-level evaluation gives the wrong answer for deployment.** The best probe by AUROC (the correctness probe) is the worst router, and over moderate shifts the router's AUROC barely moves while its deployed utility already declines towards, and on popularity shift below, the trivial policies. A study that evaluated the probe alone would have chosen the wrong probe and declared it robust.
2. **Benchmark-level evaluation cannot separate the causes.** A single source-to-target comparison shows a loss of about 0.33 utility on NQ-Open, but only the controlled severity sweep and the accounting identity show that about 0.29 of it is beyond any router's reach while about 0.04 is a misplaced threshold. The recalibration comparison then shows that this recoverable part is cheap: 25–250 target labels suffice to recover 90% of it at full shift, provided that the labels move the threshold rather than retrain the probe.
3. **Static evaluation cannot say when to recalibrate.** The streams show that the label-free signal a deployment would rely on, the score distribution, reveals domain shift quickly but misses most popularity shift. Only an evaluation that runs the cascade over time exposes this blind spot.
4. **The practical consequence** is a deployment rule: train the cascade's probe on the joint outcome of both models, treat the threshold, not the probe, as the component that needs maintaining under shift, monitor the score stream, together with a small sample of labelled outcomes, to trigger recalibration cheaply, and keep a small scheduled label budget as insurance against shifts that do not move the scores.

### C.4 Future work

1. **Tighter grading.** The rule grader and the LLM judge bracket the audit labels from below and above; a larger audit, or a judge instructed to reject answers coarser than the reference, would narrow the range of the domain-shift transport loss and could return SciQ to the confirmatory set.
2. **Other tasks and answer formats.** Long-form answers, reasoning tasks and retrieval-augmented settings, where correctness is graded differently and escalation costs differ more between queries.
3. **Faster outcome monitoring.** Sequential tests that use the probe's predicted benefit as a control variate, which could detect outcome-only shifts with far fewer labels than the plain CUSUM used here.
4. **Larger small models.** Small models of 1.5–3B parameters, where the router-controlled terms should make up a larger part of the loss.
