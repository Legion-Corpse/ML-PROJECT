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
2. **Grading.** Answers were graded offline against the gold aliases with a rule-based grader (exact match, whole-word containment with guards against negations and lists). A stratified audit of 896 non-test answers gave 96.1% agreement with reference labels assigned without seeing the grader's verdict (Wilson 95% interval 92.6–98.0%). SciQ alone reached only 82.8% (75.6–88.2%), below the 90% line fixed in advance, so SciQ is reported as an **exploratory** target and is excluded from the confirmatory conclusions. Every headline result was re-computed with exact-match-only grading (A.7).
3. **Probes.** For each family, a correctness probe (binary, $v = 1 - \hat P(s{=}1)$) and a benefit probe (four joint outcomes, $v = \hat p_{01} - \hat p_{10}$) were trained for all 21 layer × pooling configurations on the source probe-train split. The L2 strength was chosen by probe-validation log-loss, and the reported (headline) configuration is the one with the highest probe-validation AUROC for its own positive class. No calibration, test or target row was used for any choice.
4. **Shift.** Family A (domain shift): source TriviaQA, targets NQ-Open, HotpotQA and SciQ (exploratory), mixtures of 3,000 queries. Family B (popularity shift): source = the most popular 40% of PopQA, targets = three less popular bands T1 > T2 > T3, mixtures of 1,200 queries, each run as drawn and in a relation-stratified variant that matches the source mix of question types. Severities $\alpha \in \{0, 0.1, \dots, 1\}$, five mixture seeds.
5. **Thresholds and baselines.** Every router's threshold $t_S$ was tuned on the source calibration split only. The baselines are the mean and the minimum token log-probability of the small model's answer, random routing at equal cost, the two trivial policies (never or always escalate) and the oracle router.
6. **Uncertainty.** Tables give the seed-0 estimate with a 95% percentile interval from 1,000 stratified bootstrap resamples; figures show the mean over five seeds with the seed range as a band. Each severity is resampled independently, so intervals on differences between severities are conservative.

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

1. **Domain shift (Family A): capability dominates, transport is second.** On NQ-Open and HotpotQA, 70–85% of the loss is capability: the better of the two trivial policies is worth 0.25–0.28 less on the target. Threshold transport is the second term (0.036 and 0.088) and routing efficiency the third (0.011). Headroom barely changes.
2. **Popularity shift (Family B): the loss is spread across all four terms.** Once the relation mix is held fixed, capability is 0.013–0.052, routing efficiency 0.020, headroom 0.013–0.014 and transport 0.030–0.043: the four terms are of the same order. Capability and transport are the two largest; transport is the largest single term on T3, and on T2 as drawn.
3. **TTR grows steadily with severity for the benefit probe but is a step for the other routers.** For the benefit probe TTR rises roughly linearly from 0.004 at $\alpha = 0$ to 0.04 (and 0.09 on HotpotQA). For the correctness and log-probability routers on Family A, TTR stays at about zero up to $\alpha = 0.6$ and then jumps to 0.06–0.11. On Family B, their TTR is zero at every severity.
4. **TTR is real, not small-sample optimism.** The held-out adaptation gain AG, which re-tunes the threshold on one half of the target queries and evaluates on the other, recovers almost exactly the TTR (for example 0.095 vs 0.095 on HotpotQA). The loss is therefore available to a re-tuned threshold and is not an artefact of picking the best threshold on the evaluation set.
5. **The relation mix explains the T3 anomaly.** As drawn, T3 shows a *negative* capability term (the cascade's baseline gets better), because T3 is enriched in easy relation types. Matching the source relation mix removes this: the small model's T3 accuracy falls from 0.157 to 0.083, capability becomes positive (0.013), and the total loss rises from 0.011 to 0.090. The other three terms barely move.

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
- **What predicts TTR.** Across severities and targets, the benefit probe's calibration error (ECE of $v$ against the realised $l - s$) predicts its excess TTR closely (Spearman ρ = 0.88, $n = 50$), and so does the drop in its "helps" AUROC (ρ = 0.78), while the score shift (KS) is a weaker predictor (ρ = 0.52). For the correctness probe, ECE does not predict TTR at all (ρ = 0.04): a probe can stay calibrated for small-model correctness while the value of escalation changes underneath it.
- **Budget mode.** A threshold calibrated to escalate 20% of source traffic escalates only 7–8% on NQ-Open and HotpotQA (benefit probe) and overspends by 9 points on SciQ, so fixed budgets are not kept under shift either.
- **Grader sensitivity.** With exact-match-only grading, every conclusion holds. For the benefit probe at $\alpha = 1$ (mean of five seeds), TTR changes by at most 0.003 (refined vs exact-match grading: NQ-Open 0.041 vs 0.043, HotpotQA 0.093 vs 0.091, PopQA bands 0.036–0.042 vs 0.033–0.042), and the capability-then-transport ordering of the Family A decomposition is unchanged.

### A.8 RQ3: recovering the loss of a frozen threshold

For every target and severity, an adaptation sample (1,000 queries in Family A, 500 in Family B) was drawn from the source calibration split and the target label pool in proportions $(1-\alpha, \alpha)$, disjoint from the evaluation mixture. Arms R1 and R2 use it unlabelled. For arms R3–R5, $k$ of its queries have their outcomes revealed, with 20 random label draws per budget. RQ3 uses the seed-0 evaluation mixtures and the benefit probe ($\lambda = 0.2$). The recovery fraction $\rho = (U_{\text{arm}} - U_{\text{R0}}) / (\hat U^{\max} - U_{\text{R0}})$ is 1 when an arm recovers the whole transport loss and is left undefined when that loss is below 0.005. This is why SciQ, which has no material loss, is not shown.

![Recovery of the transport loss by recalibration arm at moderate (top) and full (bottom) shift.](figures/res_fig8_recovery.png)

**Table 9.** Utility at full shift ($\alpha = 1$) by arm (mean over 20 label draws), and the label budget at which adaptation-only re-tuning first reaches 90% mean recovery ($k_{90}$). All $k$ labels at $\alpha = 1$ are newly acquired target labels.

| Arm | NQ-Open | HotpotQA | PopQA T1 | PopQA T2 | PopQA T3 |
|---|---:|---:|---:|---:|---:|
| R0 frozen threshold | 0.010 | −0.010 | 0.013 | 0.034 | 0.127 |
| R1 quantile-preserve (0 labels) | 0.001 | −0.019 | 0.009 | 0.027 | 0.117 |
| R2 importance weights (0 labels) | 0.019 | 0.012 | 0.013 | 0.034 | 0.127 |
| R3 re-tune, adaptation only, $k = 25$ | 0.042 | 0.070 | 0.045 | 0.072 | 0.161 |
| R3 re-tune, adaptation only, $k = 100$ | 0.049 | 0.083 | 0.046 | 0.073 | 0.162 |
| R3 re-tune, pooled (= R4), $k = 100$ | 0.031 | 0.041 | 0.037 | 0.063 | 0.157 |
| R5 probe refit, $k = 100$ | 0.043 | 0.043 | 0.031 | 0.063 | 0.158 |
| R5 probe refit, $k = 500$ | 0.044 | 0.048 | 0.041 | 0.064 | 0.158 |
| Best threshold on the same queries ($\hat U^{\max}$) | 0.053 | 0.085 | 0.051 | 0.073 | 0.163 |
| $k_{90}$ of adaptation-only re-tuning | 250 (0.90 at 100) | 100 | 250 | 25 | 25 |

**Trends.**

1. **At full shift, a few target labels are enough.** Re-tuning the threshold on the labelled target queries alone recovers 68–88% of the transport loss with 10 labels and 75–98% with 25, reaching 90% mean recovery at 25–250 labels (100 or fewer on three of five targets). On HotpotQA, 100 labels take the cascade from a utility of −0.010 (worse than doing nothing) to 0.083, within 0.002 of the best threshold.
2. **At moderate shift, small label budgets are unreliable on their own.** At $\alpha = 0.5$ the transport loss is only 0.012–0.025, and adaptation-only re-tuning with 10–25 labels often makes things worse (mean $\rho$ down to −0.52 on NQ-Open). Pooling the labels with the source calibration split (R3 pooled) is the better choice there, recovering 47–76% at $k = 25$ on the PopQA bands.
3. **Pooling helps at moderate shift but caps recovery at full shift.** At $\alpha = 1$, pooled re-tuning plateaus at roughly 40–85% recovery however many labels are added.
4. **R4 coincides with pooled R3.** The isotonic benefit map, thresholded at $\lambda$, gives the same recovery as pooled threshold re-tuning to within 0.01 at every budget.
5. **Label-free arms do not solve the problem.** Quantile preservation (R1) makes the cascade *worse* everywhere ($\rho$ from −0.01 to −0.42). Importance weighting (R2) recovers 22–23% on the domain targets at full shift and 26–60% at $\alpha = 0.5$ on NQ-Open, HotpotQA and T3, but nothing on most popularity bands.
6. **Refitting the probe is the least label-efficient arm at full shift.** R5 recovers 48–88% with 100–1,000 labels at $\alpha = 1$, never reaching 90%, and always below adaptation-only threshold re-tuning with the same budget. At $\alpha = 0.5$ on NQ-Open it is the one arm that exceeds full recovery ($\rho \approx 1.05$ at 500–1,000 labels), because refitting can also improve the probe's ordering, which threshold arms cannot.

*Why re-tuning needs so few labels at full shift.* After full shift, escalation is rarely worth its price, so the best threshold lies near "escalate only the few queries with the highest benefit score". Locating that point is a one-dimensional search over a monotone ordering that the probe still gets roughly right (NRQ > 0, A.4), and a handful of labels shows that most escalations no longer pay. At moderate shift the loss is small and the best threshold depends on a fine balance between source and target queries, so the noise in 10–25 labels exceeds the signal; the source calibration data then acts as a stabilising prior.

*Why pooling caps recovery at full shift.* Pooled re-tuning gives the labelled target queries the same total weight as the source calibration split. It therefore optimises the threshold for a half-shifted distribution, which is right at $\alpha = 0.5$ and wrong at $\alpha = 1$. The weighting, not the number of labels, limits it.

*Why R4 equals pooled R3.* For a fixed score ordering and a linear utility, thresholding the isotonic regression of $l - s$ on $v$ at $\lambda$ picks the cut that maximises the pooled utility. The two rules differ only through tied scores and through how scores outside the fitted range are clipped, so R4 repairs what threshold re-tuning repairs and no more.

*Why the label-free arms fail.* R1 keeps the source escalation rate, about 90% in Family A and 35% in Family B. Under shift the right rate *falls*, so holding it fixed adds unnecessary escalations. R2 can only re-weight source calibration queries, whose outcomes come from the source distribution. It helps on the domain targets, where the domain classifier separates the distributions well (severity 0.91–0.98) and the re-weighted source queries resemble the target, but popularity bands are only moderately separable (0.66–0.83), so the weights stay close to uniform and the threshold barely moves. Neither arm can know that the large model's advantage has collapsed, because that information is only in labels.

*Why refitting the probe is inefficient.* R5 adds at most 500 target queries (half of the budget) to 16,000 source training queries (2,200 in Family B), so the refitted probe's ordering barely changes. Its threshold is then tuned on pooled data with the same half-shifted weighting as R3 pooled. Refitting thus pays for labels twice, for the probe and for the threshold, while the component that actually needed repair was the threshold.

---

## B. Discussion

### B.1 Explaining the main trends

1. **A good error detector is not a good router.** This is the most consistent result of the study. Hidden-state correctness probes beat output log-probabilities at detecting the small model's mistakes (AUROC 0.85 vs 0.80; 0.93 vs 0.90), yet route no better than random. The reason is the joint outcome. In both families most small-model errors are questions the large model also fails, so an error detector concentrates escalations where they are wasted. The benefit probe, which learns the joint outcome directly, is the only router with positive routing quality on every confirmatory target and the only one with a safe region on every confirmatory target. For cascades the training target matters more than the representation.
2. **Under shift, the deployed loss is mostly a loss of model value, and the recoverable part is mostly transport.** On domain shift, the capability term dominates because the large model's advantage collapses on harder question types. No routing change can recover it; it determines whether a cascade is worth running at all. Of the part a router could influence, threshold transport is the largest (0.036–0.088) and routing efficiency a distant second (0.011). The probe still orders queries better than random after shift. Its threshold, however, is tied to the source's economics, where escalating almost everything was right.
3. **Popularity shift is subtler but no less harmful to the router.** The losses are smaller in absolute terms because the source itself is harder, but they are spread over all four terms rather than concentrated in capability. As entities become less popular, both models fail together more often ($p_{00}$ rises from 0.75 to 0.79–0.89), which removes headroom. The probe's sense of what the large model knows, learned on popular entities, degrades, which lowers routing efficiency. And the threshold, set where escalating 35% of popular-entity questions paid off, overspends on obscure ones.
4. **Ranking metrics hide the threshold problem.** Up to $\alpha = 0.4$ the benefit probe's "helps" AUROC changes by at most 0.025 (on Family A it even rises slightly), while its TTR already rises from 0.004 to 0.011–0.016. An evaluation that tracked AUROC alone would declare the probe robust in exactly the range where the deployed threshold starts to lose utility.
5. **Corner policies look robust but are not useful.** Routers whose tuned threshold sits at "escalate almost everything" or "escalate nothing" show zero TTR until the trivial policy itself flips, then a step. They are never significantly better than trivial, so their apparent stability is the stability of not routing.

### B.2 Why the benefit probe performed better

- **It optimises the quantity that utility depends on.** Escalation changes utility by $l - s - \lambda$, and the benefit score estimates $\mathbb{E}[l - s \mid \mathbf{z}]$ directly. The correctness probe estimates $1 - \mathbb{E}[s \mid \mathbf{z}]$, which ignores $l$ entirely.
- **Its decision rule has an interpretable fixed point.** "Escalate if expected benefit exceeds $\lambda$" needs no tuning when the probe is calibrated. Its calibration error is the best single predictor of its transport loss, so its failure mode is diagnosable.
- **It uses the pre-generation state where that state is informative.** On PopQA the selected benefit probe reads the prompt state, which encodes entity familiarity before any answer is generated. This also means the routing decision could in principle be made before the small model answers.

### B.3 Strengths of the study

- **Controlled severity.** Mixtures turn two benchmarks into a dose–response curve with exactly known severity, and nested mixtures share queries across severities, so trends are smooth (narrow seed bands in the TTR and NRQ figures).
- **An exact accounting of the loss.** The four terms sum to the deployed loss by construction, so "where did the utility go" has a quantitative answer rather than a qualitative one.
- **Strict separation of tuning and evaluation.** Every probe, layer, pooling, L2 strength and threshold was chosen on source probe-validation or calibration data by rules fixed in advance. No test or target outcome informed any choice.
- **Robustness checks.** The headline results hold under exact-match-only grading, across five mixture seeds, and under the relation-stratified control. The held-out adaptation gain confirms that TTR is real.
- **Low cost and full reproducibility.** One generation pass (3.1 GPU-hours) supports every analysis offline; all choices are seeded.

### B.4 Weaknesses and limitations

- **Small-model capacity.** The 0.5B model is weak (accuracy 0.05–0.25), so most of the deployed loss comes from the large model's advantage collapsing rather than from the router. A larger small model would shift the balance towards the router-controlled terms.
- **Grader under-crediting.** The audit shows the grader misses some correct paraphrases (false-negative rate 5.4% overall, higher for the large model and for SciQ). This understates both models' accuracy and the gap between them, by amounts that differ across datasets. Results compare the same grader across severities, and exact-match grading gives the same conclusions, but absolute accuracies should be read as lower bounds. The reference labels come from a single labelling pass without a second independent annotator, so the audit itself carries some labelling error.
- **Accounting, not causation.** The decomposition attributes the loss to terms but does not prove what caused each one. In particular, routing efficiency depends on the mix of joint outcomes as well as on the probe's ordering.
- **One model family.** All results come from one Qwen2.5 pair and closed-book short-answer QA; other pairs, tasks or answer formats may behave differently.
- **Benchmark exposure.** Public benchmarks may overlap the models' pre-training data, which can affect absolute accuracies and the size of shifts between datasets.

---

## C. Inference

### C.1 Conclusions for each research question

- **RQ1 (frontier stability).** The routing curve of a hidden-state cascade deforms substantially under both kinds of shift: about 0.25 accuracy averaged over all escalation rates for domain shift and 0.11–0.13 for popularity shift (T1, T2). Most of the deformation is a downward shift of the whole curve caused by the two models' lower accuracy. The rest is a flattening of the probe's ordering (NRQ halves). Single-point metrics and AUROC both understate this.
- **RQ2 (failure attribution).** Capability is the largest term under domain shift (70–85% of the loss). Threshold transport is the largest term a router can recover (0.036–0.088) and grows steadily with severity. Under popularity shift, once the relation mix is controlled, the loss splits across all four terms, with capability and transport the largest. Score miscalibration of the benefit probe predicts transport closely (ρ = 0.88). The correctness probe's calibration does not, because it measures the wrong quantity.
- **RQ3 (recovery efficiency).** The transport loss is cheap to recover once labels are available. Re-tuning the threshold on target labels alone recovers about 70–90% of it with 10–25 labels and 90% with 25–250 at full shift. At moderate shift, pooling a few target labels with the source calibration data is more reliable. Label-free recalibration does not substitute for labels: keeping the escalation rate fixed makes things worse, and importance weighting recovers at most about a quarter at full shift. Refitting the probe costs more labels and recovers less than moving the threshold.

### C.2 Status of the hypotheses

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1: popularity shift → capability and headroom; domain shift → routing efficiency and transport | **Not supported** (reversed in part) | Domain shift is dominated by capability; popularity shift spreads the loss over all four terms, with capability and transport the largest (A.5) |
| H2: AUROC under-predicts loss; TTR grows where the AUROC change is not significant | **Supported** | "Helps" AUROC changes ≤ 0.025 up to $\alpha = 0.4$ while TTR rises from 0.004 to 0.011–0.016 (B.1) |
| H3: middle-layer, answer-mean probes lose less; post-generation states transport better than the prompt state | **Partly supported** | Middle layers best before and after shift; the prompt state transports *best* on domain shift and worst on popularity shift (A.7) |
| H4: at comparable AUROC the benefit probe has lower TTR than the correctness probe | **Supported on domain shift** | TTR 0.043 vs 0.061 (NQ-Open), 0.095 vs 0.116 (HotpotQA); on Family B the correctness probe has zero TTR only because it never escalates (A.5) |
| H5: label-free arms recover much of TTR; threshold re-tuning reaches 90% recovery at $k \le 100$; probe refitting needs far more labels | **Partly supported** | Label-free arms recover little (R1 negative, R2 ≤ 23% at full shift). Adaptation-only re-tuning reaches 90% at $k \le 100$ on three of five targets (25–250 overall). Probe refitting never reaches 90% within 1,000 labels (A.8) |

### C.3 Link back to the research gap

The gap this project addresses is that uncertainty signals, including hidden-state probes, are usually judged by their own ranking and calibration under shift. Cascades and routers are judged by cost–quality curves on fixed benchmarks, and no study measured how a hidden-state cascade's accuracy–cost behaviour changes along a controlled shift, attributed the deployed loss to its sources, and compared what recalibration costs. The results show why this joint view is necessary:

1. **Probe-level evaluation gives the wrong answer for deployment.** The best probe by AUROC (the correctness probe) is the worst router, and the router's AUROC barely moves while its deployed utility falls below the trivial policies. A study that evaluated the probe alone would have chosen the wrong probe and declared it robust.
2. **Benchmark-level evaluation cannot separate the causes.** A single source-to-target comparison shows a loss of about 0.33 utility on NQ-Open, but only the controlled severity sweep and the accounting identity show that about 0.29 of it is beyond any router's reach while about 0.04 is a misplaced threshold. The recalibration comparison then shows that this recoverable part is cheap: 25–250 target labels suffice to recover 90% of it at full shift, provided that the labels move the threshold rather than retrain the probe.
3. **The practical consequence** is a deployment rule: train the cascade's probe on the joint outcome of both models, monitor its calibration for the benefit of escalation (which tracks transport loss closely), and treat the threshold, not the probe, as the component that needs maintaining under shift.

### C.4 Future work

1. **Streaming drift detection.** Evaluate scheduled recalibration against drift-triggered recalibration (KS test and CUSUM on the score stream) on abrupt and gradual streams, measuring cumulative regret, labels used, detection delay and false alarms (hypothesis H6).
2. **Recalibration under every mixture seed and the full probe-refit grid.** Repeat RQ3 on all five mixture seeds, and run probe refitting at every severity and budget, to give the label-efficiency results the same seed-level uncertainty as RQ1 and RQ2.
3. **Replication on a second model family.** Repeat the study with Llama-3.2-1B-Instruct → Llama-3.1-8B-Instruct and with a larger small model (for example 1.5B), where more of the loss should fall on the router-controlled terms.
4. **Further probes and baselines.** A one-hidden-layer MLP probe, a semantic-entropy baseline from sampled answers, and conformal risk control as a recalibration arm.
5. **Grading.** An audit with several independent annotators, and a grader that credits paraphrases (for example a model-based judge validated against the audit), so that SciQ can return to the confirmatory set and absolute accuracies are no longer lower bounds.
6. **Recurring shift.** Streams that alternate between source and target, to test whether a recalibrated threshold recovers when traffic returns to the source.
