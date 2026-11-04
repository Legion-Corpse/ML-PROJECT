# Hidden-State Cascade Stability Under Query Distribution Shift: Frontier Deformation, Threshold Transfer Regret, and Drift-Triggered Recalibration in Open-Weight Language Model Cascades

Sankalp Arya (240905578) · Aditya Chetan Thakar (240905588) · Abhyuday Gupta (240905576) · Shaurya Jain (240905598)

**Abstract—**In a two-model cascade the small model would be queried to answer a general question first. However, certain queries will be forwarded to the large model after being scored using the classifier (probe). These scores are obtained from reading the internal states of the small model, and we consider different cases where the escalation threshold would not perform ideally when the queries change. We investigate the accuracy loss and utilise a utility metric equal to accuracy minus the cost of escalating. We assess both models on 57,794 closed-book questions and consider offline mixtures of source-target data, which simulate domain drift (TriviaQA to NQ-Open and HotpotQA) and popularity drift problems (from popular to obscure entities in PopQA). Under full domain shift, accuracy losses occur at all escalation rates, with an average difference of approximately 0.26 between the curves. While the ranking performance from scoring is largely consistent for moderate-sized drifts, there is a loss in utility. From an exact breakdown using an accounting identity, domain drift caused 72–87% of loss to be from loss of gain in the large model that cannot be made up by routing. The greatest loss that can be recovered was from a misaligned threshold equalling roughly a quarter to a third of total loss at higher escalation costs. Training on paired model outcomes provided useful routing for the main model pair, with the better error detection router not performing better than random. Using recalibration, 90% of threshold transport loss was recovered by re-tuning with 25–250 target labels; label-free methods did not reach this recovery level. For sudden domain drifts during replay, a score-based recalibration equalled a fixed schedule, using only a third of the labels. Not many popularity changes were detected by this score-based approach. When repeated with different models (Llama-3.2-1B to Llama-3.1-8B) and using a cross-family pair, this still resulted in the benefit probe capturing the gains from the cascade and showed that re-tuning thresholds is best at recovering the loss with the fewest labels.

**Index Terms—**Distribution shift, drift detection, hidden-state probes, language model cascade, model routing, threshold recalibration.

## I. Introduction

Querying the largest model will incur high costs. Many queries do not need such a big model. Differences in costs will be orders of magnitude \[1\], \[2\].

Using a small model first makes for a cheaper process. Only use the expensive large model if it is worth it. The decision can be made using a linear probe to calculate the likelihood based on the hidden states of the small model. However, there will be small costs to run this probe as the features are extracted. This is a feature extraction for the probe which can be seen in our implementation by having an extra teacher-forced run where the already generated answer is fed back through the small model.

The probing scores are compared with a threshold value tuned on the questions from the development set. Both the query types and unfamiliar entities will affect the probing score. Therefore, maintaining the original threshold may cause over- or under-escalation. We calculated the accuracy obtained and included the cost of the escalations. The utility metric considered throughout this paper can be calculated by finding the accuracy minus the cost.

Most of the work has been based around identifying uncertainty signals within the models and deciding to route appropriately. Different types of studies have identified how to rank and calibrate hidden state probing and uncertainty under distribution shifts \[3\], \[4\].

The most similar study is using abstention thresholds on a single Q&A domain and applying this to others \[5\]. There has been some work to show the cost quality curves for cascade and routing but these have used fixed benchmarks \[1\], \[2\]. These do not cover the issues in the cascade identified in this study which include the increase in degradation of the hidden-state cascade as the distribution shifts, what causes this and the number of labels needed to recover them. We consider three main areas which include:

- RQ1: How stable is the cascade, considering how the cost quality curve varies with query distributions?

- RQ2: How much loss was caused by changes in model capability, the headroom available to any router, the efficiency of the probe, and the cost of transferring the source threshold?

- RQ3: What is the amount of data required to recover losses caused by a frozen threshold during recalibration on fixed mixtures and replayed streams?

Contributions:

- Estimate how much the cascade degrades at controlled levels of distribution shift using a mix of queries. An exact identity has also been found for showing what part of the deployed loss is due to capability, headroom, routing efficiency and threshold transport.

- Comparison between probe training goals and representations has identified that the benefit probe had an NRQ of 0.34–0.47 for the main pair; however, the better error detector does not outperform random routing despite an error-detection AUROC of 0.85. The benefit probe provided the best routing for the models.

- Understanding and comparison of seven recalibration strategies. Using the main pair 90% of threshold transport loss could be recovered for threshold re-tuning at 25–250 labels but could not be recovered using label-free methods.

- Various methods were used to assess the cascade in terms of scheduling recalibration, scoring based and outcome-based. For an abrupt domain shift, score-based recalibration performed as well as the scheduled method with a third of the labels, but few popularity shifts were identified.

Section III describes the cascade, methods applied for controlled distribution shifts and recalibration. Section II contains related work. Section IV describes the three areas to consider to answer how the cascade deteriorates and how it can be recovered. Sections V and VI discuss the results and limitations and conclude. The Appendix assesses the six hypotheses fixed before the analysis.

## II. Related Work

### A. Hidden-State Probes

The internal activations of the language model can be used to determine whether there is likely to be a correct answer, often providing more reliable information than the output distributions \[6\], \[7\], \[8\]. These can be easily probed in a linear way. Such probes are accurate in distribution but not robust at every token position and layer \[3\].

### B. Uncertainty Under Shift

Selective question answering can suffer from issues with transfer between domains \[5\]. Additionally, predictive uncertainty degrades under dataset shift \[4\]. These studies measure the uncertainty instead and give no consideration to the loss caused by escalating queries.

### C. Cascades and Routing

FrugalGPT \[2\] and RouteLLM \[1\] provide cost quality curves for pre-specified benchmarks but cost can be traded off with quality in querying the models. Learning-to-defer theory shows that the optimal decision to defer depends on the paired outcome of both models. However, deferring based on confidence can have errors \[9\], \[10\].

### D. Recalibration and Monitoring

Methods exist to adjust the decision criterion based on covariate-shift weighting \[11\], isotonic recalibration \[12\] and conformal risk control \[13\] based on data with varying label budgets. Drift can be detected without labels via two-sample tests and CUSUM statistics \[14\], \[15\].

## III. Method

### A. Cascade, Cost, and Utility

![Fig. 1](figures/fig1_cascade_asrun.png)

*Fig. 1. The cascade as run. When the score is above the threshold $`t`$, the query is re-answered by the large model. A probe on the small model’s hidden states scores the answer to the query.*

The cascade always calls the small model. It also calls the large model on those questions with a probe-based escalation score above some threshold (Fig. 1). Accuracy measures the fraction of correct answers in the cascade, where escalated questions are answered by the large model’s answer and non-escalated questions are answered by the small model’s answer. Escalation rate measures the fraction of questions on which the cascade calls the large model. Utility is accuracy with a deduction for escalations: each escalation incurs a cost in units of accuracy. Our primary analysis uses a cost of 0.2; we also explore costs of 0.05, 0.1, 0.3, and 0.5. The question-specific expected accuracy gain from an escalation is the probability that the small model’s answer is wrong minus the probability that the large model’s answer is wrong; a question-specific escalation is worthwhile if its expected accuracy gain is greater than the cost of an escalation.

With accuracy $`A(t)`$, escalation rate $`r(t)`$, threshold $`t`$, and escalation price $`\lambda`$, utility is:

``` math
U_\lambda(t) = A(t) - \lambda\, r(t). \tag{1}
```

### B. Models, Prompt, and Grading

Our primary models are Qwen2.5-0.5B-Instruct to Qwen2.5-7B-Instruct \[16\], chosen in a pilot to have headroom for question routing (the large model must correct small-model errors on at least 10% of all source questions and must have at least 10 points higher accuracy; the originally intended 1.5B small model failed this criterion, and the pre-specified 0.5B model passed). We also explore Llama-3.2-1B-Instruct to Llama-3.1-8B-Instruct \[17\], \[18\] and Qwen2.5-0.5B to Llama-3.1-8B-Instruct.

Each model uses its recommended chat template with the same five hand-written few-shot examples, greedy decoding, and at most 32 generated tokens.

We evaluate answers offline against sets of acceptable answers (“gold aliases”). Our primary grader considers answers equivalent if they exactly match or contain a gold alias as a sequence of one or more words, with at most five other words total; it does not consider answers equivalent if they contain negations, hedging/alternative language, or lists. We audited a stratified sample of 896 graded answers; the stratum-weighted agreement rate was 96.1%, with a (Wilson) 95% confidence interval of approximately 92.6–98.0%. Agreement on SciQ was 82.8%, below our pre-specified target of 90%, so we treat results on SciQ as exploratory. We also explored using Llama-3.1-8B-Instruct as a second grader, which had 97.6% agreement with the audit labels overall (88.8% on SciQ, again below our target).

### C. Hidden-State Features and Probes

Given a question and the small model’s answer, we run another pass through the small model (teacher forcing on the question and answer) to obtain: (a) the answer’s mean and minimum token log-probability; and (b) hidden states for a subset of layers (for 24-layer Qwen2.5-0.5B-Instruct: layers 4, 7, 11, 14, 17, 21, and 24; for 16-layer Llama-3.2-1B-Instruct: layers 2, 4, 6, 8, 10, 12, 14, and 16), each summarised as the state for the last prompt token (available pre-generation), the state for the last answer token, or the mean state over answer tokens.

Our primary probes are L2-regularised logistic regression models (with standardised inputs and L2 strength set to minimise log-loss on a validation split) that predict either (a) whether the small model’s answer is correct (the correctness probe; the escalation score is higher when predicted correctness is lower) or (b) which of four ways in which the small and large model answers may be correct or incorrect applies (the benefit probe; the escalation score reflects the expected benefit of question-specific escalation, differentiating questions on which both models’ answers are correct or incorrect from questions on which escalation fixes an incorrect small model answer or replaces a correct small model answer with an incorrect one). We select the layer and pooling strategy by AUROC on the probe-validation split, using the probe-specific definition of the positive class. Baselines include probes based on (a) the answer’s mean or minimum token log-probability, (b) an approximation of semantic entropy \[19\] using clusters of five sampled answers (using canonicalisation and treating answers as similar if one contains the other as a sequence of one or more words), and (c) a multilayer perceptron (MLP) with one hidden layer. We also compare against random escalation and the degenerate policies of always or never escalating, as well as an oracle router.

### D. Shift Construction

Given a source dataset and a target dataset, a question routing evaluation dataset is a mixture of source and target questions, with the target fraction ranging from 0 to 1 in increments of 0.1. We construct such datasets using nested prefixes of a fixed random ordering of questions (so that evaluation datasets at different severities share questions).

Family A datasets (domain shift) contain a total of 3,000 questions. The source questions are from TriviaQA \[20\] and the target questions are from NQ-Open \[21\], \[22\], HotpotQA \[23\], and (exploratory) SciQ \[24\]. Family B datasets (popularity shift) contain a total of 1,200 questions drawn from different popularity bands of PopQA \[25\]: the source questions come from the most-popular 40% of entities and the target questions come from the three other popularity ranges (T1–T3). We analyse Family B datasets both as-is and balanced by question type (relation-stratified). We use five different random seeds for constructing the question mixtures. To characterise the separability of each mixture from its source, we train a domain classifier on probe features.

We remove duplicate questions within and across datasets. Among the 15,000 Family A target questions, only two are near-duplicates of TriviaQA questions (token overlap of at least 0.9); no Family B source PopQA question is about the same entity as any target PopQA question.

### E. Metrics

We evaluate routers using the following metrics (some of which apply equally to other question-specific policies):

- Routing curve: the accuracy achieved when escalating the subset of questions with highest escalation scores, plotted against the escalation rate. This threshold-free characterisation of a router generalises the risk–coverage curve \[26\] from selective classification to our two-model setting.

- Normalised routing quality (NRQ): the area between the router’s routing curve and that of random routing, normalised by the area between the routing curves of random and oracle routing (so that 0 corresponds to random routing and 1 corresponds to oracle routing).

- Frontier deformation area (FDA): signed area between routing curves under source and shifted data (positive when shifted performance is lower).

- Threshold transfer regret (TTR): the reduction in utility under shifted data when using the escalation threshold selected under source data rather than the best threshold under shifted data (selecting and evaluating the best threshold on the same shifted questions). Adaptation gain (AG) is defined similarly but the threshold is re-selected using half of the shifted questions (adaptation gain is measured on the other half).

- Safe routing envelope (SRE): the set of severities and escalation costs for which we can claim with 95% confidence that the (frozen) cascade outperforms the better trivial policy.

We decompose changes in end-to-end cascade utility into changes due to: model capability (the utility of the better always- or never-escalate policy), headroom (the oracle utility above that better trivial policy), routing efficiency (how well the router captures the available headroom), and threshold transport (the cost of reusing the source escalation threshold under shifted data). Except for threshold transport, these metrics compare quantities under source and shifted data, using the average of source and shifted values where both are needed. We use Shapley values \[27\] to split the change in the product of headroom and routing efficiency between those two factors (effectively averaging over the two orderings in which these quantities might change).

Let $`U^{\mathrm{triv}}`$ be the utility of the better trivial policy, $`H`$ the oracle headroom above it, and $`\eta=(\hat U^{\max}-U^{\mathrm{triv}})/H`$ the fraction of positive headroom captured by the best probe threshold. The deployed loss $`L(\alpha)=U(t_S;P_0)-U(t_S;P_\alpha)`$, for source threshold $`t_S`$ and shift severity $`\alpha`$, is exactly:

``` math
L=\underbrace{\Delta U^{\mathrm{triv}}}_{\text{capability}}+\underbrace{\Delta H\,\bar\eta}_{\text{headroom}}
+\underbrace{\bar H\,\Delta\eta}_{\text{efficiency}}+\underbrace{\Delta\mathrm{TTR}}_{\text{transport}},
\tag{2}
```

Here $`\hat U^{\max}`$ is the best threshold utility on the evaluation queries, and $`\mathrm{TTR}(\alpha)=\hat U^{\max}(\alpha)-U(t_S;P_\alpha)`$. The symbol $`\Delta`$ denotes source minus shifted values, except for TTR where the direction is reversed; bars denote their mean. Thus the four terms account for capability, headroom, routing efficiency, and threshold transport.

### F. Recalibration

Recalibration methods can use different subsets of questions and/or answers (from either model) for recalibrating the cascade. For RQ3 we use adaptation samples of 1,000 (Family A) or 500 (Family B) questions, drawn in mixture proportions from the source calibration split and target label pool. Labelled adaptation uses the paired correctness outcomes of both models. Recalibration methods include:

- R0: reuse the source escalation threshold;

- R1: adjust the escalation threshold to match the source escalation rate (no new labels required);

- R2: adjust the escalation threshold using density-ratio reweighting \[11\] (no new labels required);

- R3: select an escalation threshold using some/all recalibration questions with known utility (with or without also using the source calibration questions);

- R4: recalibrate predicted escalation benefits using isotonic regression \[12\];

- R5: retrain the probe;

- R6: control missed opportunity using conformal risk control \[13\], where a missed opportunity refers to a question that is not escalated despite escalation fixing an incorrect small model answer (we also measure missed opportunity using the fraction of all questions that are missed opportunities).

We measure the efficacy of recalibration methods using recovery, the fraction of threshold transfer regret addressed by recalibration (note that, unlike the transport contribution in the loss decomposition, recovery is normalised by threshold transfer regret under target data rather than the change in threshold transfer regret from source to target data).

We consider methods for determining when (how often) to request labels for recalibration:

- recalibration on a fixed schedule (every 500 or 1,000 questions);

- recalibration when drift is detected using either a two-sample Kolmogorov–Smirnov (KS) test or CUSUM \[14\], \[15\] on a stream of escalation scores;

- the previous method augmented with an additional CUSUM-based drift detector that uses (infrequent) labels.

We tune drift detectors using source data only to have at most one false positive per 10,000 questions.

We use streams of 7,000 queries in Family A and 3,000 in Family B, with abrupt, gradual, and recurring shifts. Each query is scored before its label is used for adaptation.

### G. Protocol

All router training/hyperparameter selection is done using source data only (using held-out data where relevant), as is initial escalation threshold selection; no target data is used except for recalibration (as applicable). Unless otherwise noted, results are means over five mixture construction seeds at an escalation price of 0.2, with Table I using the full test pools. Uncertainty is characterised using the spread across seeds and 1,000 stratified bootstrap resamples \[28\] (the latter is also used to determine SREs). All experiments can be reproduced offline using saved model generations (total compute for the main model pair: 3.1 GPU-hours).

## IV. Results

### A. Capability and Headroom

**TABLE I.** Test-Pool Outcomes of the Main Pair

| Pool | $`a_s`$ | $`a_L`$ | Gap | $`p_{01}`$ | $`p_{10}`$ |
|---|---:|---:|---:|---:|---:|
| TriviaQA (source A) | 0.153 | 0.541 | 0.388 | 0.406 | 0.018 |
| NQ-Open | 0.053 | 0.193 | 0.140 | 0.155 | 0.015 |
| HotpotQA | 0.083 | 0.170 | 0.087 | 0.112 | 0.026 |
| PopQA source (source B) | 0.096 | 0.240 | 0.145 | 0.159 | 0.014 |
| PopQA T1 | 0.051 | 0.094 | 0.043 | 0.055 | 0.012 |
| PopQA T2 | 0.069 | 0.084 | 0.015 | 0.041 | 0.026 |
| PopQA T3 | 0.156 | 0.158 | 0.002 | 0.057 | 0.055 |

*$`a_s`$, $`a_L`$: accuracy of the small and the large model; $`p_{01}`$: share of questions that escalation fixes (small wrong, large right); $`p_{10}`$: share it breaks.*

Before studying routing strategies, we ask how much headroom there is for routing in the first place: how often is escalation actually beneficial? Interestingly, under both shifts (Table I), the benefit of having access to a larger model is attenuated. Under domain shift, accuracy on NQ-Open and HotpotQA is lower for both models compared to the source dataset, TriviaQA. Under popularity shift, the smaller difference in accuracy between the models is consistent with results showing poorer recall of facts about less popular entities \[25\]. There is one exception to this overall trend of lower target accuracy than source accuracy: for T3, the small model actually does better on the target than the source. We believe this is due to an overabundance of relatively easy questions (e.g., about what sport someone played or what country someone is from) on T3; when we control for relation mix, we find that the small model’s accuracy plummets to 0.083. (Note that this simple control does not distinguish whether any given correct prediction was actually recalled or guessed.)

### B. A Good Error Detector Is Not a Good Router

**TABLE II.** Routers on the Source Mixtures ($`\alpha=0`$)

| Router | AUROC, small wrong (TriviaQA) | AUROC, escalation helps (TriviaQA) | NRQ, TriviaQA | NRQ, PopQA |
|---|---:|---:|---:|---:|
| Benefit probe | 0.58 | **0.68** | **0.34** | **0.47** |
| Correctness probe | **0.85** | 0.48 | $`-0.03`$ | $`-0.21`$ |
| Mean log-probability | 0.79 | 0.50 | 0.02 | $`-0.12`$ |
| Semantic entropy | 0.77 | 0.52 | 0.04 | 0.00 |
| MLP benefit probe | 0.59 | 0.66 | 0.30 | 0.44 |

Of the three signals we compare here for detecting errors made by the small model, correctness, semantic entropy, and output log-probability, correctness is the most effective (Table II). However, none of these signals are particularly useful for deciding when to invoke the large model: all three perform no better than random routing. This is because there is often nothing a router can do: the large model also gets a surprising number of questions wrong: on 44% (75%) of TriviaQA (PopQA) questions, both models are incorrect. Across all questions, escalation to the large model fixes small-model errors on 41% of TriviaQA and 16% of PopQA questions.

Benefit probes, on the other hand, are much better at identifying which questions will benefit from escalation, with NRQs ranging from 0.30 to 0.47 (the next best routers have NRQs of at most 0.04; only benefit probes have NRQs greater than 0.05). On PopQA, benefit probes are also the only ones whose performance can be made to beat that of both trivial routing policies by tuning the escalation threshold. Interestingly, using a non-linear MLP on top of the features does not outperform the linear benefit probe, indicating that it may be the training signal, rather than increased model complexity, that is key to effective routing.

### C. RQ1: The Routing Curve Under Shift

![Fig. 2](figures/res_fig3_routing_curves.png)

*Fig. 2. Routing curves of the benefit and correctness probes on the source mixture ($`\alpha=0`$, dashed) and on the pure target ($`\alpha=1`$, solid), with the oracle and random routing at $`\alpha=1`$ (mixture seed 0).*

To answer RQ1, we study degradation in performance as a function of domain and popularity shift by examining not just the performance of a router at a fixed escalation threshold (which itself may or may not transfer well), but rather its performance across all possible escalation thresholds, summarized as a routing curve. Under full domain shift, we find that the benefit probe’s routing curve on each target dataset falls below its routing curve on the source dataset at all escalation rates (Fig. 2). On average across escalation rates, the benefit probe’s FDA on the two target datasets is 0.256 (NQ-Open) and 0.257 (HotpotQA), with a range across random seeds of 0.249 to 0.269; on popularity-shifted data, the FDA from the source to each of the first two target popularity bands is about 0.12.

In addition to exhibiting lower routing curves, we find that benefit probes also have somewhat diminished ability to discriminate which examples will and won’t benefit from escalation under shift: the escalation helps AUROC of the benefit probe drops from 0.68 on TriviaQA to between 0.56 and 0.61 on NQ-Open and HotpotQA under domain shift and from 0.75 to between 0.56 and 0.61 under popularity shift. Similarly, the NRQ of the benefit probe drops from 0.34 on TriviaQA to 0.19 (NQ-Open) and 0.12 (HotpotQA) under domain shift and from 0.47 to between 0.22 and 0.29 under popularity shift.

### D. RQ2: Where the Loss Comes From

![Fig. 3](figures/res_fig6_decomposition.png)

*Fig. 3. Decomposition (2) of the deployed loss at full shift for the benefit probe ($`\lambda=0.2`$, mean of five seeds; rel.-strat.: relation-stratified; SciQ is exploratory).*

**TABLE III.** Decomposition of the Deployed Loss at Full Shift

| Target ($`\alpha=1`$) | $`L`$ | Capability | Headroom | Efficiency | Transport |
|---|---:|---:|---:|---:|---:|
| NQ-Open | 0.335 | 0.289 | 0.001 | 0.007 | 0.037 |
| HotpotQA | 0.357 | 0.256 | 0.002 | 0.009 | 0.089 |
| PopQA T1\* | 0.112 | 0.049 | 0.013 | 0.020 | 0.030 |
| PopQA T2\* | 0.119 | 0.052 | 0.014 | 0.020 | 0.033 |
| PopQA T3\* | 0.090 | 0.013 | 0.014 | 0.020 | 0.043 |

*Benefit probe, $`\lambda=0.2`$, mean of five seeds. \*Relation-stratified.*

**TABLE IV.** Domain-Shift Decomposition Across Escalation Prices

| λ | r_S | L, NQ-Open | Cap., NQ-Open | Trans., NQ-Open | L, HotpotQA | Cap., HotpotQA | Trans., HotpotQA |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.99 | 0.350 | 99% | 0% | 0.371 | 100% | 0% |
| 0.1 | 0.97 | 0.349 | 100% | 2% | 0.370 | 96% | 6% |
| 0.2 | 0.90 | 0.335 | 87% | 11% | 0.357 | 72% | 25% |
| 0.3 | 0.74 | 0.292 | 65% | 23% | 0.303 | 52% | 37% |
| 0.5 | 0.29 | 0.165 | 63% | 24% | 0.135 | 52% | 31% |

*Benefit probe, $`\alpha=1`$, mean of five seeds. $`r_S`$: share of source traffic the frozen threshold escalates; Cap., Trans.: capability and transport shares of $`L`$.*

To answer RQ2, we perform a loss accounting analysis to break down the sources of performance degradation of the frozen benefit probe cascade under domain and popularity shift (Fig. 3, Table III). We find that most of the performance degradation (72 to 87%) can be attributed to diminished model capability under domain shift, that is, the better trivial policy achieves less utility under shift. For instance, when the cost of escalation is set to 0.2, always escalating has utility 0.341 on TriviaQA, but only $`-0.007`$ on NQ-Open. A router cannot supply correct answers on questions that neither model gets right.

The next largest (and, importantly, recoverable) source of degradation we find is threshold transport: the suboptimality of using the escalation threshold selected on TriviaQA. The benefit probe’s TriviaQA escalation threshold is quite aggressive, escalating on around 90% of questions; when applied to the target datasets, it still escalates on a large fraction of questions, but a much smaller fraction of the time (0.17 on NQ-Open and 0.12 on HotpotQA, compared to 0.43 on TriviaQA) does so productively, i.e., changes an incorrect small model response to a correct large model response.

The relative contributions of diminished model capability and threshold transport depend somewhat on the cost of escalation (Table IV). When the cost of escalation is set to 0.05 or 0.1, the TriviaQA-selected policy will escalate on 97 to 99% of questions and nearly all of the probe’s degradation can be attributed to diminished model capability. When the cost of escalation is set to 0.3 to 0.5, threshold transport explains 23 to 37% of degradation and diminished model capability explains 52 to 65% of degradation, indicating that, for more selective routing policies, threshold transport explains a non-negligible, recoverable fraction of routing performance degradation. Under popularity shift (with relation mix controlled), all four terms in our loss accounting play a role, with diminished model capability explaining 14 to 44% of degradation (Table III).

The precise amount of threshold transport depends somewhat on the grader used to evaluate model performance, with an LLM-based grader that is somewhat more lenient in accepting less precise responses from the large model resulting in substantially less threshold transport (0.009 instead of 0.037 on NQ-Open and 0.042 instead of 0.089 on HotpotQA). The audit labels fall between the two automatic graders. However, both automatic graders agree that diminished model capability is the largest source of degradation and threshold transport is the largest recoverable source of degradation.

We validate our TTR estimates on held-out test data, finding that the benefit probe’s adaptation gain on HotpotQA is 0.092, similar in magnitude to its in-sample TTR of 0.093. Notably, degradation in the benefit probe’s escalation helps AUROC (at most 0.025 at moderate shift severities up to 0.4) does not foreshadow its degradation in TTR (which ranges from 0.004 to 0.017 over the same range of shift severities). We also find a strong correlation (Spearman correlation 0.88) between the benefit probe’s excess TTR and its calibration error across 50 (dataset, shift severity) combinations, compared to a much weaker correlation (0.04) for the correctness probe.

Finally, we find that the frozen benefit probe cascade’s advantage over both trivial baselines is statistically significant (95% bootstrap CI lower bound $`>0`$) for domain shift up to a shift severity of 0.6 to 0.7 and for popularity shift up to a shift severity of 0.2 to 0.3.

### E. RQ3: Recovering the Loss

![Fig. 4](figures/res_fig8_recovery.png)

*Fig. 4. Recovery of the transport loss by recalibration arm at moderate ($`\alpha=0.6`$, top) and full ($`\alpha=1`$, bottom) shift, benefit probe. R0–R4: five seeds $`\times`$ 20 label draws; R5: seed 0, five draws. The grey line marks 90% recovery.*

Having established that threshold transport can explain a meaningful fraction of the benefit probe’s degradation under shift, we next seek to answer RQ3 by studying the extent to which this performance degradation can be recovered with limited target data annotation efforts. We evaluate and compare seven approaches to adapting the frozen benefit probe cascade, summarized in Fig. 4. We find that:

- Re-tuning the escalation threshold using only target data labels is the most sample-efficient approach, recovering 67 to 88% of the threshold transport at full shift with only 10 labels and 90% of the threshold transport with 25 to 250 labels. For instance, on HotpotQA, increasing the number of labels from 0 to 100 increases the cascade’s utility from $`-0.009`$ (underperforming never escalating) to 0.081 (within 0.004 utility of using the best escalation threshold; recovers between 0.95 and 0.97 of threshold transport across the five random seeds we evaluate).

- Re-tuning the escalation threshold using a combination of target and source data labels leads to more stable performance under moderate shift, but ultimately caps out in terms of threshold transport recovered at full shift (40 to 90% recovered) since the re-tuned threshold is tuned to perform well on a distribution halfway between source and target. Isotonic recalibration (R4) gives the same result as pooled threshold re-tuning.

- Approaches that do not require target data labels are generally less effective at recovering threshold transport: fixing the escalation rate performs comparably to (and is often worse than) simply freezing the entire cascade once shift severity reaches 0.5 and importance weighting recovers at most 14% of threshold transport at full shift.

- Re-fitting the benefit probe using target data labels can be effective under moderate shift (severity 0.6; recovers between 0.86 and 1.07 of threshold transport using around 500 labels), but does not recover 90% of threshold transport at full shift.

- Using conformal risk control to adapt the escalation threshold achieves its goal of controlling the missed-fix rate (exceeding the target missed-fix rate by at most 0.004 in three experimental settings), but only recovers threshold transport when there are relatively few fixable mistakes to protect against: it recovers 89 to 100% of threshold transport under popularity shift (using 250 to 500 labels) but none under domain shift since the TriviaQA-selected escalation threshold already has high recall of fixable mistakes that conformal risk control seeks to maintain.

### F. RQ3 on Replayed Streams

![Fig. 5](figures/res_fig9_stream_regret.png)

*Fig. 5. Cumulative regret on streams for the frozen threshold, scheduled recalibration and drift-triggered recalibration (mean of 20 stream orders, threshold re-tuning on the requested labels).*

**TABLE V.** Stream Regret and Labels Requested

| Stream | Frozen | Scheduled | Score-triggered | Hybrid |
|---|---:|---:|---:|---:|
| Domain, abrupt | 272 | 45 (600) | **41** (190) | 40 (578) |
| Domain, gradual | 159 | 40 (600) | 51 (285) | **38** (668) |
| Popularity, abrupt | 82 | **10** (200) | 54 (73) | 43 (251) |
| Popularity, gradual | 69 | **17** (200) | 57 (55) | 44 (237) |

*Cumulative regret (labels requested per stream), mean over 20 orders and the confirmatory targets. Abrupt streams switch to $`\alpha=1`$. Scheduled: 100 labels every 1,000 queries; hybrid: score detectors plus one labelled query in 20.*

Next, we study the extent to which the approaches above can be used adaptively to recover performance when cascades are deployed on replayed streams of queries. We find that score-based approaches for detecting when to trigger re-tuning of the escalation threshold perform comparably to re-tuning on a fixed schedule using one third as many labels under abrupt domain shift (Fig. 5, Table V; median of around 120 queries to detect a shift after it occurs), although they exhibit slightly more regret than re-tuning on a fixed schedule under gradually changing domain shift. Detection is more challenging under popularity shift than domain shift (only detects 40 to 65% of shifts despite escalated queries becoming much less likely to be answered correctly by the large model; KS statistic for score-based approaches is 0.21 under domain shift versus 0.06 to 0.07 under popularity shift), but augmenting score-based approaches with a handful of target labels for detecting shifts improves detection to 92 to 95% (albeit incurring a median of 700 to 3,200 queries to detect a shift when using only the additional outcome-based monitor). Overall, using a small fixed schedule for collecting target labels performs best (in terms of regret) when popularity shifts (Table V).

### G. Replication Across Model Pairs

**TABLE VI.** Replication on Three Model Pairs

|  | Qwen 0.5B → 7B | Llama 1B → 8B | Qwen 0.5B → Llama 8B |
|---|---:|---:|---:|
| Source NRQ<sup>a</sup> | 0.34 / $`-0.03`$ | 0.38 / 0.30 | 0.33 / 0.15 |
| Capability share<sup>b</sup> | 72–87% | 80–87% | 82–100% |
| Transport<sup>c</sup> | 0.037 / 0.089 | 0.040 / 0.082 | 0.015 / 0.087 |
| 90% recovery<sup>d</sup> | 5 of 5 | 3 of 5 | 4 of 5 |

*$`\lambda=0.2`$, mean of five seeds. <sup>a</sup>Benefit / correctness probe, TriviaQA. <sup>b</sup>Of the domain-shift loss. <sup>c</sup>NQ-Open / HotpotQA. <sup>d</sup>Targets on which threshold re-tuning recovers 90% of the transport loss with 25–250 target labels at $`\alpha=1`$.*

We replicate our analyses on two additional LM cascade settings (Table VI) and find that our key results carry over: (i) the benefit probe remains the best router for each model pair; (ii) capability loss dominates degradation under domain shift and threshold transport is the largest recoverable component (although re-tuning does not always recover 90% of threshold transport using the same label budgets); and (iii) the benefit probe outperforms the correctness probe by increasing amounts as the small and large LMs agree on more incorrect answers (agree on incorrect answers for 28%, 29%, and 44% of TriviaQA queries across the three LM cascade settings; the correctness probe has NRQ of 0.30 for the Llama pair, which shares failures on 28% of TriviaQA queries). In the mixed-LM family setting, Qwen-0.5B’s hidden states predict whether Llama-8B fixes an error with validation AUROC of 0.65 to 0.69, compared to 0.67 to 0.73 for predicting whether Qwen-7B fixes an error. The shared-failure pattern across three pairs is descriptive, not an isolated test of model strength.

## V. Discussion

### A. Training for Escalation Benefit

The benefit probe attempts to predict how much more accurate the large model would be compared to the small model on the same question (instead of just predicting whether the small model’s answer is correct like a correctness probe). Since the decision to escalate or not should be based on a comparison between expected benefit and cost, learning to predict benefit instead of correctness is the training choice supported by our results.

### B. Keeping the Threshold

As we saw in Section IV-C, even after shifting there’s some signal left in the probe (NRQs of 0.12–0.29)—enough that the source-distribution-optimal policy of answering almost everything with the large model isn’t optimal, but not enough that it’s worth escalating as often as we did at the source. Rather than retraining from scratch we can instead just retune the threshold, keeping the probe fixed and searching over thresholds instead of probes and thresholds. Using only 25–250 labels for the new distribution’s outcomes, threshold retuning recovers 90% of transport loss for our main model pair—more than we were able to recover with probe refitting at full distribution shift (Section IV-E). We suspect this approach may work particularly well for cascades where we didn’t escalate as often in the source distribution, since as escalation prices go up a greater fraction of total deployed loss comes from the optimal threshold changing (Table IV).

### C. Limits of Score Monitoring

Monitoring probe scores to detect distribution shift only works if the shift leads to a change in scores large enough to detect. In our experiments, domain shift led to detectable changes in probe scores, but popularity shift produced a weaker score signal despite making escalation less useful. In principle we could monitor performance on a small sample of questions with known answers, but since an outcome monitor must distinguish changes of a few hundredths in mean gain from sampling noise (Section IV-F) we’d need a large sample to reliably detect a change, negating some of the appeal of using monitoring instead of scheduled recalibration.

### D. Limitations

Our experiments are limited to closed-book short-answer question answering, and while we experiment with multiple model pairs they’re all from just two model families. We didn’t experiment with other tasks where LLM cascades might be useful, e.g. summarization or classification. Some of our datapoints aren’t fully independent—some questions are near-duplicates of each other within the source dataset, and some PopQA questions refer to the same entities within a popularity band; no source entity is shared with a target band.

Our conclusions are somewhat sensitive to the grader we use to determine ground truth labels. Of the answers our rule-based grader marks incorrect, 5.4% are actually correct (and an even higher percentage for SciQ), mostly because we don’t credit semantically correct answers that are paraphrased. On the other hand, the LLM judge sometimes credits very incomplete answers, and the audit labels suggest the truth is somewhere in between. Using exact-match grading instead of the primary rule-based grading changes TTR estimates by at most 0.003, but using LLM-judge grading instead of rule-based grading roughly halves or more than halves transport loss estimates under domain shift—meaning our transport loss estimates could be off by a factor of two or more. Note that even if we knew the true TTR under the new distribution our decomposition method wouldn’t necessarily tell us the best way to adapt—it is designed to account for the total deployed loss we observe, not make causal claims.

We use offline replay to simulate streaming data instead of data from an actual deployed system. On held-out data our monitors raise between 1.1 and 2 false alarms per 10,000 datapoints, above our target of one false alarm per 10,000. Our escalation penalty is a utility proxy; it does not measure latency, token usage, or the additional feature-extraction pass. Our use of conformal risk control to bound the expected fraction of all questions that are fixable mistakes we fail to fix only applies if calibration and test questions are exchangeable—it doesn’t provide guarantees about performance on any particular stream of questions we might encounter.

## VI. Conclusion

We find deployed loss can be significant when LLM routers are deployed in new environments—in our largest domain shift experiment, cascade utility drops from 0.348 in the source environment to at most 0.014 on the domain-shift targets (Section IV-D). Most of this loss (72–87%) is due to the smaller advantage of the large model in the new environment—more loss than the router can make up for. Some loss is avoidable if the router is re-tuned in the new environment—especially if escalating to the large model is expensive.

Probe ranking metrics reveal only some of this degradation. Cascade utility can drop without the probe AUROC changing much, though we do find probes based on predicted utility, trained using data where both models answered the same question, perform best. Re-tuning thresholds using as few as 25–250 target labels can recover much of the avoidable transport loss, but it’s not clear ex ante when re-tuning is necessary. Probes can be useful for deciding when to collect new labels—under abrupt domain shift, score-triggered recalibration matches a fixed schedule with about a third of the labels, while under popularity shift a fixed schedule achieves lower regret.

We hope this work encourages practitioners deploying LLM routers to keep an eye out for transport loss and re-tune their systems when necessary. There are a number of interesting questions we didn’t get to explore. We’d like to better understand how to monitor cascades in production—can we use predicted utility as a control variate to more efficiently estimate actual utility? How do our results change if we use a bigger “small” model—will the router have more transport loss to make up for? How should we adapt cascades that produce long-form answers, where there may not be a clear ground truth and it might be more expensive to call the large model?

These label budgets apply to the short-answer tasks and model pairs tested and do not guarantee deployment performance. Grading uncertainty limits the estimated recoverable loss; a larger audit or stricter judge could support a future confirmatory SciQ evaluation.

## Appendix: Status of the Hypotheses

**TABLE VII.** Status of the Pre-Specified Hypotheses

| Hypothesis | Status |
|---|---|
| H1: popularity shift $`\to`$ capability and headroom; domain shift $`\to`$ routing efficiency and transport | Not supported (reversed in part) |
| H2: AUROC under-predicts the loss; TTR grows where the AUROC change is not significant | Descriptive support |
| H3: middle-layer, answer-mean probes lose less; post-generation states transport better than the prompt state | Partly supported |
| H4: the benefit probe has lower TTR than the correctness probe | Partly supported |
| H5: label-free arms recover much of TTR; re-tuning reaches 90% at $`k\le100`$; probe refitting needs far more labels | Partly supported |
| H6: drift-triggered recalibration matches scheduled recalibration with fewer labels | Supported on domain shift only |

Table VII summarizes our six a priori hypotheses and whether or not we find evidence to support them.

H2: Our results are consistent with this hypothesis—we do see TTR increase when domain shifts, but AUROC only goes down slightly. That said, a small AUROC change alone does not establish statistical non-significance.

H3: We find mixed evidence for this hypothesis. We find probes using hidden states from the question/prompt better maintain their ability to rank queries for escalation after domain shifts, but probes using hidden states from the small model’s answer better maintain this ability after popularity shifts.

H4: For the model pair we focus on most, probes based on estimated cascade utility do have lower TTR after domain shifts. However, correctness probes have TTR of 0 after popularity shifts because the best-performing policy is to never use the large model. Having low TTR doesn’t necessarily mean a probe is useful for routing.

## References

[1] I. Ong *et al.*, “RouteLLM: Learning to route LLMs from preference data,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2025.

[2] L. Chen, M. Zaharia, and J. Zou, “FrugalGPT: How to use large language models while reducing cost and improving performance,” *Trans. Mach. Learn. Res.*, 2024.

[3] J. Stacey, H. Orgad, K. Inui, B. Heinzerling, and N. S. Moosavi, “Hidden failures in robustness: Why supervised uncertainty quantification needs better evaluation,” arXiv:2604.11662v1, 2026.

[4] Y. Ovadia *et al.*, “Can you trust your model’s uncertainty? Evaluating predictive uncertainty under dataset shift,” in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2019.

[5] A. Kamath, R. Jia, and P. Liang, “Selective question answering under domain shift,” in *Proc. 58th Annu. Meeting Assoc. Comput. Linguistics (ACL)*, 2020, pp. 5684–5696.

[6] S. Kadavath *et al.*, “Language models (mostly) know what they know,” arXiv:2207.05221, 2022.

[7] A. Azaria and T. Mitchell, “The internal state of an LLM knows when it’s lying,” in *Findings Assoc. Comput. Linguistics: EMNLP*, 2023, pp. 967–976.

[8] H. Orgad *et al.*, “LLMs know more than they show: On the intrinsic representation of LLM hallucinations,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2025.

[9] W. Jitkrittum, N. Gupta, A. K. Menon, H. Narasimhan, A. S. Rawat, and S. Kumar, “When does confidence-based cascade deferral suffice?” in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2023.

[10] H. Mozannar and D. Sontag, “Consistent estimators for learning to defer to an expert,” in *Proc. 37th Int. Conf. Mach. Learn. (ICML)*, 2020, pp. 7076–7087.

[11] R. J. Tibshirani, R. F. Barber, E. J. Candès, and A. Ramdas, “Conformal prediction under covariate shift,” in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2019.

[12] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On calibration of modern neural networks,” in *Proc. 34th Int. Conf. Mach. Learn. (ICML)*, 2017, pp. 1321–1330.

[13] A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, and T. Schuster, “Conformal risk control,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2024.

[14] S. Rabanser, S. Günnemann, and Z. C. Lipton, “Failing loudly: An empirical study of methods for detecting dataset shift,” in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2019.

[15] E. S. Page, “Continuous inspection schemes,” *Biometrika*, vol. 41, no. 1/2, pp. 100–115, 1954.

[16] A. Yang *et al.*, “Qwen2.5 technical report,” arXiv:2412.15115, 2024.

[17] A. Grattafiori, A. Dubey, A. Jauhri, A. Pandey, A. Kadian *et al.*, “The Llama 3 herd of models,” arXiv:2407.21783, 2024.

[18] , “Llama 3.2 model card,” Hugging Face, 2024. \[Online\]. Available: <https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct>

[19] S. Farquhar, J. Kossen, L. Kuhn, and Y. Gal, “Detecting hallucinations in large language models using semantic entropy,” *Nature*, vol. 630, pp. 625–630, 2024.

[20] M. Joshi, E. Choi, D. S. Weld, and L. Zettlemoyer, “TriviaQA: A large scale distantly supervised challenge dataset for reading comprehension,” in *Proc. 55th Annu. Meeting Assoc. Comput. Linguistics (ACL)*, 2017, pp. 1601–1611.

[21] K. Lee, M.-W. Chang, and K. Toutanova, “Latent retrieval for weakly supervised open domain question answering,” in *Proc. 57th Annu. Meeting Assoc. Comput. Linguistics (ACL)*, 2019, pp. 6086–6096.

[22] T. Kwiatkowski *et al.*, “Natural Questions: A benchmark for question answering research,” *Trans. Assoc. Comput. Linguistics*, vol. 7, pp. 452–466, 2019.

[23] Z. Yang *et al.*, “HotpotQA: A dataset for diverse, explainable multi-hop question answering,” in *Proc. Conf. Empirical Methods Natural Lang. Process. (EMNLP)*, 2018, pp. 2369–2380.

[24] J. Welbl, N. F. Liu, and M. Gardner, “Crowdsourcing multiple choice science questions,” in *Proc. 3rd Workshop Noisy User-Generated Text (W-NUT)*, 2017, pp. 94–106.

[25] A. Mallen, A. Asai, V. Zhong, R. Das, D. Khashabi, and H. Hajishirzi, “When not to trust language models: Investigating effectiveness of parametric and non-parametric memories,” in *Proc. 61st Annu. Meeting Assoc. Comput. Linguistics (ACL)*, 2023, pp. 9802–9822.

[26] Y. Geifman and R. El-Yaniv, “Selective classification for deep neural networks,” in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2017.

[27] L. S. Shapley, “A value for n-person games,” in *Contributions to the Theory of Games II*, ser. Annals of Mathematics Studies, H. W. Kuhn and A. W. Tucker, Eds. Princeton, NJ, USA: Princeton Univ. Press, 1953, no. 28, pp. 307–317.

[28] B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. New York, NY, USA: Chapman & Hall, 1993.
