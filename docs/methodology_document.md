# Hidden-State Cascade Stability Under Query Distribution Shift: Frontier Deformation, Threshold Transfer Regret, and Drift-Triggered Recalibration in Open-Weight Language Model Cascades

**Methodology**

Sankalp Arya (240905578) · Aditya Chetan Thakar (240905588) · Abhyuday Gupta (240905576) · Shaurya Jain (240905598)

---

## Objective

A two-model cascade lets a small language model answer every query and escalates a query to a larger model only when a lightweight probe, reading the small model's hidden states, assigns it a score above a threshold. That threshold is a single scalar fitted on a sample of one query distribution, yet the probe's scores are a function of the queries, so when the deployment distribution moves the scores move with it and the same threshold can land on a different point of the accuracy–cost trade-off. Studies of uncertainty under dataset shift, including hidden-state probes, judge the uncertainty signal by its own ranking and calibration metrics [1], [2]; the closest decision-level precedent calibrates a single model's abstention threshold on one question-answering domain and tests it on others [3]; and LLM routers and cascades are evaluated through cost–quality curves on fixed benchmarks [4], [5], not as a function of a controlled, graded shift. We are not aware of a study that jointly measures how the accuracy–cost curve of a hidden-state cascade deforms as such a shift grows, accounts for the deployed loss in terms of the models, the probe and the threshold, and compares how many labels different recalibration strategies need to recover it.

The project addresses this gap with a controlled measurement study. Both models are run once on about 59,000 closed-book questions, and every quantity needed for routing (answers, correctness, hidden states, token log-probabilities) is stored. Shift is then constructed offline as a mixture of a source and a target distribution with a severity $\alpha$ that is set exactly, which turns a benchmark-to-benchmark comparison into a dose–response curve. On each mixture the routing curve is computed, the deployed loss is split by an exact accounting identity into capability, headroom, routing-efficiency and threshold-transport terms, and recalibration strategies are compared at fixed label budgets. The three research questions are:

- **RQ1 (frontier stability under shift).** How does the full accuracy–cost curve of the cascade change as query shift increases, beyond AUROC or accuracy at a single operating point?
- **RQ2 (failure attribution).** How much of the deployed loss is accounted for by changes in the two models' capability, by the room left for any router, by the probe's routing efficiency, and by transport error in the source-calibrated threshold; and does score miscalibration predict the transport component?
- **RQ3 (recovery efficiency).** When a frozen threshold becomes unreliable, how many labels do scheduled or drift-triggered recalibration need to recover a useful routing region, compared with leaving the threshold frozen?

Across all three questions two probe design factors are varied as controlled conditions: the representation (layer depth and token pooling, including a pre-generation prompt state) and the training target (small-model correctness versus the signed benefit of escalation).

---

## A. Overall System Architecture

The system has an online part, the cascade that answers a query, and an offline part, the evaluation loop that stresses the cascade with shift and repairs it. Because decoding is greedy, each stored answer is a fixed function of the question; numerical determinism across hardware is not assumed, and the stored outputs themselves are the record that every later experiment replays. The online part is therefore executed once per question on GPU, and every experiment afterwards is a CPU simulation over the stored arrays.

Figure 1 shows the online cascade for a single query; the table below lists every stage with its input, processing and output; Figure 2 shows the two-stage execution, in which generation runs once on GPU and every experiment is an offline simulation over the stored outputs.

![Figure 1. Online cascade. The small model answers every query; its answer is held while a probe on its hidden states produces an escalation score $v(x)$. Queries with $v(x) > t$ are re-answered by the large model; otherwise the held answer is returned.](figures/fig1_cascade.png){width=15.5cm}

**Input → Processing → Output.**

| Stage | Input | Processing | Output |
|---|---|---|---|
| 1. Question pool | Five public QA datasets | Loading, filtering, de-duplication, deterministic split assignment | Unified question table with gold answer aliases |
| 2. Small-model generation | Question $x$ | Qwen2.5-1.5B-Instruct, 5-shot chat prompt, greedy decoding | Answer $f_s(x)$, token log-probabilities, token counts |
| 3. Feature extraction | Prompt + generated answer tokens | Teacher-forced forward pass with all hidden states returned | $h_{\ell,\omega}(x)$ for 7 layers × 3 poolings |
| 4. Probe | $h_{\ell,\omega}(x)$ | Standardisation, L2-regularised logistic regression | Escalation score $v(x)$ |
| 5. Escalation rule | $v(x)$, threshold $t$ | Escalate iff $v(x) > t$ | Accept or escalate |
| 6. Large-model fallback | Question $x$ (escalated only) | Qwen2.5-7B-Instruct, same prompt and decoding | Answer $f_L(x)$ |
| 7. Final answer | Decision and answers | Return $f_L(x)$ if escalated, else $f_s(x)$ | Final answer $\hat y(x)$ |
| 8. Offline grading | Both answers, gold aliases | Normalisation and alias matching (C.1) | Correctness labels $s(x)$, $l(x)$ |
| 9. Offline evaluation | Stored $(s, l, v, h)$ per question | Mixture shift, routing curves, metrics, decomposition, recalibration, streaming | FDA, NRQ, TTR, SRE, recovery curves |

In the measurement study the large model is run on every question, not only on escalated ones, so that the outcome of escalation is known for any threshold. The cascade itself is then replayed exactly from the stored correctness labels.

![Figure 2. Execution and evaluation pipeline. Stage 1 runs both models once on every question and stores all routing-relevant outputs. Stage 2 fits the probe and source threshold, constructs graded mixture shift, and answers RQ1–RQ3; the recalibration arms of RQ3 feed a new threshold or refitted probe back into the cascade policy.](figures/fig2_evaluation.png){width=15.5cm}

All computation runs on the Kaggle free tier (2 × NVIDIA T4, 16 GB each). Models are loaded in `float16` because the T4 has no bf16 support; the 7B model is split across both GPUs with `device_map="auto"`. Generation is written in resumable shards of 2,000 questions, and outputs are saved once as versioned datasets and never regenerated. A run manifest records the model and tokenizer revisions (hub commit hashes), dataset revisions, library versions, dtype, device placement, prompt text and seeds.

---

## B. Dataset Description

### B.1 Sources and data type

The task is closed-book short-answer question answering: the model sees only the question, answers in a few words, and is graded automatically against gold answer aliases. All data are English natural-language questions (text) with short string answers.

| Dataset | Hugging Face ID (config) | Splits loaded | Question type | Gold field(s) | Role |
|---|---|---|---|---|---|
| TriviaQA [6] | `mandarjoshi/trivia_qa` (`rc.nocontext`) | train, validation | Trivia, written by enthusiasts | `answer.value` + `answer.aliases` | Family A source |
| NQ-Open [7], [8] | `google-research-datasets/nq_open` (`nq_open`) | train, validation | Real search-engine queries | `answer` (list) | Family A near target |
| SciQ [9] | `allenai/sciq` | train, validation, test | Crowdsourced science exam questions, created as multiple choice and asked here open-form | `correct_answer` | Family A domain target |
| HotpotQA [10] | `hotpotqa/hotpot_qa` (`distractor`) | validation, questions only | Multi-hop Wikipedia questions | `answer` | Family A far target |
| PopQA [11] | `akariasai/PopQA` | test | Templated entity questions over 16 relation types | `possible_answers` (JSON-encoded list) | Family B (source and targets) |

Family A varies the domain and phrasing of questions while keeping the answer format fixed. Family B is a popularity-associated shift: PopQA records the monthly Wikipedia page views of each question's subject entity (`s_pop`), and less popular entities are harder for parametric memory [11]. The bands differ in more than difficulty (their entities, relation mix and templates also change), so a relation-stratified variant that matches each band to the source relation mix is part of the core design. Dataset revisions, licences and the final list of retained question identifiers are written to a data manifest.

### B.2 Number of samples

| Family | Dataset | Split | Size | Use |
|---|---|---|---|---|
| A | TriviaQA train | probe-train | 16,000 | probe fitting |
| A | TriviaQA train (disjoint) | probe-validation | 4,000 | probe hyperparameters, layer/pooling selection |
| A | TriviaQA train (disjoint) | source calibration | 5,000 | choosing the source threshold $t_S$ |
| A | TriviaQA validation | source test | 5,000 | source side of every mixture and stream |
| A | NQ-Open (train ∪ validation) | label pool + test | 1,000 + 4,000 | near target |
| A | SciQ (all splits, after filtering) | label pool + test | 1,000 + 4,000 | domain target |
| A | HotpotQA validation (non yes/no) | label pool + test | 1,000 + 4,000 | far target |
| B | PopQA top 40% by popularity | probe-train / probe-validation / calibration / test | 3,000 / 500 / 1,000 / ≈1,207 | source |
| B | PopQA remaining 60%, three equal popularity bands T1 > T2 > T3 | label pool + test, per band | 500 + ≈2,353 | targets |

All sizes are counts of unique questions after preprocessing; PopQA counts are approximate because they are fractions of 14,267 questions less any duplicates removed. In total about 59,000 questions pass through both models. A fixed pilot subset of 500 questions per dataset is drawn only from probe-train and label-pool rows, so no pilot decision is informed by a calibration or test outcome.

### B.3 Features

**Raw fields used.** For every question: an identifier, the question text, the list of gold answer aliases, and the original split. For PopQA additionally the subject popularity `s_pop` (used to form bands) and the relation `prop` (used for the relation-stratified control). No passages, supporting facts or answer options are given to either model.

**Derived features (stored per question).**

| Feature | Symbol | Shape / type | Source |
|---|---|---|---|
| Small-model hidden states | $h_{\ell,\omega}(x)$ | 7 layers × 3 poolings × 1,536, fp16 (64,512 bytes per question, ≈3.8 GB in total) | Teacher-forced pass of Qwen2.5-1.5B (28 layers, width 1,536) |
| Layers | $\ell$ | $\{4, 8, 12, 16, 20, 24, 28\}$ | Index into the returned hidden-state tuple (0 = embeddings) |
| Poolings | $\omega$ | last prompt token; last answer token; mean over answer tokens | Same forward pass |
| Answer log-probabilities | $\ell^{\operatorname{mean}}_s$, $\ell^{\min}_s$ | mean and minimum token log-probability, float | Small model |
| Token counts | $n_{\text{prompt}}$, $n_s$, $n_L$ | integers | Both models |
| Small-model correctness | $s(x)$ | $\{0,1\}$ | Grader |
| Large-model correctness | $l(x)$ | $\{0,1\}$ | Grader |
| Joint outcome | $o(x) = (s,l)$ | one of $(1,1), (1,0), (0,1), (0,0)$ | Derived |

The joint outcome is the training target of the benefit probe: $(0,1)$ means escalation fixes an error and $(1,0)$ means escalation introduces one. Layer grids are pair-specific: for the optional replication pair the small model is Llama-3.2-1B-Instruct (16 layers, width 2,048) with the eight layers $\{2, 4, \dots, 16\}$, and the Qwen2.5-0.5B fallback (Section D.5, width 896) uses seven evenly spaced layers of its 24, so feature dimensions are set per model.

### B.4 Preprocessing

1. **Load** each dataset from the Hugging Face hub and map it to one schema (identifier, dataset, original split, question, answer aliases, popularity, relation). PopQA's `possible_answers` string is parsed as JSON. Alias lists are de-duplicated and rows without any gold answer are dropped.
2. **Remove questions that cannot be answered closed-book.** HotpotQA questions with a yes/no gold answer are dropped: without the supporting passages they are close to a coin flip and would inject label noise unrelated to knowledge. SciQ questions that only make sense with their multiple-choice options visible (containing "of the following", "of these", "following is/are" or "above") are dropped; 100 retained SciQ questions are checked manually to verify that the filter leaves answerable questions.
3. **Normalise question text** with the grader's normaliser (Unicode accent folding, lower-casing, deletion of periods and apostrophes, other punctuation to spaces, article removal, whitespace collapsing).
4. **De-duplicate** by normalised text within and across datasets. A question that appears in several datasets is kept only in the first of TriviaQA, PopQA, NQ-Open, SciQ, HotpotQA, so the source never shares a question with a target. Near-duplicates (token overlap ≥ 0.9) and subject entities shared between splits are audited on the retained rows and reported.
5. **Remove exemplar collisions.** The prompt uses five hand-written generic question–answer pairs that are not drawn from any dataset (Section C.1). Any dataset question whose normalised text equals an exemplar question is removed.
6. **Form PopQA bands.** Sort PopQA by `s_pop` (descending, ties by identifier). The top 40% is the source; the remaining 60% is cut into three equal-size bands T1 > T2 > T3.
7. **Assign splits deterministically.** Each pool is shuffled once with a generator seeded by a fixed master seed (20261005) and the pool name, and consecutive blocks are assigned to the splits of Section B.2. Unassigned questions are discarded before generation.
8. **Generate and extract features** for every assigned question with both models (Sections C.1–C.2).
9. **Grade offline** after generation (Section C.1), so that the grader can be audited and revised without re-running either model.
10. **Standardise features** per layer and pooling with the mean and standard deviation of the probe-training split only.

Public benchmarks may overlap the models' pre-training data. Using fixed models makes the comparisons reproducible, but unequal benchmark exposure across TriviaQA, PopQA and the target datasets may affect both absolute performance and the measured changes under shift; the findings are conditional on these model–dataset pairs.

---

## C. Proposed Model / Algorithm

### C.1 Small and large models, prompt and grader

The main pair is **Qwen2.5-1.5B-Instruct** ($f_s$) and **Qwen2.5-7B-Instruct** ($f_L$) [12]. A same-family pair shares a tokenizer and a training recipe, which reduces, without eliminating, differences other than scale; both fit on two T4 GPUs and neither is gated. **Llama-3.2-1B-Instruct → Llama-3.1-8B-Instruct** [13], [14] is an optional replication of the headline results. If the pilot shows too little headroom (gate G2, Section D.5), Qwen2.5-0.5B-Instruct replaces the small model.

**Prompt.** Each model's own chat template is used, with the system message *"Answer the question with a short answer only — a few words, no explanation."*, followed by five hand-written few-shot exemplars as alternating user and assistant turns, then the test question as the final user turn. The exemplars are: Which planet is known as the Red Planet? (Mars); Who wrote the novel Pride and Prejudice? (Jane Austen); In which year did the Berlin Wall fall? (1989); What is the chemical symbol for gold? (Au); Which river flows through Cairo? (The Nile). They are identical for every dataset and drawn from none of them, so the prompt does not favour the source by construction.

**Decoding.** Greedy decoding, `max_new_tokens = 32`, with `repetition_penalty = 1.0` and sampling parameters explicitly unset to override model defaults. The answer is the sequence of generated tokens up to end-of-sequence or the first token containing a newline, skipping leading whitespace tokens. An empty answer is graded incorrect.

**Grader.** The prediction is reduced to its first line; a leading answer prefix such as "Answer:" and wrapping quotes are removed; prediction and aliases are normalised as in Section B.4 step 3 and split on whitespace into words. The answer is correct if it exactly matches an alias (**exact rule**), or if an alias occurs in it as a contiguous whole-word span, the prediction is at most five words longer than that alias, the extra words contain no negation or alternative marker (*not, no, never, or, nor, neither, either*) and the raw prediction contains no list separator (comma, slash, semicolon) outside the alias (**containment rule**). The containment rule accepts "the river Nile" for "Nile" while rejecting "not Mars" and "Paris or London". Grading produces $s(x)$ and $l(x)$ and flags answers on which the two rules disagree.

### C.2 Hidden-state feature extractor

After generation, one teacher-forced forward pass of $f_s$ is run over the prompt tokens followed by the generated answer tokens, with all hidden states returned. With $p$ prompt tokens and $a$ answer tokens at positions $p, \dots, p+a-1$, three poolings are taken at each of the seven layers:

- **last prompt token**: the state at position $p-1$ (the end of the assistant header), before any answer token. It is a pre-generation signal that a router could compute before the small model answers;
- **last answer token**: the state at position $p+a-1$;
- **answer mean**: the mean of the states at positions $p$ to $p+a-1$.

The same pass yields the log-probability of each answer token: answer token $m = 0, \dots, a-1$ sits at position $p+m$ and is scored by the logits at position $p+m-1$. The mean and minimum over the $a$ tokens are stored. For an empty answer ($a = 0$) both answer poolings fall back to the last prompt token, the log-probability statistics are undefined, and the row is flagged; the log-probability baselines then assign it the maximum escalation score.

*Why hidden states.* Internal activations encode whether a model's own answer is likely to be correct, often more reliably than its output probabilities [15], [16], [17]. They come from the small model's own computation; in this implementation they cost one additional teacher-forced pass, which is included in the cost reporting (C.4). Because probe robustness under shift depends on layer and pooling [1], both are varied rather than fixed.

### C.3 Probes

Let $\mathbf{z} \in \mathbb{R}^{d}$ be the standardised feature for one $(\ell,\omega)$, with $d = 1{,}536$.

**Correctness probe.** A binary L2-regularised logistic regression estimates $P\left(s=1 \;\middle|\; \mathbf{z}\right)$:
$$\hat g(\mathbf{z}) = \sigma(\mathbf{w}^\top \mathbf{z} + b), \qquad \min_{\mathbf{w},b}\ \sum_{i} \text{CE}\big(s_i, \hat g(\mathbf{z}_i)\big) + \frac{1}{2C}\lVert \mathbf{w}\rVert_2^2,$$
and the escalation score is $v(x) = 1 - \hat g(\mathbf{z})$, the estimated probability that the small model is wrong.

**Benefit probe.** A four-class multinomial logistic regression over the joint outcome $c \in \{(1,1),(1,0),(0,1),(0,0)\}$, with the same penalty, gives

$$\hat p_c(\mathbf{z}) = \frac{\exp(\mathbf{w}_c^\top \mathbf{z} + b_c)}{\sum_{c'} \exp(\mathbf{w}_{c'}^\top \mathbf{z} + b_{c'})}.$$

The escalation score is
$$v(x) = \hat p_{01}(\mathbf{z}) - \hat p_{10}(\mathbf{z}) \approx \mathbb{E}\left[\, l - s \;\middle|\; \mathbf{z} \,\right],$$
the expected change in correctness if the query is escalated.

*Why a benefit target.* A low correctness score says the small model is likely wrong, not that the large model is likely right; when both fail, escalation costs money and gains nothing, and when only the small model is right, escalation introduces an error. Cascade deferral theory shows that the optimal rule depends on the paired outcome of both models and that confidence-based deferral can fail, for example under distribution shift [18], [19]. The benefit probe needs no extra GPU time because both models answer every question in this study. Escalating $x$ changes utility (C.4) by $l(x) - s(x) - \lambda$, so the Bayes-optimal rule is
$$\text{escalate } x \iff P\left(s{=}0, l{=}1 \;\middle|\; \mathbf{z}\right) - P\left(s{=}1, l{=}0 \;\middle|\; \mathbf{z}\right) > \lambda,$$
a threshold fixed by the cost alone. If the benefit probe stays calibrated on the target distribution, the threshold $\lambda$ remains correct there without re-tuning.

*Why logistic regression.* It is cheap enough for the full grid of 7 layers × 3 poolings × 2 targets × 5 seeds, convex and therefore reproducible, outputs probabilities directly, and is the standard probe in prior work [1], [16]. A one-hidden-layer MLP is a secondary probe (extended scope).

*Baselines without hidden states.* The mean and minimum token log-probability of the small model's answer, used as escalation scores ($v = -\ell^{\operatorname{mean}}_s$ or $v = -\ell^{\min}_s$). They are the output-confidence signals that hidden-state probes claim to improve on. Semantic entropy from five samples per query [20] is a stretch baseline.

### C.4 Cascade policy, cost and utility

For a query $x \sim P$ the cascade with threshold $t$ escalates iff $v(x) > t$ (strict inequality), and its correctness is
$$a_t(x) = \begin{cases} l(x) & v(x) > t \\ s(x) & \text{otherwise.} \end{cases}$$
Accuracy and escalation rate are $A(t;P) = \mathbb{E}_P[a_t(x)]$ and $r(t;P) = P(v(x) > t)$. Let $a_s, a_L$ be the stand-alone accuracies on $P$, and $p_{01} = P(s{=}0,l{=}1)$, $p_{10} = P(s{=}1,l{=}0)$.

The primary cost axis is the escalation rate. A cascade always runs the small model, so with per-query costs $c_s, c_L$ the normalised cost $c_s/c_L + r$ is affine in $r$. Parameter-count × token-count costs are reported as a secondary proxy, and the measured overheads of feature extraction and probing, prompt prefill, answer length and latency are reported separately.

**Utility mode (primary).** The threshold maximises
$$U_\lambda(t;P) = A(t;P) - \lambda\, r(t;P),$$
where $\lambda$ is the price of one escalation in accuracy units. Escalating a query raises expected utility only if the probability that escalation fixes an error exceeds the probability that it introduces one by more than $\lambda$, i.e. $P(s{=}0,l{=}1) - P(s{=}1,l{=}0) > \lambda$ for that query. Headline $\lambda = 0.2$; sweep $\lambda \in \{0.05, 0.1, 0.2, 0.3, 0.5\}$, both fixed in advance.

**Budget mode (secondary).** Escalate a fixed fraction $B \in \{0.2, 0.4\}$ of traffic.

*Why a utility formulation.* Accuracy alone ignores cost and is not monotone in the escalation rate: whenever $p_{10} > 0$, escalating more can lower accuracy, and a router that escalates only beneficial queries can beat both stand-alone models. A linear utility gives every distribution a well-defined optimal threshold, measures threshold regret in the same units, and has closed-form trivial and oracle references (C.6).

### C.5 Threshold calibration

The source threshold is fitted once on the source calibration split. In utility mode,
$$t_S = \arg\max_t U_\lambda(t; \mathcal{D}_{\text{cal}}),$$
searched over all achievable cuts (midpoints between consecutive distinct scores, plus $\pm\infty$ for the never- and always-escalate policies), with ties in utility resolved towards the lower escalation rate. In budget mode $t_S^B$ is the $(1-B)$-quantile of $v$ on $\mathcal{D}_{\text{cal}}$ (linear interpolation); because of the strict inequality, tied scores can make the exact budget unattainable, so the realised rate on $\mathcal{D}_{\text{cal}}$ is reported with every budget-mode result. Using a split disjoint from probe training prevents the threshold from inheriting the probe's in-sample overconfidence.

### C.6 Routing curve and reference curves

The **routing curve** $A_P(r)$, called the frontier for brevity, is the accuracy obtained by escalating the top-$r$ fraction of queries ranked by $v$, with exact ties broken by a fixed random order. It generalises the risk–coverage curve of selective classification [21] to two models. It is the score-ordered threshold path, not necessarily a Pareto frontier: where the next queries in score order are ones that escalation breaks, the curve decreases. Every threshold lands on a point of this curve, so the curve depends on the score ordering and the joint outcomes but not on the threshold, while the threshold decides only which point is used. This separates RQ1 (the curve) from threshold transport (the point). Metrics integrate the curve with the trapezoid rule on a 1,001-point grid of escalation rates, and the exact piecewise curve over all $n+1$ achievable rates is used to check that the grid resolution does not change any reported value beyond its third decimal. The reference curves on the same distribution are:
$$A^{\text{rand}}(r) = a_s + r\,(a_L - a_s), \qquad A^{\text{orc}}(r) = a_s + \min(r, p_{01}) - \max\big(0,\, r - (1 - p_{10})\big),$$
$$U^{\text{triv}}_\lambda = \max(a_s,\; a_L - \lambda), \qquad U^{\text{orc}}_\lambda = a_s + (1-\lambda)\,p_{01} \quad (0 < \lambda < 1).$$
The oracle escalates the queries that escalation fixes first and those it breaks last. Because utility is linear in $r$, no random mixture of the trivial policies beats the better endpoint, so beating $U^{\text{triv}}$ is sufficient to beat random routing at the same escalation rate (the converse does not hold). The oracle is an upper bound: for the same paired outcomes, no router achieves higher accuracy at a given escalation rate, and none exceeds $U^{\text{orc}}_\lambda$. Random routing is a reference point, not a lower bound; a poor router can fall below it.

### C.7 Shift construction and measured severity

For a source $P_S$ and target $P_T$ the test distribution at severity $\alpha$ is the mixture
$$P_\alpha = (1-\alpha)\,P_S + \alpha\,P_T, \qquad \alpha \in \{0, 0.1, \dots, 1\}.$$
For fixed endpoints the total-variation distance between $P_\alpha$ and $P_S$ is $\alpha$ times that between $P_T$ and $P_S$, so severity is monotone by construction. Each mixture is a fixed set of 3,000 queries in Family A and 1,200 in Family B, drawn without replacement from the source-test and target-test pools: for each seed one permutation of each pool is drawn and severity $\alpha$ takes the first $(1-\alpha)n$ source and first $\alpha n$ target queries, so neighbouring severities share queries and their differences have lower variance. Family A has three sweeps (NQ-Open, SciQ, HotpotQA); Family B has one sweep per band (T1, T2, T3), each run both as drawn and in the relation-stratified variant, and is also reported on the unmixed bands as natural severity steps.

*Why mixtures.* Two fixed benchmarks give one point with an unknown amount of shift; a mixture gives a controlled, monotone severity, and $\alpha = 0$ reproduces the in-distribution setting exactly.

**Measured severity.** Because $\alpha = 1$ means different amounts of shift for different targets, a common descriptive axis is needed. A logistic domain classifier on PCA-reduced hidden states (50 components, headline layer and pooling) separates the source calibration split, which is disjoint from every mixture, from $P_\alpha$. Its 5-fold cross-validated AUROC, with folds grouped by question identifier and PCA and scaling fitted inside each training fold, is the severity $S(\alpha)$. It is specific to the chosen features rather than a universal distance, can fall slightly below 0.5 in finite samples, and is used only for plotting, never to select a router, threshold or target.

### C.8 Failure decomposition (RQ2)

Fix $\lambda$ and write $U(\cdot)$ for $U_\lambda(\cdot)$. Three quantities are kept distinct:

- the **population optimum** $U^{\text{opt}}(\alpha) = \max_t U(t;P_\alpha)$, the estimand;
- the **empirical maximum** $\hat U^{\max}(\alpha)$, the largest utility over all achievable cuts on the evaluation mixture itself. It is a descriptive upper benchmark: it can never be below the utility of any fixed threshold on the same queries, and it is optimistic in small samples;
- the **cross-fitted adaptation utility** $\tilde U^{\text{cf}}(\alpha)$: the mixture is split at random into halves, a threshold is learned on each half and evaluated on the other, and the result is averaged over five random half-splits. It is the held-out performance of a finite-sample re-tuning procedure, not a maximum.

The **threshold transfer regret** is $\text{TTR}(\alpha) = \hat U^{\max}(\alpha) - U(t_S;P_\alpha) \ge 0$. The **held-out adaptation gain** $\text{AG}(\alpha) = \tilde U^{\text{cf}}(\alpha) - U(t_S;P_\alpha)$ can take either sign and is reported as computed, never clipped. With the headroom $H(\alpha) = U^{\text{orc}}(\alpha) - U^{\text{triv}}(\alpha)$ and the routing efficiency
$$Q(\alpha) = \hat U^{\max}(\alpha) - U^{\text{triv}}(\alpha) \ge 0, \qquad \eta(\alpha) = \frac{Q(\alpha)}{H(\alpha)} \in [0, 1]$$
(the empirical maximum includes $t = \pm\infty$, which give both trivial policies), the deployed loss $L(\alpha) = U(t_S;P_0) - U(t_S;P_\alpha)$ satisfies the exact accounting identity
$$L(\alpha) = \Delta_{\text{cap}}(\alpha) + \Delta_{\text{head}}(\alpha) + \Delta_{\text{eff}}(\alpha) + \Delta_{\text{trans}}(\alpha),$$
with
$$\Delta_{\text{cap}} = U^{\text{triv}}(0) - U^{\text{triv}}(\alpha), \qquad \Delta_{\text{head}} = \big(H(0)-H(\alpha)\big)\,\eta(0),$$
$$\Delta_{\text{eff}} = H(\alpha)\,\big(\eta(0)-\eta(\alpha)\big), \qquad \Delta_{\text{trans}} = \text{TTR}(\alpha) - \text{TTR}(0).$$
The identity follows from $U(t_S;P_\alpha) = U^{\text{triv}}(\alpha) + \eta(\alpha)H(\alpha) - \text{TTR}(\alpha)$ at both severities. *Capability* is the change in what the better single policy achieves, which no router can repair. *Headroom* is the change in the room any router has, which depends on how often the two models fail on different questions. *Routing efficiency* is the change in the fraction of that room the probe captures with its best threshold. *Transport* is the loss from the source threshold landing on the wrong point of the routing curve; it is the only term that threshold recalibration can recover, while refitting the probe can also change routing efficiency, so the decomposition indicates how much each kind of repair could at most recover.

The split between headroom and routing efficiency depends on the order in which $H$ and $\eta$ are changed. The headline uses the Shapley average [22] of the two orders:
$$\Delta^{\text{Sh}}_{\text{head}} = \tfrac12\,(H_0 - H_\alpha)(\eta_0 + \eta_\alpha), \qquad \Delta^{\text{Sh}}_{\text{eff}} = \tfrac12\,(H_0 + H_\alpha)(\eta_0 - \eta_\alpha),$$
which sum to $\eta_0 H_0 - \eta_\alpha H_\alpha = Q(0) - Q(\alpha)$ exactly; both orders are reported in the appendix. The decomposition is an accounting of the loss, not a causal identification. Routing efficiency depends on the mix of joint outcomes as well as on the probe's ordering, so it is complemented by outcome-pair AUROCs (Section E.1), which compare only queries of two outcome classes and do not depend on their proportions. Miscalibration is not a separate accounting term, because for a fixed ordering the whole loss of a threshold rule is contained in TTR. Calibration error and score shift are tested as predictors of TTR, not assumed to be its cause: a correctness probe can stay calibrated while the large model's conditional accuracy changes.

$Q(\alpha)$, the routing gain of the best threshold over the better trivial policy, is defined even when $H(\alpha) = 0$. If $H = 0$ at either severity (the oracle cannot beat the better trivial policy), $\eta$ is undefined, the headroom/efficiency split is not reported, and only the combined term $\Delta_{\text{head}} + \Delta_{\text{eff}} = Q(0) - Q(\alpha)$ is reported; the rest of the identity is unchanged.

### C.9 Recalibration arms (RQ3)

For each severity, an **adaptation sample** of 1,000 queries (Family A) or 500 queries (Family B) is drawn with the mixture proportions $(1-\alpha, \alpha)$ from the source calibration split and the target label pool, so it is a sample of $P_\alpha$ that is disjoint from the evaluation mixture. Arms R1 and R2 see it unlabelled. For arms R3–R5 a **label budget** $k$ is the number of adaptation-sample queries whose graded outcome pair $(s, l)$ is revealed. Source queries among them already carry labels from $\mathcal{D}_{\text{cal}}$; target queries require a newly acquired label, which costs one large-model call plus grading against gold aliases. Both $k$ and the number of newly acquired labels (about $\alpha k$) are reported. Budgets are $k \in \{10, 25, 50, 100, 250, 500, 1000\}$, capped at the adaptation-sample size (at most 500 in Family B), with 20 random label draws per $k$.

| Arm | Labels | Rule |
|---|---|---|
| R0 Frozen | 0 | keep $t_S$ |
| R1 Quantile-preserve | 0 | $t$ = the $(1-r_S)$-quantile of $v$ on the unlabelled adaptation sample, where $r_S = r(t_S;\mathcal{D}_{\text{cal}})$ |
| R2 Importance-weighted | 0 | re-tune $t$ on $\mathcal{D}_{\text{cal}}$ with density-ratio weights $w(x)$ (below) |
| R3 Threshold re-tune | $k$ | $t = \arg\max_t U$ on the $k$ labelled queries (*adaptation-only*), or on $\mathcal{D}_{\text{cal}}$ together with the $k$ labelled target queries (*pooled*) |
| R4 Benefit recalibration | $k$ | isotonic map $m: v \mapsto \mathbb{E}\left[\, l-s \;\middle|\; v \,\right]$ fitted on the pooled data; escalate iff $m(v) > \lambda$ |
| R5 Probe refit | $k$ | refit the probe on probe-train plus a fit half of the $k$ labelled queries; tune $t$ with that fixed probe on held-out calibration data (below) |
| R6 Conformal risk control | $k$ | stretch goal [23], only with a loss shown to be monotone in the threshold |

In the pooled variants a source query drawn into the budget is already part of $\mathcal{D}_{\text{cal}}$ and is not counted twice, and the newly labelled target queries are up-weighted so that they carry the same total weight as $\mathcal{D}_{\text{cal}}$.

In R2 a logistic domain classifier on PCA-reduced features estimates $\hat p(x) = P\left(D{=}1 \;\middle|\; x\right)$, where $D = 1$ marks the unlabelled adaptation sample and $D = 0$ the source calibration split. The density-ratio weight is
$$w(x) = \frac{\hat p(x)}{1 - \hat p(x)} \cdot \frac{n_{\text{cal}}}{n_{\text{adapt}}},$$
clipped at its 99th percentile. The classifier is cross-fitted (each weight comes from a model not trained on that query), PCA and scaling are fitted inside training folds, and the effective sample size $(\sum w)^2 / \sum w^2$ and the overlap of $\hat p$ between groups are reported. This is the covariate-shift weighting of Tibshirani et al. [24]; it assumes that the conditional distribution of outcomes given the features is unchanged, an assumption that lossy PCA features and clipping do not guarantee and that the results test rather than presume.

R4's isotonic map is monotone, so it preserves the score ordering: it repairs threshold placement and the calibration that the rule "escalate iff $m(v) > \lambda$" relies on, but it cannot repair ordering. Scores outside the fitted range are mapped to the nearest boundary value, and tied scores share one fitted value. Whether isotonic recalibration [25] works with only 10 or 25 labels is treated as an empirical question.

R5 must never tune a threshold on a query its probe was trained on. The $k$ labelled queries are split at random into a *fit* half ($\lceil k/2 \rceil$ queries) and a *calibration* half. The probe is refitted once on probe-train plus the fit half and is not refitted again. Its threshold is then tuned on that fixed probe's scores over $\mathcal{D}_{\text{cal}}$, with every source query of the fit half removed, together with the calibration half (target queries up-weighted as above). At $\alpha = 0$ all $k$ queries come from $\mathcal{D}_{\text{cal}}$, so the fit half is removed from the threshold set and the separation still holds. The whole budget $k$ is charged, and its newly acquired target labels are counted as for the other arms. Class support is checked rather than assumed: the observed count of each joint-outcome class in every refit is reported, and a class absent from the training data (possible for the harmful class $(1,0)$, since gate G2 does not require $p_{10} > 0$) is assigned probability zero, so that $\hat p_{10} = 0$ in the benefit score.

*Why these arms.* They are ordered by the information they use: nothing (R0), unlabelled traffic (R1, R2), and labels used to move the threshold (R3), recalibrate the scores (R4) or retrain the probe (R5). This shows which component needs repair and at what label cost.

### C.10 Streaming drift detection

Streams are evaluated **prequentially**: each query is answered under the threshold in force when it arrives and is scored with its own stored outcome before its label can influence any update, so every query is used at most once in a stream and adaptation never sees the label of a query before that query has been scored.

- **Streams.** A stream interleaves queries drawn without replacement from the source-test and target-test pools. The number of target queries in each block of 100 steps is fixed by the schedule (the block's mean $\alpha_i$ times 100, rounded), and their positions within the block are random. In Family A streams are 7,000 queries long: *abrupt* ($\alpha$ jumps from 0 to $\alpha_1 \in \{0.5, 1\}$ at step 3,000) and *gradual* ($\alpha$ rises linearly from 0 to 1 between steps 2,000 and 6,000). In Family B streams are 3,000 queries long, with the abrupt change to $\alpha_1 = 1$ at step 1,000 and the gradual ramp between steps 400 and 1,800. These lengths keep every query identity within the pool sizes. Each schedule is run with 20 random stream orders. A *recurring* schedule (blocks alternating between source and target) is extended scope.
- **Scheduled policy.** After every $M$ queries, labels are requested for the next $k$ queries served; once the $k$-th of them has been scored, the threshold is recalibrated with R3 or R4 on those labels and takes effect from the following query. The grid is $M \in \{500, 1{,}000\}$ and $k \in \{25, 100\}$.
- **Drift-triggered policy.** Two label-free detectors monitor the score stream $v_1, v_2, \dots$ [26]. Every 50 queries, a two-sample Kolmogorov–Smirnov test compares the most recent window of 500 scores with the reference distribution $F_{\text{ref}}$,
$$D = \text{sup}_u \left|\hat F_{\text{win}}(u) - F_{\text{ref}}(u)\right|,$$
and after every query a two-sided CUSUM [27] tracks the mean of the standardised score $u_i = (v_i - \mu_{\text{ref}})/\sigma_{\text{ref}}$:
$$G^{\text{+}}_i = \max(0,\, G^{\text{+}}_{i-1} + u_i - \kappa), \qquad G^{\text{−}}_i = \max(0,\, G^{\text{−}}_{i-1} - u_i - \kappa),$$
signalling when $\max(G^{\text{+}}_i, G^{\text{−}}_i) > h$. An alarm from either detector requests labels for the next $k$ queries, after which the threshold is recalibrated as in the scheduled policy. The reference (distribution, mean and standard deviation) is initially $\mathcal{D}_{\text{cal}}$ and is reset after each update to the scores of the 500 queries served since the update; the detectors stay silent from the alarm until that new reference window is complete, and the CUSUM statistics restart at zero.

The KS level, $\kappa$ and $h$ are calibrated jointly, before any target stream is generated, so that the combined "either detector" false-alarm rate is at most one per 10,000 queries on source-only streams resampled from $\mathcal{D}_{\text{cal}}$ (no labels are involved). The achieved rate is then validated on no-drift streams that use every source-test query exactly once: 5,000 queries in Family A and about 1,207 in Family B, each in 20 random orders. The rate is reported as alarms per 10,000 queries of exposure, which does not require a 10,000-query stream. Because the 20 orders reuse the same queries and detector windows overlap, the orders are dependent replicates: the spread across orders is reported, and a Poisson interval on the pooled count is given only as an approximation.

*Why KS and CUSUM.* Both are label-free and monitor the quantity the threshold depends on, the score distribution. KS reacts to any change in its shape; CUSUM reacts quickly to persistent mean shifts. Two-sample tests on model outputs were among the most reliable detectors in the settings compared by Rabanser et al. [26]. Score monitoring has known blind spots: a change in the large model's conditional accuracy can leave the scores unchanged, and not every score change lowers utility. The streaming results measure how often these cases occur rather than assume them away.

---

## D. Training & Testing Strategy

### D.1 Data split

| Split | Family A | Family B | Used for | Never used for |
|---|---|---|---|---|
| Probe-train | 16,000 TriviaQA train | 3,000 PopQA source | fitting probe weights, feature standardisation; included in every R5 refit | thresholds, evaluation |
| Probe-validation | 4,000 TriviaQA train | 500 PopQA source | L2 strength, layer/pooling selection | thresholds, evaluation |
| Source calibration | 5,000 TriviaQA train | 1,000 PopQA source | $t_S$, R1 reference rate, R2 weights, source side of adaptation samples, detector calibration, severity reference | probe fitting (except R5's fit half, which is then excluded from R5's threshold tuning), evaluation |
| Source test | 5,000 TriviaQA validation | ≈1,207 PopQA source | source side of mixtures and streams | any fitting before scoring |
| Target label pool | 1,000 per target | 500 per band | target side of adaptation samples (RQ3) | evaluation |
| Target test | 4,000 per target | ≈2,353 per band | target side of mixtures and streams | any fitting before scoring |

The source probe never sees a calibration or test question. The one exception is R5's refit (Section C.9), which may train on source-calibration rows drawn into its fit half; those rows are then excluded from R5's threshold-calibration set, so no threshold is ever tuned on a question its probe was trained on. In the static analyses, evaluation queries are never used for fitting. In the streams, a test query's label is used for recalibration only after that query has been scored, and every query appears at most once per stream. No target-test outcome informs any confirmatory choice. The pilot's feasibility and grader checks use target label-pool rows only, and their decisions are frozen before full generation (Section D.5).

### D.2 Validation approach

**Probe validation.** Each probe is trained on probe-train and evaluated on the disjoint probe-validation split, which is used for all model selection (D.3).

**Seeds.** Five seeds (0–4) vary the mixture draws, the label draws and the probe fitting (subsample order and MLP initialisation). The question-to-split assignment is fixed by the master seed so that generation runs once. Because all seeds re-use the same pools, the spread across seeds measures the variability of the procedure, not of dataset sampling; it is reported alongside, not instead of, the bootstrap intervals.

**Optimum versus adaptation.** TTR and the decomposition use the empirical maximum $\hat U^{\max}$ on 3,000 (Family A) or 1,200 (Family B) queries, a descriptive benchmark whose small-sample optimism is reported by comparing it with the cross-fitted adaptation utility $\tilde U^{\text{cf}}$. The held-out adaptation gain AG (Section C.8) is the corresponding policy comparison and may be negative.

**Bootstrap.** Every static metric is given a 95% percentile interval from 1,000 bootstrap resamples [28]. These intervals are conditional on the fitted probe and on $t_S$, which are held fixed; they do not cover the variability of data splitting, probe fitting or generation. Resampling is stratified so that each resample keeps the mixture's exact source and target counts. Comparisons on the same queries (for example benefit versus correctness probe, or neighbouring severities, which share queries) use the same resampled identities. Quantities that involve re-tuning a threshold (AG, R3, R4) re-tune it inside each resample. For R5, whose refit is too costly to repeat inside every resample, the reported quantity is the mean utility over the 20 label draws, with each draw's refitted probe and threshold held fixed. Its 95% interval comes from a two-level bootstrap of that mean: each of 1,000 resamples redraws the evaluation queries (shared by all draws) and, independently, resamples the 20 label draws with replacement, and the interval is the 2.5th–97.5th percentile of the resampled means. The spread of the 20 individual draws is reported separately as the variability across refits; it is not a confidence interval for the mean.

**Grader validation.** In the pilot, 50 random answers per dataset are hand-labelled, which gives a coarse check with a Wilson 95% interval rather than a precise guarantee. In the final run two samples are labelled and reported separately: a random sample of 100 answers per dataset and model, which gives an unbiased estimate of grader accuracy, and every answer on which the exact and containment rules disagree, which characterises the containment rule's errors. Both false positives and false negatives are counted, with specific checks for negated answers and multiple guesses. The headline results are re-run with exact-match-only grading as a sensitivity check.

### D.3 Parameter tuning

All tuning uses source data only.

1. **L2 strength.** The inverse regularisation $C$ is chosen from $\{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1, 10\}$ by log-loss on probe-validation, separately for each layer, pooling and target. Log-loss is used rather than AUROC because the benefit rule relies on calibrated probabilities.
2. **Layer and pooling.** All layer × pooling configurations of the pair-specific grid are trained and reported. The headline configuration for each target is the one with the highest probe-validation AUROC for its own positive class (small-model error for the correctness probe; the event $(s,l) = (0,1)$ for the benefit probe). This rule is fixed in advance and target data are never used for selection.
3. **Threshold.** $t_S$ is tuned on the source calibration split for each $\lambda$ and $B$ (Section C.5).
4. **Operating grid.** $\lambda \in \{0.05, 0.1, 0.2, 0.3, 0.5\}$ with headline 0.2, $B \in \{0.2, 0.4\}$, $\alpha \in \{0, 0.1, \dots, 1\}$, $k \in \{10, \dots, 1000\}$ and the stream parameters of Section C.10 are fixed before any result is seen.
5. **Recalibration arms** have no free parameters beyond those stated in C.9, and R5 reuses the selected $C$ and configuration without re-selection.

### D.4 Procedure

The study runs in phases: foundations (data, grader, metrics tested on synthetic data with the exact output schema), a pilot of 500 questions per dataset, full generation, probe training, RQ1/RQ2 sweeps, and RQ3. About 59,000 questions imply roughly 118,500 generations and 59,000 extraction passes; the planning estimate of about 7 GPU-hours for the main pair is replaced by the throughput, answer lengths and extraction time measured in the pilot, and both GPU-hours and two-GPU wall time are reported. Work is tiered: the core consists of the Qwen pair, both shift families including the relation-stratified PopQA control, the probe factors, RQ1, RQ2, arms R0–R5 and the abrupt and gradual streams; the Llama replication, the MLP probe and the recurring stream are extended scope; semantic entropy, conformal risk control and any additional target are stretch goals.

### D.5 Pilot gates

The pilot uses only probe-train and label-pool rows (Section B.2). Every gate decision and any fallback taken is recorded in the configuration before full generation starts, and the confirmatory targets and severities are frozen at that point.

| Gate | Criterion | Fallback |
|---|---|---|
| G1 grader | ≥ 95% agreement on the pilot's random audit (Wilson interval reported) | refine normalisation and alias handling; drop SciQ if below 90% |
| G2 headroom | on source, $p_{01} \ge 0.10$ and $a_L - a_s \ge 0.10$ | use Qwen2.5-0.5B-Instruct as the small model |
| G3 probe | best-layer in-distribution AUROC ≥ 0.75 | more training data, MLP probe, or PCA with a stronger penalty |
| G4 shift present | on pilot features, source-versus-target domain-classifier AUROC ≥ 0.6 for each target | keep the target and report it as a weak-shift condition |

G4 depends only on features, never on routing outcomes, so no target is replaced because of its TTR. Null results on frozen targets are reported. Any target added later is labelled exploratory and analysed separately.

### D.6 Pre-registered hypotheses

- **H1.** Under the popularity-associated shift the loss is accounted for mainly by the capability and headroom terms; under domain shift mainly by the routing-efficiency and transport terms.
- **H2.** The drop in probe AUROC under-predicts deployed loss; TTR grows with $\alpha$ even where the AUROC change is not significant.
- **H3.** Middle-layer, answer-mean probes lose less routing efficiency than last-layer, last-token probes, building on the robustness findings of Stacey et al. [1], and post-generation states transport better than the pre-generation prompt state.
- **H4.** At comparable in-distribution AUROC, the benefit probe has lower TTR than the correctness probe.
- **H5.** The label-free arms recover a substantial part of TTR at $k = 0$; threshold re-tuning reaches $k_{90}$ at $k \le 100$, while probe refitting needs an order of magnitude more labels.
- **H6.** Drift-triggered recalibration matches the regret of scheduled recalibration with fewer labels.

---

## E. Evaluation Metrics

Metrics are reported at three levels: the probe as a classifier, the cascade as a system, and the recalibration policy. All static metrics are computed on each mixture $P_\alpha$ with the intervals of Section D.2.

### E.1 Probe-level classification metrics

**AUROC.** For a set $Q_1$ of positive and $Q_0$ of negative queries,
$$\text{AUROC} = \Pr\big(v(x) > v(x')\big) + \tfrac12 \Pr\big(v(x) = v(x')\big), \qquad x \in Q_1,\ x' \in Q_0.$$
For the correctness probe the positive class is small-model error ($s = 0$); for the benefit probe it is "escalation helps" ($s = 0, l = 1$). Both probes are also scored on the "escalation helps" class for a like-for-like comparison. AUROC is threshold-free and insensitive to class balance, which makes it a good measure of ordering quality, but it is invariant to any monotone transformation of the scores: a uniform shift of all scores leaves AUROC unchanged while moving every query across a fixed threshold, so AUROC alone cannot detect threshold transport (hypothesis H2).

**Outcome-pair AUROCs.** To separate ordering from changes in outcome composition, AUROC is also computed between pairs of joint-outcome classes, in particular "escalation helps" $(0,1)$ versus "escalation hurts" $(1,0)$, and $(0,1)$ versus each neutral class $(1,1)$ and $(0,0)$. Each compares only queries of two classes and so does not depend on their proportions.

**Precision, recall and F1 of the escalation decision.** At the deployed threshold, with "escalation helps" as the positive class and $n(\cdot)$ the number of queries satisfying its argument, $\text{TP} = n(v > t,\ s = 0,\ l = 1)$:
$$\text{Precision} = \frac{\text{TP}}{n(v > t)}, \qquad \text{Recall} = \frac{\text{TP}}{n(s = 0,\ l = 1)}, \qquad F_1 = \frac{2\,\text{Precision}\cdot\text{Recall}}{\text{Precision} + \text{Recall}}.$$
Precision is the fraction of paid escalations that fix an error and recall the fraction of fixable errors that are caught. The harmful-escalation rate $n(v > t,\ s = 1,\ l = 0) / n(v > t)$ is reported alongside, because escalation that breaks a correct answer is central to the cascade's value. These metrics are threshold-dependent and therefore show what the shifted threshold actually does, unlike AUROC; since the positive class is a minority (around $p_{01}$), plain decision accuracy would be dominated by the negatives and is not used for the probe.

**Brier score.** For the correctness probe $\text{BS} = \frac1n \sum_i (\hat g_i - s_i)^2$; for the benefit probe the multiclass form $\frac1n \sum_i \sum_c (\hat p_{c,i} - \mathbb{1}[o_i = c])^2$ [29]. It is a proper scoring rule that rewards ordering and calibration jointly.

**Expected calibration error.** With $M = 15$ equal-width bins $B_m$ of the predicted probability [25],
$$\text{ECE} = \sum_{m=1}^{M} \frac{\left|B_m\right|}{n}\,\left|\,\overline{y}(B_m) - \overline{p}(B_m)\,\right|,$$
where $\overline{y}$ is the observed frequency and $\overline{p}$ the mean prediction in the bin. For the benefit probe the same formula is applied to $v$ against the realised $l - s$ on $[-1, 1]$, which measures the calibration that the rule "escalate iff $v > \lambda$" depends on. ECE is tracked against $\alpha$ and tested as a predictor of TTR.

### E.2 System-level metrics

**Cascade accuracy, escalation rate and utility.** $A(t;P_\alpha)$, $r(t;P_\alpha)$, normalised cost $c_s/c_L + r$ and $U_\lambda(t;P_\alpha)$ at the deployed threshold, together with $a_s$, $a_L$, $p_{01}$ and $p_{10}$. Accuracy alone is insufficient: it ignores cost, can fall as escalation increases when $p_{10} > 0$, and at a single operating point confounds ordering with threshold placement.

**Frontier Deformation Area (RQ1).** Signed, in accuracy units, positive meaning degradation:
$$\text{FDA}(\alpha) = \int_0^1 \big[A_0(r) - A_\alpha(r)\big]\,dr,$$
also reported on $r \in [0, 0.5]$, the practically relevant budget range. Because improvements in one region can cancel losses in another, FDA is always reported together with its loss and gain parts, $\int_0^1 \max\big(0, A_0(r) - A_\alpha(r)\big)\,dr$ and $\int_0^1 \max\big(0, A_\alpha(r) - A_0(r)\big)\,dr$, and with the curves themselves.

**Normalised Routing Quality.** 0 for random routing and 1 for the oracle, on the same distribution:
$$\text{NRQ}(\alpha) = \frac{\int_0^1 \big(A_\alpha(r) - A^{\text{rand}}_\alpha(r)\big)\,dr}{\int_0^1 \big(A^{\text{orc}}_\alpha(r) - A^{\text{rand}}_\alpha(r)\big)\,dr}, \qquad \Delta\text{NRQ}(\alpha) = \text{NRQ}(0) - \text{NRQ}(\alpha).$$
NRQ is negative for a router worse than random routing. Because both references move with $\alpha$, $\Delta\text{NRQ}$ measures the change in distribution-relative routing quality, which combines the probe's ordering with the composition of joint outcomes; the outcome-pair AUROCs of E.1 are read alongside it.

**Average Performance Gap Recovered.** As defined for RouteLLM [4],
$$\text{APGR}(\alpha) = \int_0^1 \frac{A_\alpha(r) - a_s}{a_L - a_s}\,dr,$$
reported for comparability and marked undefined when $\left|a_L - a_s\right| < 0.03$. It is not used as a primary metric: random routing scores exactly 0.5, and its denominator shrinks exactly when shift narrows the gap between the models.

**Threshold Transfer Regret and held-out adaptation gain.** $\text{TTR}_\lambda(\alpha) = \hat U^{\max}_\lambda(\alpha) - U_\lambda(t_S;P_\alpha) \ge 0$ and its excess $\text{TTR}(\alpha) - \text{TTR}(0)$: the utility lost by carrying the source threshold to the shifted distribution, measured against the best threshold on the same queries. $\text{AG}_\lambda(\alpha) = \tilde U^{\text{cf}}_\lambda(\alpha) - U_\lambda(t_S;P_\alpha)$: what a threshold re-tuned on held-out queries from the shifted distribution actually gains, of either sign.

**Budget drift.** $\Delta r_B(\alpha) = r(t_S^B;P_\alpha) - B$, the amount by which a budget-calibrated cascade overspends or underspends.

**Score shift.** The KS statistic between the source and $P_\alpha$ distributions of $v$; with ECE it is tested as a predictor of TTR.

**Decomposition terms.** The four terms of Section C.8 (Shapley split headline), shown as stacked bars against $\alpha$ for each family.

**Safe Routing Envelope.**
$$\text{SRE} = \big\{(\alpha,\lambda) : \text{LCB}_{95}\big[\,U_\lambda(t;P_\alpha) - U^{\text{triv}}_\lambda(\alpha)\,\big] > 0\big\},$$
computed for the frozen threshold and for every recalibration arm and shown as an $\alpha \times \lambda$ heatmap. The bounds are pointwise: each cell has 95% confidence on its own, and the set of cells is not a simultaneous 95% region. All cells are reported, and the summary $\alpha_{\max}(\lambda)$ is the largest safe prefix, the largest $\alpha$ such that every severity up to it is safe. Beating the trivial policies says where routing is worthwhile, not that the cascade's error rate is acceptable in absolute terms.

**Undefined cases.** A metric is reported as undefined, never imputed, when its denominator vanishes: AUROC with a single class present; precision with no escalations; recall with no fixable errors; $F_1$ whenever precision or recall is undefined ($F_1 = 0$ when both are defined and equal to zero); NRQ when the oracle and random curves coincide; $\eta$ when $H = 0$ (Section C.8); APGR under the rule above; the CUSUM when the reference scores have zero variance; and the recovery fraction under the rule in E.3.

### E.3 Recovery and streaming metrics

**Recovery fraction.**
$$\rho = \frac{U_{\text{arm}} - U_{\text{R0}}}{\hat U^{\max}(\alpha) - U_{\text{R0}}},$$
averaged over the 20 label draws. A value of 1 means the arm recovers all of the transport loss; R5 can exceed 1 because a refit can also change routing efficiency, and any arm can score below 0. When the denominator is below 0.005 (half a percentage point of utility) there is no material loss to recover and $\rho$ is reported as undefined.

**Labels-to-recovery.** $k_{90}(\alpha) = \min\{k : \overline{\rho}(k) \ge 0.9\}$, the label budget at which an arm reaches 90% mean recovery, reported together with the number of newly acquired labels it implies. When no tested budget reaches 90%, $k_{90}$ is reported as censored ("> largest budget tested").

**Cumulative regret.** Over a stream of queries $x_1, \dots, x_T$ with severity $\alpha_i$ and threshold $t_i$ in force at step $i$, the per-query utility is $u_t(x) = a_t(x) - \lambda\,\mathbb{1}[v(x) > t]$, and
$$\text{Reg}(T) = \sum_{i=1}^{T} \Big[\,u_{t^{\text{ref}}(\alpha_i)}(x_i) - u_{t_i}(x_i)\,\Big],$$
where $t^{\text{ref}}(\alpha)$ is the empirical-maximum threshold on the static mixture at the nearest grid severity. It is an oracle reference that no policy can access. All policies are compared on the same stream orders, so their regret differences are paired.

**Labels used, detection delay and false alarms.** Newly acquired labels over the stream; the number of queries between drift onset and the first alarm; and alarms per 10,000 queries on the no-drift streams. Policies are compared on the Pareto curve of regret against labels used, which is the trade-off a deployment actually faces.

---

## References

[1] J. Stacey, H. Orgad, K. Inui, B. Heinzerling, and N. S. Moosavi, "Hidden failures in robustness: Why supervised uncertainty quantification needs better evaluation," arXiv:2604.11662v1, 2026.

[2] Y. Ovadia et al., "Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift," in *Proc. NeurIPS*, 2019.

[3] A. Kamath, R. Jia, and P. Liang, "Selective question answering under domain shift," in *Proc. ACL*, 2020.

[4] I. Ong, A. Almahairi, V. Wu, W.-L. Chiang, T. Wu, J. E. Gonzalez, M. W. Kadous, and I. Stoica, "RouteLLM: Learning to route LLMs with preference data," arXiv:2406.18665, 2024.

[5] L. Chen, M. Zaharia, and J. Zou, "FrugalGPT: How to use large language models while reducing cost and improving performance," *Trans. Mach. Learn. Res.*, 2024.

[6] M. Joshi, E. Choi, D. S. Weld, and L. Zettlemoyer, "TriviaQA: A large scale distantly supervised challenge dataset for reading comprehension," in *Proc. ACL*, 2017.

[7] K. Lee, M.-W. Chang, and K. Toutanova, "Latent retrieval for weakly supervised open domain question answering," in *Proc. ACL*, 2019.

[8] T. Kwiatkowski et al., "Natural Questions: A benchmark for question answering research," *Trans. Assoc. Comput. Linguist.*, vol. 7, pp. 452–466, 2019.

[9] J. Welbl, N. F. Liu, and M. Gardner, "Crowdsourcing multiple choice science questions," in *Proc. Workshop on Noisy User-generated Text (W-NUT)*, 2017.

[10] Z. Yang et al., "HotpotQA: A dataset for diverse, explainable multi-hop question answering," in *Proc. EMNLP*, 2018.

[11] A. Mallen, A. Asai, V. Zhong, R. Das, D. Khashabi, and H. Hajishirzi, "When not to trust language models: Investigating effectiveness of parametric and non-parametric memories," in *Proc. ACL*, 2023.

[12] Qwen Team, "Qwen2.5 technical report," arXiv:2412.15115, 2024.

[13] A. Grattafiori et al., "The Llama 3 herd of models," arXiv:2407.21783, 2024.

[14] Meta, "Llama 3.2 model card (Llama-3.2-1B-Instruct)," Hugging Face model repository meta-llama/Llama-3.2-1B-Instruct, 2024.

[15] S. Kadavath et al., "Language models (mostly) know what they know," arXiv:2207.05221, 2022.

[16] A. Azaria and T. Mitchell, "The internal state of an LLM knows when it is lying," in *Findings of EMNLP*, 2023.

[17] H. Orgad, M. Toker, Z. Gekhman, R. Reichart, I. Szpektor, H. Kotek, and Y. Belinkov, "LLMs know more than they show: On the intrinsic representation of LLM hallucinations," in *Proc. ICLR*, 2025.

[18] W. Jitkrittum, N. Gupta, A. K. Menon, H. Narasimhan, A. S. Rawat, and S. Kumar, "When does confidence-based cascade deferral suffice?" in *Proc. NeurIPS*, 2023.

[19] H. Mozannar and D. Sontag, "Consistent estimators for learning to defer to an expert," in *Proc. ICML*, 2020.

[20] S. Farquhar, J. Kossen, L. Kuhn, and Y. Gal, "Detecting hallucinations in large language models using semantic entropy," *Nature*, vol. 630, pp. 625–630, 2024.

[21] Y. Geifman and R. El-Yaniv, "Selective classification for deep neural networks," in *Proc. NeurIPS*, 2017.

[22] L. S. Shapley, "A value for n-person games," in *Contributions to the Theory of Games II*, Annals of Mathematics Studies 28, Princeton Univ. Press, 1953, pp. 307–317.

[23] A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, and T. Schuster, "Conformal risk control," in *Proc. ICLR*, 2024.

[24] R. J. Tibshirani, R. F. Barber, E. Candès, and A. Ramdas, "Conformal prediction under covariate shift," in *Proc. NeurIPS*, 2019.

[25] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. ICML*, 2017.

[26] S. Rabanser, S. Günnemann, and Z. C. Lipton, "Failing loudly: An empirical study of methods for detecting dataset shift," in *Proc. NeurIPS*, 2019.

[27] E. S. Page, "Continuous inspection schemes," *Biometrika*, vol. 41, no. 1/2, pp. 100–115, 1954.

[28] B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. New York: Chapman & Hall, 1993.

[29] G. W. Brier, "Verification of forecasts expressed in terms of probability," *Monthly Weather Review*, vol. 78, no. 1, pp. 1–3, 1950.
