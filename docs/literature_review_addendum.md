# Literature Review: Addendum and Revisions

This addendum lists the changes to make to `literature_review.pdf` before final submission. The original keeps its required structure (twelve IEEE/Springer/Elsevier papers plus three preprints). The new material goes into **Section D.2 (Background positioning)** as background citations `[B3]` onwards, so the publisher requirement for the main fifteen is unaffected.

> **Verify every reference before submission.** The background references below were compiled from memory. Titles, authors and venues should be correct, but check each against the paper itself (DOI, arXiv ID, page numbers). Pull concrete numbers from the papers directly; this addendum deliberately quotes none.

---

## 1. Corrections to the existing text

### 1.1 Taxonomy placement (Section B)
The subsection "Hidden representations and post-generation reliability" currently holds [11]–[15]. Only [11] and [12] belong there.

| Paper | Current subsection | Correct placement | Reason |
|---|---|---|---|
| [13] Triana et al. | Hidden representations | Pre-generation routing | Your own table labels it pre-generation; routing comes from the prompt alone. |
| [14] Ramani & Venugopalan | Hidden representations | Output-level confidence | The detector is a transformer classifier over text, not over hidden states. Change "hidden-state adjacent" in Section C to "post-generation (output-level)". |
| [15] de Wynter et al. | Hidden representations | Its own short "Diagnostic studies of output quality" subsection, or the end of output-level | No routing signal is produced at all. |

The hidden-state strand then has two papers. That is fine as long as Section D.2 (below) covers the probe literature as background.

### 1.2 Venue labels
- **[1] RouteLLM:** published at ICLR 2025 (verify). Replace "preprint" with the conference citation.
- **[6] FrugalGPT:** already cites TMLR 2024, so drop "(preprint)" from the venue line and from the Section B intro, which says three papers are preprints.
- Update the Overview sentence to match: two preprints instead of three, unless [11] is still arXiv-only when you submit.

### 1.3 Findings with no numbers
Add at least one concrete figure from each paper:
- **[4] PEARL:** the energy reduction and the accuracy delta relative to the best baseline.
- **[11] Stacey et al.:** the in-distribution vs out-of-distribution probe metric (AUROC or PRR) for the best and worst configurations. This is the most important paper in the review, so it needs the most precise summary.
- **[12] HaluGNN:** the headline AUROC and the fraction of labelled data used.
- **[2] Pozi & Sato:** what "16× deployment efficiency" is measured against.

### 1.4 Repetitive "Relevance" paragraphs
Nearly every relevance paragraph ends with "does not study threshold transfer under graded shift". Say it once in D.1, then use each paper's relevance line for what the project **takes** from that paper: a design choice, a baseline, or a metric. Examples:
- [1]: "We adopt RouteLLM's APGR as a baseline frontier metric (Section 3 below)."
- [11]: "We take its layer and pooling factors as a controlled design factor in our probe."
- [9]: "We report Brier score alongside AUROC, following CeRTS."

---

## 2. Replacement text for Section D.2 (Background positioning)

Drop-in paragraphs follow. Citation keys refer to the reference list in Section 5.

**Cascade deferral theory.** Confidence-based deferral, where the small model's answer is kept whenever its confidence exceeds a threshold, has been analysed formally. Jitkrittum et al. [B3] characterise when this simple rule is optimal for a two-model cascade and show settings in which it fails, motivating post-hoc deferral rules that also model the downstream model [B4]. Learning-to-defer methods [B5] train the deferral decision jointly with its consequence rather than from the first model's error alone. Gupta et al. [B6] extend cascade deferral to generative language models with token-level uncertainty aggregation. Together these show that the right escalation signal depends on the *paired* outcome of both models. That is the observation in D.1 that "reliability estimation and routing utility are not identical", and it motivates the benefit-aware probe studied here.

**LLM cascades and routers.** Beyond FrugalGPT [6] and RouteLLM [1], AutoMix [B7] uses self-verification of the small model's answer to decide escalation. Hybrid LLM [B8] routes on predicted quality gap. Yue et al. [B9] cascade on answer consistency across reasoning representations. Dekoninck et al. [B10] unify routing and cascading in one framework, and RouterBench [B11] standardises router evaluation over cost-quality curves. None evaluates a hidden-state escalation gate under controlled, graded query shift.

**Hidden-state probes.** Language models' internal activations encode whether their own answers are correct. Kadavath et al. [B12] train P(IK) heads; Azaria & Mitchell [B1] and Marks & Tegmark [B13] find linear truth directions; Burns et al. [B14] recover them without labels. Semantic Entropy Probes [B15] predict sampling-based semantic uncertainty [B16] from a single forward pass. Orgad et al. [B17] show that error-detection probes generalise poorly across tasks, independently corroborating Stacey et al. [11].

**Selective prediction and uncertainty under shift.** The closest pre-LLM precedent is Kamath et al. [B18], who calibrate an abstention threshold for question answering on one domain and evaluate it on others, finding that confidence-based abstention degrades under domain shift. This is a single-model version of the threshold-transfer problem studied here. More broadly, Ovadia et al. [B19] show that calibration of predictive uncertainty deteriorates as dataset shift increases, and Desai & Durrett [B20] report the same for pre-trained transformers out of domain. Selective classification [B21] supplies the risk-coverage framing that the cascade frontier generalises.

**Recalibration and shift detection.** When labels on the shifted distribution are scarce, importance-weighting under covariate shift [B22], adaptive conformal inference [B23] and conformal risk control [B24] adjust thresholds with few or no target labels. Label-free accuracy estimation [B25] predicts target performance from source-calibrated confidence. Temperature and isotonic scaling [B26] provide few-label recalibration baselines, and two-sample-test shift detectors [B27] supply the trigger for drift-triggered recalibration. These methods are the arms compared in RQ3.

**Positioning (keep the original closing sentence, extended).** None of these studies, including Stacey et al. [11], Kamath et al. [B18] and Jitkrittum et al. [B3], reports the complete accuracy-cost frontier of a two-model hidden-state cascade as query shift increases, decomposes that frontier's degradation into capability, ranking, and threshold-transport components, or compares recalibration strategies against a frozen threshold under a stated label budget.

---

## 3. New paragraph: how the proposed metrics relate to existing ones

Insert at the end of D.3, after the paragraph introducing FDA, TTR and SRE.

> RouteLLM [1] already summarises router quality with the Average Performance Gap Recovered (APGR), the mean over call rates of (router accuracy − weak accuracy)/(strong accuracy − weak accuracy), and the Call-Performance Threshold (CPT). APGR has two properties that make it unsuitable as the sole measure under shift. First, random routing already scores about 0.5, so the score does not isolate routing skill. Second, the denominator shrinks when shift narrows the gap between the two models (e.g. on long-tail questions both models fail), so APGR becomes unstable exactly where shift is most severe. We therefore normalise between the random-routing line and the oracle router on the *same* distribution (Normalised Routing Quality, NRQ). FDA reports the deformation in raw accuracy units, and NRQ reports the part attributable to ranking. APGR is still reported for comparability with RouteLLM. Formal definitions are in `METHODOLOGY.md`.

---

## 4. Suggested additions to the research questions

Keep RQ1–RQ3 as written, and add one sentence after them:

> Across all three questions, two probe design factors are varied as controlled conditions: (a) the **representation** (layer depth; last-token vs response-mean pooling; pre-generation prompt state vs post-generation answer state), and (b) the **training target**, i.e. predicting small-model correctness vs predicting the *benefit of escalation* (whether the larger model fixes an error the smaller one made).

Factor (a) tests whether Stacey et al.'s robustness findings [11] carry over once the probe drives a routing decision. Factor (b) turns D.1's second observation into a testable intervention.

---

## 5. Background reference list (append after [B2])

[B3] W. Jitkrittum, N. Gupta, A. K. Menon, H. Narasimhan, A. S. Rawat, and S. Kumar, "When does confidence-based cascade deferral suffice?" in *Advances in Neural Information Processing Systems (NeurIPS)*, 2023.

[B4] H. Narasimhan, W. Jitkrittum, A. K. Menon, A. S. Rawat, and S. Kumar, "Post-hoc estimators for learning to defer to an expert," in *NeurIPS*, 2022.

[B5] H. Mozannar and D. Sontag, "Consistent estimators for learning to defer to an expert," in *Proc. Int. Conf. Machine Learning (ICML)*, 2020.

[B6] N. Gupta, H. Narasimhan, W. Jitkrittum, A. S. Rawat, A. K. Menon, and S. Kumar, "Language model cascades: Token-level uncertainty and beyond," in *Int. Conf. Learning Representations (ICLR)*, 2024.

[B7] P. Aggarwal, A. Madaan, et al., "AutoMix: Automatically mixing language models," in *NeurIPS*, 2024 (arXiv:2310.12963).

[B8] D. Ding, A. Mallick, C. Wang, R. Sim, S. Mukherjee, V. Rühle, L. V. S. Lakshmanan, and A. H. Awadallah, "Hybrid LLM: Cost-efficient and quality-aware query routing," in *ICLR*, 2024.

[B9] M. Yue, J. Zhao, M. Zhang, L. Du, and Z. Yao, "Large language model cascades with mixture of thoughts representations for cost-efficient reasoning," in *ICLR*, 2024.

[B10] J. Dekoninck, M. Baader, and M. Vechev, "A unified approach to routing and cascading for LLMs," arXiv:2410.10347, 2024.

[B11] Q. J. Hu, J. Bieker, X. Li, N. Jiang, B. Keigwin, G. Ranganath, K. Keutzer, and S. K. Upadhyay, "RouterBench: A benchmark for multi-LLM routing system," arXiv:2403.12031, 2024.

[B12] S. Kadavath et al., "Language models (mostly) know what they know," arXiv:2207.05221, 2022.

[B13] S. Marks and M. Tegmark, "The geometry of truth: Emergent linear structure in large language model representations of true/false datasets," in *Conf. Language Modeling (COLM)*, 2024.

[B14] C. Burns, H. Ye, D. Klein, and J. Steinhardt, "Discovering latent knowledge in language models without supervision," in *ICLR*, 2023.

[B15] J. Kossen, J. Han, M. Razzak, L. Schut, S. Malik, and Y. Gal, "Semantic entropy probes: Robust and cheap hallucination detection in LLMs," arXiv:2406.15927, 2024.

[B16] S. Farquhar, J. Kossen, L. Kuhn, and Y. Gal, "Detecting hallucinations in large language models using semantic entropy," *Nature*, vol. 630, 2024.

[B17] H. Orgad, M. Toker, Z. Gekhman, R. Reichart, I. Szpektor, H. Kotek, and Y. Belinkov, "LLMs know more than they show: On the intrinsic representation of LLM hallucinations," in *ICLR*, 2025.

[B18] A. Kamath, R. Jia, and P. Liang, "Selective question answering under domain shift," in *Proc. Annu. Meeting Assoc. Comput. Linguistics (ACL)*, 2020.

[B19] Y. Ovadia et al., "Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift," in *NeurIPS*, 2019.

[B20] S. Desai and G. Durrett, "Calibration of pre-trained transformers," in *Proc. Conf. Empirical Methods Nat. Lang. Process. (EMNLP)*, 2020.

[B21] Y. Geifman and R. El-Yaniv, "Selective classification for deep neural networks," in *NeurIPS*, 2017.

[B22] R. J. Tibshirani, R. F. Barber, E. Candès, and A. Ramdas, "Conformal prediction under covariate shift," in *NeurIPS*, 2019.

[B23] I. Gibbs and E. Candès, "Adaptive conformal inference under distribution shift," in *NeurIPS*, 2021.

[B24] A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, and T. Schuster, "Conformal risk control," in *ICLR*, 2024.

[B25] S. Garg, S. Balakrishnan, Z. C. Lipton, B. Neyshabur, and H. Sedghi, "Leveraging unlabeled data to predict out-of-distribution performance," in *ICLR*, 2022.

[B26] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *ICML*, 2017.

[B27] S. Rabanser, S. Günnemann, and Z. C. Lipton, "Failing loudly: An empirical study of methods for detecting dataset shift," in *NeurIPS*, 2019.

**Dataset citations (needed in the methodology section):**

[D1] M. Joshi, E. Choi, D. S. Weld, and L. Zettlemoyer, "TriviaQA: A large scale distantly supervised challenge dataset for reading comprehension," in *ACL*, 2017.

[D2] K. Lee, M.-W. Chang, and K. Toutanova, "Latent retrieval for weakly supervised open domain question answering," in *ACL*, 2019 (NQ-Open; built on T. Kwiatkowski et al., "Natural Questions," *TACL*, 2019).

[D3] Z. Yang et al., "HotpotQA: A dataset for diverse, explainable multi-hop question answering," in *EMNLP*, 2018.

[D4] J. Welbl, N. F. Liu, and M. Gardner, "Crowdsourcing multiple choice science questions," in *Proc. Workshop on Noisy User-generated Text (W-NUT)*, 2017 (SciQ).

[D5] A. Mallen, A. Asai, V. Zhong, R. Das, D. Khashabi, and H. Hajishirzi, "When not to trust language models: Investigating effectiveness of parametric and non-parametric memories," in *ACL*, 2023 (PopQA).
