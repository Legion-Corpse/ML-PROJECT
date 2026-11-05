# Demo Script: Hidden-State Cascade Stability Under Query Distribution Shift

A presentation script for the interactive demo, [`demo/simulator.html`](../demo/simulator.html), split among the
four of us. It runs about **15 minutes**, plus questions. **Abhyuday leads**: he presents the four headline
results and closes with what is new. Sankalp opens, Aditya sets up the experiment, and Shaurya covers
deployment and replication.

| Part | Speaker | What they cover | Demo view | Time |
|---|---|---|---|---|
| 1 | **Sankalp Arya** | The problem, how a cascade works, two real example questions | 1 · The cascade (top) | 0:00–2:30 |
| 2 | **Aditya Chetan Thakar** | The data, how we control the shift, scale and pre-registration | 1 · The cascade (outcome bars) | 2:30–4:30 |
| 3 | **Abhyuday Gupta** | **The four headline results**: error detector ≠ router; AUROC hides the damage; where the loss goes; the cheap fix | 1 (finding 1), 2, 3, 4 | 4:30–11:00 |
| 4 | **Shaurya Jain** | When to pay for labels in deployment; replication on two more model pairs | 5 · Live stream | 11:00–13:15 |
| 5 | **Abhyuday Gupta** | **What is new** compared with earlier work, three takeaways, close | (stays on 5) | 13:15–14:45 |

**How to read this script.** *Italic lines in brackets* are actions on screen. Everything else is spoken. Bold
numbers are the ones the audience can see on screen at that moment, so say them while pointing at them. You do
not need to memorise the words; do hit every number and every hand-off line.

**One colour rule helps when pointing.** In every view, blue marks the part worth paying for (the benefit probe, the
questions the large model fixes, the threshold loss, re-tuning, the score trigger). Orange is the alternative it is
compared with, and greys are references.

---

## Before you start (two minutes, done once)

1. Open `demo/simulator.html` in Chrome or Edge. It needs no internet and no installs.
2. Press **F11** for full screen. On a projector, stay on the **light theme** (button at the top right) and zoom
   the browser to 110–125% if the room is large.
3. **Reload the page** (this resets every slider) and press **1** to start on the first view.
4. Check the starting states as you reach each view (they are the defaults after a reload):
   - View 2: **NQ-Open**, **Benefit probe**, slider at **40%**. Abhyuday drags it to 0% first.
   - View 3: price **0.2**.
   - View 4: **NQ-Open**, **100% new**, **25 labels**.
   - View 5: **Domain**, **Suddenly**.
5. Keys: **1–5** switch views, **P** plays the animation on views 2 and 5. Hovering over any chart shows the
   exact values.
6. Whoever is speaking drives the laptop. The hand-off line is the cue to pass it over. Abhyuday can simply
   stay at the laptop: he drives parts 3 and 5, and can click for the others if they prefer to face the room.

---

## Part 1 · Sankalp Arya: the problem and the cascade (≈2½ min)

*[View 1 on screen, scrolled to the top so the diagram is visible.]*

Good morning. We are Sankalp, Aditya, Abhyuday and Shaurya, and our project is about a problem that every
team using language models runs into: how do you keep answers good without paying for the biggest model on
every single request?

The common answer is a **cascade**. *[Point at the diagram from left to right.]* Every question first goes to
a small, cheap model. In our study that is Qwen2.5 with half a billion parameters. While it answers, a tiny
classifier called a **probe** reads the small model's internal state, its hidden activations, and turns them
into a score. If the score is above a **threshold**, we do not trust the small answer and send the question to
a large model, the 7-billion-parameter Qwen2.5-7B, which is far more accurate and far more expensive.

Think of a junior doctor who sees every patient, and a gut-feeling meter that tells them when to call the
senior consultant. The threshold is how nervous the junior has to feel before making that call.

We judge the cascade with one number, **utility**: its accuracy minus a price for every escalation. Our
headline price is 0.2: one escalation costs as much as a fifth of a correct answer. The threshold is tuned once,
on the questions you had when you built the system. But real traffic changes: users start asking different
kinds of questions, or about less famous things. That is **distribution shift**, and our project asks what
breaks in the cascade when it happens, how badly, why, and how cheaply it can be fixed.

Routing is harder than it looks. These are real questions from our test set. *[In "Real questions from the
test set", click **Large model fixes it**.]* "Who tried to steal Christmas from the town of Whoville?" The
small model says *The Wizard of Oz*; the large model says *the Grinch*. Escalating here is money well spent.
*[Click **Both wrong**.]* "Who played the lawyer Miranda Hobbes in *Sex and the City*?" Small model: *Tom
Hanks*. Large model: *Kim Cattrall*, who played a different character. Both are wrong, so escalating here costs
money and buys nothing.

Aditya will explain how we turned this into an experiment.

---

## Part 2 · Aditya Chetan Thakar: the data and the controlled shift (≈2 min)

*[Stay on view 1. Point at the dataset names in "Only one kind of question is worth escalating".]*

The cascade is built on the questions at the top of each group, TriviaQA and popular PopQA entities, and then
deployed on new questions. We study two kinds of shift. **Domain shift**: from TriviaQA trivia to NQ-Open,
which are real search-engine questions, and HotpotQA, which needs several facts at once. **Popularity shift**:
from PopQA questions about famous entities to questions about progressively more obscure ones.

Comparing one dataset with another only tells you that something changed, not how quickly things break. So we
built **mixtures**: test sets in which a fraction of the questions comes from the new distribution and the rest
from the old one, in 10% steps from 0 to 100%, each with five random seeds. That turns "dataset A versus
dataset B" into a dose–response curve.

Both models answered all **57,794** questions once, on free Kaggle GPUs, and every analysis runs offline on
those answers and the small model's hidden states. We fixed our hypotheses, metrics and model-selection rules
before running anything. We even swapped the small model when our pre-registered pilot check showed the first
choice left too little room for the large model to help.

*[Point at the coloured bars.]* These bars already show why shift is dangerous. On TriviaQA, the large model
fixes **41%** of questions, but **44%** are ones both models get wrong. On NQ-Open and HotpotQA about **80%**
are both wrong, and on the less popular PopQA bands almost **90%**. The blue slice, the only one worth paying
for, shrinks.

That shrinking blue slice is exactly why the choice of probe matters so much. Abhyuday will take you through
what we found.

---

## Part 3 · Abhyuday Gupta: the four headline results (≈6½ min)

### Result 1: a good error detector is not a good router

*[Scroll down to "Finding 1".]*

The obvious probe is trained to detect the small model's mistakes, and it is excellent at that: an AUROC of
**0.85**. But as a router it scores **−0.03** on our routing-quality scale, where 0 is escalating at random and
1 is a perfect router. It finds mistakes, but about half of them are mistakes the large model makes too, so
escalating them is wasted money.

So we trained a second probe, the **benefit probe**, on what happens to *both* models: it predicts whether
escalating will actually help. It is a worse mistake detector, **0.58**, but a far better router: **0.34** on
TriviaQA and **0.47** on PopQA. **A good error detector is not a good router**, and that holds before any
shift at all.

### Result 2: under shift, the routing curve falls while AUROC barely moves

*[Press **2**. Drag the "Shift severity" slider to **0%**.]*

This is a **routing curve**. For every escalation rate on the horizontal axis, it shows the cascade's
accuracy. The grey line is a perfect router and the dotted line is random escalation. *[Point at the two
markers.]* The black dot is where our old threshold sits: it sends about **90%** of questions to the large
model. The hollow circle is the best threshold for the current traffic. They sit at different escalation rates,
but the curve is nearly flat up there, so they are worth almost the same: the **regret**, the utility we lose
by using the old threshold instead of the best one, is only **0.004** per question.

*[Press **P**. Pause at **40%** by pressing P again.]*

Now we replace more and more of the questions with NQ-Open. The dashed line is the curve before the shift and
the solid line is the curve now. *[Point at the two numbers on the right.]* At 40% new questions, the probe's AUROC
has moved by **0.006**: essentially nothing. If you were monitoring AUROC, the standard way to check a
classifier, you would say all is well. But the regret is already **2.7 times** its no-shift level.

*[Press **P** to continue to **100%**.]* At full shift the whole curve has dropped by about 26 accuracy points,
averaged over every escalation rate: the curve drop, which we call FDA, is **0.256**. The regret is almost
**ten times** what it was.

*[Click **HotpotQA**, keeping 100%.]* HotpotQA is even more striking. *[Point at the hollow circle at 0%.]*
The best move now is to escalate almost nothing, because the large model rarely fixes these questions. But the
old threshold still sends about **85%** of them to the large model. That costs **0.093** utility per
question, more than the best this cascade can achieve at all, which is **0.085**. **The standard metric hides
the damage.**

### Result 3: where the loss goes

*[Press **3**. Price at **0.2**.]*

So how much of this loss is the router's fault? To answer that, we derived an **exact accounting identity**.
At full shift, the cascade's total loss splits into four parts that always add up exactly to the total.
*[Point at each colour as you name it.]*

- **Capability**, in dark grey: both models simply know less about the new questions. No router can fix that.
- **Headroom**, in light grey: the large model fixes fewer of the small model's mistakes, so escalation can win
  less.
- **Routing efficiency**, in orange: the probe ranks the new questions less well.
- **Threshold transport**, in blue: the old threshold now sits in the wrong place.

At our headline price, capability is **72 to 87%** of the domain-shift loss. Most of the damage is not the
router's fault, and no clever routing would undo it. But among the parts routing *can* fix, the threshold is
by far the largest: **11%** on NQ-Open and **25%** on HotpotQA, against at most 3% each for headroom and
efficiency. On popularity shift the threshold is already **27 to 48%** of the loss.

*[Click **0.3**, then **0.5**.]* As escalation gets more expensive, the cascade has to be more selective, so
exactly where you put the threshold matters more: its share of the domain-shift loss grows to between **23 and
37%**. The diagnosis is very practical: the part you can repair is, for the most part, a single number.

### Result 4: the fix is cheap

*[Press **4**. NQ-Open, 100% new, 25 labels.]*

How cheaply can we repair it? We compared seven recalibration strategies, from doing nothing to conformal risk
control. Two need no labels at all: matching the old score distribution, and reweighting the old labels so they
look like the new traffic. *[Point at the two flat dashed lines.]* They do not work. On NQ-Open the better one
recovers **12%** of the loss, and the other makes things worse.

*[Point at the blue line and the outlined number on the right.]* The blue line is the simplest thing possible: re-tune the
threshold on a handful of newly labelled questions. With **25 labels** it already recovers **74%** of the
threshold loss. *[Drag the slider to **250**.]* With 250 it crosses the 90% line. *[Click **HotpotQA**.]* On
HotpotQA, **100** labels are enough. *[Click **PopQA T2**.]* On the popularity bands, as few as **25**.
Across all five datasets, **25 to 250 labels recover 90%** of the loss a router can recover. Retraining the
whole probe, the dark grey line, is unstable, and re-tuning on old and new labels together, the orange line, gets
diluted by the old data.

So the fix is cheap. The hard part is knowing *when* to apply it in a live system. Shaurya?

---

## Part 4 · Shaurya Jain: deployment and replication (≈2¼ min)

*[Press **5**. Domain, Suddenly.]*

In deployment, questions arrive one at a time and nobody tells you when the traffic changes. Labels cost
money, so the real question is when to buy them. We replayed streams in which the traffic switches partway
through and compared four policies. *[Point at the legend.]* Light grey never re-tunes. Orange follows a **fixed
schedule**, 100 labels every 1,000 questions. Blue is a **score trigger**: drift detectors watch the probe's
scores and buy 100 labels only when an alarm fires. Dark grey is a **hybrid** that also labels one question in
twenty.

*[Press **P** and let it run.]* The shift starts at question 3,000. The frozen threshold's regret climbs to
**272**. *[Point at the blue marker.]* The detector fires a median of about **120** questions after the
shift, and the score trigger ends at **41**: as good as the schedule's **45**, with **190** labels instead of
**600**. About a third of the labels.

*[Click **Popularity**, then press **P**.]* Popularity shift is different. What changes is the *large*
model's knowledge, and the probe only reads the small model, so the scores barely move. The detector fires in
only **65%** of streams, and late; the score trigger ends at **54**, while a plain fixed schedule ends at
**10** with **200** labels. So: if a shift shows up in the scores, monitor them and save labels; if it does not,
keep a small regular label budget.

And these results **replicate**. We repeated everything with Llama-3.2-1B → Llama-3.1-8B, and with a mixed
cascade, Qwen-0.5B → Llama-8B. The benefit probe is the best router in every pair, capability dominates the
loss, and the threshold is the largest part you can fix. Even the size of the error-detector problem is
predictable: it grows with how often both models fail together, which happens on 28% of TriviaQA questions for
Llama, 29% for the mixed pair and 44% for Qwen.

Abhyuday will close with what makes this work new.

---

## Part 5 · Abhyuday Gupta: what is new, and the takeaways (≈1½ min)

*[Stay on view 5.]*

Earlier work studies pieces of this problem. Routers such as RouteLLM and FrugalGPT optimise cost against
quality, but do not study what happens as traffic drifts. Work on probes and uncertainty under shift looks at
one model's signal, not the two-model decision to escalate. We connect all of it:

- a controlled dose–response design for shift;
- an exact decomposition of the deployed loss;
- the label cost of repairing it;
- monitoring on live streams.

We do it at scale: 115,588 graded answers per model pair, three model pairs, about 260,000 recalibration
trials and 8,400 stream runs. And our hypotheses were written down in advance, including the ones that turned
out to be wrong, which we report as well.

Three takeaways for anyone running a cascade:

1. **Train the probe on whether escalation helps**, not on whether the small model is wrong.
2. **Do not trust AUROC to tell you the cascade is healthy**; track the routing curve and the regret.
3. **When traffic shifts, re-tune the threshold on 25 to 250 labels.** Monitor scores to catch domain shift
   cheaply, but keep a small label budget for the shifts that scores cannot see.

Thank you. We are happy to take questions.

---

## If time is short: an 8-minute version

- **Part 1:** skip the utility paragraph and the second example question.
- **Part 2:** one sentence on the datasets and one on the mixtures; keep the bars.
- **Part 3:** keep all four results, but play straight from 0% to 100% on NQ-Open, show only price 0.2 and 0.5
  on view 3, and only NQ-Open plus PopQA T2 on view 4.
- **Part 4:** play only the domain stream, state the popularity result in one sentence, and give the
  replication in one sentence.
- **Part 5:** keep the three takeaways.

## If something goes wrong

- **Laptop or browser trouble:** the same results are in the report's figures. Use Fig. 2 (routing curves),
  Fig. 3 (decomposition), Fig. 4 (recovery) and Fig. 5 (streams) in `docs/final_report.pdf`, and Table V for
  the stream numbers.
- **An animation runs too fast:** press **P** to pause, or drag the slider by hand. Every number is also in the
  readouts and tables.
- **Lost the starting state:** reload the page. It reopens on the last view with every control reset.

---

## Questions: who answers what

Abhyuday takes the questions about the main results and the contribution; the others take their areas. Whoever
owns the area answers first; anyone can add a sentence. Keep answers to two or three sentences, and offer to
show the relevant view.

**Abhyuday (main results, contribution)**

- *What is the single most important result?* That the threshold, not the probe, is what needs maintaining,
  and that maintaining it is cheap: 25–250 labels recover 90% of what a router can recover, while AUROC would
  never have warned you.
- *What is new compared with earlier work?* Earlier routing work optimises cost against quality on fixed test
  sets, and earlier shift work studies one model's signal. We measure the two-model escalation decision under
  controlled, graded shift, attribute the loss exactly, price the repair in labels and test monitoring on
  streams.
- *Is AUROC really not enough?* AUROC measures how well a score ranks errors, not whether escalating them pays.
  Up to 40% shift the benefit probe's AUROC moves by at most 0.025 while its regret roughly triples.
- *Could the regret just be overfitting the best threshold?* We checked on held-out data: tune on one half
  of the shifted set, evaluate on the other. On HotpotQA that gain is 0.092, against an in-sample regret of
  0.093.
- *Is the decomposition causal?* No. It is an exact accounting identity, and we present it as one. Its value
  is diagnostic: it separates the loss no router can fix from the loss a threshold update can fix.
- *Why did conformal risk control not fix it?* It guarantees a missed-fix rate, which preserves escalation.
  Under domain shift the old threshold already escalates about 90%, so keeping that rate keeps paying when
  escalation no longer helps. It works on popularity shift, where it recovers 89–100%.

**Sankalp (the cascade and the probes)**

- *Why not just use a stronger small model?* The model choice followed a rule fixed in advance: the large
  model had to fix at least 10% of source questions and beat the small model by 10 points. The 1.5B model failed
  that on PopQA, so the rule selected 0.5B. The stronger Llama-1B gives the same conclusions.
- *Why logistic-regression probes rather than a neural network?* They are cheap, standard and interpretable.
  A one-hidden-layer MLP does not beat the linear benefit probe (NRQ 0.30 against 0.34). What the probe is
  trained to predict matters more than its capacity.

**Aditya (data, shift design, rigour)**

- *Why mixtures instead of real-world drift?* A mixture has an exactly known severity, so we get a
  dose–response curve and can see where performance breaks. Real drift is mostly a change in the mix of
  question types, which is what a mixture is. The streams in view 5 add abrupt, gradual and recurring
  arrival.
- *How reliable is the grading?* A stratified audit of 896 answers agrees with the grader on 96.1%. We also
  re-ran everything with exact-match grading and with an LLM judge over all 115,588 answers; the conclusions
  hold under all three.
- *Any data leakage?* Every probe, layer and threshold choice uses source data only. A duplicate audit found 2
  near-duplicates among 15,000 target questions and no PopQA entity shared between source and target bands.
- *Are the results statistically meaningful?* Five mixture seeds, 1,000 bootstrap resamples, 20 label draws per
  budget and 20 stream orders; the main effects replicate on two more model pairs.

**Shaurya (deployment, replication, cost)**

- *Why does score monitoring miss popularity shift?* The probe reads the small model, whose state looks similar
  for famous and obscure entities. What collapses is the large model's knowledge, which only shows up in
  labelled outcomes. That is why the hybrid adds a small outcome sample.
- *What does it cost to run?* Generation for the main pair took 3.1 GPU-hours on free Kaggle GPUs; everything
  else runs offline on a CPU, and every table and figure regenerates from the committed outputs.
- *How would a company use this?* Train the probe on paired outcomes, track utility rather than AUROC, monitor
  scores plus a small outcome sample, and re-tune the threshold on 25–250 labels when an alarm fires.

**Limitations, if asked (Abhyuday, or anyone):** short-answer factual QA only, which is what makes correctness
measurable at scale; three model pairs from two families; the decomposition is accounting, not causation; and
the grader under-credits some paraphrases, which changes the size of the transport term but not the
conclusions.
