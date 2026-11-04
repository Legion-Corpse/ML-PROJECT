# Demo Script: Hidden-State Cascade Stability Under Query Distribution Shift

A presentation script for the interactive demo, [`demo/simulator.html`](../demo/simulator.html), split among the
four of us. It runs about **14 minutes**, plus questions. Each part is about 3½ minutes and owns one stretch of
the story and of the demo. The split follows the author order; swap names freely, but keep the sections
intact.

| Part | Speaker | What they cover | Demo view | Time |
|---|---|---|---|---|
| 1 | **Sankalp Arya** | The problem, how a cascade works, finding 1 (error detector ≠ router) | 1 · The cascade | 0:00–3:30 |
| 2 | **Aditya Chetan Thakar** | How we built controlled shift, the routing curve, finding 2 (AUROC hides the damage) | 2 · Watch it break | 3:30–7:00 |
| 3 | **Abhyuday Gupta** | Where the loss goes (exact decomposition), how cheaply it can be fixed | 3 · Where the loss goes, 4 · Fix it | 7:00–10:30 |
| 4 | **Shaurya Jain** | When to pay for labels in deployment, replication, what is new, takeaways | 5 · Live stream | 10:30–14:00 |

**How to read this script.** *Italic lines in brackets* are actions on screen. Everything else is spoken. Bold
numbers are the ones the audience can see on screen at that moment, so say them while pointing at them. You do
not need to memorise the words; do hit every number and every hand-off line.

---

## Before you start (two minutes, done once)

1. Open `demo/simulator.html` in Chrome or Edge. It needs no internet and no installs.
2. Press **F11** for full screen. On a projector, stay on the **light theme** (button at the top right) and zoom
   the browser to 110–125% if the room is large.
3. **Reload the page** (this resets every slider) and press **1** to start on the first view.
4. Check the starting states as you reach each view (they are the defaults after a reload):
   - View 2: **NQ-Open**, **Benefit probe**, slider at **40%**. Speaker 2 drags it to 0% first.
   - View 3: price **0.2**.
   - View 4: **NQ-Open**, **100% new**, **25 labels**.
   - View 5: **Domain**, **Suddenly**.
5. Keys: **1–5** switch views, **P** plays the animation on views 2 and 5. Hovering over any chart shows the
   exact values.
6. Whoever is speaking drives the laptop. The hand-off line is the cue to pass it over.

---

## Part 1 · Sankalp Arya: the problem and the cascade (≈3½ min)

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
headline price is 0.2, which means one escalation costs as much as a fifth of a correct answer. The threshold is
the knob that trades accuracy against cost, and in practice it is tuned once, on the questions you had when
you built the system.

But real traffic changes. Users start asking different kinds of questions, or about less famous things. That
is **distribution shift**, and our project asks four things about it: what breaks in the cascade, how badly,
why, and how cheaply it can be fixed.

First, though, routing is harder than it looks. These are real questions from our test set.
*[In "Real questions from the test set", click **Large model fixes it**.]* "Who tried to steal Christmas from
the town of Whoville?" The small model says *The Wizard of Oz*; the large model says *the Grinch*. Escalating
here is money well spent. *[Click **Both wrong**.]* "Who played the lawyer Miranda Hobbes in *Sex and the
City*?" Small model: *Tom Hanks*. Large model: *Kim Cattrall*, who played a different character. Both are
wrong, so escalating here costs money and buys nothing.

*[Point at the coloured bars on the right.]* This shows how common each case is. On TriviaQA, the data the
system was built on, the large model fixes **41%** of questions, but **44%** are ones both models get wrong.
Now look at the shifted data: on NQ-Open and HotpotQA about **80%** are both wrong, and on the less popular
PopQA bands almost **90%**. The blue slice, the only one worth paying for, shrinks.

*[Scroll down to "Finding 1".]* That gives our first finding. The obvious probe is trained to detect the
small model's mistakes, and it is excellent at that: an AUROC of **0.85**. But as a router it scores
**−0.03** on our routing-quality scale, where 0 is escalating at random and 1 is a perfect router. It finds
mistakes, but about half of them are mistakes the large model makes too. So we trained a second probe, the
**benefit probe**, on what happens to *both* models: it predicts whether escalating will actually help. It is a
worse mistake detector, **0.58**, but a far better router: **0.34** on TriviaQA and **0.47** on PopQA.

**A good error detector is not a good router.** That is our first result, and it holds before any shift.
Aditya will now show what happens when the questions change.

---

## Part 2 · Aditya Chetan Thakar: controlled shift and the routing curve (≈3½ min)

To study shift properly we had to control it. Comparing one dataset with another tells you that something
changed, not how quickly things break. So we built **mixtures**: test sets in which a fraction of the questions
comes from the new distribution and the rest from the old one, in 10% steps from 0 to 100%, each with five
random seeds. That turns "model on dataset A versus dataset B" into a dose–response curve.

We used two kinds of shift. **Domain shift**: from TriviaQA trivia to NQ-Open, which are real search-engine
questions, and HotpotQA, which needs several facts at once. **Popularity shift**: from PopQA questions about
famous entities to questions about progressively more obscure ones.

Both models answered all **57,794** questions once, on free Kaggle GPUs, and every analysis runs offline on
those answers and the small model's hidden states. We also fixed our hypotheses, metrics and model-selection
rules before running anything. We even swapped the small model when our pre-registered pilot check showed the
first choice left too little room for the large model to help.

*[Press **2**. Drag the "Shift severity" slider to **0%**.]*

This is a **routing curve**. For every escalation rate on the horizontal axis, it shows the cascade's
accuracy. The grey line is a perfect router and the dotted line is random escalation. *[Point at the two
markers.]* The black dot is where our old threshold sits: it sends about **90%** of questions to the large
model. The hollow circle is the best threshold for the current traffic. Right now they almost coincide: the
**regret**, the utility we lose by using the old threshold instead of the best one, is only **0.004** per
question.

*[Press **P** (or Play). Pause at **40%** by pressing P again.]*

Now we replace more and more of the questions with NQ-Open. The dashed line is the curve before the shift and
the solid line is the curve now. *[Point at the tiles on the right.]* At 40% new questions, the probe's AUROC
has moved by **0.006**: essentially nothing. If you were monitoring AUROC, the standard way to check a
classifier, you would say all is well. But the regret is already **2.7 times** its no-shift level.

*[Press **P** to continue to **100%**.]* At full shift the whole curve has dropped by about 26 accuracy points,
averaged over every escalation rate: the curve drop, which we call FDA, is **0.256**. The regret is almost
**ten times** what it was.

*[Click **HotpotQA**, keeping 100%.]* HotpotQA is even more striking. *[Point at the hollow circle at 0%.]*
The best move now is to escalate almost nothing, because the large model rarely fixes these questions. But the
old threshold still sends about **85%** of them to the large model. That costs **0.093** utility per
question, more than the best this cascade can achieve at all, which is **0.085**.

*[Optional, if time allows: click **Correctness probe**, then back to **Benefit probe**.]* For comparison, the
correctness probe's curve hugs the random line before and after the shift: that is finding one again.

So, our second finding: **under shift the routing curve falls while AUROC barely moves.** The standard metric
hides the damage. Which raises the question of how much of this loss is actually the router's fault.
Abhyuday?

---

## Part 3 · Abhyuday Gupta: where the loss goes, and how cheaply it can be fixed (≈3½ min)

*[Press **3**. Price at **0.2**.]*

To answer that, we derived an **exact accounting identity**. At full shift, the cascade's total loss splits
into four parts that always add up exactly to the total. *[Point at each colour as you name it.]*

- **Capability**, in blue: both models simply know less about the new questions. No router can fix that.
- **Headroom**, in orange: the large model fixes fewer of the small model's mistakes, so escalation can win
  less.
- **Routing efficiency**, in green: the probe ranks the new questions less well.
- **Threshold transport**, in yellow: the old threshold now sits in the wrong place.

At our headline price, capability is **72 to 87%** of the domain-shift loss. Most of the damage is not the
router's fault, and no amount of clever routing would undo it. But among the parts routing *can* fix, the
threshold is by far the largest: **11%** on NQ-Open and **25%** on HotpotQA, against at most 3% each for
headroom and efficiency. On popularity shift the threshold is already **27 to 48%** of the loss.

*[Click **0.3**, then **0.5**.]* Watch what happens as escalation gets more expensive. The cascade has to be
more selective, so exactly where you put the threshold matters more, and its share of the domain-shift loss
grows to between **23 and 37%**. The diagnosis is very practical: the part you can repair is, for the most part,
a single number.

*[Press **4**. NQ-Open, 100% new, 25 labels.]*

So how cheaply can we repair that number? We compared seven recalibration strategies, from doing nothing to
conformal risk control. Two need no labels at all: matching the old score distribution, and reweighting the
old labels so they look like the new traffic. *[Point at the two flat dashed lines.]* They do not work. On
NQ-Open the better one recovers **12%** of the loss, and the other makes things worse.

*[Point at the blue line and the top tile.]* The blue line is the simplest thing possible: re-tune the
threshold on a handful of newly labelled questions. With **25 labels** it already recovers **74%** of the
threshold loss. *[Drag the slider to **250**.]* With 250 it crosses the 90% line. *[Click **HotpotQA**.]* On
HotpotQA, **100** labels are enough. *[Click **PopQA T2**.]* On the popularity bands, as few as **25**.
Across all five datasets, **25 to 250 labels recover 90%** of the loss a router can recover.

The alternatives are worse. Retraining the whole probe, the green line, is unstable: it beats re-tuning at
some budgets and loses at others. Re-tuning on old and new labels together, the orange line, gets diluted by
the old data.

So **the fix is cheap**. The hard part is knowing *when* to apply it in a live system. Shaurya?

---

## Part 4 · Shaurya Jain: deployment, replication, and what is new (≈3½ min)

*[Press **5**. Domain, Suddenly.]*

In deployment, questions arrive one at a time and nobody tells you when the traffic changes. Labels cost
money, so the real question is when to buy them. We replayed streams of questions in which the traffic
switches partway through, and compared four policies. *[Point at the legend.]*

- Grey: **never re-tune**.
- Orange: a **fixed schedule**, 100 labels every 1,000 questions.
- Blue: a **score trigger**. It watches the distribution of the probe's scores with statistical drift
  detectors, calibrated to about one false alarm per 10,000 questions, and buys 100 labels only when an alarm
  fires.
- Green: a **hybrid** that also labels one question in twenty, to catch what the scores miss.

*[Press **P** and let it run.]* The shift starts at question 3,000. *[Point at the grey line.]* The frozen
threshold's regret climbs steeply, to **272** by the end. *[Point at the blue marker.]* The score detector
fires a median of about **120** questions after the shift, and the score-triggered policy ends at **41**:
as good as the fixed schedule's **45**, but with **190** labels instead of **600**. About a third of the
labels.

*[Click **Popularity**, then press **P**.]* Now popularity shift. Questions about obscure entities do not look
different to the probe, because what changes is the *large* model's knowledge, and the probe only reads the
small model. The scores barely move, the detector fires in only **65%** of streams and late, and the score
trigger ends at **54**. A plain fixed schedule ends at **10** with **200** labels. The lesson: if a shift shows
up in the scores, monitor them and save labels; if it does not, and popularity drift does not, keep a small
regular label budget.

Two more things make these results solid. First, **they replicate**. We repeated everything with
Llama-3.2-1B → Llama-3.1-8B, and with a mixed cascade, Qwen-0.5B → Llama-8B. The benefit probe is the best
router in every pair, capability dominates the loss, and the threshold is the largest part you can fix. Even
the size of the error-detector problem is predictable: it grows with how often both models fail together,
which happens on 28% of TriviaQA questions for Llama, 29% for the mixed pair and 44% for Qwen.

Second, **what is new**. Earlier work studies pieces of this problem. Routers such as RouteLLM and FrugalGPT
optimise cost against quality, but do not study what happens as traffic drifts. Work on probes and uncertainty
under shift looks at one model's signal, not the two-model decision to escalate. We connect all of it:

- a controlled dose–response design for shift;
- an exact decomposition of the deployed loss;
- the label cost of repairing it;
- monitoring on live streams.

We do it at scale: 115,588 graded answers per model pair, three model pairs, about 260,000 recalibration
trials and 8,400 stream runs. And our hypotheses were written down in advance, including the ones that turned
out to be wrong, which we report as well.

To close, three takeaways for anyone running a cascade:

1. **Train the probe on whether escalation helps**, not on whether the small model is wrong.
2. **Do not trust AUROC to tell you the cascade is healthy**; track the routing curve and the regret.
3. **When traffic shifts, re-tune the threshold on 25 to 250 labels.** Monitor scores to catch domain shift
   cheaply, but keep a small label budget for the shifts that scores cannot see.

Thank you. We are happy to take questions.

---

## If time is short: an 8-minute version

- **Part 1:** skip the utility paragraph and the second example question; keep the bars and the finding-1 table.
- **Part 2:** skip the mixture details beyond one sentence; play straight from 0% to 100% on NQ-Open, then
  HotpotQA.
- **Part 3:** show only price 0.2 and 0.5 on view 3, and only NQ-Open plus PopQA T2 on view 4.
- **Part 4:** play only the domain stream and state the popularity result in one sentence; keep the three
  takeaways.

## If something goes wrong

- **Laptop or browser trouble:** the same results are in the report's figures. Use Fig. 2 (routing curves),
  Fig. 3 (decomposition), Fig. 4 (recovery) and Fig. 5 (streams) in `docs/final_report.pdf`, and Table V for
  the stream numbers.
- **An animation runs too fast:** press **P** to pause, or drag the slider by hand. Every number is also in the
  tiles and tables.
- **Lost the starting state:** reload the page. It reopens on the last view with every control reset.

---

## Questions: who answers what

Whoever owns the area answers first; anyone can add a sentence. Keep answers to two or three sentences, and
offer to show the relevant view.

**Sankalp (the cascade, probes, finding 1)**

- *Why not just use a stronger small model?* The model choice followed a rule fixed in advance: the large
  model had to fix at least 10% of source questions and beat the small model by 10 points. The 1.5B model failed
  that on PopQA, so the rule selected 0.5B. The stronger Llama-1B gives the same conclusions.
- *Why logistic-regression probes rather than a neural network?* They are cheap, standard and interpretable.
  A one-hidden-layer MLP does not beat the linear benefit probe (NRQ 0.30 against 0.34). What the probe is
  trained to predict matters more than its capacity.
- *How reliable is the grading?* A stratified audit of 896 answers agrees with the grader on 96.1%. We also
  re-ran everything with exact-match grading and with an LLM judge over all 115,588 answers; the conclusions
  hold under all three.

**Aditya (shift design, metrics, finding 2)**

- *Why mixtures instead of real-world drift?* A mixture has an exactly known severity, so we get a
  dose–response curve and can see where performance breaks. Real drift is mostly a change in the mix of
  question types, which is what a mixture is. The streams in view 5 add abrupt, gradual and recurring
  arrival.
- *Is AUROC really not enough?* AUROC measures how well a score ranks errors, not whether escalating them pays.
  Up to 40% shift the benefit probe's AUROC moves by at most 0.025 while its regret roughly triples.
- *Could the regret just be overfitting the best threshold?* We checked on held-out data: tune on one half
  of the shifted set, evaluate on the other. On HotpotQA that gain is 0.092, against an in-sample regret of
  0.093.
- *Any data leakage?* Every probe, layer and threshold choice uses source data only. A duplicate audit found 2
  near-duplicates among 15,000 target questions and no PopQA entity shared between source and target bands.

**Abhyuday (decomposition, recovery)**

- *Is the decomposition causal?* No. It is an exact accounting identity, and we present it as one. Its value
  is diagnostic: it separates the loss no router can fix from the loss a threshold update can fix.
- *Why did conformal risk control not fix it?* It guarantees a missed-fix rate, which preserves escalation.
  Under domain shift the old threshold already escalates about 90%, so keeping that rate keeps paying when
  escalation no longer helps. It works on popularity shift, where it recovers 89–100%.
- *What is the single most important result?* That the threshold, not the probe, is what needs maintaining,
  and that maintaining it is cheap: 25–250 labels recover 90% of what a router can recover, while AUROC would
  never have warned you.

**Shaurya (streams, replication, novelty)**

- *Why does score monitoring miss popularity shift?* The probe reads the small model, whose state looks similar
  for famous and obscure entities. What collapses is the large model's knowledge, which only shows up in
  labelled outcomes. That is why the hybrid adds a small outcome sample.
- *Are the results statistically meaningful?* Five mixture seeds, 1,000 bootstrap resamples, 20 label draws per
  budget and 20 stream orders; the main effects replicate on two more model pairs.
- *What does it cost to run?* Generation for the main pair took 3.1 GPU-hours on free Kaggle GPUs; everything
  else runs offline on a CPU, and every table and figure regenerates from the committed outputs.
- *How would a company use this?* Train the probe on paired outcomes, track utility rather than AUROC, monitor
  scores plus a small outcome sample, and re-tune the threshold on 25–250 labels when an alarm fires.

**Limitations, if asked (anyone):** short-answer factual QA only, which is what makes correctness measurable at
scale; three model pairs from two families; the decomposition is accounting, not causation; and the grader
under-credits some paraphrases, which changes the size of the transport term but not the conclusions.
