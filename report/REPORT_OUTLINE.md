# Small Brain, Big Reasoning: technical report (outline)

> **Limit: 4 pages, including tables and references.** Required by the rules: approach, ablations, error analysis, compute used, and disclosure of every dataset, model and AI tool.
> `[FILL]` = waiting for tonight's results. `[YOU]` = only the team can answer. Remove this box and all page budgets before submitting.

**Team:** Vernius (C.Ajay, K.Kriti)· **Repository:** https://github.com/kritikarunam30/vernius.git · **Commit:** [FILL] · **Weights:** [FILL: link, version]

---

## 1. Summary (budget: 0.3 page)

- One-sentence result: our model scores **[FILL]** against **[FILL]** for the untrained Qwen3-1.7B on an 800-puzzle test set that was opened once.
- Final model: **[FILL: name]**, [FILL] parameters (limit 2.0B), [FILL] votes per puzzle at most, [FILL] minutes for 2,000 puzzles on one T4.
- Main finding: *training on solutions in a foreign style teaches the test format and destroys reasoning. The model has to learn in its own words.* Everything else follows from this.

## 2. What we learned before choosing a method (budget: 0.6 page)

We first fine-tuned Qwen3-1.7B in the obvious ways and measured each on 1,500 puzzles (400 seen, 500 harder, 600 unseen types). One answer per puzzle, no voting.

**Table 1. Training on solutions written by puzzle code**

| Model | Objective | Seen | Harder | Unseen | Tokens per puzzle |
|---|---|---|---|---|---|
| Untrained | 0.378 | 0.450 | 0.314 | 0.382 | 414 |
| Kit solutions only | 0.275 | **0.618** | 0.188 | 0.200 | 161 |
| Code-written solutions for more puzzle types | 0.238 | 0.330 | 0.202 | 0.210 | 205 |
| Same, surprising tokens left out of the loss, strength 0.75 | 0.397 | 0.428 | 0.330 | 0.430 | 374 |

The standard error of the objective is about 0.013, so the last row is not a proven gain.

Points to make:
- Kit-only training gains 17 points on seen types and loses 13 on harder and 18 on unseen ones. The organisers' own baseline shows the same direction (0.245 → 0.213).
- The answers shrink from 414 to 161 tokens: the model copies the short solution style instead of reasoning.
- Leaving out the tokens the model finds surprising (28% of the solution tokens) removes the damage, but also most of the learning (final loss 0.011).
- Conclusion: the training signal has to come from the model's own answers. This leads to the two methods in section 3.

## 3. Approach (budget: 1.0 page)

**3.1 Two methods built on the same idea**

| | Plan 2: own correct answers | Plan 3: word-by-word coaching |
|---|---|---|
| Who writes the answers | the small model | the small model |
| What it learns from | only its correct, short answers | a larger model's probabilities for every token |
| Learns from wrong answers | no | yes |
| Loss | cross-entropy | exact reverse KL over the full vocabulary |
| Related work | STaR [1], rejection-sampling fine-tuning [2] | on-policy distillation [3, 4] |

- Submitted: **[FILL: Plan 2 or Plan 3]**, chosen on 960 tuning puzzles by a rule fixed before the results (DECISIONS.md).
- Plan 3 details: Qwen3-4B-Instruct-2507 as tutor, 1,280 new answers per round, 20 steps per round, LoRA rank 32, learning rate 1e-4. Both models share one vocabulary, so the full distributions can be compared.
- Plan 2 details: up to 10,000 puzzles, unsolved ones tried again, shortest correct answer kept, [FILL] examples, LoRA rank 16.

**3.2 What is specific to our solution (novelty)** [YOU: check that you agree with each claim]
- Exact full-vocabulary distillation from a 4B tutor on free T4 GPUs: the tutor sends its last hidden states, not its vocabulary scores, to the student's GPU, and the loss is computed in slices.
- Choosing the strength of the adapter (1.0 or 0.5) on tuning data, following weight interpolation [5].
- Voting that stops as soon as the remaining votes cannot change the result, which saves tokens (the tie-breaker).

**3.3 Inference**
- vLLM, at most 1,024 new tokens per call, first answer greedy, further answers sampled, majority vote over the model's own `ANSWER:` lines.
- The puzzle text is only passed to the model. No solver, tool, lookup or internet.
- If vLLM fails, the same script continues with plain transformers. It stops by itself at 105 minutes.

## 4. Data (budget: 0.4 page)

| Set | Puzzles | Use |
|---|---|---|
| Training pool | 10,000: 4,000 from the kit, 5,000 from our 8 own types, 1,000 from GSM8K | training |
| Tune | 960: 240 seen, 240 harder, 480 unseen (6 types) | all decisions |
| Lockbox | 800: 200 seen, 200 harder, 400 unseen (4 other types) | opened once, at the end |

- No puzzle and no "unseen" type of the two test sets is in the training pool (checked by script).
- Tune and lockbox use different unseen types, so choosing on tune cannot leak into the final number.

## 5. Results and ablations (budget: 0.8 page)

**Table 2. Starting models, untrained, tune set** (one answer per puzzle)

| Model | Parameters | Objective | Seen | Harder | Unseen | Cut off |
|---|---|---|---|---|---|---|
| **Qwen3-1.7B** | 1.72B | **0.394** | 0.392 | 0.213 | 0.629 | 12% |
| Noema-2B | 1.88B | 0.318 | 0.292 | 0.163 | 0.560 | 31% |
| Qwen3.5-2B, text part | 1.88B | 0.311 | 0.313 | 0.125 | 0.613 | 38% |
| LFM3-1.7B, no thinking | 1.73B | 0.242 | 0.233 | 0.104 | 0.469 | 70% |
| LFM3-1.7B, thinking | 1.73B | 0.200 | 0.200 | 0.096 | 0.346 | 67% |

The newer models lose mainly because their answers do not fit into 1,024 tokens. This says nothing about their quality without that limit.

**Table 3. Training methods, tune set** [FILL]

| Model | Strength | Objective | Seen | Harder | Unseen |
|---|---|---|---|---|---|
| Untrained | – | [FILL] | | | |
| Plan 2, learning rate 1e-4 | 1.0 / 0.5 | [FILL] | | | |
| Plan 2, learning rate 3e-4 | 1.0 / 0.5 | [FILL] | | | |
| Plan 3, middle round | 1.0 | [FILL] | | | |
| Plan 3, last round | 1.0 / 0.5 | [FILL] | | | |

**Table 4. Final test, lockbox, opened once** [FILL: untrained Qwen3-1.7B, our model with 1 answer, our model with up to 3 votes]

**Figure 1.** Plan 3: share of correct answers before each round [FILL from `logs/reward_curve.json`]

Report the standard error next to every comparison, and say so when a difference is not proven.

## 6. Error analysis (budget: 0.5 page)

**Table 5. Accuracy by puzzle type: what kit-only training breaks and fixes** (from the run in section 2; 50 puzzles per seen type, 25 per harder type and 100 per unseen type)

| Type | Untrained | Kit only | Reading |
|---|---|---|---|
| Direction (seen) | 0.20 | 0.66 | fixed: one repeatable procedure |
| Blood relations (seen) | 0.30 | 0.76 | fixed: one repeatable procedure |
| Seating (harder) | 0.52 | 0.04 | broken: needs search |
| Ages (not in the kit) | 0.96 | 0.00 | erased, although the model could already solve it |
| Balance scale (unseen) | 0.66 | 0.24 | broken: general reasoning lost |

- Untrained Qwen3-1.7B on the tune set: 47% right, 39% finished but wrong, 12% cut off, 3% without an answer line. On harder puzzles 30% were cut off.
- Failure groups to count for the final model on the lockbox: wrong step, cut off at 1,024 tokens, no `ANSWER:` line, correct reasoning with a wrong final line. [FILL]
- One short example of a repaired puzzle and one remaining failure. [FILL]
- What still fails and why. [FILL] In the first run no tested model solved any harder work-rate or symbol puzzle (0.00).

## 7. Compute and reproducibility (budget: 0.3 page)

| Run | Hardware | Time |
|---|---|---|
| First experiments (section 2) | Kaggle T4 x2 | 2.26 h |
| Model test | Kaggle T4 x2 | about 1.1 h |
| Plan 2 | Kaggle T4 x2 | [FILL] |
| Plan 3 | Kaggle T4 x2 | [FILL] |
| Final rehearsal | Kaggle T4 x2 (submission timed on one GPU) | [FILL] |

- Everything runs on free Kaggle GPUs. Seeds, package versions and model revisions are fixed.
- All generated training data is in the repository. The training can be repeated from it with the commands in README.md.
- SHA-256 of the final weights: [FILL from `logs/final_weights.json`]

## 8. Disclosure (budget: 0.2 page; required by the rules)

| Item | Use | Licence |
|---|---|---|
| Qwen3-1.7B | starting model | Apache 2.0 |
| Noema-2B, Qwen3.5-2B | tested as starting models | Apache 2.0 |
| LFM3-1.7B | tested as a starting model | LFM Open License 1.0 |
| Qwen3-4B-Instruct-2507 | tutor, training only | Apache 2.0 |
| Organisers' training data | training | competition data |
| GSM8K (1,000 problems) | training | MIT |
| Our own puzzle generators | training and test sets | our code |
| vLLM, PyTorch, Transformers, PEFT, Accelerate | software | open source |
| Claude Code (Anthropic) | AI tool: wrote and tested code, helped with planning and this report | – |

## References (budget: 0.2 page)

1. Zelikman et al., *STaR: Bootstrapping Reasoning With Reasoning*, 2022.
2. Yuan et al., *Scaling Relationship on Learning Mathematical Reasoning with Large Language Models*, 2023.
3. Agarwal et al., *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes*, 2024.
4. Lu and Thinking Machines Lab, *On-Policy Distillation*, 2025. https://www.thinkingmachines.ai/blog/on-policy-distillation/
5. Wortsman et al., *Robust Fine-Tuning of Zero-Shot Models*, 2022.
6. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021.
7. Wang et al., *Self-Consistency Improves Chain of Thought Reasoning in Language Models*, 2022.
8. Cobbe et al., *Training Verifiers to Solve Math Word Problems* (GSM8K), 2021.
