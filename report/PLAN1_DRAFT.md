# Learning from its own words: teaching a 1.7B model to reason on unseen puzzles

**Team:** Ajay and Kriti (TODO: full names, team name) · Innov-AI-tion 2027

## 1. Summary
Fine-tuning on the supplied solutions makes Qwen3-1.7B better at familiar puzzles and worse at new ones. We asked whether the cause is *who writes the training solutions*. We trained the same model on similar puzzles with solutions written by code or by language models, and tested it on puzzle types that never entered training. Code-written solutions cut the unseen-type score from 0.38 to 0.21. Verified model-written solutions raised it to 0.50. Our submission uses the second recipe with majority voting. With five votes it scores 0.520 on our local test. TODO: compare with the untrained model with five votes, and add the lockbox result.

## 2. Approach
**Data.** We mixed starter-kit puzzles (8 types), 12 puzzle types from our own generators, and GSM8K maths problems. Each generator answer is confirmed by a separate checker. Qwen3-1.7B solved the puzzles itself, and we kept a solution only if the answer was right and the text was complete, short and free of backtracking. Qwen3-8B then tried puzzles the small model had missed. The final set has 8,574 solutions: 7,517 from the small model and 1,057 from the larger one. Of these, 2,716 are at difficulty 3.

**Training.** LoRA with rank 16, learning rate 5e-5 and one epoch: a deliberately light touch, then merged into the base model.

**Inference.** One greedy answer plus sampled answers, combined by majority vote, with at most 1,024 new tokens per call. The script adds rounds only while time allows.

**What is new here.** Self-generated data, token masking and voting are published methods. Our contribution is the controlled comparison: does familiar wording come from who writes the solution, or can masking surprising words recover it from code-written solutions?

## 3. How we tested
- **Local test (1,500 puzzles):** 400 familiar, 500 harder and 600 from six types we never trained on, scored with the official formula. We used it to choose between models, so these scores are slightly optimistic.
- **Lockbox (500 puzzles):** four types from another author's generators, used once after the recipe was fixed.
- One standard error is about 2 points on the 600 unseen puzzles, so we treat gaps under 3 points as ties.

## 4. Results and ablations
One greedy answer per puzzle, full adapter strength:

| Training data | Overall | Familiar | Harder | Unseen |
|---|---|---|---|---|
| None (untrained model) | 0.378 | 0.450 | 0.314 | 0.382 |
| Kit solutions only, lr 2e-4 | 0.275 | **0.618** | 0.188 | 0.200 |
| Code-written, 20 types + GSM8K | 0.238 | 0.330 | 0.202 | 0.210 |
| The same, surprising words masked | 0.384 | 0.380 | 0.328 | 0.435 |
| Model-written (A1, 5,877) | 0.441 | 0.483 | 0.386 | 0.455 |
| **Model-written, more and harder (A2, 8,574)** | **0.457** | 0.473 | 0.390 | **0.502** |
| A2 with lr 1e-4 | 0.453 | 0.473 | 0.392 | 0.490 |

**Findings**
1. **Familiar gains can hide a collapse.** Kit-only training gave the best familiar score and nearly halved the unseen score.
2. **Who writes the solution matters.** Code-written solutions hurt all three groups; model-written ones improved all three.
3. **Masking repairs code-written data.** Skipping the 28% of words the base model found surprising raised the overall score from 0.238 to 0.384, about the level of the untrained model.
4. **More and harder data helped a little.** A2 beats A1 by 1.6 points overall, which is within noise. The unseen gain is 4.7 points.

TODO from final_b: masking on model-written data, second seed, kit families only.
**Voting (A2, same run):**

| Answers per puzzle | Overall | Familiar | Harder | Unseen |
|---|---|---|---|---|
| 1 | 0.459 | 0.478 | 0.396 | 0.498 |
| 3 | 0.493 | 0.513 | 0.424 | 0.537 |
| 4 | 0.511 | 0.520 | 0.450 | 0.555 |
| 5 | **0.520** | 0.525 | 0.448 | **0.577** |

**Lockbox (A2, five votes): 0.306.** Base conversion 0.704, cube rotation 0.248, leg counting 0.192, family and friends riddles 0.080. These types are much harder for the model than the six we used for selection. Voting barely helped here (0.300 with one answer). TODO from final_check: the untrained model on the same puzzles.

## 5. Error analysis
TODO: Kriti's labels for 100 wrong answers (count per cause, one short example each).

Already visible in the scores (one greedy answer):
- **Never solved:** time-and-work puzzles at level 4 score 0.00 before and after training.
- **Still weak:** water-jug puzzles (0.07), harder scheduling (0.08) and harder coding (0.08).
- **Strongest unseen types:** balance (0.93) and painted cube (0.81).
- **Out of tokens:** 9.7% of answers reach the 1,024-token limit, much the same as before training (9.5%).

## 6. Compute
| Run | Hardware | Time |
|---|---|---|
| Final data, two candidates and scoring | Kaggle T4 x2 | 4.35 h |
| of which the submitted adapter | one T4 | 1.31 h |
| First round (A1, M1) | Kaggle T4 x2 | 3.64 h |
| Code-written comparisons | Kaggle T4 x2 | 2.26 h |
| Packaging and full rehearsal | Kaggle T4 x2 | 1.57 h |
| Remaining comparisons, Phase 0, final check | Kaggle T4 | TODO |

Full 2,000-puzzle inference on one T4: 83.8 of 120 minutes, five answers per puzzle, 1,730 generated tokens per puzzle.

## 7. Limits
- We check final answers, not each step. While reading the training data we found a direction puzzle whose steps are wrong but whose answer is right.
- The files of the first A1 were lost when a Kaggle session reset. Its scores were kept, and we retrained it with the same settings.
- Our unseen types are our own choice, so the hidden test may behave differently.

## 8. Disclosures
Models: Qwen3-1.7B, Qwen3-8B-AWQ. Data: starter kit, GSM8K training split, our generators; Reasoning Gym for the lockbox test only. AI tools: Claude Code for research, planning, code, notebooks and drafting. TODO: Kriti's tools.
