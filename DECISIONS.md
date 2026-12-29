# Decisions

Plain-language record of each major choice: what we chose, what else was possible, why, and the evidence. Newest results go at the end.

## 1. Build two different solutions and submit the better one (25 Dec 2026)
- **Chosen:** Plan 2 (learn from own correct answers) and Plan 3 (word-by-word coaching by a larger model).
- **Alternatives:** only one of them; continue last night's method.
- **Why:** they fail for different reasons, so one can rescue the other. Both fit in the GPU hours of one account: about 10 hours of sessions are planned and about 25 hours are left. Even if Kaggle counts a T4 x2 session double (not confirmed), that is about 21 hours.
- **Evidence:** last night's method (training on solutions written by the puzzle code, with the numbers hidden from the loss) scored 0.397 against 0.378 for the untrained model, with a statistical error of about 0.013. That is not a proven gain. Training on the kit's solutions alone made the model worse (0.275).

## 2. One Kaggle account
- **Chosen:** run everything on the existing account.
- **Alternative:** a second account for the second plan.
- **Why:** Kaggle's terms allow one account per person. A ban tonight could cost us the weights and the notebooks.

## 3. Choose the starting model by a test (Plan 2)
- **Chosen:** compare Qwen3-1.7B, Noema-2B, Qwen3.5-2B (text part only) and LFM3-1.7B on the same 960 puzzles before training.
- **Rule fixed in advance:** a new model replaces Qwen3-1.7B only if it scores at least 3 points higher and its training test on a T4 works. LFM3 must also beat the other new models by 3 points, because it needs a newer vLLM than the organisers use.
- **Limit check:** 1.72B, 1.88B, 1.88B and 1.73B parameters. Qwen3.5-2B is 2.27B as published; without its image part it is 1.88B, which is what we would submit.
- **Evidence (25 Dec, 960 puzzles, one answer each):** Qwen3-1.7B 0.394, Noema-2B 0.318, Qwen3.5-2B 0.311, LFM3-1.7B 0.242 without and 0.200 with thinking. The uncertainty is about 0.018.
- **Result:** we stay with Qwen3-1.7B. The newer models write longer answers, and 31% to 70% of them were cut off at 1,024 tokens, against 12% for Qwen3.
- **Note:** the LFM3 runs crashed while saving, because of the bug in section 9. All 960 answers had been saved and were scored afterwards with the fixed code.

## 4. Train on the model's own answers, not on answers written by code (Plan 2)
- **Why:** in last night's run, solutions in a foreign style lowered the score. The model's own correct solutions keep its style and only make its good behaviour more frequent.
- **Alternative:** solutions from a commercial AI. Rejected: free limits are too small (for example 100 requests per day), Gemini's terms do not allow using its output to build competing models, and xAI's appear to say the same.
- **Evidence (25 Dec):** four versions scored 0.400 to 0.411 on `tune`, against 0.379 and 0.394 for the untrained model in two runs. The gain is probably real but small, and not proven: the best version is 2.4 points better, with a 95% range of -0.7 to +5.6.

## 5. Tutor: Qwen3-4B-Instruct-2507 (Plan 3)
- **Chosen instead of** Qwen3-8B, which was in the first proposal.
- **Why:** it fits on a T4 in fp16 without compression, it was built to answer without a long thinking phase, and it uses exactly the same vocabulary as Qwen3-1.7B, which this method needs.
- **Safety check:** the run first compares both models on 400 puzzles that are never trained on. If the tutor is not at least 5 points better, it stops.
- **Evidence:** tokenizer files of both models are identical (checked). Published MMLU-Pro without thinking: 69.6 for the tutor, 40.2 for the small model. On our 400 check puzzles: 0.780 for the tutor, 0.566 for the small model, so the run went ahead.

## 5b. Rule for choosing between Plan 2 and Plan 3 (fixed on 25 Dec, 16:35, before any result was known)
- *The tie-breakers below were replaced later the same day, see section 15.*
- The version with the highest objective on `tune` is submitted.
- If two versions are less than 2 points apart, the difference is within the statistical error. Then we take the one that is safer on the judges' machine: a Qwen3-1.7B version before a newer model type, because it loads faster in vLLM. If that is equal too, the one with fewer tokens per puzzle, which is the official tie-breaker.
- If no trained version beats its untrained model by 2 points, we say so in the report and submit the best one anyway.

## 6. Test sets
- `tune` (960 puzzles) is used for all decisions. `lockbox` (800 puzzles) is opened once, for the winner only.
- **Checked:** no training puzzle appears in either set. The training pool contains none of the puzzle types that play the "unseen" role in them.

## 7. Votes per puzzle
- *The time limits below were changed on 26 Dec, see section 17.*
- **Chosen:** up to 5 answers per puzzle and a majority vote, stopping early when the vote is decided. No new pass starts after 90 minutes; everything stops at 105 (limit 120).
- **Evidence:** speed on the T4 is about 600 tokens per second. The final rehearsal measures the real time.

## 8. Keep vLLM independent of downloads on the judges' machine
- **Chosen:** `solve.py` switches off vLLM's FlashInfer sampler.
- **Why:** in vLLM 0.32 that sampler uses GPU code that is installed separately, or compiled at first use. The judges' machine is offline and may have neither. The rest of vLLM does not need it on their GPU.
- **Evidence:** read in the vLLM 0.32.0 source code. The rehearsal runs with this setting and, if Kaggle allows it, with the internet cut off.
- **Backup:** if vLLM still fails, `solve.py` continues with plain transformers and keeps all saved answers (tested with a simulated failure).

## 9. Bug found by the model test: an empty answer line crashed the program
- **What happened:** if a model writes `ANSWER:` followed only by spaces, the answer extraction fails. The code came from the starter kit, and the official `evaluate.py` has the same weakness.
- **Fix:** `solve.py`, `gen_traces.py` and `distill.py` now treat this as an empty answer. The official scorer is unchanged.
- **Evidence:** 594,000 random strange answers without a crash. For single answers the result was always the same as the official scorer's.
- **Remaining risk:** the Plan 3 run started before the fix. If it stops because of this, all finished rounds are saved and can still be scored.

## 10. Rehearse before the final choice, but open the final test only once
- **Chosen:** Plan 3 gets a full timed rehearsal as soon as it is finished, so a valid submission exists early. The final test set (`lockbox`) stays closed until the winner is known.
- **Why:** waiting for both plans would leave only one chance for the two-hour rehearsal before the deadline.
- **Evidence:** Kaggle charged about 2 h 41 min for about 2 h 45 min of T4 x2 sessions, so two GPUs are not counted double, and there are enough hours for a second rehearsal.

## 11. Plan 1 (Ajay's model) joins the comparison (25 Dec, 18:00)
- **What it is:** Qwen3-1.7B trained on 8,574 checked solutions: 7,517 of its own and 1,057 from Qwen3-8B. It is finished, and its timed run on 2,000 puzzles took 83.8 of 120 minutes.
- **Chosen:** the rule in 5b applies unchanged to all three plans. It was written before Plan 1 was scored on `tune`.
- **Why a new test is needed:** Plan 1's 0.520 comes from its own 1,500 puzzles and five votes. Our `tune` scores use other puzzles and one answer. The two numbers cannot be compared. `plan1/notebooks/7_compare_on_tune.ipynb` scores Plan 1 on `tune` with the same program as the others.
- **Checked:** none of Plan 1's training puzzles is in `tune` or `lockbox`, and none of its puzzle types plays the "unseen" role in `tune`.
- **Exception for `lockbox`:** its types `match_count` and `sign_swap` are close to two types Plan 1 trained on (knockout matches and swapped signs). If Plan 1 wins, we report the lockbox score without these two types as well.
- **Safety:** Plan 1 is our fallback if Plans 2 and 3 fail or run late.
- **Folder:** Plan 1's files were moved into the same layout as Plans 2 and 3. `solve.py`, the data, the logs and the original notebooks are unchanged.

## 12. First comparison of Plans 2 and 3 on `tune` (25 Dec, 20:15)
- **Scores, one answer each:** Plan 3 (round 3, strength 0.5) 0.426; Plan 2 ("strong", strength 1) 0.411; untrained 0.379 and 0.394 in two runs of the same model. The official scorer gives the same numbers. Against the average of the two untrained runs, Plan 3 gains 3.9 points (95% range +0.3 to +7.6) and Plan 2 gains 2.4 (-0.7 to +5.6).
- **What the rule in 5b says:** the two plans are 1.5 points apart, so it is a tie. Both are Qwen3-1.7B, so the tie-breaker is fewer tokens per puzzle, and that is Plan 2 (400 against 636). Plan 1 has not been scored on `tune` yet, so there is no winner yet.
- **Why Plan 3 is not further ahead:** the small model copied the tutor's long, self-checking style. 30% of its answers reach the 1,024-token limit without an answer (untrained: 11%). At full strength it is 48%, and the score falls to 0.374. On the puzzles where Plan 3 does finish, it is right 76% of the time, and the untrained model gets 58 to 60% of the same puzzles.
- **Same input, different score:** the untrained model was run twice with identical settings and got 0.394 and 0.379. 27 of 960 results changed, probably because of rounding differences on the GPU. Differences of about 1.5 points between two versions therefore mean little.
- **Checked:** none of the training puzzles of either plan is in `tune`, `lockbox` or the rehearsal set. All 4,000 training solutions of Plan 2 have the right final answer. All six trained versions have different weights.
- **Speed:** one vote on 2,000 puzzles takes about 36 minutes for Plan 3 and 22 for Plan 2 on a T4, so Plan 3 can use fewer votes in the time limit.
- **Still missing:** Plan 1 on `tune`, and both plans with voting, as in the submitted program (`experiments/compare_votes.ipynb`).

## 13. Deadline moved to 29 December
- **Source:** the organisers' answer of 25 Dec. They also confirmed that the repository and the weights may become public right after the deadline.
- **Effect:** the final test set stays closed until the last candidate is chosen. Repository and weights stay private until the deadline has passed.

## 14. Plan 1 on the same puzzles (25 Dec, 20:50)
- **One answer each:** Plan 1 scored 0.425, and 0.418 when the same model answered again in the voting run. Plan 3 has 0.426 and Plan 2 has 0.411. All three are less than 2 points apart, so by the rule in 5b this is a tie. The tie-breaker, fewer tokens, hardly separates Plan 2 (400) and Plan 1 (410).
- **Five votes, as in the submitted program:** Plan 1 scored 0.495, the untrained model 0.457. The gain is 3.9 points (95% range +0.7 to +7.1). This confirms, on puzzles Ajay did not build, the gain he measured on his own test.
- **Voting matters more than any training so far:** it adds about 7 points to both models. After 1, 2, 3, 4 and 5 votes Plan 1 has 0.418, 0.436, 0.466, 0.479 and 0.495.
- **Time:** five votes on 2,000 puzzles would take Plan 1 about 92 minutes plus loading on a T4. Our `solve.py` would stop after four, because its time guard assumes that every pass is as long as the first. The fifth pass is much shorter. To be corrected in the final version.
- **Loading:** Plan 1 needed 19 minutes to load in this run, because Kaggle reads attached files over the network. From the local disk the same model size loads in under 2 minutes.
- **Still missing:** Plans 2 and 3 with voting (`experiments/compare_votes.ipynb`). There is no winner before that.

## 15. New tie-breaker: the score with voting (25 Dec, 23:41)
- **Rule in 5b, still valid:** the highest `tune` score with one answer wins if it leads by 2 points or more.
- **New, if plans are within 2 points:** the higher `tune` score with voting wins. We count only the votes that fit in the time limit for 2,000 puzzles on a T4.
- **If they are still within 2 points:** the faster plan wins, because it is safer on the judges' machine.
- **Replaces:** the old tie-breakers in 5b (safer model type, then fewer tokens per puzzle).
- **Why:** the judges run our program with voting, so this score measures what they measure. The old tie-breaker would have decided between Plans 1 and 2 on a difference of 10 tokens (410 against 400).
- **What we knew when we changed it:** the change was proposed before any voting score on `tune` was known. It was approved after Plan 1's voting score (0.495) and the untrained model's (0.457) were in, and before those of Plans 2 and 3. The report shows both scores for every plan and says when the rule changed.

## 16. Plan 1 wins the comparison of the three plans (25 Dec, 23:50)
- **Rule used:** section 15, committed to GitHub before the voting scores of Plans 2 and 3 were opened.

| `tune`, 960 puzzles | One answer | Votes that fit on a T4 | Score with those votes | Score with all 5 votes | Time for 5 votes on 2,000 puzzles |
|---|---|---|---|---|---|
| **Plan 1** | 0.425 | 5 | **0.495** | 0.495 | 94 min |
| Plan 2 | 0.411 | 5 | 0.470 | 0.470 | 98 min |
| Plan 3 | 0.426 | 2 | 0.445 | 0.520 | 170 min |
| Untrained | 0.379 / 0.394 | 5 | 0.457 | 0.457 | 94 min |

- **Result:** with one answer the plans are within 2 points. With the votes that fit, Plan 1 leads Plan 2 by 2.6 points and Plan 3 by 5.0. The times include 2 minutes for loading and are calculated from 960 puzzles, not measured on 2,000.
- **If the time guard is not corrected:** Plans 1 and 2 stop after four votes, at 0.479 and 0.462. That is less than 2 points, and Plan 1 is then still chosen because it is slightly faster.
- **What speaks for Plan 3:** with all five votes it has the best score of all. Its lead over Plan 1 is 2.5 points (95% range -1.6 to +6.3), so it is not proven. The judges' GPU would have to be about 1.6 times as fast as a T4 for five votes to fit. It has more computing power, but we found no measurement for this kind of work and cannot test it.
- **What holds Plan 3 back:** 36% of its answers are cut off at 1,024 tokens. They cost time and give no vote.
- **Plan 2:** 1.3 points above the untrained model with voting (95% range -1.7 to +3.9). This is not a proven gain.
- **The final test set is still closed.**

## 17. The final program uses its time better (26 Dec)
- **Problem:** the old `solve.py` assumed that every round of votes takes as long as the first. Plan 1 would have stopped after four votes although the fifth fits.
- **Chosen:** the program estimates the time of each batch from the length of the earlier answers to the same puzzles, with 25% and one minute in reserve. It starts a batch only if it should end before 105 minutes. Extra votes go to the least decided puzzles first, so a shortage of time costs little.
- **Rules:** this uses only the model's own answers and their length. The puzzle text is still only passed to the model.
- **Evidence:** the real saved answers of Plans 1 and 3 were replayed for 2,000 puzzles with a simulated clock:

| Speed of the GPU | Plan 1 | Plan 3 (round 3, strength 0.5) |
|---|---|---|
| 0.6 x T4 | 0.466, 102 min | 0.445, 101 min |
| 1.0 x T4 | **0.496, 96 min** | 0.481, 100 min |
| 1.3 x T4 | 0.496, 74 min | 0.494, 103 min |
| 1.6 x T4 | 0.496, 61 min | **0.508, 103 min** |

- **Effect on the choice:** Plan 3 improves from 0.445 to 0.481 on a T4. Plan 1 stays ahead by 1.5 points. That is under 2, and Plan 1 is also the faster one, so it is still chosen (section 15).
- **Not used:** shorter token limits for the extra votes, and giving up on puzzles after two unfinished answers. Both lowered Plan 1's score in the same replay.
- **Next:** a real timed run (`plan1/notebooks/8_final_rehearsal.ipynb`).

## 18. Teach Plan 3 to finish its answers (26 Dec)
- **Why:** Plan 3 learned the most, but 36% of its answers are cut off. They take the most time and give no vote.
- **Chosen:** two short training runs on the coached model, one per GPU (`plan3/notebooks/3_shorter_answers.ipynb`).
  - **mix:** normal training on 4,000 short, correct solutions.
  - **pairs:** preference training (DPO). For puzzles it did not finish, it sees a short correct solution next to its own unfinished answer and learns to prefer the first.
- **Why not only its own short solutions:** on seating, scheduling, coding and truth-teller puzzles it has almost none (0 to 4% of its saved answers). Plan 2's solutions by the untrained model fill these gaps.
- **Why the second method:** Plan 2 showed that normal training on correct answers changes the length only a little (cut-off answers fell from 11-12% to 10%). Preference training also shows the model what to avoid.
- **Comparison without training:** the coaching at strength 0.3.
- **Checked before the run:** the new loss gives the same values and gradients as an independent calculation. The whole notebook ran with tiny models.
- **Rule for using it:** it replaces Plan 1 only if it wins by section 15.

## 19. Error analysis on the shared test (26 Dec)
- **Chosen:** 40 wrong answers of Plan 1, drawn at random (seed 2026) from the 370 puzzles in `tune` where its five votes chose a wrong answer. Each has one cause and one line on what went wrong: `report/error_sample.csv`.
- **Instead of:** the 100 errors in `plan1/results/errors_to_label.csv`. They come from Plan 1's own test, not from the puzzles that all three plans share.
- **Who labelled:** Claude Code proposed the labels from the written solutions. The team checks them and marks each row in the column `checked_by_team`. The report says so.

## 20. Plan 3 "mix" replaces Plan 1 as our candidate (results of 26 Dec)
- **Rule used:** 5b, unchanged. The highest `tune` score with one answer wins if it leads by 2 points or more.

| `tune`, 960 puzzles | One answer | Five votes | Expected on a T4 | Cut off (one answer) |
|---|---|---|---|---|
| **Plan 3 "mix"** | **0.464** | **0.541** | **0.516** | 17% |
| Plan 3 "pairs", strength 1 / 0.5 | 0.434 / 0.461 | 0.486 / not run | not calculated | 13% / 18% |
| Plan 3 before this step (round 3, strength 0.5) | 0.426 | 0.520 | 0.445 | 30% |
| Plan 1, seed 0 / seed 1 | 0.418 / 0.420 | 0.495 / 0.488 | 0.482 | 11% / 12% |

- **Result:** "mix" leads Plan 1 by 4.6 points with one answer (95% range 1.1 to 8.0) and by 4.5 with five votes (0.9 to 8.0). It is also ahead with the votes that fit on a T4.
- **What it is:** the coached model of Plan 3, trained once more on 4,000 short, correct solutions. Most of them are its own.
- **Caution:** it is the best of four new versions scored on the same puzzles, so its score is probably a little too high. The final test set is still closed.
- **Checked:** the official scorer gives the same score. None of its training puzzles is in `tune`, `lockbox` or the rehearsal set.
- **Preference training ("pairs") shortened the answers most, but lost part of what the coaching had taught.** Not used.
- **Timed run of Plan 1:** passed, valid output, 102 minutes on one T4. Only four votes fitted, not five as calculated in sections 16 and 17. The rehearsal puzzles need about 20% more time each than the `tune` puzzles. "Expected on a T4" above takes this into account.
- **Not done:** Kaggle did not allow us to cut the internet during the timed run (`internet_blocked: false`).
- **Still missing:** a timed run of "mix".

## 21. Two experiments to improve "mix" (27 Dec)
- **Both team members work on Plan 3,** each with a different experiment. Plan 1 stays unchanged as the backup.
- **Experiment A, weak types** (`plan3/notebooks/4_kit_solutions.ipynb`): "mix" gets few blood relation, direction and coding puzzles right. Training only on the kit's solutions was much better on these types and on series, but cut the unseen score from 0.382 to 0.200. So the kit's procedures replace only these four types in the data of "mix": 1,600 of about 4,800 solutions. The notebook prints their share of the text.
  - **Two versions with the same puzzles:** the kit's own wording, and the same solutions rewritten by Qwen3-4B. This shows whether the wording or the procedure matters.
- **Experiment B, more puzzle types** (`plan3/notebooks/5_new_types.ipynb`): 12 new types, solved by "mix" itself. Ten are new, `mixture` and `letters` come from Plan 1. One version also gets more seating, scheduling, calendar and arithmetic.
- **Left out on Ajay's advice:** `symbols` and `counting`. They are close to `sign_swap` and `match_count` in the final test set.
- **Earlier evidence, from Ajay:** his mixed model "M1" scored 0.400 on his test, against 0.441 for the same kind of model without code-written solutions. It held only 123 code-written solutions and also masked surprising words, so it does not answer the question of experiment A.
- **Rule, fixed before any result:** we compare with "mix" on two tests: `tune` with up to three votes (about what fits on a T4), and Plan 1's 1,500 puzzles with one answer. A change is kept if it gains at least 1 point on average over both tests, and if the unseen score is not more than 3 points lower on either test. If several versions pass, the highest average wins. What passes is combined and trained once more.
- **If nothing passes:** "mix" is submitted.
- **Checked before the run:** 5,000 new puzzles against independent answer checkers, no errors. No new puzzle is in any test set or in the first training pool. The final test set is not in the uploaded files.

## 22. The judges' machine, and submitting before the trial run (27 Dec)
- **Known from the rules (Appendix B):** one RTX 4000 Ada with 20 GB. The rules also say that a run which finishes within 120 minutes on a T4 will finish on their server.
- **What this means:** we expect it to be at least as fast as a T4. On paper it has about 3.3 times the computing power and about 1.1 times the memory speed. We have not measured our model on it.
- **What "mix" would score on `tune`,** by replaying its saved answers. Real puzzles are assumed to take 20% longer, as in the timed run of Plan 1:

| Judges' GPU compared with a T4 | Score of "mix" | What fits |
|---|---|---|
| Same speed | 0.516 | two full votes and part of the third |
| 1.5 times | 0.531 | three votes and part of the fourth |
| 2 times or more | 0.543 | all five votes, in 88 minutes or less |

- **No change to `solve.py`:** it measures its own speed, uses as many votes as fit and stops at 105 minutes.
- **We keep judging models by the votes that fit on a T4,** because that is the only speed we can test. Testing more than five votes becomes more useful, because at twice the speed there is time left.
- **Submission moved forward:** the rules say every submission gets a trial run about 24 hours before the deadline, so around the night of 28 Dec. Our schedule had the submission on 29 Dec. A complete, working version now goes in by the evening of 28 Dec: the best model that has passed its own timed run by then.
- **Why:** it is the only test on the real machine, and a failure there would mean a score of 0 in the final run.

## 23. Results of experiments A and B: "own_words" is the new best model (27 Dec)

| Model | `tune`, up to 3 votes | Plan 1's test, one answer | Average change against "mix" | Unseen, `tune` / Plan 1's test | Rule of section 21 |
|---|---|---|---|---|---|
| "mix" (before) | 0.515 | 0.554 | | | |
| **A, own_words** | **0.549** | **0.560** | **+2.0** (95% range -0.2 to +4.1) | +0.2 / -1.3 | **kept** |
| A, kit_words | 0.493 | 0.551 | -1.3 (-3.5 to +1.0) | -1.5 / -0.7 | dropped |
| B, new_types | 0.522 | 0.544 | -0.2 (-2.2 to +1.8) | +1.2 / -2.0 | dropped |
| B, new_types_more | 0.528 | 0.546 | +0.2 (-1.6 to +2.1) | -1.0 / -3.5 | dropped |

- **Choice:** "own_words" replaces "mix". It is the only version that passes the rule. The range still includes a small loss, so the gain is likely but not proven.
- **The wording matters, not only the method.** Both versions of A practise the same puzzles with the same steps. The kit's own wording made the model worse overall, the rewritten text made it better.
- **More puzzle types did not help with unseen types.** Twelve extra types changed the unseen score by +1.2 and -2.0 points on the two tests. This is a useful negative result for the report.
- **What got better:** blood relations and direction on both tests, for example harder direction puzzles on Plan 1's test from 0.28 to 0.76.
- **What got worse:** series, in all four comparisons (seen and harder, on both tests).
- **What still goes wrong:** harder puzzles. In the wrong answers we read, the model often knew the method but slipped in a long chain of steps. Harder scheduling puzzles mostly run into the 1,024-token limit.
- **Checked:** all scores were computed again from the saved answers with the official scorer and agree with Kaggle's.

## 24. Next round: longer puzzles, other settings, more votes (27 Dec, evening)
- **Notebook 6** (`plan3/notebooks/6_longer_puzzles.ipynb`):
  - "series_back": the data of own_words, but series gets its old solutions from "mix" back.
  - "longer": the same plus up to 1,200 rewritten solutions for longer direction, blood relation, coding and calendar puzzles.
- **Notebook 7** (`plan3/notebooks/7_settings_and_votes.ipynb`), with the data of own_words:
  - "seed_1": the same training with another random seed, to see how much is luck.
  - "two_epochs": the training data is read twice.
  - own_words with up to nine votes, in case the judges' GPU is fast.
- **Why longer puzzles:** the harder score is our lowest one, and the total is a weighted product, so the lowest part is where a gain counts most.
- **Limit of our test:** the generator for these puzzles and the harder part of our tests come from the same team. Our longest test puzzles stay longer than the training puzzles, the coding words are different and no puzzle is shared. Even so, the harder score may rise more on our test than on the hidden one. Plan 1's test was written separately and is the better check.
- **Rule, fixed before any result:** the base is the average of own_words and seed_1 on each test. A change is kept if it gains at least 1 point on average over both tests, and the unseen score is not more than 3 points lower on either. The highest average wins. If data and settings both pass, they are combined in one more training run on 28 Dec, if time allows. If nothing passes, own_words is submitted, not the luckier of the two seeds.
- **Votes:** the limit in `solve.py` goes from five to nine only if nine votes score at least 1 point more than five.
- **Checked before the run:** 4,000 longer puzzles against independent answer checkers, no errors.

## 25. Results of notebooks 6 and 7: "longer" is the new best model (28 Dec)
The base is the average of the two trainings of own_words (seeds 0 and 1): 0.539 on `tune` with up to 3 votes, 0.560 on Plan 1's test with one answer.

| Model | `tune`, up to 3 votes | Plan 1's test, one answer | Average change against the base | Unseen, `tune` / Plan 1's test | Rule of section 24 |
|---|---|---|---|---|---|
| **longer** | **0.582** | **0.589** | **+3.6** (95% range +1.7 to +5.5) | -1.2 / +2.3 | **kept** |
| two_epochs | 0.520 | 0.588 | +0.4 (-1.4 to +2.2) | 0.0 / +1.5 | dropped |
| series_back | 0.566 | 0.541 | +0.4 (-1.5 to +2.2) | +0.8 / -0.7 | dropped |
| own_words, seed 0 / seed 1 | 0.549 / 0.529 | 0.560 / 0.559 | | | base |

- **Choice:** "longer" is the model we submit, unless a later one passes the same kind of rule. It is the only version that passes, and the whole range is above zero. No settings change passed, so nothing is combined.
- **Where the gain comes from:** mostly direction puzzles. On `tune`, harder ones rose from 0.23 to 0.80 and normal ones from 0.53 to 0.90 (against own_words, seed 0). Harder blood relations rose from 0.28 to 0.48 on Plan 1's test, but not on `tune`.
- **What did not work:** coding. Only 15% of the rewritten longer coding solutions were usable, because Qwen3-4B often did not finish them, so just 67 were added. Coding, scheduling and harder calendar puzzles are still weak.
- **How much is luck:** two trainings that differ only in the random seed scored 0.549 and 0.529 on `tune`, and 0.560 and 0.559 on Plan 1's test. A gain of 2 points on `tune` alone therefore proves little.

**Votes.** own_words with up to nine votes: 0.571 with five, 0.596 with seven, 0.591 with nine. Nine is 1.9 points better than five (95% range +0.1 to +3.7), so the limit goes up, as fixed in section 24.
- **Changed order in `solve.py`:** five votes for every open puzzle first, as before. If time is left, only puzzles where the best answer leads by at most one vote get more, up to nine.
- **Why:** nine votes for every open puzzle scored lower than five at medium GPU speed in our simulation (0.561 against 0.572), because time went into puzzles that were almost decided. The new order scores the same as nine for all (0.590 against 0.591) with 20% fewer tokens, and it was never worse than five votes at the speeds we simulated.
- **Time:** in the simulation it stops by 102 minutes at every speed, from two thirds of a T4 to 2.5 times a T4. The timed run in `plan3/notebooks/8_package_and_rehearsal.ipynb` checks this for real.

## 26. One more round: scheduling, seating and calendar (28 Dec)
- **What:** `plan3/notebooks/9_other_weak_types.ipynb`, on Ajay's account, while the timed run of "longer" goes on.
  - "rest": the data of longer, plus up to 1,000 rewritten solutions of scheduling, seating and calendar puzzles from the kit.
  - "rest_more": the same plus up to 600 more solutions of longer blood relation and calendar puzzles.
- **Why:** these types are still weak, and the training data of "longer" has only 128 scheduling and 225 seating solutions. Rewritten solutions helped blood relations and direction.
- **Why short scheduling solutions:** our model often runs out of tokens on this type. So only puzzles whose worked solution in the kit is short are used.
- **Alternatives:** stop here. That is safer for the schedule, but "longer" is ready to submit either way, so the round costs only GPU hours.
- **Rule, fixed before any result:** the base is "longer" (0.582 on `tune` with up to 3 votes, 0.589 on Plan 1's test with one answer). A version replaces it only if it gains at least 1 point on average over both tests, and the unseen score is not more than 3 points lower on either. This is strict, because "longer" was itself picked as the best of several and may have been a little lucky.
- **The final test set stays closed** until the last model is fixed.

## 27. Results of notebooks 8 and 9: "longer" passes its timed run, "rest" is the last candidate (28 Dec)
**Timed run of "longer":** the organisers' command on 2,000 puzzles finished in 100.8 minutes on one T4. All 2,000 puzzles got two votes and 1,750 got a third. 1,827 have an answer; for the other 173 no attempt reached an `ANSWER:` line. Kaggle did not allow us to cut the internet for this run, so it ran in offline mode only by its settings.

**Votes:** "longer" scores 0.582 on `tune` with up to three votes, 0.603 with five and 0.635 with nine. Nine is 5.2 points better than three (95% range +3.2 to +7.2). On a T4 only about three votes fit for 2,000 puzzles. The organisers' GPU should fit more, but we have not measured it.

**Round 3**, against "longer" (0.582 / 0.589):

| Model | `tune`, up to 3 votes | Plan 1's test, one answer | Average change | Unseen, `tune` / Plan 1's test | Rule of section 26 |
|---|---|---|---|---|---|
| **rest** | **0.606** | **0.591** | **+1.3** (95% range -0.7 to +3.2) | -1.3 / -0.5 | **passed** |
| rest_more | 0.619 | 0.576 | +1.2 (-0.8 to +3.1) | -1.0 / -4.3 | failed: unseen on Plan 1's test |

- **Choice:** "rest" becomes the last candidate, because it passes the rule that we fixed before the results. The gain is small and not proven: the range includes zero. In 91% of the resampled tests it is better than "longer".
- **What it did not repair:** harder scheduling stays at 3%, and only 19% of the rewritten scheduling and 30% of the seating solutions were usable. Most were not finished in time.
- **Order:** "longer" is submitted first, because it is complete and timed. "rest" replaces it only if its own timed run passes.
- **No more training after this.** `plan3/notebooks/10_final_model.ipynb` (later replaced, see section 29) does the timed run of "rest" and opens the final test set once, for "rest" and for the untrained model with the same number of votes. The result is reported as it is and does not change the choice.

## 28. One submission, no trial run (28 Dec, evening)
- **New information:** the organisers told us that there is no trial run. We can submit only once, until 29 December, 11:59 PM. This replaces the plan of sections 22 and 27 to submit "longer" first.
- **What changes:** nothing is submitted on 28 December. "longer" stays complete and ready as the fallback.
- **Our own check instead of the trial run:** before submitting, we take a fresh copy of the final commit, download the weights from the link in the README and follow the README's commands exactly on Kaggle. A failure on the real server would score 0, so this check is not optional.
- **Target:** submit by about 6 PM on 29 December, to leave time for problems. Repository and weights become public only after the deadline.

## 29. Final plan: test one mix of our three best versions, then stop (28 Dec, night)
Both of us agreed on this plan before any of its results were known. We are at college from 9 am to 5 pm on 29 December, so everything runs unattended.

- **What:** "mix" is the coached model plus the average of the three changes learned by "longer", "rest" and "rest_more". All three were trained from the same coached model with the same settings. Nothing is trained. (This is not the "mix" of section 20, an earlier version trained on 4,000 own solutions.)
- **Why it may help:** the three changes point in a similar direction (similarity 0.63 to 0.71 over all layers) but each has its own noise. Averaging keeps the shared part and cancels some of the noise. The model keeps its size and speed.
- **How:** for each version we compute the full change of every weight matrix (B x A x scaling), add one third of each to the coached model in fp32, and convert to fp16 once (`plan3/mix_lora.py`). Averaging the A and B parts separately would be wrong.
- **Checks before scoring:** same base and same layers for all three; mixing three copies of "rest" must give "rest"; the mixed change must be 0.88 to 0.92 times as long as the average of the three (computed from the files: 0.881); 1,720,574,976 parameters.
- **Only this one equal mix is tested.** No other weights or strengths, because every extra try makes a lucky pass more likely.

**Rule, fixed before the result.** We checked the numbers of "rest" against the raw output of notebook 9: 0.6062 on `tune` with up to 3 votes and 0.5909 on Plan 1's test with one answer, average 0.5985. "mix" replaces "rest" only if

1. the average of both tests is at least **0.6085**, and
2. unseen is not more than 3 points below "rest" on either test: at least 0.7512 on `tune` (rest: 0.7812) and 0.5933 on Plan 1's test (rest: 0.6233).

Otherwise "rest" is our final model.

| Notebook | When | What |
|---|---|---|
| `10_A_mix_test.ipynb` | tonight | builds, checks and scores "mix", prints PASS or FAIL |
| `11_B_timed_run_rest.ipynb` | tonight | the organisers' command with "rest" on 2,000 puzzles |
| `12_C_final_model.ipynb` | 29 Dec, before 8:30 am | for the final model only: the timed run if it is "mix", then the final test set |

- **Fallbacks:** if the timed run of "mix" fails, we submit "rest". If that of "rest" fails too, we submit "longer", which passed its timed run in 100.8 minutes.
- **The final test set** is opened once, by notebook C, for the final model and the untrained one with the same settings. The result is only reported. Notebook C keeps it closed if the timed run fails.
- **This changes section 27**, where "rest" was the last candidate. These three notebooks replace the earlier notebook 10, which would have opened the final test set for "rest" right away.
- **Reproducibility:** training data, settings, seeds, losses and learning rates, hardware and GPU hours of the coaching and of all three versions are in `logs/` and `generated_data/`, whichever model wins.
- **Submission:** together, by 9 pm on 29 December. No new training.
- **Check before submitting** (section 28): `13_D_check_submission.ipynb` takes a fresh copy of the final commit and the weights from the link, installs only what the README says, and runs the organisers' command on 96 `tune` puzzles with downloads blocked. This matters because our notebooks also ran `vllm download-kernels`, which the README does not mention. We do not know yet whether the program runs as well without it.

## 30. The mix misses the pass mark, so "rest" is the final model (29 Dec)
| | `tune`, up to 3 votes | Plan 1's test, one answer | Average | Unseen, `tune` / Plan 1's test |
|---|---|---|---|---|
| **rest** | 0.6062 | 0.5909 | **0.5985** | 0.7812 / 0.6233 |
| mix | 0.6217 | 0.5938 | 0.6078 | 0.7833 / 0.6200 |

- **Rule of section 29:** an average of at least 0.6085 was needed. "mix" reached 0.6078, so it failed, by less than a tenth of a point. Its unseen scores were fine. We calculated the scores again from the saved answers and got the same numbers.
- **Decision:** "rest" is submitted. The gain of the mix is 0.9 points, with a 95% range from -1.0 to +2.7, so it may be luck. We fixed the pass mark before the result for exactly this case and do not move it afterwards.
- **What we learned:** averaging three versions was at least not worse than the best of them, without any training. With more test puzzles it might be a proven gain.
- **Timed run of "rest":** the organisers' command on 2,000 puzzles finished in 101.1 minutes on one T4. The validator accepts the output. All puzzles got two votes and 1,750 got a third; 1,792 have an answer. As before, Kaggle did not let us cut the internet.
- **Next:** notebook C uploads the weights of "rest" and opens the final test set, for "rest" and the untrained model.
- **Weights link:** version 1 of the Kaggle dataset has the right files but not the folder `base/`, which `solve.py` needs. Notebook `14_E_weights_folder.ipynb` checked the SHA-256 and uploaded the same files inside `base/`. We submit **version 2**.
- **Notebooks:** A and B are in the repository as they ran. They contain an extra cell that uploads the results to a private Kaggle dataset; the experiments themselves are unchanged.
- **Error analysis of the final model:** `report/error_sample.csv` now holds 40 wrong answers of "rest" instead of Plan 1's (section 19 describes the old sample). They were drawn at random (seed 29) from the 256 puzzles in `tune` where its three votes chose a wrong answer. Claude Code read the solutions and proposed the causes.

## 31. Our tests share some puzzles, and how we report the final test (29 Dec, morning, before the final test was opened)
Found in a last cross-check of all files:

- **What is shared:** the "seen" puzzles of all our tests come from the 1,000 labelled puzzles of the starter kit (`dev.jsonl`). Plan 1's test was written separately, so nobody compared it with the other two until now. 138 of the 240 seen puzzles in `tune` and 121 of the 200 seen puzzles in `lockbox` are also in Plan 1's test. `tune` and `lockbox` share none. No harder or unseen puzzle is shared.
- **Similar types:** grid paths are an unseen type in both `tune` and Plan 1's test. Two unseen types of `lockbox` resemble types in Plan 1's test: `balance_scale` (its `balance`) and `sign_swap` (its `symbols`). None of these types is in the training of the submitted model.
- **Not affected:** training. We checked again that no training puzzle is in any test.
- **Does it change the choice of the model?** No. Without the 138 shared puzzles in Plan 1's test, "rest" is 1.35 points better than "longer" (before: 1.3), and "mix" is 0.75 points better than "rest" (before: 0.9). If we leave out its grid paths too, the values are 1.3 and 0.6.
- **Decision, fixed before the result:** we used Plan 1's test to choose, so the main result of the final test leaves out the 121 shared puzzles: 679 puzzles (79 seen, 200 harder, 400 unseen). The score of all 800 is reported next to it. Notebook C runs unchanged on all 800, and the 121 are left out when we calculate the score from the saved answers.
- **Instead of:** drawing new seen puzzles. That would mean changing the test and the notebook an hour before the run.
- **Weakness:** only 8 to 12 puzzles per seen type are left, so the seen score has a larger statistical error.

## 32. Result of the final test (29 Dec)
Notebook C opened the final test once, for "rest" and the untrained model, with up to nine votes. We report it as fixed in section 31.

| Objective | One answer | Three votes | Five votes | Nine votes | Seen | Harder | Unseen |
|---|---|---|---|---|---|---|---|
| Untrained, 679 puzzles | 0.397 | 0.472 | 0.495 | 0.496 | 0.424 | 0.310 | 0.792 |
| **"rest", 679 puzzles** | 0.542 | 0.596 | 0.627 | **0.655** | 0.596 | 0.525 | 0.830 |
| Untrained, all 800 | 0.418 | 0.478 | 0.500 | 0.503 | 0.445 | 0.310 | 0.792 |
| "rest", all 800 | 0.559 | 0.625 | 0.660 | 0.683 | 0.685 | 0.525 | 0.830 |

- **Gain:** 15.9 points on the 679 puzzles (95% range 10.6 to 21.4), 18.0 on all 800 (14.0 to 22.0).
- **Where it comes from:** harder puzzles +21.5 points, seen +17.2, unseen +3.8 (0.6 to 6.7). Three of the four unseen types were easy for the untrained model too; swapped signs rose from 36% to 51%.
- **What did not work:** harder scheduling stayed at 20%. Harder blood relations fell from 32% to 16%; on `tune` they had risen from 17% to 27%, so with 25 and 30 puzzles this may be chance.
- **Effect on the choice of the model:** none, as decided before. The model has the SHA-256 that was timed and submitted.

## Results
| Date | Model | Test set | Objective | Notes |
|---|---|---|---|---|
| 24 Dec | Qwen3-1.7B untrained | old proxy, 1,500 | 0.378 | error about 0.013 |
| 24 Dec | code-written solutions, strength 0.75 | old proxy, 1,500 | 0.397 | not a proven gain |
| 24 Dec | kit solutions only | old proxy, 1,500 | 0.275 | worse |
| 25 Dec | Plan 1, one answer | old proxy, 1,500 | 0.457 | untrained in the same way: 0.378 |
| 25 Dec | Plan 1, five votes | old proxy, 1,500 | 0.520 | untrained in the same way: 0.457 |
| 25 Dec | Plan 1, five votes | its own lockbox, 500 | 0.306 | untrained in the same way: 0.286, a tie |
| 25 Dec | Qwen3-1.7B untrained | tune, 960 | 0.394 | seen 0.392, harder 0.213, unseen 0.629 |
| 25 Dec | Noema-2B untrained | tune, 960 | 0.318 | 31% cut off |
| 25 Dec | Qwen3.5-2B text part, untrained | tune, 960 | 0.311 | 38% cut off |
| 25 Dec | LFM3-1.7B without / with thinking | tune, 960 | 0.242 / 0.200 | 70% / 67% cut off |
| 25 Dec | Qwen3-1.7B untrained, second run | tune, 960 | 0.379 | seen 0.375, harder 0.200, unseen 0.617; 11% cut off |
| 25 Dec | Plan 2 "gentle", strength 0.5 / 1 | tune, 960 | 0.408 / 0.400 | 11% / 10% cut off, about 400 tokens |
| 25 Dec | Plan 2 "strong", strength 0.5 / 1 | tune, 960 | 0.404 / 0.411 | at strength 1: seen 0.383, harder 0.229, unseen 0.671; 10% cut off, 400 tokens |
| 25 Dec | Plan 3 round 3, strength 0.5 | tune, 960 | 0.426 | seen 0.467, harder 0.188, unseen 0.735; 30% cut off, 636 tokens |
| 25 Dec | Plan 3 round 1 / round 3, strength 1 | tune, 960 | 0.382 / 0.374 | 47% / 48% cut off, 739 tokens |
| 25 Dec | Plan 1, one answer | tune, 960 | 0.425 | seen 0.450, harder 0.213, unseen 0.683; 12% cut off, 410 tokens |
| 25 Dec | Plan 1, five votes | tune, 960 | 0.495 | seen 0.504, harder 0.275, unseen 0.760; 1,663 tokens |
| 25 Dec | Qwen3-1.7B untrained, five votes | tune, 960 | 0.457 | seen 0.413, harder 0.258, unseen 0.756; 1,628 tokens |
| 25 Dec | Plan 2 "strong", strength 1, five votes | tune, 960 | 0.470 | seen 0.438, harder 0.279, unseen 0.731; 1,610 tokens |
| 25 Dec | Plan 3 round 3, strength 0.5, five votes | tune, 960 | 0.520 | does not fit in the time limit on a T4; seen 0.550, harder 0.271, unseen 0.815; 2,580 tokens |
| 25 Dec | Plan 3 round 3, strength 0.5, two votes | tune, 960 | 0.445 | what fits on a T4; seen 0.492, harder 0.196, unseen 0.765 |
| 26 Dec | Plan 3 "mix", one answer / five votes | tune, 960 | 0.464 / 0.541 | five votes: seen 0.567, harder 0.292, unseen 0.829; 2,273 tokens |
| 26 Dec | Plan 3 "pairs", strength 1, one answer / five votes | tune, 960 | 0.434 / 0.486 | five votes: seen 0.508, harder 0.254, unseen 0.765; 1,755 tokens |
| 26 Dec | Plan 3 "pairs", strength 0.5, one answer | tune, 960 | 0.461 | 18% cut off, 541 tokens |
| 26 Dec | Plan 3 round 3, strength 0.3, one answer | tune, 960 | 0.431 | 22% cut off, 585 tokens |
| 26 Dec | Plan 1, five votes, seed 1 | tune, 960 | 0.488 | seed 0 gave 0.495 |
| 27 Dec | A "own_words", one answer / three votes | tune, 960 | 0.498 / **0.549** | three votes: seen 0.558, harder 0.321, unseen 0.810; 13% cut off |
| 27 Dec | A "kit_words", one answer / three votes | tune, 960 | 0.463 / 0.493 | three votes: seen 0.562, harder 0.229, unseen 0.794 |
| 27 Dec | B "new_types", one answer / three votes | tune, 960 | 0.459 / 0.522 | three votes: seen 0.550, harder 0.271, unseen 0.821 |
| 27 Dec | B "new_types_more", one answer / three votes | tune, 960 | 0.479 / 0.528 | three votes: seen 0.558, harder 0.288, unseen 0.798 |
| 27 Dec | "mix", one answer | Plan 1's test, 1,500 | 0.554 | seen 0.562, harder 0.474, unseen 0.615 |
| 27 Dec | A "own_words", one answer | Plan 1's test, 1,500 | 0.560 | seen 0.600, harder 0.476, unseen 0.602 |
| 27 Dec | A "kit_words", one answer | Plan 1's test, 1,500 | 0.551 | seen 0.600, harder 0.442, unseen 0.608 |
| 27 Dec | B "new_types" / "new_types_more", one answer | Plan 1's test, 1,500 | 0.544 / 0.546 | unseen 0.595 / 0.580 |
| 28 Dec | **"longer"**, one answer / three votes | tune, 960 | 0.541 / **0.582** | three votes: seen 0.592, harder 0.379, unseen 0.794; 15% cut off |
| 28 Dec | "series_back", one answer / three votes | tune, 960 | 0.495 / 0.566 | three votes: seen 0.583, harder 0.338, unseen 0.815 |
| 28 Dec | "two_epochs", one answer / three votes | tune, 960 | 0.477 / 0.520 | three votes: seen 0.633, harder 0.238, unseen 0.806 |
| 28 Dec | "own_words", seed 1, one answer / three votes | tune, 960 | 0.477 / 0.529 | three votes: seen 0.567, harder 0.283, unseen 0.802 |
| 28 Dec | "own_words", five / seven / nine votes | tune, 960 | 0.571 / 0.596 / 0.591 | nine votes: seen 0.604, harder 0.363, unseen 0.838; 3,658 tokens |
| 28 Dec | **"longer"**, one answer | Plan 1's test, 1,500 | **0.589** | seen 0.645, harder 0.492, unseen 0.628 |
| 28 Dec | "two_epochs" / "series_back" / "own_words" seed 1, one answer | Plan 1's test, 1,500 | 0.588 / 0.541 / 0.559 | unseen 0.620 / 0.598 / 0.608 |
| 28 Dec | **"longer"**, five / nine votes | tune, 960 | 0.603 / **0.635** | nine votes: seen 0.654, harder 0.442, unseen 0.815; 2,883 tokens |
| 28 Dec | **"rest"**, one answer / three votes | tune, 960 | 0.549 / **0.606** | three votes: seen 0.642, harder 0.408, unseen 0.781 |
| 28 Dec | "rest_more", one answer / three votes | tune, 960 | 0.568 / 0.619 | three votes: seen 0.671, harder 0.417, unseen 0.783 |
| 28 Dec | **"rest"**, one answer | Plan 1's test, 1,500 | **0.591** | seen 0.637, harder 0.510, unseen 0.623 |
| 28 Dec | "rest_more", one answer | Plan 1's test, 1,500 | 0.576 | seen 0.660, harder 0.492, unseen 0.585 |
| 28 Dec | "mix" of longer, rest and rest_more, three votes | tune, 960 | 0.622 | seen 0.675, harder 0.421, unseen 0.783 |
| 28 Dec | "mix" of longer, rest and rest_more, one answer | Plan 1's test, 1,500 | 0.594 | seen 0.645, harder 0.516, unseen 0.620 |
| 29 Dec | **"rest"**, nine votes | **final test, 679** | **0.655** | seen 0.596, harder 0.525, unseen 0.830; all 800: 0.683 |
| 29 Dec | Qwen3-1.7B untrained, nine votes | final test, 679 | 0.496 | seen 0.424, harder 0.310, unseen 0.792; all 800: 0.503 |
