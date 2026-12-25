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
- **Evidence:** pending (notebook 2).

## 5. Tutor: Qwen3-4B-Instruct-2507 (Plan 3)
- **Chosen instead of** Qwen3-8B, which was in the first proposal.
- **Why:** it fits on a T4 in fp16 without compression, it was built to answer without a long thinking phase, and it uses exactly the same vocabulary as Qwen3-1.7B, which this method needs.
- **Safety check:** the run first compares both models on 400 puzzles that are never trained on. If the tutor is not at least 5 points better, it stops.
- **Evidence:** tokenizer files of both models are identical (checked). Published MMLU-Pro without thinking: 69.6 for the tutor, 40.2 for the small model. On our puzzles: pending.

## 5b. Rule for choosing between Plan 2 and Plan 3 (fixed on 25 Dec, 16:35, before any result was known)
- The version with the highest objective on `tune` is submitted.
- If two versions are less than 2 points apart, the difference is within the statistical error. Then we take the one that is safer on the judges' machine: a Qwen3-1.7B version before a newer model type, because it loads faster in vLLM. If that is equal too, the one with fewer tokens per puzzle, which is the official tie-breaker.
- If no trained version beats its untrained model by 2 points, we say so in the report and submit the best one anyway.

## 6. Test sets
- `tune` (960 puzzles) is used for all decisions. `lockbox` (800 puzzles) is opened once, for the winner only.
- **Checked:** no training puzzle appears in either set. The training pool contains none of the puzzle types that play the "unseen" role in them.

## 7. Votes per puzzle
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
