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
- **Evidence:** pending (notebook 1).

## 4. Train on the model's own answers, not on answers written by code (Plan 2)
- **Why:** in last night's run, solutions in a foreign style lowered the score. The model's own correct solutions keep its style and only make its good behaviour more frequent.
- **Alternative:** solutions from a commercial AI. Rejected: free limits are too small (for example 100 requests per day), Gemini's terms do not allow using its output to build competing models, and xAI's appear to say the same.
- **Evidence:** pending (notebook 2).

## 5. Tutor: Qwen3-4B-Instruct-2507 (Plan 3)
- **Chosen instead of** Qwen3-8B, which was in the first proposal.
- **Why:** it fits on a T4 in fp16 without compression, it was built to answer without a long thinking phase, and it uses exactly the same vocabulary as Qwen3-1.7B, which this method needs.
- **Safety check:** the run first compares both models on 400 puzzles that are never trained on. If the tutor is not at least 5 points better, it stops.
- **Evidence:** tokenizer files of both models are identical (checked). Published MMLU-Pro without thinking: 69.6 for the tutor, 40.2 for the small model. On our puzzles: pending.

## 6. Test sets
- `tune` (960 puzzles) is used for all decisions. `lockbox` (800 puzzles) is opened once, for the winner only.
- **Checked:** no training puzzle appears in either set. The training pool contains none of the puzzle types that play the "unseen" role in them.

## 7. Votes per puzzle
- **Chosen:** up to 5 answers per puzzle and a majority vote, stopping early when the vote is decided. No new pass starts after 90 minutes; everything stops at 105 (limit 120).
- **Evidence:** speed on the T4 is about 600 tokens per second. The final rehearsal measures the real time.

## Results
| Date | Model | Test set | Objective | Notes |
|---|---|---|---|---|
| 24 Dec | Qwen3-1.7B untrained | old proxy, 1,500 | 0.378 | error about 0.013 |
| 24 Dec | code-written solutions, strength 0.75 | old proxy, 1,500 | 0.397 | not a proven gain |
| 24 Dec | kit solutions only | old proxy, 1,500 | 0.275 | worse |
