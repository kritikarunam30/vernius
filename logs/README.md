# Logs of our final versions

The submitted model is "rest". All runs used free Kaggle T4 GPUs. The method, the commands and the mixing script are in [`plan3/README.md`](../plan3/README.md), under "Reproduce the weights".

| Path | Contents |
|---|---|
| `final_weights.json` | for "rest": SHA-256 of the weights, parameters, settings, hardware, GPU hours, result of the timed run |
| `step1_coaching/` | word-by-word coaching by Qwen3-4B (`plan3/distill.py`), the start of all three versions: settings, seeds, loss and learning rate per step, accuracy per round (`reward_curve.json`), hardware and GPU hours (`run_summary.json`) |
| `step2_longer/`, `step2_rest/`, `step2_rest_more/` | training on written solutions (`plan3/train.py`): settings, seeds, loss and learning rate, hardware, GPU hours, and how the training set was made up |
| `mix_test/` | scores of "mix", the average of the three versions, and the check of our rule (not submitted) |
| `timed_run_longer/` | the organisers' command with "longer" on 2,000 puzzles, on one T4: log, time, number of answers, engine |
| `timed_run_rest/` | the organisers' command with "rest" on 2,000 puzzles, on one T4: log, time, number of answers, engine |
| `final_test/` | the final test, opened once on 29 December: all answers of "rest" and of the untrained model to the 800 puzzles in `plan3/eval/lockbox.jsonl`, up to nine votes. `results.jsonl` has the scores of all 800. The report leaves out 121 puzzles that are also in our development test (DECISIONS, section 31) |
