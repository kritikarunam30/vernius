# Logs of our final versions

The final model is either "rest" or "mix", the average of "longer", "rest" and "rest_more"; "longer" is the fallback. The records of all three are kept here. See `DECISIONS.md`, section 29. All runs used free Kaggle T4 GPUs. The method, the commands and the mixing script are in [`plan3/README.md`](../plan3/README.md), under "Reproduce the weights".

| Path | Contents |
|---|---|
| `final_weights.json` | for "longer": SHA-256 of the weights, parameters, settings, hardware, GPU hours, result of the timed run |
| `step1_coaching/` | word-by-word coaching by Qwen3-4B (`plan3/distill.py`), the start of all three versions: settings, seeds, loss and learning rate per step, accuracy per round (`reward_curve.json`), hardware and GPU hours (`run_summary.json`) |
| `step2_longer/`, `step2_rest/`, `step2_rest_more/` | training on written solutions (`plan3/train.py`): settings, seeds, loss and learning rate, hardware, GPU hours, and how the training set was made up |
| `timed_run_longer/` | the organisers' command with "longer" on 2,000 puzzles, on one T4: log, time, number of answers, engine |
