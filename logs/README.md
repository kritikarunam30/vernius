# Logs of the submitted model

Built for the submitted model, "longer". All runs used free Kaggle T4 GPUs.

| Path | Contents |
|---|---|
| `final_weights.json` | SHA-256 of the weights, parameters, settings, hardware, GPU hours, result of the timed run |
| `step1_coaching/` | word-by-word coaching by Qwen3-4B (`plan3/distill.py`): settings, loss and learning rate per step, accuracy per round |
| `step2_longer/` | training on written solutions (`plan3/train.py`): settings, loss and learning rate, and how the training set was made up |
| `timed_run/` | the organisers' command on 2,000 puzzles, on one T4: log, time, number of answers, engine |
