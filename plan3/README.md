# Plan 3: word-by-word coaching (on-policy distillation)

Qwen3-1.7B writes its own answers. A larger open model, Qwen3-4B-Instruct-2507, reads each answer and gives its probability for every possible next word. The small model is trained to move towards those probabilities. The large model is used only during training; the final program contains only the small model.

## Run it on Kaggle

1. Kaggle → **Create → New Dataset** → upload `plan3_upload.zip` → keep it **Private** → name it `plan3-code`.
2. **Create → New Notebook → File → Import Notebook** → choose the file from `notebooks/`.
3. On the right: **Accelerator: GPU T4 x2**, **Internet: on**, **Add Input → Your Work → Datasets → plan3-code**.
4. Press **Save Version → Save & Run All (Commit)**. You can close the tab.

| Notebook | Time | Extra input | What to send back |
|---|---|---|---|
| `1_coaching.ipynb` | about 4 h, or 30 min if the tutor is not good enough | none | everything below "SEND THIS BACK" |
| `2_final_rehearsal.ipynb` | about 2 h | output of notebook 1; set `ADAPTER` to the best round | everything below "SEND THIS BACK" |

Notebook 2 is run **once**, only if Plan 3 beats Plan 2. It opens the final test set, which must not be used to choose between models.

**To continue an interrupted run:** add the output of the interrupted version as an input and run notebook 1 again. Finished rounds and saved answers are reused.

## How one round works

1. The current small model answers 1,280 puzzles, using both GPUs.
2. 20 training steps of 64 answers each. The small model is on GPU 0 and the tutor on GPU 1. The loss is the exact reverse KL divergence over the full vocabulary on every answer token (at most 768 per answer).
3. The new version is saved and the next round starts with it.

The share of correct answers printed before each round is the learning curve (`logs/reward_curve.json`).

## Files

`distill.py` is the method. The other files are the same as in Plan 2: `solve.py` (final program), `merge_lora.py`, `eval_models.py`, `kaggle_env.py`, `puzzles/`, `data/`, `eval/`, `kit/`.
