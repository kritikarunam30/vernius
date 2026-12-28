# Plan 2: learn from its own correct answers

A model of at most 2.0B parameters solves up to 10,000 training puzzles. We keep only its own correct, short solutions and fine-tune it on them (LoRA). No other model writes any training data.

## Run it on Kaggle

One-time preparation:
1. Kaggle → **Create → New Dataset** → upload a zip of this folder (`plan2/`) → keep it **Private** → name it `plan2-code`.
2. For each notebook: **Create → New Notebook → File → Import Notebook** → choose the file from `notebooks/`.
3. On the right: **Accelerator: GPU T4 x2**, **Internet: on**, **Add Input → Your Work → Datasets → plan2-code**.
4. Press **Save Version → Save & Run All (Commit)**. You can close the tab.

| Notebook | Time | Extra input | What to send back |
|---|---|---|---|
| `1_model_test.ipynb` | about 70 min | none | everything below "SEND THIS BACK" |
| `2_answers_and_training.ipynb` | about 2.5 h | none; `MODEL` is set to the winner of notebook 1 | everything below "SEND THIS BACK" |
| `3_final_rehearsal.ipynb` | about 2 h | output of notebook 2 | everything below "SEND THIS BACK" |

Notebook 3 is run **once**, only if Plan 2 beats Plan 3. It opens the final test set, which must not be used to choose between models.

**If a run is interrupted:** notebook 2 continues only while its session is alive. If the session itself ends, start it again.

## Reproduce the weights

Install `requirements.txt`, download the base model at the revision listed in `kaggle_env.py`, then train on the saved answers in `generated_data/own.jsonl`:

```bash
python train.py --model BASE --train generated_data/own.jsonl --out runs/gentle --lr 1e-4      # the "strong" run uses --lr 3e-4
python merge_lora.py --base BASE --adapter runs/gentle/adapter --scale 1.0 --out weights/base
```

The seeds are fixed. The exact settings of the submitted run are in `logs/train_config.json` and `logs/final_weights.json`. `gen_traces.py` creates `own.jsonl` again from `data/pool.jsonl`; because it works for a fixed time, the number of answers differs slightly between runs.

## Files

| File | Purpose |
|---|---|
| `solve.py` | the final program: `python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/` |
| `gen_traces.py` | writes solutions and keeps the correct ones |
| `train.py` | LoRA fine-tuning, with checkpoints and logs |
| `merge_lora.py` | merges the LoRA into the model at a chosen strength |
| `eval_models.py` | scores models with the official scorer |
| `kaggle_env.py` | installation, pinned model versions, both-GPU job runner |
| `puzzles/` | the code that made the extra puzzle types and the test sets |
| `data/pool.jsonl` | 10,000 training puzzles: 4,000 from the kit, 5,000 from our own 8 types, 1,000 from GSM8K. Use this saved file: building it again gives about 4% different puzzles |
| `eval/tune.jsonl` | 960 puzzles for making decisions |
| `eval/lockbox.jsonl` | 800 puzzles, opened once at the very end |
| `eval/rehearsal_2000.jsonl` | 2,000 puzzles for timing |
| `kit/` | the organisers' scorer and validator, unchanged |
