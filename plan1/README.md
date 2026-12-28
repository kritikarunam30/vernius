# Plan 1: verified solutions from the model itself and from a larger one

Qwen3-1.7B solves training puzzles, and we keep only its correct, short solutions. Qwen3-8B then tries puzzles the small model had missed. The small model is fine-tuned (LoRA) on both: 8,574 solutions, 7,517 of them its own. Built by C. Ajay.

## Status: trained and tested

| | |
|---|---|
| Submitted version | "A2", adapter at full strength |
| Parameters at inference | 1,720,574,976 (tied embeddings counted once) |
| Training | LoRA rank 16, learning rate 5e-5, 1 epoch, seed 0, one T4, 1.31 GPU hours |
| SHA-256 of `weights/base/model.safetensors` | `6c79460ed0129c011210ae72def47cd477aa424870eddd51f5bf5b13f5044d2d` |
| SHA-256 of the adapter | `4fcff9a912b8d43f1a3831b9cd183c16d0aeaa7322c4262293d064ad66c66837` |
| Full run | 2,000 puzzles, five answers each: 83.8 of 120 minutes on one T4 |
| Weights | private Kaggle dataset until the deadline |

## Results

Five votes per puzzle, on Plan 1's own tests (details in [results/final_check.md](results/final_check.md)):

| | Overall | Familiar | Harder | Unseen | Lockbox |
|---|---|---|---|---|---|
| Untrained Qwen3-1.7B | 0.457 | 0.513 | 0.358 | 0.503 | 0.286 |
| **Plan 1 (A2)** | **0.520** | 0.525 | 0.448 | **0.577** | 0.306 |

The local test has 1,500 puzzles, the lockbox 500 puzzles of four other types. The lockbox gap is within noise.

What we compared, with one answer per puzzle on the local test and full adapter strength:

| Training data | Overall | Familiar | Harder | Unseen |
|---|---|---|---|---|
| None (untrained model) | 0.378 | 0.450 | 0.314 | 0.382 |
| Kit solutions only | 0.275 | **0.618** | 0.188 | 0.200 |
| Code-written solutions, 20 types + GSM8K | 0.238 | 0.330 | 0.202 | 0.210 |
| The same, surprising words masked | 0.384 | 0.380 | 0.328 | 0.435 |
| Verified model-written solutions (A1, 5,877) | 0.441 | 0.483 | 0.386 | 0.455 |
| **The same method, more and harder puzzles (A2, 8,574)** | **0.457** | 0.473 | 0.390 | **0.502** |

Gaps under about 3 points are within noise. A1's files were lost when a Kaggle session reset; its scores were kept. A2 was trained separately and does not depend on it.

**How we split the work.** Ajay: model-written solutions (A1, A2), packaging and the timed run. Kriti: the kit-only and code-written comparison runs.

**On the 960 puzzles shared by all three plans (`tune`, notebook 7):** 0.425 with one answer and 0.495 with five votes. The untrained model has 0.457 with five votes.

## Run it on Kaggle

1. Zip the folders `data/` and `eval/` together → Kaggle → **Create → New Dataset** → upload the zip → keep it **Private**.
2. **Create → New Notebook → File → Import Notebook** → choose the file from `notebooks/`.
3. On the right: **Accelerator: GPU T4 x2**, **Internet: on**, **Add Input** → the dataset, the starter kit and **Qwen 3 / transformers / 1.7b**.
4. Press **Save Version → Save & Run All (Commit)**. You can close the tab.

| Notebook | Time | Purpose |
|---|---|---|
| `0_baseline.ipynb` | – | untrained model and vLLM speed |
| `1_first_round.ipynb` | 3.6 h | first version (A1) and a mix with code-written solutions |
| `2_code_written_comparison.ipynb` | 2.3 h | the same training on code-written solutions |
| **`3_final_training.ipynb`** | 4.4 h | **collects the solutions, trains A2 and scores it** |
| **`4_package_and_rehearsal.ipynb`** | 1.6 h | merges A2, timed run on 2,000 puzzles; also needs the output of notebook 3 |
| `5_ablations.ipynb` | – | masking, second seed, kit types only; no results in this folder yet |
| `6_final_check.ipynb` | 13 min | final scores and a run with outside connections blocked |
| `7_compare_on_tune.ipynb` | about 1 h | Plan 1 on the tuning puzzles of Plans 2 and 3; needs a zip of the `plan2/` folder and the weights |
| **`8_final_rehearsal.ipynb`** | about 2 h | timed run on 2,000 puzzles with the submitted `solve.py`; needs `plan1_upload.zip` and the weights |

`plan1_upload.zip` is not in the repository. It holds `solve.py`, `eval_models.py`, `kaggle_env.py`, `merge_lora.py`, `kit/` and `eval/` from `plan2/`, and a file `PLAN.txt` with the word `plan1`.

Notebooks 0 to 6 come unchanged from the original package. They carry their own copy of the code under its original names (see "Files"). Notebooks 1 and 2 read the code from the dataset instead, so they need it there under those names.

## Reproduce the weights

Install `requirements.txt` and download Qwen3-1.7B (`BASE`). Then train on the saved solutions, about 1.3 hours on one T4:

```bash
python train.py --model BASE --train data/a2.jsonl --n 10000 --out runs/a2
python merge_lora.py --model BASE --adapter runs/a2/adapter --scale 1.0 --out weights/base
```

`data/a2.jsonl` has SHA-256 `aa8b2371a0e685d6002f7c52e583d0652c4b8ef2f2d858071952c96d6f99d1e6`, the same as in `logs/final_a2/train_config.json`. The seeds are fixed, but GPU runs can still differ slightly. We have not repeated the full GPU run to compare hashes.

To build the puzzles again, set `KIT` to the organisers' starter kit folder:

```bash
python puzzles/build_pool.py && python puzzles/holdout.py && python puzzles/build_sets.py && python puzzles/build_pool2.py
python tools/check_data.py --kit $KIT      # right answers only, no test puzzle and no held-out type in the training data
```

This gives the same puzzles and answers. The wording of a few code-written syllogism solutions can change; Plan 1 does not train on them.

## Run inference

```bash
pip install -r requirements.txt
vllm download-kernels          # once, while online
python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
```

The first answer is greedy, later ones are sampled, and the majority wins. Each call is limited to 1,024 new tokens. No new round starts if it would end after 90 minutes, and vLLM is stopped at 100. The puzzle text is only passed to the model: no solvers, tools, retrieval or lookup.

## Files

| File | Purpose | Name in the notebooks and logs |
|---|---|---|
| `solve.py` | the program Plan 1 was first tested with, unchanged. **The submitted program is [`solve.py`](../solve.py) in the main folder** | same |
| `gen_traces.py` | writes solutions and keeps the correct, clean ones | `train/selfgen.py` |
| `build_data.py` | joins them into `data/a2.jsonl` | `train/build_a2.py` |
| `train.py` | LoRA fine-tuning, with checkpoints and logs | `train/train_lora.py` |
| `merge_lora.py` | merges the LoRA into the model at a chosen strength | `train/merge.py` |
| `eval_models.py` | scores an adapter at several strengths | `tools/sweep.py` |
| `tools/` | scoring by vote count, error sampling, data check | `tools/`, `train/build_a.py` |
| `puzzles/` | our 12 puzzle types with independent answer checks, held-out types, lockbox | `gen/` |
| `data/` | `a2.jsonl` (the training data) and all puzzles it was made from | same |
| `eval/` | local test (`proxy.jsonl`) and `lockbox.jsonl`; never used for training | same |
| `logs/`, `results/` | settings, loss and learning-rate log, hardware, GPU hours, hashes; scores by puzzle type | same |
| `kit/` | the organisers' scorer and validator, unchanged | – |

## Data and models

| Item | Use | Licence |
|---|---|---|
| Starter kit | 3,335 training puzzles; its dev puzzles only for tests | organisers |
| Our generators (`puzzles/puzzles.py`) | 4,639 training puzzles in 12 types | ours |
| GSM8K, training split | 600 training problems | MIT |
| Qwen3-1.7B | starting model; wrote 7,517 of the solutions | Apache 2.0 |
| Qwen3-8B-AWQ | wrote 1,057 of the solutions; not used at inference | Apache 2.0 |
| Reasoning Gym 0.1.25 | lockbox test only | Apache 2.0 |
