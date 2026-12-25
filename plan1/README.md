# Plan 1: learn from verified model-written solutions

**Team Vernius:** C. Ajay and K. Kriti

Qwen3-1.7B fine-tuned to solve logic and aptitude puzzles, including types it never saw in training. It learns from solutions written by language models and checked against known answers, not from code-written solutions.

| | |
|---|---|
| Base model | Qwen3-1.7B (Apache-2.0), non-thinking mode |
| Parameters at inference | 1,720,574,976 (tied embeddings counted once) |
| Training | LoRA r=16, alpha=16, lr 5e-5, 1 epoch, 8,574 examples, seed 0, one T4, 1.31 GPU hours |
| Final weights | `weights/base/model.safetensors` (adapter merged, fp16) |
| SHA-256 of the weights | `6c79460ed0129c011210ae72def47cd477aa424870eddd51f5bf5b13f5044d2d` |
| SHA-256 of the adapter | `4fcff9a912b8d43f1a3831b9cd183c16d0aeaa7322c4262293d064ad66c66837` |
| Weights | Private Kaggle dataset; the fixed-version link goes in the submission form |

## Results
Five votes per puzzle, on our own tests (details in `results/final_check_results.md`):

| | Overall | Familiar | Harder | Unseen | Lockbox |
|---|---|---|---|---|---|
| Untrained Qwen3-1.7B | 0.457 | 0.513 | 0.358 | 0.503 | 0.286 |
| **Plan 1 model (A2)** | **0.520** | 0.525 | 0.448 | **0.577** | 0.306 |

The lockbox gap is within noise. The 2,000-puzzle rehearsal took 83.8 minutes on one Kaggle T4.

**What we compared.** One answer per puzzle on the local test (1,500 puzzles), full adapter strength:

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

**Not comparable with Plans 2 and 3 as it stands.** Their scores come from a different test set (`tune`), so the plans must be scored on the same puzzles before one is chosen.

## Run inference
```bash
pip install -r requirements.txt
vllm download-kernels          # once, while online
python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
```
`weights/base/` must hold the merged model. The script writes `predictions.csv`, `generations.jsonl` and `run_info.json`.

- Round 0 is greedy. Later rounds are sampled (temperature 0.7, top-p 0.8, top-k 20). The final answer is the majority vote over the `ANSWER:` lines the model wrote; ties go to the greedy answer.
- Every generation call is limited to 1,024 new tokens, and a cut-off output is never continued. `--samples 1` turns voting off.
- No new round starts if it would end after 90 minutes, and vLLM is stopped at 100 minutes. Finished rounds are kept.
- If vLLM cannot start, `transformers` answers greedily instead. It is much slower: on a T4 we estimate it would not reach every puzzle in a 2,000-puzzle file before its 108-minute stop, and the rest would be left blank.
- There are no solvers, tools, retrieval or lookup tables. Puzzle text is only passed to the model.

## Reproduce the training
Tested on Kaggle, GPU T4 x2, Python 3.14. `KIT` is the starter kit folder and `MODEL` the Qwen3-1.7B folder.

**The final adapter, from the committed data (about 1.3 hours on one T4):**
```bash
python train/train_lora.py --model $MODEL --train data/a2.jsonl --n 10000 --out runs/a2
python train/merge.py --model $MODEL --adapter runs/a2/adapter --scale 1.0 --out weights/base
```
`data/a2.jsonl` has SHA-256 `aa8b2371a0e685d6002f7c52e583d0652c4b8ef2f2d858071952c96d6f99d1e6`, the same file recorded in `logs/final_a2/train_config.json`. Seeds are set before the adapter is created. Two CPU runs of a tiny model gave identical files; GPU runs can still differ slightly, and we have not repeated the full GPU run to compare hashes.

**The training data, from the start:**
```bash
python gen/build_pool.py                 # our puzzles, levels 1-3 (level 4 goes to eval/ only)
python gen/build_sets.py                 # round 1 pool and the local test (needs small_brain_big_reasoning_starter_kit/ inside plan1/)
python gen/build_pool2.py                # harder pool
```
`kaggle/final_a.ipynb` then collects the verified solutions, trains and scores in one run. Sampling on a GPU is not bit-identical, so use the committed `data/a2.jsonl` to reproduce the weights.

**Check the data:** `python tools/check_data.py --kit $KIT` confirms that every solution ends in the right answer and that no test puzzle or held-out type is in the training file.

## Folders
| Folder | Contents |
|---|---|
| `gen/` | Puzzle generators with independent answer checks, held-out types, pool builders |
| `train/` | Solution collection, data building, LoRA training, merging |
| `tools/` | Scoring, adapter-strength sweep, error sampling, notebook builders |
| `data/` | All puzzles and solutions used for training |
| `eval/` | Local test (`proxy.jsonl`) and the lockbox (`lockbox.jsonl`); neither is used for training |
| `kaggle/` | Our notebooks. `final_a` made the final model, `pack` merged and timed it. `final_b` holds extra comparisons with no results recorded here |
| `logs/` | Configuration, loss and learning-rate log, hardware, GPU hours, hashes |
| `results/` | Scores by puzzle type |

## Data, models and tools we used
| Item | Use | Licence |
|---|---|---|
| Starter kit puzzles | 3,335 training puzzles; dev puzzles for local tests only | Organisers |
| Our generators (`gen/puzzles.py`) | 4,639 training puzzles in 12 types | Ours |
| GSM8K, training split | 600 training problems | MIT |
| Qwen3-1.7B | Base model; wrote 7,517 of the training solutions | Apache-2.0 |
| Qwen3-8B-AWQ | Wrote 1,057 of the training solutions; not used at inference | Apache-2.0 |
| Reasoning Gym 0.1.25 | Lockbox test only, never training | Apache-2.0 |
| Claude Code (Anthropic) | AI tool: research, planning, writing and testing code, notebooks, documentation | - |
