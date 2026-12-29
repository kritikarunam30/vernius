# Plan 3: word-by-word coaching (on-policy distillation)

Qwen3-1.7B writes its own answers. A larger open model, Qwen3-4B-Instruct-2507, reads each answer and gives its probability for every possible next word. The small model is trained to move towards those probabilities. The large model is used only during training; the final program contains only the small model.

## Run it on Kaggle

1. Kaggle → **Create → New Dataset** → upload a zip of this folder (`plan3/`) → keep it **Private** → name it `plan3-code`.
2. **Create → New Notebook → File → Import Notebook** → choose the file from `notebooks/`.
3. On the right: **Accelerator: GPU T4 x2**, **Internet: on**, **Add Input → Your Work → Datasets → plan3-code**.
4. Press **Save Version → Save & Run All (Commit)**. You can close the tab.

| Notebook | Time | Extra input | What to send back |
|---|---|---|---|
| `1_coaching.ipynb` | about 4 h, or 30 min if the tutor is not good enough | none | everything below "SEND THIS BACK" |
| `2_final_rehearsal.ipynb` | about 2 h | output of notebook 1; set `ADAPTER` to the best round | everything below "SEND THIS BACK" |
| `3_shorter_answers.ipynb` | about 3.5 h | output of notebook 1 and output of Plan 2 notebook 2 | the output as a zip |
| `4_kit_solutions.ipynb` | about 3 to 3.5 h | none; uses the dataset from `plan3_ab.zip` instead | the output as a zip |
| `5_new_types.ipynb` | about 4 h | none; uses the dataset from `plan3_ab.zip` instead | the output as a zip |
| `6_longer_puzzles.ipynb` | about 3 to 3.5 h | none; uses the datasets from `plan3_ab.zip` and `plan3_round2.zip` | the output as a zip |
| `7_settings_and_votes.ipynb` | about 4 h | none; uses the datasets from `plan3_ab.zip` and `plan3_round2.zip` | the output as a zip |
| `8_package_and_rehearsal.ipynb` | about 2.5 h | none; uses only the dataset from `plan3_final.zip` | `send_back.zip` from the output |
| `9_other_weak_types.ipynb` | about 3.5 h | none; uses only the dataset from `plan3_round3.zip` | the output as a zip |
| `10_A_mix_test.ipynb` | about 1.5 h | none; uses only the dataset from `plan3_finish.zip` | `send_back.zip` from the output |
| `11_B_timed_run_rest.ipynb` | about 2.5 h | the same dataset | `timed_run.zip` from the output |
| `12_C_final_model.ipynb` | about 3.5 h for "mix", 2 h for "rest" | the same dataset; set `MODEL` in the first cell | `send_back.zip` from the output |
| `13_D_check_submission.ipynb` | about 30 min | a fresh copy of this repository and the weights dataset from the link | `check.zip` from the output |
| `14_E_weights_folder.ipynb` | 10 min, no GPU | the weights dataset | none; it uploads the same weights again inside the folder `base/` |

Notebook 2 was replaced by notebooks 8, 11 and 12. Only notebook 12 opens the final test set, once, for the final model. That set must not be used to choose between models. Notebook 13 checks the finished submission: it follows the main README literally on a fresh copy.

**To continue an interrupted run:** add the output of the interrupted version as an input and run notebook 1 again. Finished rounds and saved answers are reused.

`plan3_ab.zip`, `plan3_round2.zip`, `plan3_final.zip`, `plan3_round3.zip` and `plan3_finish.zip` are not in the repository, because they hold trained weights. `plan3_finish.zip` contains the code, the test sets and the adapters of the coaching, "longer", "rest" and "rest_more". `plan3_final.zip` contains the code, the test sets and the two adapters that make up "longer". `plan3_round2.zip` contains this folder, Plan 1's test and the adapter "own_words". `plan3_ab.zip` contains this folder, Plan 1's test (`plan1/eval/proxy.jsonl`), and in `start/` the coached adapter (round 3), the adapter "mix" and its training data.

## Reproduce the weights

The submitted model is "rest". It and its two sister versions, "longer" and "rest_more", are trained in two steps. Install `requirements.txt` and download both models at the revisions listed in `kaggle_env.py`: `STUDENT` is Qwen3-1.7B and `TUTOR` is Qwen3-4B-Instruct-2507. Then run this in the folder `plan3/`:

```bash
# Step 1: word-by-word coaching (two GPUs). With the saved answers in place, it trains on exactly those.
mkdir -p runs/coach && cp -r ../generated_data/step1_coaching runs/coach/rollouts
python distill.py --student STUDENT --tutor TUTOR --out runs/coach --rounds 4 --hours 11
python merge_lora.py --base STUDENT --adapter runs/coach/round_03/adapter --scale 0.5 --out coached/base

# Step 2: training on written solutions (one GPU). Each version starts from the same coached model.
for v in longer rest rest_more; do
  python train.py --model coached/base --train ../generated_data/training_set_$v.jsonl --out runs/$v --lr 3e-4
done
```

Then make the weights in `weights/base/`:

```bash
# "rest", the submitted model ("longer" works in the same way)
python merge_lora.py --base coached/base --adapter runs/rest/adapter --scale 1 --out weights/base

# "mix", tested but not submitted: one third of the full change of each version (no training; not the earlier version "mix" of notebook 3)
python mix_lora.py --base coached/base --adapters runs/longer/adapter runs/rest/adapter runs/rest_more/adapter --out weights/base
```

The vote settings go into the same folder: `echo '{"max_samples": 9, "thinking": 0}' > weights/base/run_settings.json`

The seeds are fixed, and the settings and losses of our runs are in `logs/`. Small differences between GPUs can still change the last digits of the weights, so a new training run may not give the same SHA-256.

To create the training solutions again, run notebooks 1, 3, 4, 6 and 9 in this order. Notebook 3 also needs the untrained model's solutions from Plan 2 (`generated_data/own_solutions_untrained.jsonl`).

## How one round works

1. The current small model answers 1,280 puzzles, using both GPUs.
2. 20 training steps of 64 answers each. The small model is on GPU 0 and the tutor on GPU 1. The loss is the exact reverse KL divergence over the full vocabulary on every answer token (at most 768 per answer).
3. The new version is saved and the next round starts with it.

The share of correct answers printed before each round is the learning curve (`logs/reward_curve.json`).

## Files

`distill.py` is the method. `mix_lora.py` averages the changes of several versions. `final_steps.py` holds the steps shared by notebooks 10 to 12. `shorten.py` makes the training data for notebook 3, which teaches the coached model to finish its answers. `extend.py` makes the training data for notebooks 4, 5, 6 and 9. `puzzles/new_types.py` and `puzzles/build_new.py` make the puzzles for 4 and 5 (`data/kit_pick.jsonl`, `data/new_pool.jsonl`), `puzzles/long_types.py` and `puzzles/build_long.py` those for 6 (`data/long_pick.jsonl`), and `puzzles/build_rest.py` those for 9 (`data/rest_pick.jsonl`). `data/own_words.jsonl` is the training data of "own_words", made by notebook 4. `data/longer.jsonl` is the training data of "longer", made by notebook 6. The other files are the same as in Plan 2: `solve.py` (final program), `gen_traces.py`, `train.py`, `merge_lora.py`, `eval_models.py`, `kaggle_env.py`, `puzzles/`, `data/`, `eval/`, `kit/`.
