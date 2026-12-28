# Generated training data

The final model is either "rest" or "mix", the average of "longer", "rest" and "rest_more"; "longer" is the fallback. The records of all three are kept here. See `DECISIONS.md`, section 29. Everything here was written by a model and used to train our final versions. The puzzles themselves are in `plan3/data/`.

| File | Contents | Rows |
|---|---|---|
| `step1_coaching/round_00.jsonl` to `round_03.jsonl` | answers of the small model that the larger model coached, step 1 (the rollouts) | 5,120 |
| `own_solutions_untrained.jsonl` | solutions of the untrained Qwen3-1.7B, checked and filtered (Plan 2) | 4,000 |
| `own_solutions_mix.jsonl` | solutions of the coached model, with gaps filled from the file above; training set of the earlier version "mix" (26 Dec), and part of the three sets below | 4,000 |
| `rewritten_kit.jsonl` | all attempts of Qwen3-4B to rewrite the starter kit's worked solutions in its own words | 3,068 |
| `rewritten_longer.jsonl` | the same for longer puzzles from our own generators | 2,498 |
| `rewritten_other_types.jsonl` | the same for scheduling, seating and calendar puzzles from the kit, and more longer puzzles | 2,900 |
| **training_set_longer.jsonl** | **the exact training set of "longer", step 2**: puzzle, answer, solution, who wrote it, and token ids | 5,521 |
| **training_set_rest.jsonl** | **the exact training set of "rest", step 2**: puzzle, answer, solution, who wrote it, and token ids | 6,038 |
| **training_set_rest_more.jsonl** | **the exact training set of "rest_more", step 2**: puzzle, answer, solution, who wrote it, and token ids | 6,588 |

SHA-256 of the training sets, the same as in `logs/step2_*/training_data_report.json`:

- `training_set_longer.jsonl`: `60b7ec0c1b447dbf12f02d44a901125e3bd4d2144d076d84923cc535dfc04e13`
- `training_set_rest.jsonl`: `40d3f964f287fd6b016ce8c3d79812bb5f1a1bb9e9aeed04adf66cc8c17bb7ba`
- `training_set_rest_more.jsonl`: `8648e5b4ee3883205162aa4c737b5cf968380751c6cc9fb74946f7904763127a`

No puzzle in these files is in one of our test sets (`plan2/eval/`, `plan1/eval/`).
