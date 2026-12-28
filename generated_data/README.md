# Generated training data

Built for the submitted model, "longer". Everything here was written by a model and used on the way to the submitted weights. The puzzles themselves are in `plan3/data/`.

| File | Contents | Rows |
|---|---|---|
| `step1_coaching/round_00.jsonl` to `round_03.jsonl` | answers of the small model that the larger model coached, step 1 | 5,120 |
| `own_solutions_untrained.jsonl` | solutions of the untrained Qwen3-1.7B, checked and filtered (Plan 2) | 4,000 |
| `own_solutions_mix.jsonl` | solutions of the coached model, with gaps filled from the file above | 4,000 |
| `rewritten_kit.jsonl` | all attempts of Qwen3-4B to rewrite the starter kit's worked solutions in its own words | 3,068 |
| `rewritten_longer.jsonl` | the same for longer puzzles from our own generators | 2,498 |
| **training_set_longer.jsonl** | **the exact training set of step 2**: puzzle, answer, solution, who wrote it, and token ids | 5,521 |

SHA-256 of `training_set_longer.jsonl`: `60b7ec0c1b447dbf12f02d44a901125e3bd4d2144d076d84923cc535dfc04e13`, the same as in `logs/step2_longer/training_data_report.json`.

No puzzle in these files is in one of our test sets (`plan2/eval/`, `plan1/eval/`).
