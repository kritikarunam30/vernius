# final_check results (use these as the "final_check log")

Run on 25 Dec 2026, Kaggle T4 x2, 13 minutes. Both models answered the same 2,000 puzzles with the same script and settings. The model weights have SHA-256 `6c79460ed0129c011210ae72def47cd477aa424870eddd51f5bf5b13f5044d2d`.

## Local test (1,500 puzzles)
| Model | Votes | Overall | Familiar | Harder | Unseen |
|---|---|---|---|---|---|
| Untrained | 1 | 0.383 | 0.458 | 0.318 | 0.385 |
| Untrained | 3 | 0.437 | 0.510 | 0.352 | 0.458 |
| Untrained | 4 | 0.446 | 0.503 | 0.352 | 0.487 |
| Untrained | 5 | 0.457 | 0.513 | 0.358 | 0.503 |
| A2 | 1 | 0.459 | 0.478 | 0.396 | 0.498 |
| A2 | 3 | 0.493 | 0.513 | 0.424 | 0.537 |
| A2 | 4 | 0.511 | 0.520 | 0.450 | 0.555 |
| **A2** | **5** | **0.520** | 0.525 | 0.448 | **0.577** |

## Lockbox (500 puzzles, 125 per type, five votes)
| Type | Untrained | A2 |
|---|---|---|
| Family and friends riddles | 0.048 | 0.080 |
| Base conversion | 0.680 | 0.704 |
| Cube rotation | 0.224 | 0.248 |
| Leg counting | 0.192 | 0.192 |
| **All** | **0.286** | **0.306** |

With one answer: untrained 0.276, A2 0.300.

## Unseen types in the local test (100 puzzles each, five votes)
| Type | Untrained | A2 |
|---|---|---|
| Alibi | 0.71 | 0.72 |
| Balance | 0.80 | 0.98 |
| Dice | 0.20 | 0.26 |
| Grid paths | 0.27 | 0.52 |
| Water jugs | 0.10 | 0.12 |
| Painted cube | 0.94 | 0.86 |

## What the report can and cannot say
- **Can say:** with five votes each, A2 beats the untrained model by 6.3 points overall and 7.3 points on the unseen types of the local test.
- **Must say:** on the lockbox the gap is only 2.0 points, which is a tie. We have not shown a clear gain on those four types.
- **Must say:** the unseen gain comes mostly from grid paths (+25) and balance (+18). Painted cube fell by 8.
- **Must say:** about half of the gain on harder puzzles comes from one trained type, counting (0.12 to 1.00).
- **Must say:** the familiar gap (0.525 against 0.513) is a tie.
- **Voting helps both models:** +7.4 points for the untrained model and +6.1 for A2, from one answer to five.
- **Small differences from the earlier table:** these one-answer scores (0.383 and 0.459) come from a second run. The first run gave 0.378 and 0.457. GPU runs are not bit-identical.

## Script test
The fixed `solve.py` answered 300 puzzles with Python-level outside connections blocked: valid output, and no outside connection was attempted. This is not the same as a machine with no internet.
