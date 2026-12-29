# Vernius: a 1.7B model that learns to reason in its own words

Submission for **Innov-AI-tion, "Small Brain, Big Reasoning"** (Elan & nVision, IIT Hyderabad) by team Vernius: C. Ajay and K. Kriti.

A small language model (Qwen3-1.7B, limit 2.0B parameters) that solves logic and aptitude puzzles, including puzzle types it was never trained on.

| Our 960 test puzzles, none of them used in training | One answer | Up to 3 votes |
|---|---|---|
| Untrained Qwen3-1.7B | 0.389 | 0.427 |
| **Our model** | **0.549** | **0.606** |

**Final test, 679 puzzles never used before, up to nine votes: 0.655, untrained 0.496.** We opened it only once, after the model was fixed. Details are in the [report](report/report.pdf).

Score = seen^0.3 × harder^0.3 × unseen^0.4, computed with the official scorer. We also used these 960 puzzles to choose between versions, so the scores are slightly optimistic.

## The idea

Training on the supplied solutions made the model better at practised puzzles (45% → 62%) and much worse at new types (38% → 20%). It copied the short style and stopped reasoning. **What matters is who writes the training solutions.** So our model learns only from solutions written by language models, in two steps:

1. **Coaching.** The small model answers puzzles. A larger open model (Qwen3-4B) gives its own probabilities for every token of those answers, and the small model moves towards them. We use this change at half strength.
2. **Training on 6,038 written solutions.** The small model wrote 3,420 of them itself (366 before and 3,054 after coaching). For the other 2,618, a program worked out the solution (1,652 from the starter kit, 966 from our generators), and Qwen3-4B rewrote it in its own words. This teaches puzzle types that the small model could not solve alone, such as directions and family relations.

In a direct comparison on the same puzzles, the rewritten solutions scored 3.3 points higher than the original wording (95% range 0.9 to 5.5).

The larger model is used only in training. The submitted program runs Qwen3-1.7B alone.

We first built three methods and compared them on the same puzzles: [Plan 1](plan1/README.md) (verified solutions), [Plan 2](plan2/README.md) (own correct answers) and [Plan 3](plan3/README.md) (coaching). **The submitted model, called "rest", is a further development of Plan 3.** Every later step was kept or dropped by a rule fixed before its results. The rule for the first three plans was changed once, before the deciding scores were known. All of this is in [DECISIONS.md](DECISIONS.md) (sections 5b, 15 and 21 to 30). Ablations and error analysis are in the [report](report/).

## Run it

You need Linux, Python 3.14 and one NVIDIA GPU with 16 GB or more. No API keys and no environment variables are needed. After setup it runs offline.

```bash
git clone https://github.com/kritikarunam30/vernius.git
cd vernius
python3.14 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download the folder `base/` with the weights and put it in `weights/`, so that `weights/base/model.safetensors` exists. Keep all its files: `run_settings.json` holds the number of votes.

| | |
|---|---|
| Link (fixed version) | https://www.kaggle.com/datasets/kritikarunam/vernius-weights/versions/2 |
| Parameters | 1,720,574,976 |
| SHA-256 of `base/model.safetensors` | `541b5a0a32741ad1fcf890bdc7da55c2a036ab9615f9e7f107850ed1dc36b88b` |

Then run:

```bash
python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
```

It writes `predictions.csv`, `generations.jsonl` and `run_info.json` to `out/`. Our timed run on 2,000 puzzles took 101.1 minutes on one Kaggle T4 (limit 120).

To try it and score the result on our tuning puzzles:

```bash
python solve.py --input plan2/eval/tune_inputs.jsonl --output-dir out/ --weights-dir weights/
python plan2/kit/validate.py out/predictions.csv plan2/eval/tune_inputs.jsonl out/generations.jsonl
python plan2/kit/evaluate.py out/predictions.csv plan2/eval/tune.jsonl --details
```

### How `solve.py` works
1. It answers every puzzle once with vLLM, at most 1,024 new tokens per call.
2. It samples more answers and takes a majority vote. Every puzzle can get up to five answers, the least decided puzzles first, and it stops asking about a puzzle once the vote cannot change. If time is left, close votes get up to nine.
3. It starts a batch only if it should end in time, saves after every batch and stops by itself at 105 minutes (limit 120). On one T4, 2,000 puzzles get about three answers each. A faster GPU gets further. If vLLM fails, it continues with plain transformers.

The puzzle text is only passed to the model. There is no solver, lookup, tool or internet access.

## Reproduce the weights

Everything ran on free Kaggle GPUs (T4 x2). The commands for the submitted model are in the README of [Plan 3](plan3/README.md), under "Reproduce the weights". The READMEs of [Plan 1](plan1/README.md) and [Plan 2](plan2/README.md) describe the other two methods.

- Generated training data: [`generated_data/`](generated_data/README.md)
- Settings, loss and learning-rate log, hardware, GPU hours and hash of the final weights: [`logs/`](logs/README.md)

## Repository

| Path | Contents |
|---|---|
| `solve.py`, `requirements.txt` | the submitted program and its packages |
| `plan1/`, `plan2/`, `plan3/` | the three methods: code, notebooks, training puzzles, test sets, puzzle generators |
| `logs/`, `generated_data/` | from the runs that produced the submitted weights |
| `experiments/` | logs of the earlier experiments and of the model comparison; notebook that compares Plans 2 and 3 with voting |
| `report/` | technical report |
| `DECISIONS.md` | every major decision, the alternatives and the evidence |

## Models, data and tools used

| Item | Use | Licence |
|---|---|---|
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | starting model | Apache 2.0 |
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | coach, and writer of 2,618 rewritten solutions; training only | Apache 2.0 |
| [Qwen3-8B-AWQ](https://huggingface.co/Qwen/Qwen3-8B-AWQ) | wrote 1,057 training solutions in Plan 1; not part of the submitted model | Apache 2.0 |
| [Noema-2B](https://huggingface.co/NoemaAI-labs/Noema-2B), [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | compared, not submitted | Apache 2.0 |
| [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) | compared, not submitted | LFM Open License 1.0 |
| Organisers' starter kit | training puzzles and worked solutions, scorer, validator, parts of the inference template | competition material |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | training problems: 1,000 in the puzzle pool, 424 in the final training set (600 in Plan 1) | MIT |
| Our own generators (`puzzles/` in each plan) | training puzzles, longer puzzles with worked solutions, and the test sets | ours |
| [Reasoning Gym](https://github.com/open-thought/reasoning-gym) 0.1.25 | Plan 1's lockbox test, never training | Apache 2.0 |
| vLLM, PyTorch, Transformers, PEFT, Accelerate | software | open source |
| Claude Code (Anthropic) | AI assistant: wrote and tested code, helped with planning and documentation | – |
