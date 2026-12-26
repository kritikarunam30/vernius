# Vernius: a 1.7B model that learns to reason in its own words

Submission for **Innov-AI-tion, "Small Brain, Big Reasoning"** (Elan & nVision, IIT Hyderabad) by team Vernius: C. Ajay and K. Kriti.

A small language model (Qwen3-1.7B, limit 2.0B parameters) that solves logic and aptitude puzzles, including puzzle types it was never trained on.

| | Score on our final test (800 puzzles, opened once) |
|---|---|
| Untrained Qwen3-1.7B | [FILL] |
| **Our model** | **[FILL]** |

Score = seen^0.3 × harder^0.3 × unseen^0.4, computed with the official scorer.

## The idea

Training on ready-made solutions made the model better at practised puzzles (45% → 62%) and much worse at new types (38% → 20%). It copied the short style and stopped reasoning. So we train on solutions written by language models, mostly by **the small model itself**, and never on solutions written by code.

We built three methods and submit the best one. All are compared on the same 960 puzzles, by a rule fixed before any trained model was scored on them. Its tie-breaker was changed once, before the deciding scores were known ([DECISIONS.md](DECISIONS.md), sections 5b and 15):

- **[Plan 1](plan1/README.md), verified solutions:** the model trains on 8,574 checked solutions. It wrote 88% of them; Qwen3-8B wrote the rest, for puzzles the small model had missed.
- **[Plan 2](plan2/README.md), own correct answers:** the model solves up to 10,000 puzzles and is fine-tuned on its own correct, short solutions.
- **[Plan 3](plan3/README.md), word-by-word coaching:** a larger open model (Qwen3-4B) gives its probabilities for every token of the small model's answers, and the small model moves towards them. The larger model is used only in training.

**Submitted: [FILL: Plan 1, 2 or 3, run, strength].** Details, ablations and error analysis are in the [report](report/).

## Run it

You need Linux, Python 3.14 and one NVIDIA GPU with 16 GB or more. No API keys and no environment variables are needed. After setup it runs offline.

```bash
git clone https://github.com/kritikarunam30/vernius.git
cd vernius
python3.14 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download the weights and put them in `weights/base/`:

| | |
|---|---|
| Link (fixed version) | [FILL] |
| Parameters | [FILL] |
| SHA-256 of `base/model.safetensors` | [FILL] |

Then run:

```bash
python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
```

It writes `predictions.csv`, `generations.jsonl` and `run_info.json` to `out/`. Our timed run on 2,000 puzzles took [FILL] minutes on one Kaggle T4.

To try it and score the result on our tuning puzzles:

```bash
python solve.py --input plan2/eval/tune_inputs.jsonl --output-dir out/ --weights-dir weights/
python plan2/kit/validate.py out/predictions.csv plan2/eval/tune_inputs.jsonl out/generations.jsonl
python plan2/kit/evaluate.py out/predictions.csv plan2/eval/tune.jsonl --details
```

### How `solve.py` works
1. It answers every puzzle once with vLLM, at most 1,024 new tokens per call.
2. It samples more answers (up to [FILL] in total) and takes a majority vote. The least decided puzzles come first, and it stops asking about a puzzle once the vote cannot change.
3. It starts a batch only if it should end in time, saves after every batch and stops by itself at 105 minutes (limit 120). If vLLM fails, it continues with plain transformers.

The puzzle text is only passed to the model. There is no solver, lookup, tool or internet access.

## Reproduce the weights

Everything runs on free Kaggle GPUs (T4 x2). Step-by-step instructions are in the README of [Plan 1](plan1/README.md), [Plan 2](plan2/README.md) and [Plan 3](plan3/README.md), under "Run it on Kaggle" and "Reproduce the weights".

- Generated training data: `generated_data/`
- Settings, loss and learning-rate log, hardware, GPU hours and hash of the final weights: `logs/`

## Repository

| Path | Contents |
|---|---|
| `solve.py`, `requirements.txt` | the submitted program and its packages |
| `plan1/`, `plan2/`, `plan3/` | the three methods: code, notebooks, training puzzles, test sets, puzzle generators |
| `logs/`, `generated_data/` | from the run that produced the submitted weights |
| `experiments/` | logs of the earlier experiments and of the model comparison; notebook that compares Plans 2 and 3 with voting |
| `report/` | technical report |
| `DECISIONS.md` | every major decision, the alternatives and the evidence |

## Models, data and tools used

| Item | Use | Licence |
|---|---|---|
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | starting model | Apache 2.0 |
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | tutor in Plan 3, training only | Apache 2.0 |
| [Qwen3-8B-AWQ](https://huggingface.co/Qwen/Qwen3-8B-AWQ) | wrote 1,057 training solutions in Plan 1, training only | Apache 2.0 |
| [Noema-2B](https://huggingface.co/NoemaAI-labs/Noema-2B), [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | compared, not submitted | Apache 2.0 |
| [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) | compared, not submitted | LFM Open License 1.0 |
| Organisers' starter kit | 4,000 training puzzles, scorer, validator, parts of the inference template | competition material |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | 1,000 training problems (600 in Plan 1) | MIT |
| Our own generators (`puzzles/` in each plan) | 5,000 training puzzles (4,639 in Plan 1) and the test sets | ours |
| [Reasoning Gym](https://github.com/open-thought/reasoning-gym) 0.1.25 | Plan 1's lockbox test, never training | Apache 2.0 |
| vLLM, PyTorch, Transformers, PEFT, Accelerate | software | open source |
| Claude Code (Anthropic) | AI assistant: wrote and tested code, helped with planning and documentation | – |
