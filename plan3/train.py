"""LoRA fine-tuning (a small add-on is trained; the model itself stays frozen).

    python train.py --model MODEL --train own.jsonl --out runs/main

Rows hold either `ids` (the exact tokens the model wrote, from gen_traces.py) or `solution` (text). Only the solution counts
in the loss. Rows that also hold `bad_ids` (an answer the model should avoid) are trained as pairs, see PairTrainer.
The seed is set before the adapter is created, checkpoints are saved, and an interrupted run continues.
Writes <out>/adapter and <out>/logs (configuration, loss and learning-rate log, hardware, GPU hours, SHA-256).

--trial runs a few steps on the longest examples and writes <out>/trial.json: is the loss finite, how fast, how much memory."""
import argparse
import glob
import json
import math
import os
import platform
import random
import sys
import time
from collections import Counter

if os.environ.get("NO_FLA"):        # fall back to the slow but safe PyTorch code for Qwen3.5's linear attention
    sys.modules["fla"] = None
import torch
import transformers
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solve import chat_prompts, sha256      # the prompt is the same code in training and inference


def encode(tok, rows, thinking, max_len):
    enc = []
    for r, p in zip(rows, chat_prompts(tok, [r["question"] for r in rows], thinking)):
        a = tok(p, add_special_tokens=False)["input_ids"]
        b = r.get("ids") or tok(r["solution"].strip(), add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        bad = r.get("bad_ids", [])
        if len(a) + max(len(b), len(bad)) <= max_len:      # too long: dropped, never cut (a cut example would lose its ANSWER line)
            enc.append({"ids": a + b, "prompt": len(a), **({"bad": a + bad} if bad else {})})
    return enc


def make_batches(enc, micro_bs, max_tokens):
    """One item = one micro-batch of examples with similar length, so little is wasted on padding."""
    out = []
    size = lambda e: 2 * max(len(e["ids"]), len(e["bad"])) if "bad" in e else len(e["ids"])        # a pair fills two rows
    for w in range(0, len(enc), micro_bs * 32):
        cur = []
        for e in sorted(enc[w:w + micro_bs * 32], key=size):
            if cur and (len(cur) == micro_bs or (len(cur) + 1) * size(e) > max_tokens):
                out.append(cur)
                cur = []
            cur.append(e)
        out.append(cur)
    return out


class LeanTrainer(Trainer):
    """Same loss as usual, but the vocabulary scores are computed in small slices, so they fit in a T4's memory."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        lm = self.accelerator.unwrap_model(model).get_base_model()
        target = inputs["labels"][:, 1:]
        keep = target != -100
        f = lambda h, t: torch.nn.functional.cross_entropy(lm.lm_head(h).float(), t, reduction="sum")
        with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
            hidden = lm.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], use_cache=False).last_hidden_state
            h, t = hidden[:, :-1][keep], target[keep]
            loss = sum(checkpoint(f, h[i:i + 256], t[i:i + 256], use_reentrant=False) for i in range(0, len(t), 256))
        return loss / (num_items_in_batch if num_items_in_batch is not None else keep.sum())


class PairTrainer(LeanTrainer):
    """Preference training (DPO). First half of a batch: good answers; second half: the answers to avoid, for the same puzzles.
    The model without the adapter is the reference. The usual loss on the good answer is added, so that it stays likely."""
    beta, seen = 0.1, []

    def answer_logp(self, model, inputs):
        """Summed log-probability and length of every answer in the batch."""
        lm = self.accelerator.unwrap_model(model).get_base_model()
        target = inputs["labels"][:, 1:]
        keep = target != -100
        f = lambda h, t: -torch.nn.functional.cross_entropy(lm.lm_head(h).float(), t, reduction="none")
        with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
            hidden = lm.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], use_cache=False).last_hidden_state
            h, t = hidden[:, :-1][keep], target[keep]
            lp = torch.cat([checkpoint(f, h[i:i + 256], t[i:i + 256], use_reentrant=False) for i in range(0, len(t), 256)])
        return torch.zeros(len(target), device=lp.device).index_add(0, keep.nonzero()[:, 0], lp.float()), keep.sum(1)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        with torch.no_grad(), self.accelerator.unwrap_model(model).disable_adapter():
            ref, _ = self.answer_logp(model, inputs)
        new, n = self.answer_logp(model, inputs)
        k = len(new) // 2
        margin = (new[:k] - ref[:k]) - (new[k:] - ref[k:])
        self.seen.append((margin.detach().mean().item(), (margin > 0).float().mean().item()))
        loss = (-torch.nn.functional.logsigmoid(self.beta * margin) - new[:k] / n[:k]).mean()
        return loss / (self.args.gradient_accumulation_steps if num_items_in_batch is not None else 1)     # the Trainer divides only in the second case

    def log(self, logs, *a, **k):
        if self.seen and "loss" in logs:
            logs = {**logs, "margin": round(sum(m for m, _ in self.seen) / len(self.seen), 3), "good_answer_preferred": round(sum(p for _, p in self.seen) / len(self.seen), 3)}
            self.seen.clear()
        super().log(logs, *a, **k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0, help="use at most this many examples (0 = all)")
    ap.add_argument("--thinking", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-batch-tokens", type=int, default=5000)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    set_seed(args.seed)
    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rows = [json.loads(l) for l in open(args.train, encoding="utf-8") if l.strip()]
    random.Random(args.seed).shuffle(rows)
    if args.trial:
        rows = sorted(rows, key=lambda r: -len(r["question"]) - len(r.get("solution", "")))[:160]
    rows = rows[:args.n] if args.n else rows
    enc = encode(tok, rows, args.thinking, args.max_len)
    stats = {"examples": len(enc), "dropped_too_long": len(rows) - len(enc), "mean_tokens": sum(len(e["ids"]) for e in enc) / len(enc), "max_tokens": max(len(e["ids"]) for e in enc),
             "mean_solution_tokens": sum(len(e["ids"]) - e["prompt"] for e in enc) / len(enc), "by_family": dict(sorted(Counter(r["family"] for r in rows).items()))}
    print("data:", json.dumps(stats), flush=True)
    batches = make_batches(enc, args.micro_bs, args.max_batch_tokens)

    def collate(items):
        b = [(e["ids"], e["prompt"]) for e in items[0]] + [(e["bad"], e["prompt"]) for e in items[0] if "bad" in e]
        m = max(len(x) for x, _ in b)
        pad = lambda x, v: x + [v] * (m - len(x))
        return {"input_ids": torch.tensor([pad(x, tok.pad_token_id) for x, _ in b]), "attention_mask": torch.tensor([pad([1] * len(x), 0) for x, _ in b]),
                "labels": torch.tensor([pad([-100] * p + x[p:], -100) for x, p in b])}

    model = AutoModelForCausalLM.from_pretrained(args.model, device_map={"": 0 if cuda else "cpu"}, dtype=torch.float16 if cuda else torch.float32, trust_remote_code=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    set_seed(args.seed)                     # the adapter starts the same way in every run with this seed
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.rank, lora_dropout=0.0, task_type="CAUSAL_LM", target_modules="all-linear"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()
    ta = TrainingArguments(output_dir=f"{args.out}/ckpt", per_device_train_batch_size=1, gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr,
                           num_train_epochs=args.epochs, max_steps=12 if args.trial else -1, warmup_steps=0.03, lr_scheduler_type="cosine", logging_steps=1 if args.trial else 5,
                           save_strategy="no" if args.trial else "steps", save_steps=args.save_steps, save_total_limit=1, fp16=cuda, report_to=[],
                           remove_unused_columns=False, seed=args.seed, data_seed=args.seed)
    pairs = ["bad" in e for e in enc]
    assert all(pairs) or not any(pairs), "either all rows are pairs or none"
    tr = (PairTrainer if all(pairs) else LeanTrainer)(model=model, args=ta, train_dataset=batches, data_collator=collate)
    ck = [] if args.trial else sorted(glob.glob(f"{args.out}/ckpt/checkpoint-*"), key=lambda p: int(p.rsplit("-", 1)[1]))
    if ck:
        print("continuing from", ck[-1], flush=True)
    t = time.time()
    res = tr.train(resume_from_checkpoint=ck[-1] if ck else None)
    secs = time.time() - t
    peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else 0
    losses = [h["loss"] for h in tr.state.log_history if "loss" in h]
    finite = bool(losses) and all(math.isfinite(float(x)) for x in losses) and all(torch.isfinite(p).all().item() for p in model.parameters() if p.requires_grad)
    moved = any(p.abs().sum().item() > 0 for n, p in model.named_parameters() if "lora_B" in n)     # zero = every step was skipped
    if args.trial:
        used = 12 * args.grad_accum / max(1, len(batches)) * sum(len(e["ids"]) for e in enc)
        rep = {"ok": finite and moved, "tokens_per_s": round(used / secs), "peak_gb": round(peak, 1), "first_loss": float(losses[0]), "last_loss": float(losses[-1]), "linear_attention": "safe" if os.environ.get("NO_FLA") else "fast",
               **{k: v for k, v in [h for h in tr.state.log_history if "loss" in h][-1].items() if k in ("margin", "good_answer_preferred")}}
        os.makedirs(args.out, exist_ok=True)
        json.dump(rep, open(f"{args.out}/trial.json", "w"))
        print("TRIAL", json.dumps(rep), flush=True)
        sys.stdout.flush()
        os._exit(0 if rep["ok"] else 1)     # everything is saved; ends at once, so a slow shutdown cannot block the next job
    assert finite and moved, "training failed: the loss is not finite or no step was applied. Do not use this adapter"
    model.save_pretrained(f"{args.out}/adapter")

    logs = f"{args.out}/logs"
    os.makedirs(logs, exist_ok=True)
    ver = {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__, "peft": __import__("peft").__version__}
    dump = lambda name, x: json.dump(x, open(f"{logs}/{name}", "w", encoding="utf-8"), indent=1, default=str)
    dump("train_config.json", {"command": " ".join(sys.argv), "args": vars(args), "versions": ver, "trainer_args": {k: str(v) for k, v in ta.to_dict().items()},
                               "data": {"file": os.path.basename(args.train), "sha256": sha256(args.train), **stats}, "seeds": {"all": args.seed}})
    with open(f"{logs}/log_history.jsonl", "w") as f:
        f.writelines(json.dumps(r, default=str) + "\n" for r in tr.state.log_history)
    wall = time.time() - t_start
    dump("run_summary.json", {"gpus": [torch.cuda.get_device_name(0)] if cuda else [], "wall_seconds": round(wall), "gpu_hours": round(wall / 3600, 3), "peak_gb": round(peak, 1),
                              "global_steps": tr.state.global_step, "train_loss": res.training_loss, "resumed": bool(ck),
                              "weight_sha256": {os.path.basename(p): sha256(p) for p in glob.glob(f"{args.out}/adapter/*.safetensors")}})
    print(f"finished: {tr.state.global_step} steps, loss {res.training_loss:.4f}, {wall / 60:.1f} minutes, peak {peak:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)         # as above
