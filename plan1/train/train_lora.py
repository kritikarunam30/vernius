"""LoRA SFT on verified traces (rows need `question` and `solution`; loss on the solution only).

python train_lora.py --model <base> --train data.jsonl --out runs/a1 [--mask-ppl 2.5] [--lr 5e-5] [--seed 0]

Based on the kit's train_sft.py. Differences: seeds are set BEFORE the LoRA is created (the kit's are not), alpha = rank,
optional masking of tokens the base model finds surprising (Selective Token Masking), periodic checkpoints, data hash in the logs.
"""
import argparse, glob, hashlib, json, os, platform, random, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch, transformers
import torch.nn.functional as fn
from torch.utils.checkpoint import checkpoint
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")  # identical to solve.py


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""): h.update(c)
    return h.hexdigest()


DEV = "cuda" if torch.cuda.is_available() else "cpu"          # CPU is only for tiny local tests
CHUNK = 1024                                                  # solution tokens scored at once


def solution_nll(lm, ids, att, labels):
    """Per-token loss for the solution tokens only. Scoring all prompt tokens too would need several GB per batch."""
    with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
        h = lm.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
    keep = labels[:, 1:] != -100
    h, tgt = h[keep], labels[:, 1:][keep]
    part = lambda x, y: fn.cross_entropy(lm.lm_head(x.to(lm.lm_head.weight.dtype)).float(), y, reduction="none")
    run = (lambda x, y: checkpoint(part, x, y, use_reentrant=False)) if torch.is_grad_enabled() else part
    return torch.cat([run(h[i:i + CHUNK], tgt[i:i + CHUNK]) for i in range(0, len(tgt), CHUNK)])


class SolutionTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        lm = self.accelerator.unwrap_model(model).get_base_model()
        nll = solution_nll(lm, inputs["input_ids"], inputs["attention_mask"], inputs["labels"])
        return nll.mean() if num_items_in_batch is None else nll.sum() / num_items_in_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--train", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0, help="use the first n rows after shuffling (0 = all)")
    ap.add_argument("--epochs", type=float, default=1.0); ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--rank", type=int, default=16); ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=1536); ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mask-ppl", type=float, default=0.0, help="ignore solution tokens with base perplexity above this")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--longest", type=int, default=0, help="memory test: use only the k longest examples")
    a = ap.parse_args()
    t0 = time.time()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    set_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    rows = [json.loads(l) for l in open(a.train, encoding="utf-8")]
    random.Random(a.seed).shuffle(rows)
    rows = rows[:a.n] if a.n else rows

    data, dropped = [], 0
    for r in rows:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}]
        p = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)["input_ids"]
        body, _, last = r["solution"].rpartition("ANSWER:")
        b = tok(body, add_special_tokens=False)["input_ids"]
        e = tok("ANSWER:" + last + tok.eos_token, add_special_tokens=False)["input_ids"]
        ids = p + b + e
        if len(ids) > a.max_len: dropped += 1; continue          # never train on a cut-off solution
        data.append({"input_ids": ids, "labels": [-100] * len(p) + b + e, "keep_from": len(p) + len(b)})
    if a.longest: data = sorted(data, key=lambda d: -len(d["input_ids"]))[:a.longest]
    print(f"{len(data)} examples, max {max(len(d['input_ids']) for d in data)} tokens, {dropped} too long, mean {sum(len(d['input_ids']) for d in data)/len(data):.0f} tokens", flush=True)

    def collate(batch):
        m = max(len(d["input_ids"]) for d in batch)
        out = {"input_ids": torch.full((len(batch), m), tok.pad_token_id), "labels": torch.full((len(batch), m), -100),
               "attention_mask": torch.zeros((len(batch), m), dtype=torch.long)}
        for i, d in enumerate(batch):
            n = len(d["input_ids"])
            out["input_ids"][i, :n] = torch.tensor(d["input_ids"]); out["labels"][i, :n] = torch.tensor(d["labels"])
            out["attention_mask"][i, :n] = 1
        return out

    model = AutoModelForCausalLM.from_pretrained(a.model, device_map={"": DEV}, dtype=torch.float16 if DEV == "cuda" else torch.float32)
    masked = total = 0
    if a.mask_ppl:
        limit = torch.log(torch.tensor(a.mask_ppl)).item()
        model.eval()
        order = sorted(range(len(data)), key=lambda i: len(data[i]["input_ids"]))
        for s in range(0, len(order), 16):
            part = [data[i] for i in order[s:s + 16]]
            b = collate(part)
            with torch.no_grad():
                nll = solution_nll(model, b["input_ids"].to(DEV), b["attention_mask"].to(DEV), b["labels"].to(DEV)).tolist()
            pos = 0
            for d in part:                                        # nll holds each row's solution tokens in order
                lab = d["labels"]
                for k in [k for k, x in enumerate(lab) if x != -100]:
                    if k < d["keep_from"]:                        # the ANSWER line and end token are always kept
                        total += 1
                        if nll[pos] > limit: lab[k] = -100; masked += 1
                    pos += 1
            assert pos == len(nll)
        torch.cuda.empty_cache()
        print(f"masked {masked}/{total} solution tokens ({masked/max(1,total):.1%}) in {time.time()-t0:.0f}s", flush=True)

    model.config.use_cache = False
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    set_seed(a.seed)                                              # adapter init is reproducible
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():
        if p.requires_grad: p.data = p.data.float()
    model.print_trainable_parameters()
    warm = {"warmup_steps": 0.03} if int(transformers.__version__.split(".")[0]) >= 5 else {"warmup_ratio": 0.03}
    args = TrainingArguments(output_dir=os.path.join(a.out, "ckpt"), per_device_train_batch_size=a.micro_bs,
        gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr, num_train_epochs=a.epochs, max_steps=a.max_steps,
        lr_scheduler_type="cosine", logging_steps=10, save_strategy="steps", save_steps=200, save_total_limit=1, fp16=DEV == "cuda",
        seed=a.seed, data_seed=a.seed, report_to=[], remove_unused_columns=False, dataloader_num_workers=0, **warm)
    tr = SolutionTrainer(model=model, args=args, train_dataset=data, data_collator=collate)
    res = tr.train()
    ad = os.path.join(a.out, "adapter")
    model.save_pretrained(ad); tok.save_pretrained(ad)

    logs = os.path.join(a.out, "logs"); os.makedirs(logs, exist_ok=True)
    wall = time.time() - t0
    vers = {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__, "peft": __import__("peft").__version__}
    json.dump({"command": " ".join(sys.argv), "args": vars(a), "versions": vers, "train_file_sha256": sha256(a.train),
               "trainer_args": {k: v if isinstance(v, (int, float, str, bool, type(None))) else str(v) for k, v in tr.args.to_dict().items()}},
              open(os.path.join(logs, "train_config.json"), "w"), indent=1, default=str)
    with open(os.path.join(logs, "log_history.jsonl"), "w") as f:
        for h in tr.state.log_history: f.write(json.dumps(h, default=str) + "\n")
    n_gpu = torch.cuda.device_count()
    json.dump({"gpus": [torch.cuda.get_device_name(i) for i in range(n_gpu)], "wall_seconds": round(wall), "gpu_hours": round(wall / 3600 * n_gpu, 3),
               "examples": len(data), "too_long": dropped, "masked_token_share": masked / max(1, total), "global_steps": tr.state.global_step,
               "train_loss": res.training_loss, "weight_sha256": {os.path.relpath(p, a.out): sha256(p) for p in glob.glob(ad + "/*.safetensors")}},
              open(os.path.join(logs, "run_summary.json"), "w"), indent=1)
    print(open(os.path.join(logs, "run_summary.json")).read(), flush=True)


if __name__ == "__main__":
    main()
