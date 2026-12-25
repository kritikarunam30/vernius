"""Plan 3: on-policy distillation ("word-by-word coaching").

    python distill.py --student MODEL --tutor TUTOR --out runs/coach --hours 3

The small model (student) writes its own answers. A larger model (tutor) reads them and says, for every word, how likely it
would have made each choice. The student moves towards the tutor's choices. The tutor is never used at inference.

One round = 1. the student answers 1,280 puzzles (vLLM, both GPUs)   2. 20 training steps of 64 answers each
(student on GPU 0, tutor on GPU 1). Loss: exact reverse KL divergence over the whole vocabulary, on every answer token.

Every round is saved. Run the same command again to continue; answers that are already saved are reused, which also
allows the training to be repeated from the saved answers.
Both models must share one vocabulary (here: the Qwen3 family)."""
import argparse
import glob
import json
import math
import os
import platform
import random
import shutil
import signal
import subprocess
import sys
import time
from collections import defaultdict
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "kit")]
from evaluate import normalize_answer
from solve import chat_prompts, extract_answer, sha256      # the kit's own extract_answer crashes on "ANSWER:" followed only by spaces

load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
CHECK = 400         # the last 400 puzzles are kept out of training; they compare student and tutor at the start


def puzzles(a):
    rows = load(a.pool)
    random.Random(0).shuffle(rows)
    return rows[:-CHECK], rows[-CHECK:]


def correct(g, r):
    p = normalize_answer(extract_answer(g["text"]), r["answer_type"])
    return p != "" and p == normalize_answer(r["answer"], r["answer_type"])


# ------------------------------------------------------------------ step 1: the student answers puzzles (one process per GPU)
def rollout(a):
    from solve import VLLMEngine
    k, r = a.shard, a.round
    rows = puzzles(a)[0]
    rows = [rows[i % len(rows)] for i in range(r * a.per_round, (r + 1) * a.per_round)][k::2]
    eng = VLLMEngine(a.weights_dir, SimpleNamespace(seed=10_000 + 10 * r + k, gpu_mem=0.88, temperature=0.8, top_p=0.95, top_k=-1, thinking=0))
    eng.chunk = len(rows)
    out = eng.generate([x["question"] for x in rows], 1)
    with open(f"{a.out}/rollouts/part_{k}.tmp", "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"id": x["id"], "n_tokens": n, "text": t, "ids": ids}, ensure_ascii=False) + "\n" for x, (t, n, ids) in zip(rows, out))


def make_rollouts(a, r, adapter):
    path = f"{a.out}/rollouts/round_{r:02d}.jsonl"
    if os.path.exists(path):
        return path
    w = "/tmp/student"
    if os.path.islink(f"{w}/base"):
        os.unlink(f"{w}/base")
    shutil.rmtree(w, ignore_errors=True)
    os.makedirs(w)
    if adapter:
        subprocess.run([sys.executable, f"{HERE}/merge_lora.py", "--base", a.student, "--adapter", adapter, "--out", f"{w}/base"], check=True, stdout=subprocess.DEVNULL)
    else:
        os.symlink(os.path.abspath(a.student), f"{w}/base")
    ps = [subprocess.Popen([sys.executable, __file__, "--job", "rollout", "--shard", str(k), "--round", str(r), "--weights-dir", w, "--out", a.out, "--pool", a.pool, "--per-round", str(a.per_round)],
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(k)), start_new_session=True) for k in (0, 1)]
    done = [p.wait() == 0 for p in ps]
    for p in ps:            # end helper processes too, so the GPU memory is free for training
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    time.sleep(5)
    assert all(done), "the student could not answer the puzzles; see the messages above"
    parts = [f"{a.out}/rollouts/part_{k}.tmp" for k in (0, 1)]
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.writelines(open(p, encoding="utf-8").read() for p in parts)
    os.replace(path + ".tmp", path)
    [os.remove(p) for p in parts]
    return path


# ------------------------------------------------------------------ step 2: training on the tutor's opinion
def kl_sum(h_student, h_tutor, head_student, head_tutor, chunk=256):
    """Sum over positions of KL(student || tutor), exact over the vocabulary. Small slices keep the memory low."""
    def f(hs, ht):
        with torch.no_grad():
            lt = torch.log_softmax(F.linear(ht, head_tutor).float(), -1)
        ls = torch.log_softmax(F.linear(hs, head_student).float(), -1)
        return (ls.exp() * (ls - lt)).sum()
    return sum(checkpoint(f, h_student[i:i + chunk], h_tutor[i:i + chunk], use_reentrant=False) for i in range(0, len(h_student), chunk))


def pad(seqs, device):
    m = max(map(len, seqs))
    return (torch.tensor([s + [0] * (m - len(s)) for s in seqs], device=device), torch.tensor([[1] * len(s) + [0] * (m - len(s)) for s in seqs], device=device))


def answer_positions(prompts, answers, device):
    """(row, column) of every position whose NEXT token belongs to the answer."""
    row = [i for i, y in enumerate(answers) for _ in y]
    col = [len(p) - 1 + j for p, y in zip(prompts, answers) for j in range(len(y))]
    return torch.tensor(row, device=device), torch.tensor(col, device=device)


def micro_batches(items, max_tokens):
    out, cur = [], []
    for e in sorted(items, key=lambda e: len(e["ps"]) + len(e["y"])):
        if cur and (len(cur) + 1) * (len(e["ps"]) + len(e["y"])) > max_tokens:
            out.append(cur)
            cur = []
        cur.append(e)
    return out + [cur]


def train_round(a, r, prev, path):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cuda = torch.cuda.is_available()
    d0, d1, half = ("cuda:0", "cuda:1", torch.float16) if cuda else ("cpu", "cpu", torch.float32)
    tok, tok_t = AutoTokenizer.from_pretrained(a.student), AutoTokenizer.from_pretrained(a.tutor)
    pool = {x["id"]: x for x in load(a.pool)}
    items = []
    for g in load(path):
        q = pool[g["id"]]["question"]
        y = g["ids"] if g["n_tokens"] >= 1024 or g["ids"][-1] in (tok.eos_token_id, tok.pad_token_id) else g["ids"] + [tok.eos_token_id]     # stopping is taught too
        items.append({"ps": tok(chat_prompts(tok, [q])[0], add_special_tokens=False)["input_ids"], "pt": tok_t(chat_prompts(tok_t, [q])[0], add_special_tokens=False)["input_ids"],
                      "y": y[:a.max_answer]})
    random.Random(r).shuffle(items)

    tutor = AutoModelForCausalLM.from_pretrained(a.tutor, device_map={"": d1}, dtype=half).eval()
    student = AutoModelForCausalLM.from_pretrained(a.student, device_map={"": d0}, dtype=half)
    student.config.use_cache = False
    student.gradient_checkpointing_enable()
    student.enable_input_require_grads()
    torch.manual_seed(a.seed)
    if prev:
        student = PeftModel.from_pretrained(student, f"{prev}/adapter", is_trainable=True)
    else:
        student = get_peft_model(student, LoraConfig(r=a.rank, lora_alpha=a.rank, lora_dropout=0.0, task_type="CAUSAL_LM", target_modules="all-linear"))
    params = [p for p in student.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    student.train()
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    scaler, step = torch.amp.GradScaler("cuda", enabled=cuda, init_scale=2.0**16), 0
    if prev:
        st = torch.load(f"{prev}/optimizer.pt", map_location=d0, weights_only=True)
        opt.load_state_dict(st["opt"]), scaler.load_state_dict(st["scaler"])
        step = st["step"]
    lm = student.get_base_model()
    head_s, head_t = lm.lm_head.weight, tutor.lm_head.weight.to(d0)
    log, bad, t0 = [], 0, time.time()
    for b in range(0, len(items) - a.batch + 1, a.batch):
        t, batch = time.time(), items[b:b + a.batch]
        n = sum(len(e["y"]) for e in batch)
        lr = a.lr * min(1.0, (step + 1) / 5)
        for g in opt.param_groups:
            g["lr"] = lr
        total = 0.0
        for mb in micro_batches(batch, a.max_batch_tokens):
            ys = [e["y"] for e in mb]
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                with torch.no_grad():       # starts on GPU 1 and runs while GPU 0 works on the student
                    ids, att = pad([e["pt"] + e["y"] for e in mb], d1)
                    ht = tutor.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[answer_positions([e["pt"] for e in mb], ys, d1)]
                ids, att = pad([e["ps"] + e["y"] for e in mb], d0)
                hs = lm.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[answer_positions([e["ps"] for e in mb], ys, d0)]
                loss = kl_sum(hs, ht.to(d0), head_s, head_t) / n
            scaler.scale(loss).backward()
            total += loss.item()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        scaler.step(opt)            # skipped automatically if a gradient overflowed
        scaler.update()
        opt.zero_grad(set_to_none=True)
        bad = 0 if math.isfinite(total) and math.isfinite(norm) else bad + 1
        assert bad < 6, "six steps in a row were not finite: stopping"
        step += 1
        log.append({"round": r, "step": step, "loss": total, "learning_rate": lr, "grad_norm": norm, "answer_tokens": n, "seconds": round(time.time() - t, 1)})
        if step % 5 == 0 or b == 0:
            print(f"round {r + 1}, step {step}: distance to tutor {total:.4f}, {log[-1]['seconds']}s per step", flush=True)
    d = f"{a.out}/round_{r:02d}"
    shutil.rmtree(d, ignore_errors=True)
    student.save_pretrained(f"{d}/adapter")
    torch.save({"opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step}, f"{d}/optimizer.pt")
    json.dump({"log": log, "train_seconds": round(time.time() - t0), "peak_gb": [round(torch.cuda.max_memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())]}, open(f"{d}/done.json", "w"))


# ------------------------------------------------------------------ the whole run
def answer_report(a, path):
    pool, fam = {x["id"]: x for x in load(a.pool)}, defaultdict(list)
    gens = load(path)
    for g in gens:
        fam[pool[g["id"]]["family"]].append(correct(g, pool[g["id"]]))
    return {"accuracy": round(sum(map(sum, fam.values())) / len(gens), 4), "mean_tokens": round(sum(g["n_tokens"] for g in gens) / len(gens)), "cut_off": round(sum(g["n_tokens"] >= 1024 for g in gens) / len(gens), 3),
            "families": {f: round(sum(v) / len(v), 2) for f, v in sorted(fam.items())}}


def tutor_check(a):
    """Is the tutor clearly better than the student? If not, there is nothing to learn and the run stops before it costs hours."""
    res = f"{a.out}/check"
    labels = f"{res}/check.jsonl"
    os.makedirs(res, exist_ok=True)
    with open(labels, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in puzzles(a)[1])
    ps = [subprocess.Popen([sys.executable, f"{HERE}/eval_models.py", "--base", m, "--name", n, "--labels", labels, "--engine", "vllm", "--out", f"{res}/{n}"], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(k)))
          for k, (n, m) in enumerate((("student", a.student), ("tutor", a.tutor)))]
    assert all([p.wait() == 0 for p in ps]), "the check of student and tutor failed; see the messages above"
    both = {n: {k: v for k, v in load(f"{res}/{n}/results.jsonl")[-1].items() if k in ("objective", "cut_off", "tokens_per_puzzle", "families")} for n in ("student", "tutor")}
    s, t = both["student"]["objective"], both["tutor"]["objective"]
    print("\n" + "\n".join(f"CHECK {n}: score {x['objective']:.3f}, {x['tokens_per_puzzle']:.0f} tokens per puzzle, {x['cut_off']:.1%} cut off at 1,024 tokens, by type {json.dumps(x['families'])}" for n, x in both.items()), flush=True)
    assert t >= s + a.min_gap, f"the tutor is not at least {a.min_gap * 100:.0f} points better than the student, so Plan 3 cannot help. Stopping to save your GPU hours"
    return both


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student"), ap.add_argument("--tutor"), ap.add_argument("--out", required=True)
    ap.add_argument("--pool", default=f"{HERE}/data/pool.jsonl")
    ap.add_argument("--hours", type=float, default=3.0, help="start no new round that would end after this")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--per-round", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--max-answer", type=int, default=768, help="only the first tokens of very long answers are used")
    ap.add_argument("--max-batch-tokens", type=int, default=5000)
    ap.add_argument("--min-gap", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--job", default="all", choices=["all", "rollout", "train"], help=argparse.SUPPRESS)
    ap.add_argument("--round", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--shard", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--weights-dir", help=argparse.SUPPRESS)
    a = ap.parse_args()
    os.makedirs(f"{a.out}/rollouts", exist_ok=True)
    prev_of = lambda r: f"{a.out}/round_{r - 1:02d}" if r else None
    if a.job == "rollout":
        return rollout(a)
    if a.job == "train":
        train_round(a, a.round, prev_of(a.round), f"{a.out}/rollouts/round_{a.round:02d}.jsonl")
        sys.stdout.flush()
        os._exit(0)         # everything is saved; ends at once, so a hanging exit can never block the next round

    t0, longest, history = time.time(), 0.0, []
    check = tutor_check(a)
    for r in range(a.rounds):
        t, prev = time.time(), prev_of(r)
        fresh = not os.path.exists(f"{a.out}/round_{r:02d}/done.json")
        if fresh and t - t0 + 1.05 * longest > a.hours * 3600:
            break
        path = make_rollouts(a, r, f"{prev}/adapter" if prev else None) if fresh else f"{a.out}/rollouts/round_{r:02d}.jsonl"
        rep = answer_report(a, path)
        print(f"\n=== before round {r + 1}: {rep['accuracy']:.1%} of its own answers are correct, {rep['mean_tokens']} tokens each, {rep['cut_off']:.1%} cut off", flush=True)
        if fresh:       # a separate process, so all GPU memory is free again for the next answers
            subprocess.run([sys.executable, __file__, "--job", "train", "--round", str(r)] + [x for k in ("student", "tutor", "out", "pool", "lr", "rank", "batch", "max_answer", "max_batch_tokens", "seed")
                                                                                             for x in (f"--{k.replace('_', '-')}", str(getattr(a, k)))], check=True)
            longest = max(longest, time.time() - t)
        history.append({"round": r + 1, "before_training": rep, **json.load(open(f"{a.out}/round_{r:02d}/done.json"))})
        write_logs(a, history, check, time.time() - t0)
        if prev and os.path.exists(f"{prev}/optimizer.pt"):
            os.remove(f"{prev}/optimizer.pt")       # only the newest one is needed to continue
    print(f"finished {len(history)} rounds in {(time.time() - t0) / 3600:.2f} hours", flush=True)


def write_logs(a, history, check, wall):
    import transformers
    logs = f"{a.out}/logs"
    os.makedirs(logs, exist_ok=True)
    ver = {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__, "peft": __import__("peft").__version__, "vllm": __import__("importlib.metadata", fromlist=["version"]).version("vllm")}
    dump = lambda n, x: json.dump(x, open(f"{logs}/{n}", "w", encoding="utf-8"), indent=1, default=str)
    dump("train_config.json", {"command": " ".join(sys.argv), "args": vars(a), "versions": ver, "data_sha256": sha256(a.pool), "method": "on-policy distillation, exact reverse KL, batched rounds"})
    with open(f"{logs}/log_history.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for h in history for x in h["log"])
    dump("reward_curve.json", [{"round": h["round"], **h["before_training"]} for h in history])
    dump("run_summary.json", {"gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "wall_seconds": round(wall), "gpu_hours": round(wall / 3600 * torch.cuda.device_count(), 2),
                              "rounds": len(history), "global_steps": history[-1]["log"][-1]["step"], "student_and_tutor_check": check, "peak_gb": history[-1]["peak_gb"],
                              "rollouts_sha256": {os.path.basename(p): sha256(p) for p in sorted(glob.glob(f"{a.out}/rollouts/*.jsonl"))},
                              "weight_sha256": {os.path.relpath(p, a.out): sha256(p) for p in sorted(glob.glob(f"{a.out}/round_*/adapter/*.safetensors"))}})


if __name__ == "__main__":
    main()
