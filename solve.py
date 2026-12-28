"""Small Brain, Big Reasoning: inference script.

    python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

weights/base/     the merged model (base model + our LoRA, fp16); run_settings.json in it holds the prompt mode and vote settings
weights/adapter/  optional LoRA adapter (used only by the transformers engine)

How it works
  1. A small parent process starts a worker that uses vLLM. If the worker fails, the parent starts a second worker that
     uses plain transformers. The second worker keeps every answer the first one already saved.
  2. Pass 1 answers every puzzle once (greedy). Passes 2 to 5 add sampled answers for a majority vote, only for puzzles
     whose vote is still open, the least decided ones first. If time is left, puzzles that are still close after that
     (the best answer leads by at most one vote) get more answers, up to the limit in run_settings.json.
  3. All three output files are rewritten after every chunk, so a valid submission exists from the first minute.
  4. A batch of extra answers starts only if it should end before 105 minutes. The time it needs is estimated from the
     length of the earlier answers. The parent stops everything at 105 minutes (limit: 120).

Rules: at most 1,024 new tokens per generation call. The puzzle text is only passed to the model; the vote looks only at
answers the model generated. No solvers, lookup tables, tools or internet.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import platform
import re
import signal
import struct
import subprocess
import sys
import threading
import time
from collections import Counter

MAX_NEW_TOKENS = 1024
NO_NEW_PASS_S = 100 * 60       # start no extra answers after this
HARD_STOP_S = 105 * 60         # everything stops here, files already written
FIRST_VOTES = 5                # votes for every open puzzle; more votes only for close ones
SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")      # identical in training
ANSWER_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)                  # same rules as evaluate.py
NESTED_RE = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)


# ------------------------------------------------------------------ answers and voting (model output only)
def extract_answer(text):
    m = ANSWER_RE.findall(text or "")
    ans = m[-1].strip() if m else ""
    ans = ans.splitlines()[0].strip() if ans else ""        # "ANSWER:" followed only by spaces is an empty answer
    n = NESTED_RE.match(ans)
    while n:
        ans = n.group(1).strip()
        n = NESTED_RE.match(ans)
    return ans[:64].strip()


def vote_key(ans):
    """Groups spellings of the same answer ('**12.50**' and '12.5'). It never sees the puzzle."""
    s = re.sub(r"[\s.。,;:!]+$", "", ans.strip().strip("*`\"' ")).strip("*`\"' ").lower()
    n = s.replace(",", "").replace("₹", "").strip()
    if re.fullmatch(r"[+-]?\d+(\.\d+)?", n):
        return f"{float(n):.2f}"
    return re.sub(r"[\s\-_]+", "", re.sub(r"^(a|an|the)\s+(?=\S{2,})", "", s))


def vote(samples):
    """samples: the generations of one puzzle, in order. Majority wins; a tie goes to the earliest answer."""
    answers = [a for a in (extract_answer(g["text"]) for g in samples) if a and vote_key(a)]
    if not answers:
        return ""
    c = Counter(vote_key(a) for a in answers)
    top = max(c.values())
    return next(a for a in answers if c[vote_key(a)] == top)


def lead(samples):
    """How many votes the most common answer is ahead of the second one. 0 = a tie, or no answer yet."""
    c = Counter(vote_key(a) for a in (extract_answer(g["text"]) for g in samples) if a).most_common(2)
    return (c[0][1] if c else 0) - (c[1][1] if len(c) > 1 else 0)


def undecided(samples, max_samples):
    """True while more samples could still change the majority."""
    return max_samples - len(samples) > lead(samples)


# ------------------------------------------------------------------ model facts, read from the weight files
def weight_files(weights):
    return [p for d in ("base", "adapter") for p in sorted(glob.glob(os.path.join(weights, d, "**", "*"), recursive=True))
            if p.endswith((".safetensors", ".bin", ".pt", ".gguf"))]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def count_params(weights):
    """Unique parameters from the safetensors headers. A tied output layer counts once, as in the rules."""
    cfg = json.load(open(os.path.join(weights, "base", "config.json"), encoding="utf-8"))
    total = 0
    for p in sorted(glob.glob(os.path.join(weights, "base", "*.safetensors"))):
        with open(p, "rb") as f:
            head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        for name, t in head.items():
            if name == "__metadata__" or (cfg.get("tie_word_embeddings") and name.endswith("lm_head.weight")):
                continue
            n = 1
            for d in t["shape"]:
                n *= d
            total += n
    return total


# ------------------------------------------------------------------ output files
class Store:
    """Holds every generation and writes the three output files. Writing is atomic, so a kill cannot leave half a file."""

    def __init__(self, rows, out, info):
        self.rows, self.out, self.info = rows, out, info
        self.gens = {r["id"]: [] for r in rows}
        self.lock = threading.Lock()

    def resume(self):
        p = os.path.join(self.out, "generations.jsonl")
        if os.path.exists(p):
            for l in open(p, encoding="utf-8"):
                g = json.loads(l)
                if g["id"] in self.gens:
                    self.gens[g["id"]].append(g)

    def add(self, ids, results):
        for i, (text, n, _) in zip(ids, results):
            self.gens[i].append({"id": i, "sample": len(self.gens[i]), "n_tokens": int(min(n, MAX_NEW_TOKENS)), "text": text})

    def _write(self, name, fn):
        tmp = os.path.join(self.out, name + ".tmp")
        with open(tmp, "w", encoding="utf-8", errors="replace", newline="") as f:
            fn(f)
        os.replace(tmp, os.path.join(self.out, name))

    def save(self):
        with self.lock:
            def preds(f):
                w = csv.writer(f)
                w.writerow(["id", "answer"])
                w.writerows([r["id"], vote(self.gens[r["id"]])] for r in self.rows)
            self._write("generations.jsonl", lambda f: f.writelines(json.dumps(g, ensure_ascii=False) + "\n" for r in self.rows for g in self.gens[r["id"]]))
            self._write("predictions.csv", preds)
            tok = sum(g["n_tokens"] for gs in self.gens.values() for g in gs)
            self.info.update(n_puzzles=len(self.rows), n_answered=sum(bool(vote(g)) for g in self.gens.values()),
                             n_generations=sum(map(len, self.gens.values())), mean_generated_tokens=tok / max(1, len(self.rows)),
                             wall_seconds=round(elapsed(), 1))
            self._write("run_info.json", lambda f: json.dump(self.info, f, indent=1))


T0 = float(os.environ.get("SOLVE_T0", time.time()))


def elapsed():
    return time.time() - T0


# ------------------------------------------------------------------ engines: generate(questions, sample_index) -> [(text, n_tokens, token_ids)]
def chat_prompts(tok, questions, thinking=False):
    out = []
    for q in questions:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
        out.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=bool(thinking)))
    return out


class VLLMEngine:
    chunk = 1000        # large chunks keep the GPU full; the first one is smaller, so files appear early

    def __init__(self, weights, args):
        from vllm import LLM, SamplingParams
        self.SP = SamplingParams
        if os.path.isdir(os.path.join(weights, "adapter")):
            raise RuntimeError("the vLLM engine expects merged weights in base/")
        self.llm = LLM(model=os.path.join(weights, "base"), dtype="float16", seed=args.seed, max_model_len=4096, trust_remote_code=True,
                       gpu_memory_utilization=args.gpu_mem, max_num_seqs=128)
        self.tok, self.args = self.llm.get_tokenizer(), args

    def generate(self, questions, k):
        a = self.args
        sp = self.SP(temperature=0.0, max_tokens=MAX_NEW_TOKENS) if k == 0 else \
            self.SP(temperature=a.temperature, top_p=a.top_p, top_k=a.top_k, max_tokens=MAX_NEW_TOKENS, seed=a.seed + k)
        outs = self.llm.generate(chat_prompts(self.tok, questions, a.thinking), sp, use_tqdm=False)
        return [(o.outputs[0].text, len(o.outputs[0].token_ids), list(o.outputs[0].token_ids)) for o in outs]


class HFEngine:
    chunk = 48

    def __init__(self, weights, args):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.args = torch, args
        base = os.path.join(weights, "base")
        self.tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        cuda = torch.cuda.is_available()
        ver = tuple(int(x) for x in transformers.__version__.split(".")[:2])
        kw = {"dtype" if ver >= (4, 56) else "torch_dtype": torch.float16 if cuda else torch.float32}
        self.model = AutoModelForCausalLM.from_pretrained(base, device_map={"": 0 if cuda else "cpu"}, trust_remote_code=True, **kw)
        ad = os.path.join(weights, "adapter")
        if os.path.isdir(ad):
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, ad).merge_and_unload()
        self.model.eval()

    def generate(self, questions, k):
        torch, a = self.torch, self.args
        from transformers import StoppingCriteria, StoppingCriteriaList
        try:
            enc = self.tok(chat_prompts(self.tok, questions, a.thinking), return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            plen, tok = enc["input_ids"].shape[1], self.tok

            class LoopStop(StoppingCriteria):     # from the kit: ends a sequence that repeats one line 4 times
                def __call__(self, ids, scores, **kw):
                    done = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
                    n = ids.shape[1] - plen
                    if n >= 128 and n % 32 == 0:
                        for i, t in enumerate(tok.batch_decode(ids[:, plen:], skip_special_tokens=True)):
                            lines = [l.strip() for l in t.splitlines()[:-1] if len(l.strip()) >= 20]
                            done[i] = bool(lines) and max(Counter(lines).values()) >= 4
                    return done
            torch.manual_seed(a.seed + 1000 * k + len(questions))
            how = dict(do_sample=False) if k == 0 else dict(do_sample=True, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k)
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tok.pad_token_id, repetition_penalty=1.0,
                                          stopping_criteria=StoppingCriteriaList([LoopStop()]), **how)[:, plen:]
            lens = (gen != tok.pad_token_id).sum(dim=1).tolist()
            return [(t, n, g[g != tok.pad_token_id].tolist()) for t, n, g in zip(tok.batch_decode(gen, skip_special_tokens=True), lens, gen)]
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(questions) == 1:
                raise
            h = len(questions) // 2
            HFEngine.chunk = max(1, min(HFEngine.chunk, h))
            print(f"out of memory: batch size is now {h}", flush=True)
        return self.generate(questions[:h], k) + self.generate(questions[h:], k)


# ------------------------------------------------------------------ worker: loads one engine and answers
def worker(args):
    rows = [json.loads(l) for l in open(args.input, encoding="utf-8-sig") if l.strip()]
    info = {"engine": args.engine, "max_samples": args.max_samples, "seed": args.seed, "thinking": bool(args.thinking)}
    try:
        info["n_params"] = count_params(args.weights_dir)
    except Exception as e:
        info["n_params_error"] = repr(e)
    store = Store(rows, args.output_dir, info)
    store.resume()

    def hashes():       # reads the weight files while the model loads
        info["weight_sha256"] = {os.path.relpath(p, args.weights_dir).replace(os.sep, "/"): sha256(p) for p in weight_files(args.weights_dir)}
    th = threading.Thread(target=hashes)
    th.start()
    eng = (VLLMEngine if args.engine == "vllm" else HFEngine)(args.weights_dir, args)
    import torch
    import transformers
    info.update(torch=torch.__version__, transformers=transformers.__version__, python=platform.python_version(),
                gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], load_seconds=round(elapsed(), 1))
    th.join()
    store.save()
    print(f"[{args.engine}] loaded after {elapsed():.0f}s; {len(rows)} puzzles; {info.get('n_params', 0):,} parameters", flush=True)
    q = {r["id"]: r["question"] for r in rows}
    info["passes"] = []
    speed, stop = float("inf"), False       # tokens per second in the latest pass

    def needed(ids):        # expected seconds: each puzzle's earlier answers show how long its next one will be; 25% and a minute in reserve
        return 60 + 1.25 * sum(sum(g["n_tokens"] for g in store.gens[i]) / max(1, len(store.gens[i])) for i in ids) / speed

    def open_vote(g, k):    # does this puzzle need another answer in pass k + 1?
        if k < FIRST_VOTES:
            return k == 0 or undecided(g, min(FIRST_VOTES, args.max_samples))
        return lead(g) <= 1 and undecided(g, args.max_samples)
    for k in range(args.max_samples):
        todo = [r["id"] for r in rows if len(store.gens[r["id"]]) <= k and open_vote(store.gens[r["id"]], k)]
        if not todo:
            continue
        if k or args.engine == "hf":        # least decided first, so that a shortage of time costs little; then similar lengths together (less padding)
            todo.sort(key=lambda i: (lead(store.gens[i]), len(q[i])))
        t, b, tokens = elapsed(), 0, 0
        while b < len(todo):
            n = min(eng.chunk, 256) if k == b == 0 else eng.chunk
            if k:
                left = args.hard_stop - elapsed()
                while n > 200 and needed(todo[b:b + n]) > left:      # not enough time for a full batch: try a smaller one
                    n //= 2
                stop = elapsed() > args.no_new_pass or needed(todo[b:b + n]) > left
                if stop:
                    print(f"pass {k + 1} stopped at {b}/{len(todo)} puzzles: {elapsed() / 60:.0f} minutes used", flush=True)
                    break
            ids = todo[b:b + n]
            results = eng.generate([q[i] for i in ids], k)
            store.add(ids, results)
            b += len(ids)
            tokens += sum(r[1] for r in results)
            speed = max(1.0, tokens / max(0.001, elapsed() - t))
            store.save()
            print(f"pass {k + 1}: {b}/{len(todo)} puzzles, {elapsed() / 60:.1f} min", flush=True)
        if b:
            info["passes"].append({"pass": k + 1, "puzzles": b, "seconds": round(elapsed() - t, 1)})
            store.save()
        if stop:
            break
    info["finished"] = True
    store.save()
    print(f"done: {info['n_answered']}/{len(rows)} answered, {info['mean_generated_tokens']:.0f} tokens per puzzle, {elapsed() / 60:.1f} minutes", flush=True)


# ------------------------------------------------------------------ parent: fallback and hard stop
def parent(args):
    os.makedirs(args.output_dir, exist_ok=True)
    for n in ("predictions.csv", "generations.jsonl", "run_info.json"):   # never mix with an older run
        if os.path.exists(os.path.join(args.output_dir, n)):
            os.remove(os.path.join(args.output_dir, n))
    env = dict(os.environ, SOLVE_T0=str(T0), PYTHONUTF8="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1")
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"    # that sampler may need to download or compile GPU code at the first vote; this run is offline
    cmd = [sys.executable, os.path.abspath(__file__)] + sys.argv[1:]
    done = False
    for eng in (["vllm", "hf"] if args.engine == "auto" else [args.engine]):
        limit = args.hard_stop - elapsed()
        if limit < 60:
            break
        print(f"starting the {eng} engine", flush=True)
        p = subprocess.Popen(cmd + ["--worker", "--engine", eng], env=env, start_new_session=os.name == "posix")
        try:
            # vLLM must have saved its first chunk after 25 minutes, otherwise it is treated as stuck (loading took 9 minutes for one model on Kaggle)
            while p.poll() is None and elapsed() < args.hard_stop:
                time.sleep(1)
                if eng == "vllm" and args.engine == "auto" and elapsed() > args.vllm_start and not _started(args):
                    print("vLLM is too slow to start", flush=True)
                    break
        finally:
            if p.poll() is None:
                print(f"stopping the {eng} worker after {elapsed() / 60:.1f} minutes; saved answers are kept", flush=True)
                p.kill()
                p.wait()
            if os.name == "posix":      # also end any helper process, so the GPU memory is free
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        if p.returncode == 0:
            done = True
            break
        if elapsed() >= args.hard_stop:
            break
        print(f"the {eng} engine ended with code {p.returncode}", flush=True)
        time.sleep(5)       # let the GPU memory be released
    if not os.path.exists(os.path.join(args.output_dir, "predictions.csv")):   # last resort: valid but empty
        rows = [json.loads(l) for l in open(args.input, encoding="utf-8-sig") if l.strip()]
        Store(rows, args.output_dir, {"weight_sha256": {os.path.relpath(p, args.weights_dir).replace(os.sep, "/"): sha256(p) for p in weight_files(args.weights_dir)}}).save()
    print(f"total {elapsed() / 60:.1f} minutes; {'finished normally' if done else 'STOPPED EARLY'}", flush=True)
    return 0


def _started(args):
    p = os.path.join(args.output_dir, "generations.jsonl")
    return os.path.exists(p) and os.path.getsize(p) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--engine", choices=["auto", "vllm", "hf"], default="auto")
    ap.add_argument("--max-samples", type=int, help="1 = greedy only")
    ap.add_argument("--thinking", type=int, choices=[0, 1], help="open the model's thinking section in the prompt")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--no-new-pass", type=float, default=NO_NEW_PASS_S)
    ap.add_argument("--hard-stop", type=float, default=HARD_STOP_S)
    ap.add_argument("--vllm-start", type=float, default=25 * 60)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    # the organisers pass no extra options, so the final settings travel with the weights
    p = os.path.join(args.weights_dir, "base", "run_settings.json")
    saved = {"max_samples": 5, "thinking": 0, **(json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {})}
    for k, v in saved.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.worker:
        worker(args)
    else:
        sys.exit(parent(args))


if __name__ == "__main__":
    main()
