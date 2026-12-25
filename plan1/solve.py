"""Inference: python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

Round 0 is greedy, rounds 1..N-1 are sampled; the final answer is the majority vote over the ANSWER: lines the
model wrote (ties go to the greedy answer). Every generation call is capped at 1,024 new tokens and a cut-off
output is never continued. Puzzle text is only ever passed to the model.

vLLM runs in a child process and saves after each round. If it cannot start or dies, finished rounds are kept;
if there are none, transformers generate() answers every puzzle greedily.
"""
import argparse, csv, glob, hashlib, json, os, platform, re, struct, subprocess, sys, time
from collections import Counter, defaultdict

SAMPLES = 8                  # maximum answers per puzzle; 1 = greedy only, no voting
MAX_NEW_TOKENS = 1024        # competition limit per generation call
TEMPERATURE, TOP_P, TOP_K = 0.7, 0.8, 20
ROUND_STOP_S = 90 * 60       # no new voting round if it would end after this
FIRST_ROUND_S = 40 * 60      # give up on vLLM if round 0 is not finished by now
WORKER_KILL_S = 100 * 60     # hard stop for the vLLM process
HF_STOP_S = 108 * 60         # transformers fallback starts no batch after this
HF_BATCH = 48
SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")

# ---- answers: same extraction rule as the official scorer ----
ANSWER_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
NESTED_RE = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
DIRS = {"n": "north", "s": "south", "e": "east", "w": "west", "ne": "northeast", "nw": "northwest",
        "se": "southeast", "sw": "southwest"}
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def extract_answer(text):
    m = ANSWER_RE.findall(text or "")
    ans = (m[-1].strip().splitlines() or [""])[0].strip() if m else ""  # the kit's version crashes on a cut-off "ANSWER: "
    n = NESTED_RE.match(ans)
    while n:
        ans = n.group(1).strip()
        n = NESTED_RE.match(ans)
    return ans[:64]


def vote_key(ans):
    """Groups equivalent spellings of a model answer ('NE' = 'North-East', '12.50' = '12.5', '42 km' = '42')."""
    s = ans.replace("\u2013", "-").replace("\u2212", "-").lower()
    s = re.sub(r"[\s.。,;:!*`\"']+$", "", s.strip().strip("*`\"' "))
    s = re.sub(r"^(a|an|the)\s+(?=\S{2,})", "", s)
    m = re.fullmatch(r"(?:₹|rs\.?|inr)?\s*([+-]?\d[\d,]*(?:\.\d+)?)(?:\s*[%°]|\s+[a-z][a-z ./-]*)?", s)
    if m:
        return f"{float(m.group(1).replace(',', '')):.2f}"
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", s)
    if m:
        return f"{int(m.group(1)):02d}:{m.group(2)}"
    t = re.sub(r"[\s\-_]", "", s)
    t = DIRS.get(t, t)
    return next((d for d in DAYS if t == d[:3]), t)


def vote(samples):
    """samples: generation records of one puzzle. Cut-off outputs only count when nothing else has an answer."""
    samples = sorted(samples, key=lambda g: g["sample"])
    for pool in ([g for g in samples if g["n_tokens"] < MAX_NEW_TOKENS], samples):
        answers = [a for a in (extract_answer(g["text"]) for g in pool) if a and vote_key(a)]
        if answers:
            count = Counter(map(vote_key, answers))
            best = max(count.values())
            return next(a for a in answers if count[vote_key(a)] == best)  # earliest: the greedy answer if tied
    return ""


# ---- weights ----
def weight_files(weights_dir):
    return sorted(p for p in glob.glob(os.path.join(weights_dir, "**", "*"), recursive=True)
                  if p.endswith((".safetensors", ".bin", ".pt")))


def weight_hashes(weights_dir):
    out = {}
    for p in weight_files(weights_dir):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        out[os.path.relpath(p, weights_dir).replace(os.sep, "/")] = h.hexdigest()
    return out


def count_params(weights_dir):
    """Unique parameters from the safetensors headers; tied embeddings count once."""
    tied = json.load(open(os.path.join(weights_dir, "base", "config.json"), encoding="utf-8")).get("tie_word_embeddings")
    total = 0
    for p in weight_files(weights_dir):
        if not p.endswith(".safetensors"):
            raise ValueError(f"cannot count parameters of {p}")
        with open(p, "rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        for name, t in header.items():
            if name == "__metadata__" or (tied and name == "lm_head.weight"):
                continue
            n = 1
            for d in t["shape"]:
                n *= d
            total += n
    return total


def build_prompt(tok, question):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def read_rows(path):
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(l) for l in f if l.strip()]


# ---- vLLM worker (child process) ----
def vllm_worker(a):
    from vllm import LLM, SamplingParams
    if os.path.isdir(os.path.join(a.weights_dir, "adapter")):
        raise RuntimeError("vLLM path needs merged weights in weights/base")
    rows = read_rows(a.input)
    llm = LLM(model=os.path.join(a.weights_dir, "base"), dtype="float16", max_model_len=6144,
              gpu_memory_utilization=0.90, max_num_seqs=a.max_seqs, seed=0)
    tok = llm.get_tokenizer()
    prompts = [build_prompt(tok, r["question"]) for r in rows]
    print(f"[vllm] ready after {time.time() - a.t0:.0f}s", flush=True)
    longest = 0.0
    for k in range(a.samples):
        if k and time.time() - a.t0 + 1.1 * longest > ROUND_STOP_S:
            print(f"[vllm] time limit: stopping after {k} rounds", flush=True)
            break
        t = time.time()
        sp = (SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS) if k == 0 else
              SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K, max_tokens=MAX_NEW_TOKENS, seed=k))
        outs = llm.generate(prompts, sp, use_tqdm=False)
        part = os.path.join(a.output_dir, f"round_{k}.jsonl")
        with open(part + ".tmp", "w", encoding="utf-8") as f:
            for r, o in zip(rows, outs):
                c = o.outputs[0]
                f.write(json.dumps({"id": r["id"], "sample": k, "n_tokens": len(c.token_ids), "text": c.text},
                                   ensure_ascii=False) + "\n")
        os.replace(part + ".tmp", part)  # a round counts only when complete
        longest = max(longest, time.time() - t)
        n = sum(len(o.outputs[0].token_ids) for o in outs)
        print(f"[vllm] round {k}: {time.time() - t:.0f}s, {n / (time.time() - t):.0f} tok/s, "
              f"mean {n / len(rows):.0f} tok/puzzle", flush=True)


def run_vllm(a):
    """Runs the worker and returns the generations of every completed round."""
    cmd = [sys.executable, os.path.abspath(__file__), "--input", a.input, "--output-dir", a.output_dir,
           "--weights-dir", a.weights_dir, "--samples", str(a.samples), "--max-seqs", str(a.max_seqs),
           "--t0", str(a.t0), "--worker"]
    p = subprocess.Popen(cmd, start_new_session=True)
    first = os.path.join(a.output_dir, "round_0.jsonl")
    while p.poll() is None:
        t = time.time() - a.t0
        if t > WORKER_KILL_S or (t > FIRST_ROUND_S and not os.path.exists(first)):
            print("[main] vLLM is over its time limit: stopping it", flush=True)
            break
        time.sleep(2)
    try:  # the whole process group, so no engine process keeps GPU memory
        os.killpg(p.pid, 9)
    except (AttributeError, ProcessLookupError, PermissionError):
        p.kill()
    p.wait()
    print(f"[main] vLLM worker exit code {p.returncode}", flush=True)
    gens = []
    for k in range(a.samples):
        part = os.path.join(a.output_dir, f"round_{k}.jsonl")
        if os.path.exists(part):
            gens += read_rows(part)
    return gens


# ---- transformers fallback ----
def run_hf(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base, adapter = os.path.join(a.weights_dir, "base"), os.path.join(a.weights_dir, "adapter")
    tok = AutoTokenizer.from_pretrained(base)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base, device_map={"": 0}, dtype=torch.float16)
    if os.path.isdir(adapter):
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.eval()
    rows, gens, i, bs = read_rows(a.input), [], 0, HF_BATCH
    while i < len(rows) and time.time() - a.t0 < HF_STOP_S:
        batch = rows[i:i + bs]
        try:
            enc = tok([build_prompt(tok, r["question"]) for r in batch], return_tensors="pt", padding=True).to(0)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, temperature=None,
                                     top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs //= 2
            continue
        for r, g in zip(batch, out[:, enc["input_ids"].shape[1]:]):
            gens.append({"id": r["id"], "sample": 0, "n_tokens": int((g != tok.pad_token_id).sum()),
                         "text": tok.decode(g, skip_special_tokens=True)})
        i += len(batch)
        print(f"[hf] {i}/{len(rows)} done, {time.time() - a.t0:.0f}s", flush=True)
    return gens


def write_outputs(a, rows, gens, engine):
    by_id = defaultdict(list)
    for g in gens:
        by_id[g["id"]].append(g)
    with open(os.path.join(a.output_dir, "predictions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for r in rows:
            try:
                answer = vote(by_id[r["id"]])
            except Exception as e:  # one odd output must never cost the whole run
                print(f"[main] no vote for {r['id']}: {e!r}", flush=True)
                answer = ""
            w.writerow([r["id"], answer])
    with open(os.path.join(a.output_dir, "generations.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            for g in sorted(by_id[r["id"]], key=lambda g: g["sample"]):
                f.write(json.dumps(g, ensure_ascii=False) + "\n")
    info = {"n_params": count_params(a.weights_dir), "weight_sha256": weight_hashes(a.weights_dir), "engine": engine,
            "samples_per_puzzle": len({g["sample"] for g in gens}), "n_puzzles": len(rows), "n_answered": len(by_id),
            "mean_generated_tokens": sum(g["n_tokens"] for g in gens) / max(1, len(rows)),
            "python": platform.python_version(), "wall_seconds": round(time.time() - a.t0, 1)}
    with open(os.path.join(a.output_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--samples", type=int, default=SAMPLES)
    ap.add_argument("--max-seqs", type=int, default=256)
    ap.add_argument("--engine", choices=["auto", "hf"], default="auto")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--t0", type=float, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.t0 = a.t0 or time.time()
    os.environ.update(HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1")   # no network use
    if a.worker:
        return vllm_worker(a)
    os.makedirs(a.output_dir, exist_ok=True)
    for old in glob.glob(os.path.join(a.output_dir, "round_*.jsonl*")):
        os.remove(old)
    rows = read_rows(a.input)
    gens, engine = [], "vllm"
    if a.engine == "auto":
        try:
            gens = run_vllm(a)
        except Exception as e:
            print(f"[main] vLLM failed: {e!r}", flush=True)
    if not gens:
        engine = "transformers"
        print("[main] using transformers", flush=True)
        gens = run_hf(a)
    write_outputs(a, rows, gens, engine)


if __name__ == "__main__":
    main()
