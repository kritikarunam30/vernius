"""Plan 2 training data: the model's own correct solutions.

    python gen_traces.py generate --weights-dir weights/ --out traces/ --shard 0/2 --minutes 85
    python gen_traces.py filter   --traces traces/ --out own.jsonl --n 4000

generate  tries every puzzle once, then tries again only the puzzles it has not solved yet, until the time is up.
          It can be interrupted at any time and continues where it stopped.
filter    keeps one solution per puzzle: correct, finished within the token limit, no loops, nothing after the answer.
The exact tokens the model wrote are stored, so training sees precisely the model's own words."""
import argparse
import glob
import hashlib
import json
import os
import random
import re
import statistics
import sys
import time
from collections import Counter
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "kit")]
from evaluate import normalize_answer
import solve
from solve import HFEngine, VLLMEngine, extract_answer      # the kit's own extract_answer crashes on "ANSWER:" followed only by spaces

SHARE = {"kit": 0.45, "own": 0.45, "gsm8k": 0.10}     # target mix of puzzle sources
SECOND_GUESS = re.compile(r"\b(wait|hold on|let me re|let's re-?(check|think|consider|evaluate)|hmm|i made a mistake|that's not right|try again|contradicts? (this|our))", re.I)
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def reject(g, r, thinking, max_tokens):
    """Why a solution is not used, or None."""
    text = g["text"].strip()
    if g["n_tokens"] >= 1024 or "ANSWER:" not in text:
        return "not finished"
    if normalize_answer(extract_answer(text), r["answer_type"]) != normalize_answer(r["answer"], r["answer_type"]):
        return "wrong answer"
    if not re.match(r"[*_`#\s]*(final\s+)?answer", text.splitlines()[-1].strip(), re.I):
        return "text after the answer"
    if g["n_tokens"] > max_tokens:
        return "too long"
    lines = [l.strip() for l in text.splitlines() if len(l.strip()) >= 20]
    if lines and max(Counter(lines).values()) >= 3:
        return "loop"
    if g["n_tokens"] < 25:
        return "no steps shown"
    if not thinking and SECOND_GUESS.search(text):
        return "second-guessing"
    return None


def generate(a):
    t0 = time.time()
    k, n = map(int, a.shard.split("/"))
    rows = load(a.pool)[k::n][:a.limit or None]
    solve.MAX_NEW_TOKENS = min(1024, a.max_new_tokens)
    os.makedirs(a.out, exist_ok=True)
    path = f"{a.out}/traces_{k}of{n}.jsonl"
    tries, solved, pool = Counter(), set(), {r["id"]: r for r in rows}
    if os.path.exists(path):
        for g in load(path):
            tries[g["id"]] += 1
            if reject(g, pool[g["id"]], a.thinking, a.max_tokens) is None:
                solved.add(g["id"])
    args = SimpleNamespace(seed=1000 + k, gpu_mem=0.88, temperature=0.7, top_p=0.8, top_k=20, thinking=a.thinking)
    try:
        eng = VLLMEngine(a.weights_dir, args)
    except Exception as e:
        print("vLLM failed, using transformers (much slower):", repr(e)[:300], flush=True)
        eng = HFEngine(a.weights_dir, args)
    print(f"loaded after {time.time() - t0:.0f}s; {len(rows)} puzzles in shard {a.shard}", flush=True)
    tok, tg = 0, time.time()
    with open(path, "a", encoding="utf-8") as f:
        for s in range(a.passes):
            todo = [r for r in rows if tries[r["id"]] <= s and r["id"] not in solved]
            for b in range(0, len(todo), eng.chunk):
                if time.time() - t0 > a.minutes * 60:
                    print("time limit reached; everything so far is saved", flush=True)
                    return
                part = todo[b:b + eng.chunk]
                for r, (text, nt, ids) in zip(part, eng.generate([r["question"] for r in part], s + 1)):    # s + 1: always sampled, never greedy
                    g = {"id": r["id"], "sample": s, "n_tokens": nt, "text": text, "ids": ids}
                    f.write(json.dumps(g, ensure_ascii=False) + "\n")
                    tok += nt
                    tries[r["id"]] += 1
                    if reject(g, r, a.thinking, a.max_tokens) is None:
                        solved.add(r["id"])
                f.flush()
                print(f"pass {s + 1}: {b + len(part)}/{len(todo)}, {len(solved)} usable solutions, {tok / (time.time() - tg):.0f} tokens/s, {(time.time() - t0) / 60:.0f} min", flush=True)


def filt(a):
    pool, paths = {r["id"]: r for r in load(a.pool)}, sorted(glob.glob(f"{a.traces}/**/traces_*.jsonl", recursive=True))
    assert paths, f"no traces_*.jsonl under {a.traces}"
    why, best, tried = Counter(), {}, set()
    for p in paths:
        for g in load(p):
            tried.add(g["id"])
            w = reject(g, pool[g["id"]], a.thinking, a.max_tokens)
            why[w or "usable"] += 1
            if w is None and (g["id"] not in best or g["n_tokens"] < best[g["id"]]["n_tokens"]):
                best[g["id"]] = g
    fam = {}
    for i in sorted(best):
        fam.setdefault((pool[i]["source"], pool[i]["family"]), []).append(i)
    nf, rng, chosen, spare = Counter(s for s, _ in fam), random.Random(0), [], []
    for (src, _), ids in sorted(fam.items()):
        q = round(SHARE[src] * a.n / nf[src])
        rng.shuffle(ids)
        chosen += ids[:q]
        spare += ids[q:q + q // 2] if src != "gsm8k" else []       # hard families yield fewer solutions; others may fill up to 1.5x their share
    rng.shuffle(spare)
    chosen += spare[:max(0, a.n - len(chosen))]
    out = []
    for i in chosen:
        r, ids = pool[i], list(best[i]["ids"])
        while ids and ids[-1] in a.eos:
            ids.pop()
        out.append({**{k: r[k] for k in ("id", "family", "difficulty", "answer_type", "question", "answer", "source")}, "solution": best[i]["text"], "ids": ids + [a.eos[0]]})
    rng.shuffle(out)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    tr = Counter(pool[i]["family"] for i in tried)
    rep = {"rows": len(out), "sha256": hashlib.sha256(open(a.out, "rb").read()).hexdigest(), "attempts": dict(why), "puzzles_tried": len(tried), "puzzles_solved": len(best),
           "solved_share_by_family": {f: round(len(ids) / tr[f], 2) for (_, f), ids in sorted(fam.items())}, "used_by_family": dict(sorted(Counter(r["family"] for r in out).items())),
           "median_tokens": statistics.median(len(r["ids"]) for r in out)}
    json.dump(rep, open(os.path.splitext(a.out)[0] + "_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))
    if len(best) < 0.3 * len(tried):
        print("WARNING: under 30% of the puzzles were solved. This is the early warning sign for Plan 2.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["generate", "filter"])
    ap.add_argument("--pool", default=f"{HERE}/data/pool.jsonl")
    ap.add_argument("--thinking", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=800, help="longer solutions are not used")
    ap.add_argument("--max-new-tokens", type=int, default=1024, help="writing stops here; slightly above --max-tokens saves time")
    ap.add_argument("--limit", type=int, default=0, help="only this many puzzles per shard, for a quick check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights-dir"), ap.add_argument("--shard", default="0/1"), ap.add_argument("--passes", type=int, default=6), ap.add_argument("--minutes", type=float, default=85)
    ap.add_argument("--traces"), ap.add_argument("--n", type=int, default=4000)
    a = ap.parse_args()
    if a.cmd == "generate":
        generate(a)
    else:
        from transformers import AutoTokenizer
        assert a.weights_dir, "filter needs --weights-dir for the end-of-answer token"
        t = AutoTokenizer.from_pretrained(f"{a.weights_dir}/base", trust_remote_code=True)
        a.eos = [t.eos_token_id] + [i for i in (t.pad_token_id,) if i is not None]
        filt(a)
