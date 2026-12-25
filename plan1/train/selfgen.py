"""Collects verified model-written solutions: sample, check against the known answer, keep only clean short ones.
Used first with the untrained Qwen3-1.7B, then with a larger teacher on puzzles the small model never solved.

python selfgen.py --model <dir> --pool pool_r1.jsonl --kit <kit> --out kept.jsonl --shard 0/2 --minutes 100 [--prior kept_a.jsonl ...]
"""
import argparse, json, os, random, re, sys, time
from collections import Counter, defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from solve import build_prompt, extract_answer, read_rows

QUOTA = {"kit": 300, "own": 250, "gsm8k": 600}           # per family, both shards together: 6,000 in total
BACKTRACK = re.compile(r"\b(wait|hmm|let me (re|try|check|double)|let's re|mistake|contradict\w* the (clue|given)|recheck|try again)\b", re.I)


def clean(text, n_tokens, r, kit, max_tokens=600):
    """Returns the trace to train on, or None. The answer must be right and the text finished, short and direct."""
    if n_tokens > max_tokens or text.upper().count("ANSWER:") != 1:
        return None
    gold = kit.normalize_answer(r["answer"], r["answer_type"])
    if not gold or kit.normalize_answer(extract_answer(text), r["answer_type"]) != gold:
        return None
    body = text[:text.upper().rindex("ANSWER:")].rstrip(" *_#\n")
    lines = [l.strip() for l in body.splitlines() if len(l.strip()) >= 20]
    if len(body) < 40 or BACKTRACK.search(body) or (lines and max(Counter(lines).values()) >= 3):
        return None
    return f"{body}\nANSWER: {r['answer']}"


def main():
    ap = argparse.ArgumentParser()
    for k in ("--model", "--pool", "--kit", "--out"): ap.add_argument(k, required=True)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--minutes", type=float, default=100)
    ap.add_argument("--passes", type=int, default=4); ap.add_argument("--prior", nargs="*", default=[])
    ap.add_argument("--chunk", type=int, default=1000); ap.add_argument("--max-seqs", type=int, default=128)
    ap.add_argument("--tag", default="self"); ap.add_argument("--max-tokens", type=int, default=600, help="longest solution kept")
    ap.add_argument("--quota", default="", help="for example kit=400,own=250,gsm8k=300; per family, all shards together")
    a = ap.parse_args()
    if a.quota: QUOTA.update((k, int(v)) for k, v in (x.split("=") for x in a.quota.split(",")))
    sys.path.insert(0, a.kit)
    import evaluate as kit
    from vllm import LLM, SamplingParams
    t0, (i, n) = time.time(), map(int, a.shard.split("/"))
    done, kept = set(), Counter()
    for p in a.prior:                                     # every shard's earlier results count towards the quota
        for r in read_rows(p): done.add(r["id"]); kept[r["family"]] += 1
    need = lambda r: QUOTA[r["source"]] / n - kept[r["family"]] / (n if a.prior else 1) - new[r["family"]]
    new = Counter()
    rows = [r for r in read_rows(a.pool)[i::n] if r["id"] not in done]
    llm = LLM(model=a.model, dtype="float16", max_model_len=4096, gpu_memory_utilization=0.90, max_num_seqs=a.max_seqs, seed=i)
    tok = llm.get_tokenizer()
    tried, toks, solved, speed = Counter(), 0, set(), 0
    t1 = time.time()
    with open(a.out, "w", encoding="utf-8") as f:
        for k in range(a.passes):
            todo = [r for r in rows if r["id"] not in solved]
            while todo and time.time() - t0 < a.minutes * 60:
                todo = [r for r in todo if need(r) > 0]    # stop spending time on families that are full
                part, todo = todo[:a.chunk], todo[a.chunk:]
                if not part: break
                sp = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, max_tokens=a.max_tokens + 100, seed=1000 * k + len(todo))
                for r, o in zip(part, llm.generate([build_prompt(tok, r["question"]) for r in part], sp, use_tqdm=False)):
                    c = o.outputs[0]; toks += len(c.token_ids); tried[r["family"]] += 1
                    s = clean(c.text, len(c.token_ids), r, kit, a.max_tokens)
                    if s and need(r) > 0:
                        solved.add(r["id"]); new[r["family"]] += 1
                        f.write(json.dumps(dict(r, solution=s, trace=a.tag, n_tokens=len(c.token_ids)), ensure_ascii=False) + "\n")
                f.flush(); speed = toks / (time.time() - t1)
                print(f"[{a.tag} {a.shard}] pass {k}, {(time.time()-t0)/60:.0f} min, kept {len(solved)}, {speed:.0f} tok/s", flush=True)
    print(f"[{a.tag} {a.shard}] DONE kept/tried " + json.dumps({x: f"{new[x]}/{tried[x]}" for x in sorted(tried)}), flush=True)


if __name__ == "__main__":
    main()
