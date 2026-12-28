"""Plan 3, third step (27 Dec): training data for two experiments that build on "mix" (4,000 short, correct solutions).

Experiment A: the starter kit's step-by-step procedures for blood relations, direction, coding and series.
    python extend.py rewrite --weights-dir WRITER --shard 0/2 --out rewrites/     a language model writes the kit's solutions in its own words
    python extend.py data-a  --traces rewrites/ --mix mix.jsonl --model MODEL --out data/
  kit_words.jsonl   mix, but its solutions for the four types are replaced by the kit's solutions
  own_words.jsonl   the same with the rewritten solutions. Same puzzles in both files, so only the wording differs

Experiment B: more puzzle types.
    python gen_traces.py generate --pool data/new_pool.jsonl ...                  the current best model solves the new puzzles
    python extend.py data-b  --traces traces/ --mix mix.jsonl --model MODEL --out data/
  new_types.jsonl       mix plus correct solutions for 12 new puzzle types
  new_types_more.jsonl  the same plus more solutions for seating, scheduling, calendar and arithmetic

Next round (27 Dec, evening), built on the winner of the two experiments, own_words.jsonl:
    python extend.py rewrite --pool data/long_pick.jsonl --max-tokens 650 ...     rewrites the worked solutions of longer puzzles
    python extend.py data-c  --traces rewrites/ --own own_words.jsonl --mix mix.jsonl --model MODEL --out data/
  series_back.jsonl     own_words, but series gets its old solutions from mix back, because the rewritten ones made series worse
  longer.jsonl          the same plus rewritten solutions for longer direction, blood relation, coding and calendar puzzles

Third round (28 Dec), built on the winner of the second one, longer.jsonl:
    python extend.py rewrite --pool data/rest_pick.jsonl --max-tokens 750 ...     rewrites the kit's scheduling, seating and calendar solutions and more longer puzzles
    python extend.py data-d  --traces rewrites/ --own data/longer.jsonl --model MODEL --out data/
  rest.jsonl            longer, plus rewritten scheduling, seating and calendar solutions from the kit
  rest_more.jsonl       the same plus more of the longer blood relation and calendar puzzles

The solution is shown to the writer only here, to make training data. It plays no part in the final program."""
import argparse
import glob
import hashlib
import json
import os
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from types import SimpleNamespace

from gen_traces import load, reject

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("id", "family", "difficulty", "answer_type", "question", "answer", "source")
FOUR = ("blood", "coding", "direction", "series")
PROMPT = """{question}

A checked solution of this puzzle:
{solution}

Write your own complete solution of the puzzle in your own words. Follow the same steps in the same order and write down every intermediate result. Write it as if you had solved the puzzle yourself: do not mention that a solution was given. Be concise."""
MENTION = re.compile(r"\b(given|provided|checked|above|reference|original|sample|worked)\s+(\w+\s+)?(solution|steps?|explanation|reasoning)\b|\bsolution (was|is) (given|provided)|\bin my own words\b|\bas (shown|stated) in the solution", re.I)


def usable(g, r, max_tokens):
    """Why a rewritten solution is not used, or None."""
    return reject(g, r, 0, max_tokens) or ("mentions the given solution" if MENTION.search(g["text"]) else None)


def rewrite(a):
    import solve
    from solve import VLLMEngine
    t0, (k, n) = time.time(), map(int, a.shard.split("/"))
    rows = load(a.pool)[k::n][:a.limit or None]
    solve.MAX_NEW_TOKENS = min(1024, a.max_tokens + 8)
    os.makedirs(a.out, exist_ok=True)
    path, done, tries = f"{a.out}/traces_{k}of{n}.jsonl", set(), Counter()
    pool = {r["id"]: r for r in rows}
    if os.path.exists(path):
        for g in load(path):
            tries[g["id"]] += 1
            if usable(g, pool[g["id"]], a.max_tokens) is None:
                done.add(g["id"])
    eng = VLLMEngine(a.weights_dir, SimpleNamespace(seed=2000 + k, gpu_mem=0.88, temperature=0.7, top_p=0.8, top_k=20, thinking=0))
    print(f"loaded after {time.time() - t0:.0f}s; {len(rows)} puzzles in shard {a.shard}", flush=True)
    with open(path, "a", encoding="utf-8") as f:
        for s in range(a.passes):
            todo = [r for r in rows if tries[r["id"]] <= s and r["id"] not in done]
            for b in range(0, len(todo), 300):
                if time.time() - t0 > a.minutes * 60:
                    print("time limit reached; everything so far is saved", flush=True)
                    return
                part = todo[b:b + 300]
                for r, (text, nt, ids) in zip(part, eng.generate([PROMPT.format(**r) for r in part], s + 1)):
                    g = {"id": r["id"], "sample": s, "n_tokens": nt, "text": text, "ids": ids}
                    f.write(json.dumps(g, ensure_ascii=False) + "\n")
                    tries[r["id"]] += 1
                    if usable(g, r, a.max_tokens) is None:
                        done.add(r["id"])
                f.flush()
                print(f"pass {s + 1}: {b + len(part)}/{len(todo)}, {len(done)} usable, {(time.time() - t0) / 60:.0f} min", flush=True)


def shortest(a, check):
    """The shortest usable answer for every puzzle, and why the others are not used."""
    pool, files, why, best, tried = {r["id"]: r for r in load(a.pool)}, sorted(glob.glob(f"{a.traces}/traces_*.jsonl")), Counter(), {}, set()
    assert files, f"no answers in {a.traces}"
    for g in (g for f in files for g in load(f)):
        w = check(g, pool[g["id"]], a.max_tokens)
        tried.add(g["id"])
        why[w or "usable"] += 1
        if w is None and (g["id"] not in best or g["n_tokens"] < best[g["id"]]["n_tokens"]):
            best[g["id"]] = g
    fam = defaultdict(list)
    for i in sorted(best):
        fam[pool[i]["family"]].append(i)
    tr = Counter(pool[i]["family"] for i in tried)
    return pool, best, fam, {"answers": dict(why), "puzzles_tried": len(tried), "usable_share_by_type": {f: round(len(fam[f]) / tr[f], 2) for f in sorted(tr)}}


def row(r, g, writer, eos):
    ids = list(g["ids"])
    while ids and ids[-1] in eos:
        ids.pop()
    return {**{k: r[k] for k in KEYS}, "writer": writer, "solution": g["text"], "ids": ids + [eos[0]]}


def save(a, sets, rep):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    os.makedirs(a.out, exist_ok=True)
    for name, rows in sets.items():
        random.Random(0).shuffle(rows)
        assert len({r["id"] for r in rows}) == len(rows), f"{name}: a puzzle is in the data twice"
        p = f"{a.out}/{name}.jsonl"
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        size = {id(r): len(r["ids"]) if "ids" in r else len(tok(r["solution"], add_special_tokens=False)["input_ids"]) + 1 for r in rows}
        added = [r for r in rows if r["writer"] not in ("coached", "untrained")]
        rep[name] = {"rows": len(rows), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(), "median_tokens": statistics.median(size.values()),
                     "added_rows": len(added), "added_share_of_tokens": round(sum(size[id(r)] for r in added) / sum(size.values()), 3), "added_by_type": dict(sorted(Counter(r["family"] for r in added).items()))}
    json.dump(rep, open(f"{a.out}/{a.cmd.replace('-', '_')}_report.json", "w"), indent=1)
    print(json.dumps(rep))


def eos_ids(model):
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained(model)
    return [t.eos_token_id] + [i for i in (t.pad_token_id,) if i is not None]


def data_a(a):
    pool, best, fam, rep = shortest(a, usable)
    eos, rng, kit, own = eos_ids(a.model), random.Random(0), [], []
    for f in FOUR:
        rng.shuffle(fam[f])
        for i in fam[f][:a.per_type]:
            kit.append({**{k: pool[i][k] for k in KEYS}, "writer": "starter kit", "solution": pool[i]["solution"]})
            own.append(row(pool[i], best[i], "rewritten", eos))
    keep = [r for r in load(a.mix) if r["family"] not in FOUR]
    save(a, {"kit_words": keep + kit, "own_words": [dict(r) for r in keep] + own}, rep)


def data_b(a):
    pool, best, fam, rep = shortest(a, lambda g, r, m: reject(g, r, 0, m))
    eos, rng, new, more = eos_ids(a.model), random.Random(0), [], []
    for f in sorted(fam):
        rng.shuffle(fam[f])
        fresh = pool[fam[f][0]]["source"] == "new"
        (new if fresh else more).extend(row(pool[i], best[i], "mix", eos) for i in fam[f][:a.per_type if fresh else a.per_kit_type])
    mix = load(a.mix)
    save(a, {"new_types": mix + new, "new_types_more": [dict(r) for r in mix + new] + more}, rep)


def data_c(a):
    pool, best, fam, rep = shortest(a, usable)
    eos, rng, long = eos_ids(a.model), random.Random(0), []
    for f in sorted(fam):
        rng.shuffle(fam[f])
        long += [row(pool[i], best[i], "rewritten, longer", eos) for i in fam[f][:a.per_type]]
    base = [r for r in load(a.own) if r["family"] != "series"] + [r for r in load(a.mix) if r["family"] == "series"]
    save(a, {"series_back": base, "longer": [dict(r) for r in base] + long}, rep)


def data_d(a):
    pool, best, _, rep = shortest(a, usable)
    eos, rng, part = eos_ids(a.model), random.Random(0), defaultdict(list)
    for i in sorted(best):
        part[pool[i]["source"], pool[i]["family"]].append(i)
    rep["usable_by_source"] = {f"{f} ({s})": len(v) for (s, f), v in sorted(part.items())}

    def take(source, most):
        out = []
        for (s, f), ids in sorted(part.items()):
            if s == source:
                rng.shuffle(ids)
                out += [row(pool[i], best[i], "rewritten" if s == "kit" else "rewritten, longer", eos) for i in ids[:most.get(f, 0)]]
        return out
    base = load(a.own) + take("kit", {"scheduling": 400, "seating": 400, "calendar": 200})
    save(a, {"rest": base, "rest_more": [dict(r) for r in base] + take("long2", {"blood": 300, "calendar": 300})}, rep)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rewrite", "data-a", "data-b", "data-c", "data-d"])
    ap.add_argument("--pool", help="default: data/kit_pick.jsonl (rewrite, A), data/new_pool.jsonl (B), data/long_pick.jsonl (C) or data/rest_pick.jsonl (D)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights-dir"), ap.add_argument("--shard", default="0/1"), ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--passes", type=int, default=2), ap.add_argument("--minutes", type=float, default=45)
    ap.add_argument("--max-tokens", type=int, default=0, help="longer solutions are not used (default 450 for A, 600 for B, 650 for C, 750 for D)")
    ap.add_argument("--traces"), ap.add_argument("--own"), ap.add_argument("--mix"), ap.add_argument("--model")
    ap.add_argument("--per-type", type=int, default=0, help="solutions per added type (default 400 for A, 200 for B, 300 for C)")
    ap.add_argument("--per-kit-type", type=int, default=300, help="extra solutions per kit type in new_types_more")
    a = ap.parse_args()
    pool, tokens, per_type = {"data-b": ("new_pool", 600, 200), "data-c": ("long_pick", 650, 300), "data-d": ("rest_pick", 750, 0)}.get(a.cmd, ("kit_pick", 450, 400))
    a.pool, a.max_tokens, a.per_type = a.pool or f"{HERE}/data/{pool}.jsonl", a.max_tokens or tokens, a.per_type or per_type
    {"rewrite": rewrite, "data-a": data_a, "data-b": data_b, "data-c": data_c, "data-d": data_d}[a.cmd](a)
