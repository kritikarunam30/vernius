"""Plan 3, second step: training data that teaches the coached model to finish its answers.

    python shorten.py --traces traces/ --own own.jsonl --model MODEL --out data/

The coached model copied its tutor's long, self-checking style, and many answers reach the token limit without a result.
Two data sets are made from the answers it wrote for the training puzzles (gen_traces.py):

mix.jsonl    one short, correct solution per puzzle, for normal fine-tuning. Where the coached model has too few for a
             puzzle type, the short solutions of the untrained model (own.jsonl from Plan 2) fill the gap.
pairs.jsonl  for puzzles it did not finish: a short, correct solution next to its own unfinished answer, for preference
             training (PairTrainer in train.py)."""
import argparse
import glob
import hashlib
import json
import os
import random
import statistics
from collections import Counter, defaultdict

from gen_traces import SHARE, load, reject

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("id", "family", "difficulty", "answer_type", "question", "answer", "source")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", nargs="+", required=True, help="folders with traces_*.jsonl, or files")
    ap.add_argument("--own", required=True, help="own.jsonl from Plan 2")
    ap.add_argument("--model", required=True, help="for the end-of-answer token")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", default=f"{HERE}/data/pool.jsonl")
    ap.add_argument("--n", type=int, default=4000, help="size of mix.jsonl")
    ap.add_argument("--max-tokens", type=int, default=600, help="longer solutions of the coached model are not used")
    ap.add_argument("--per-family", type=int, default=250, help="at most this many pairs per puzzle type")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    pool, own = {r["id"]: r for r in load(a.pool)}, {r["id"]: r for r in load(a.own)}
    files = [f for t in a.traces for f in (sorted(glob.glob(f"{t}/traces_*.jsonl")) if os.path.isdir(t) else [t])]
    assert files, "no answers found"
    why, short, unfinished, tried = Counter(), {}, {}, set()
    for f in files:
        for g in load(f):
            i, w = g["id"], reject(g, pool[g["id"]], 0, a.max_tokens)
            tried.add(i)
            why[w or "usable"] += 1
            if w is None and (i not in short or g["n_tokens"] < short[i]["n_tokens"]):
                short[i] = g
            if g["n_tokens"] > a.max_tokens and "ANSWER:" not in g["text"] and i not in unfinished:
                unfinished[i] = g

    def row(i, coached):
        ids = list(short[i]["ids"] if coached else own[i]["ids"])
        while ids and ids[-1] in (tok.eos_token_id, tok.pad_token_id):
            ids.pop()
        return {**{k: pool[i][k] for k in KEYS}, "writer": "coached" if coached else "untrained", "solution": short[i]["text"] if coached else own[i]["solution"], "ids": ids + [tok.eos_token_id]}

    rng, fam, by_own = random.Random(0), defaultdict(list), defaultdict(list)
    families = sorted({(r["source"], r["family"]) for r in pool.values()})
    for i in sorted(short):
        fam[pool[i]["source"], pool[i]["family"]].append(i)
    for i in sorted(own):
        by_own[pool[i]["source"], pool[i]["family"]].append(i)
    mix, spare = [], []
    for key in families:
        q = round(SHARE[key[0]] * a.n / sum(s == key[0] for s, _ in families))
        rng.shuffle(fam[key]), rng.shuffle(by_own[key])
        mix += [row(i, True) for i in fam[key][:q]]
        mix += [row(i, False) for i in [i for i in by_own[key] if i not in short][:max(0, q - len(fam[key]))]]
        spare += [row(i, True) for i in fam[key][q:q + q // 2]]
    rng.shuffle(spare)
    mix += spare[:max(0, a.n - len(mix))]
    pairs, count = [], Counter()
    for i in rng.sample(sorted(unfinished), len(unfinished)):
        if (i in short or i in own) and count[pool[i]["family"]] < a.per_family:
            count[pool[i]["family"]] += 1
            pairs.append({**row(i, i in short), "bad": unfinished[i]["text"], "bad_ids": list(unfinished[i]["ids"])})
    os.makedirs(a.out, exist_ok=True)
    rep = {"answers": dict(why), "puzzles_tried": len(tried), "finished_short_and_correct": len(short), "unfinished": len(unfinished)}
    for name, rows in (("mix", mix), ("pairs", pairs)):
        rng.shuffle(rows)
        p = f"{a.out}/{name}.jsonl"
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        rep[name] = {"rows": len(rows), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(), "median_tokens": statistics.median(len(r["ids"]) for r in rows) if rows else 0,
                     "by_family": {f: dict(Counter(r["writer"] for r in rows if r["family"] == f)) for f in sorted({r["family"] for r in rows})}}
    json.dump(rep, open(f"{a.out}/shorten_report.json", "w"), indent=1)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
