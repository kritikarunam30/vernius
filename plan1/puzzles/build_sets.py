"""data/pool_r1.jsonl: 12,000 puzzles (40% kit, 50% own, 10% GSM8K; difficulty 1-2 only) in balanced order, so any prefix
keeps the mix. data/kit_only_r1.jsonl: 6,000 kit puzzles. eval/proxy.jsonl: local copy of the competition score."""
import json, os, random, re, sys
from collections import Counter, defaultdict
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
KIT = os.path.join(os.environ.get("KIT", os.path.join(ROOT, "..", "starter_kit")), "data")      # the organisers' starter kit
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]


def write(path, rows):
    with open(os.path.join(ROOT, path), "w", encoding="utf-8", newline="\n") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(path, len(rows), dict(Counter(r.get("split", r.get("source")) for r in rows)))


def main():
    rng = random.Random(2027)
    dev = load(KIT + "/dev.jsonl"); held = {r["question"] for r in dev} | {r["question"] for r in load(KIT + "/dev_unlabeled.jsonl")}
    train = load(KIT + "/train.jsonl")
    print("kit train rows also in dev files:", sum(r["question"] in held for r in train))
    kit, own = defaultdict(list), defaultdict(list)
    for r in train:
        if r["difficulty"] <= 2 and r["question"] not in held: kit[r["family"]].append(dict(r, source="kit"))
    for r in load(ROOT + "/data/own_train.jsonl"):
        if r["difficulty"] <= 2: own[r["family"]].append(dict(r, source="own"))
    gsm = []
    for i, r in enumerate(load(ROOT + "/data/gsm8k_train_raw.jsonl")):
        body, ans = r["answer"].split("####"); ans = ans.strip().replace(",", "")
        if re.fullmatch(r"-?\d+", ans):
            gsm.append({"id": f"gsm8k-{i}", "family": "gsm8k", "difficulty": 0, "answer_type": "integer", "question": r["question"].strip() + " Answer with just the integer.",
                        "answer": ans, "solution": re.sub(r"<<.*?>>", "", body).strip() + f"\nANSWER: {ans}", "source": "gsm8k"})
    for g in (*kit.values(), *own.values(), gsm): rng.shuffle(g)
    kf, of = sorted(kit), sorted(own)
    pool = []
    for b in range(100):                                   # blocks of 120: 48 kit (6 x 8), 60 own (5 x 12), 12 GSM8K
        block = [kit[f][b * 6 + i] for f in kf for i in range(6)] + [own[f][b * 5 + i] for f in of for i in range(5)] + gsm[b * 12:b * 12 + 12]
        rng.shuffle(block); pool += block
    write("data/pool_r1.jsonl", pool)
    kit_only = [kit[f][i] for i in range(750) for f in kf]
    write("data/kit_only_r1.jsonl", kit_only)
    by = defaultdict(list)
    for r in dev: by[(r["family"], r["difficulty"] == 3)].append(r)
    keep = ("id", "family", "answer_type", "question", "answer", "split")
    ev = [dict(r, split="seen") for f in kf for r in by[(f, False)][:50]] + [dict(r, split="harder") for f in kf for r in by[(f, True)][:25]]
    ev += load(ROOT + "/eval/own_harder.jsonl") + load(ROOT + "/eval/unseen_tune.jsonl")
    ev = [{k: r[k] for k in keep} for r in ev]
    assert not {r["question"] for r in ev} & {r["question"] for r in pool + kit_only}, "test puzzle inside training data"
    assert len({r["id"] for r in ev}) == len(ev)
    write("eval/proxy.jsonl", ev)


main()
