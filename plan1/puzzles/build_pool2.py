"""data/pool_r2.jsonl: round 2 puzzles, about 70% difficulty 3 and 30% difficulty 2, none of them in round 1 or in any test file.
Balanced blocks, so any prefix keeps the mix. Level 4 and the six held-out types are never included."""
import json, os, random, re
from collections import Counter, defaultdict
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
KIT = os.path.join(os.environ.get("KIT", os.path.join(ROOT, "..", "starter_kit")), "data")      # the organisers' starter kit
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
BLOCKS, PER = 150, {"kit": 8, "own": 4}
rng = random.Random(2028)
used = {r["question"] for p in (KIT + "/dev.jsonl", KIT + "/dev_unlabeled.jsonl", ROOT + "/eval/proxy.jsonl", ROOT + "/data/pool_r1.jsonl") for r in load(p)}
by = defaultdict(lambda: defaultdict(list))
for src, path in (("kit", KIT + "/train.jsonl"), ("own", ROOT + "/data/own_train.jsonl")):
    for r in load(path):
        if r["difficulty"] in (2, 3) and r["question"] not in used:
            used.add(r["question"]); by[(src, r["family"])][r["difficulty"]].append(dict(r, source=src))
stream = {}
for (src, fam), lv in sorted(by.items()):
    n = BLOCKS * PER[src]
    for g in lv.values(): rng.shuffle(g)
    hard = lv[3][:round(0.7 * n)]
    rows = hard + lv[2][:n - len(hard)]
    if len(rows) < n: print("note:", fam, "has only", len(rows))
    rng.shuffle(rows); stream[(src, fam)] = rows
gsm = []
for i, r in enumerate(load(ROOT + "/data/gsm8k_train_raw.jsonl")):
    body, ans = r["answer"].split("####"); ans = ans.strip().replace(",", ""); q = r["question"].strip() + " Answer with just the integer."
    if re.fullmatch(r"-?\d+", ans) and q not in used:
        gsm.append({"id": f"gsm8k-{i}", "family": "gsm8k", "difficulty": 0, "answer_type": "integer", "question": q, "answer": ans,
                    "solution": re.sub(r"<<.*?>>", "", body).strip() + f"\nANSWER: {ans}", "source": "gsm8k"})
rng.shuffle(gsm)
pool = []
for b in range(BLOCKS):
    block = [r for (src, _), rows in stream.items() for r in rows[b * PER[src]:(b + 1) * PER[src]]] + gsm[b * 3:b * 3 + 3]
    rng.shuffle(block); pool += block
assert len({r["id"] for r in pool}) == len(pool) == len({r["question"] for r in pool})
with open(ROOT + "/data/pool_r2.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for r in pool: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(pool), Counter(r["source"] for r in pool), Counter(r["difficulty"] for r in pool))
