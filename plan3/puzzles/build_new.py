"""Builds the puzzles for experiments A and B (27 Dec). Run once; the results are in ../data.

    python puzzles/build_new.py

data/kit_pick.jsonl   A: 600 starter-kit puzzles each of blood relations, coding, direction and series, with the kit's solutions
data/new_pool.jsonl   B: 350 puzzles of each of 12 new types (10 from new_types.py, `mixture` and `letters` from Plan 1), and 450 each of
                      seating, scheduling, calendar and arithmetic from the kit

No puzzle is in the first training pool or in any test set, also not in Plan 1's. Plan 1's types `symbols` and `counting` are left
out on purpose: they are close to `sign_swap` and `match_count` in the lockbox."""
import json
import os
import random
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("KIT", os.path.join(HERE, "..", "..", "starter_kit"))
from build_sets import EVAL, KIT, TRAIN, dump, generate, load
from heldout_types import LOCKBOX_TYPES, UNSEEN_TYPES
from new_types import NEW_TYPES

PLAN1 = os.path.join(HERE, "..", "..", "plan1")
norm = lambda q: re.sub(r"\W+", " ", q.lower()).strip()

if __name__ == "__main__":
    tests = [f"{EVAL}/{f}.jsonl" for f in ("tune", "lockbox", "rehearsal_2000")] + [f"{PLAN1}/eval/{f}.jsonl" for f in ("proxy", "lockbox")] + [f"{KIT}/{f}.jsonl" for f in ("dev", "dev_unlabeled")]
    raw = {r["question"] for p in tests + [f"{TRAIN}/pool.jsonl"] for r in load(p)}
    taken, rng = {norm(q) for q in raw}, random.Random(27)
    kit = {}
    for r in load(f"{KIT}/train.jsonl"):
        if norm(r["question"]) not in taken:
            kit.setdefault((r["family"], r["difficulty"]), []).append(r)

    def pick(families, share):
        return [{**r, "source": "kit"} for f in families for d, k in share.items() for r in rng.sample(kit[f, d], k)]

    a = pick(("blood", "coding", "direction", "series"), {1: 150, 2: 225, 3: 225})
    b = [{**r, "source": "new"} for r in generate(NEW_TYPES, 350, [1, 2, 2, 3, 3], "new-types", set(raw))]
    old = load(f"{PLAN1}/data/own_train.jsonl")
    for f in ("mixture", "letters"):
        rows = [r for r in old if r["family"] == f and norm(r["question"]) not in taken]
        b += [{**{k: r[k] for k in ("id", "family", "difficulty", "answer_type", "question", "answer", "solution")}, "source": "new"} for r in rng.sample(rows, 350)]
    b += pick(("seating", "scheduling", "calendar", "arith"), {1: 100, 2: 175, 3: 175})
    rng.shuffle(a), rng.shuffle(b)
    for rows in (a, b):
        qs = {norm(r["question"]) for r in rows}
        assert len(qs) == len(rows) == len({r["id"] for r in rows}), "a puzzle is in the data twice"
        assert not qs & taken, "a puzzle is in a test set or in the first training pool"
    assert not {r["family"] for r in b} & (set(UNSEEN_TYPES) | set(LOCKBOX_TYPES) | {"symbols", "counting", "gridpaths", "paintedcube", "dice", "balance", "jugs", "alibi"})
    info = {n: {"rows": len(r), "sha256": dump(f"{TRAIN}/{n}.jsonl", r), "by_type": dict(sorted(Counter(x["family"] for x in r).items()))} for n, r in (("kit_pick", a), ("new_pool", b))}
    json.dump(info, open(f"{TRAIN}/NEW_INFO.json", "w"), indent=1)
    print(json.dumps(info, indent=1))
