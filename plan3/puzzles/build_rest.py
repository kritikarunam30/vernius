"""Builds data/rest_pick.jsonl for notebook 9 (28 Dec): the kit types that are still weak, and more of the longer puzzles that helped.

    python puzzles/build_rest.py

source "kit"    700 scheduling, 600 seating and 300 calendar puzzles from the starter kit, with the kit's solutions. For scheduling only
                puzzles with a short solution, because our model often runs out of tokens on this type
source "long2"  350 more longer puzzles each of blood relations and calendar (long_types.py, another seed)

No puzzle is in any test set, in the kit's dev files or in earlier training data."""
import json
import os
import random
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("KIT", os.path.join(HERE, "..", "..", "starter_kit"))
from build_long import PLAN1, norm
from build_sets import EVAL, KIT, TRAIN, dump, load
from long_types import LONG_TYPES
from test_types import make

if __name__ == "__main__":
    files = [f"{EVAL}/{f}.jsonl" for f in ("tune", "lockbox", "rehearsal_2000")] + [f"{PLAN1}/eval/{f}.jsonl" for f in ("proxy", "lockbox")] + [f"{KIT}/{f}.jsonl" for f in ("dev", "dev_unlabeled")]
    taken = {norm(r["question"]) for p in files + [f"{TRAIN}/{f}.jsonl" for f in ("pool", "kit_pick", "new_pool", "long_pick")] for r in load(p)}
    rng, train = random.Random(28), load(f"{KIT}/train.jsonl")
    kit_all, rows = {norm(r["question"]) for r in train}, []
    for f, n in (("scheduling", 700), ("seating", 600), ("calendar", 300)):
        for d, share in ((1, 0.2), (2, 0.4), (3, 0.4)):
            free = [r for r in train if (r["family"], r["difficulty"]) == (f, d) and norm(r["question"]) not in taken and (f != "scheduling" or len(r["solution"]) <= 1200)]
            rows += [{**r, "source": "kit"} for r in rng.sample(free, round(n * share))]
    taken |= kit_all
    for name in ("blood", "calendar"):
        gen, check = LONG_TYPES[name]
        g, n = random.Random(f"long2-{name}"), 0
        while n < 350:
            r = make(gen, g, 4)
            if norm(r["question"]) not in taken:
                assert check(r["question"]) == {r["answer"]}, r
                taken.add(norm(r["question"]))
                rows.append({**r, "source": "long2"})
                n += 1
    rng.shuffle(rows)
    assert len({r["id"] for r in rows}) == len({norm(r["question"]) for r in rows}) == len(rows) == 2300
    info = {"rest_pick": {"rows": len(rows), "sha256": dump(f"{TRAIN}/rest_pick.jsonl", rows), "by_type": {f"{f} ({s})": c for (f, s), c in sorted(Counter((r["family"], r["source"]) for r in rows).items())}}}
    json.dump(info, open(f"{TRAIN}/REST_INFO.json", "w"), indent=1)
    print(json.dumps(info, indent=1))
