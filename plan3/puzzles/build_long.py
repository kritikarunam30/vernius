"""Builds data/long_pick.jsonl: 450 longer puzzles each of direction, blood relations, coding and calendar, with worked solutions (27 Dec).

    python puzzles/build_long.py

No puzzle is in any test set, in the starter kit or in earlier training data. The coding words are not those of our tests."""
import json
import os
import random
import re
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("KIT", os.path.join(HERE, "..", "..", "starter_kit"))
from build_sets import EVAL, KIT, TRAIN, dump, load
from long_types import LONG_TYPES
from test_types import make

PLAN1 = os.path.join(HERE, "..", "..", "plan1")
norm = lambda q: re.sub(r"\W+", " ", q.lower()).strip()

if __name__ == "__main__":
    files = [f"{EVAL}/{f}.jsonl" for f in ("tune", "lockbox", "rehearsal_2000")] + [f"{PLAN1}/eval/{f}.jsonl" for f in ("proxy", "lockbox")] + [f"{KIT}/{f}.jsonl" for f in ("train", "dev", "dev_unlabeled")]
    taken = {norm(r["question"]) for p in files + [f"{TRAIN}/{f}.jsonl" for f in ("pool", "kit_pick", "new_pool")] for r in load(p)}
    rows = []
    for name, (gen, check) in LONG_TYPES.items():
        rng, n = random.Random(f"long-{name}"), 0
        while n < 450:
            r = make(gen, rng, 4)
            if norm(r["question"]) in taken:
                continue
            assert check(r["question"]) == {r["answer"]}, r
            taken.add(norm(r["question"]))
            rows.append({**r, "source": "long"})
            n += 1
    random.Random(0).shuffle(rows)
    assert len({r["id"] for r in rows}) == len(rows) == 1800
    info = {"long_pick": {"rows": len(rows), "sha256": dump(f"{TRAIN}/long_pick.jsonl", rows), "by_type": dict(sorted(Counter(r["family"] for r in rows).items()))}}
    json.dump(info, open(f"{TRAIN}/LONG_INFO.json", "w"), indent=1)
    print(json.dumps(info, indent=1))
