"""Writes data/own_train.jsonl (levels 1-3) and eval/own_harder.jsonl (level 4, never trained on)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from puzzles import TYPES, make
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PER = {1: 700, 2: 700, 3: 700}


def build(levels, start=0):
    rows, seen = [], set()
    for fam in TYPES:
        for lv, n in levels.items():
            got, seed = 0, start
            while got < n and seed < start + 20 * n:
                x = make(fam, lv, seed); seed += 1
                if x["question"] not in seen:
                    seen.add(x["question"]); rows.append(x); got += 1
            if got < n: print(f"note: {fam} level {lv} has only {got} distinct puzzles")
    return rows


def write(path, rows):
    with open(os.path.join(ROOT, path), "w", encoding="utf-8", newline="\n") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(path, len(rows))


if __name__ == "__main__":
    write("data/own_train.jsonl", build(PER))
    write("eval/own_harder.jsonl", [dict(x, split="harder") for x in build({4: 25}, start=10 ** 6)])
