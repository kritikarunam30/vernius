"""Checks the final training file: every solution ends in the right answer, no test puzzle and no held-out type is inside.
python tools/check_data.py --kit <starter kit>"""
import argparse, json, os, sys
from collections import Counter
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser(); ap.add_argument("--kit", required=True); a = ap.parse_args()
sys.path.insert(0, a.kit)
import evaluate as kit
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
rows = load(ROOT + "/data/a2.jsonl")
test = [r for p in ("/eval/proxy.jsonl", "/eval/lockbox.jsonl") for r in load(ROOT + p)] + load(a.kit + "/data/dev.jsonl") + load(a.kit + "/data/dev_unlabeled.jsonl")
norm = lambda x, r: kit.normalize_answer(x, r["answer_type"])
wrong = [r["id"] for r in rows if not norm(r["answer"], r) or norm(kit.extract_answer(r["solution"]), r) != norm(r["answer"], r)]
squash = lambda q: " ".join(q.split()).lower()
leak = {squash(r["question"]) for r in rows} & {squash(r["question"]) for r in test}
held = {"gridpaths", "paintedcube", "dice", "balance", "jugs", "alibi", "color_cube_rotation", "aiw", "base_conversion", "leg_counting"}
print(len(rows), "rows;", "wrong answers:", len(wrong), "; test puzzles inside:", len(leak), "; held-out types inside:", sorted(held & {r["family"] for r in rows}))
print("sources", dict(Counter(r["source"] for r in rows)), "written by", dict(Counter(r["trace"] for r in rows)), "duplicates", len(rows) - len({squash(r["question"]) for r in rows}))
sys.exit(bool(wrong or leak or held & {r["family"] for r in rows}))
