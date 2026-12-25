"""a2.jsonl: every verified model-written solution, without duplicates, shuffled.
python build_data.py --kept self0.jsonl self1.jsonl teacher0.jsonl ... --out a2.jsonl"""
import argparse, json, os, random
from collections import Counter
ap = argparse.ArgumentParser()
ap.add_argument("--kept", nargs="+", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
rows, seen = [], set()
for p in a.kept:
    for l in (open(p, encoding="utf-8") if os.path.exists(p) else []):
        r = json.loads(l)
        if r["question"] in seen: continue
        seen.add(r["question"]); rows.append(r)
random.Random(0).shuffle(rows)
with open(a.out, "w", encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
for fam in sorted({r["family"] for r in rows}):
    c = Counter(r["trace"] for r in rows if r["family"] == fam); d = Counter(r["difficulty"] for r in rows if r["family"] == fam)
    print(f"DATA {fam:11s} self {c['self']:4d}  teacher {c['teacher']:4d}  difficulty {dict(sorted(d.items()))}")
print("DATA a2", len(rows), dict(Counter(r["trace"] for r in rows)), "difficulty", dict(sorted(Counter(r["difficulty"] for r in rows).items())))
