"""a1.jsonl: verified model-written solutions only. m1.jsonl: the same, with each family topped up to its quota by code-written solutions.
python tools/build_a1.py --pool pool_r1.jsonl --kept a.jsonl b.jsonl ... --out-dir data/"""
import argparse, json, os, random, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gen_traces import QUOTA, read_rows
ap = argparse.ArgumentParser()
ap.add_argument("--pool", required=True); ap.add_argument("--kept", nargs="+", required=True); ap.add_argument("--out-dir", required=True)
a = ap.parse_args()
kept, seen = defaultdict(list), set()
for p in a.kept:
    for r in (read_rows(p) if os.path.exists(p) else []):
        if r["id"] not in seen: seen.add(r["id"]); kept[r["family"]].append(r)
pool = defaultdict(list)
for r in read_rows(a.pool): pool[r["family"]].append(r)
a1, m1 = [], []
for fam, rows in sorted(pool.items()):
    q = QUOTA[rows[0]["source"]]; got = kept[fam][:q]
    a1 += got
    m1 += got + [dict(r, trace="code") for r in rows if r["id"] not in seen][:q - len(got)]
    c = Counter(r["trace"] for r in got)
    print(f"DATA {fam:11s} self {c['self']:4d}  teacher {c['teacher']:4d}  code top-up {q - len(got):4d}")
for name, rows in (("a1", a1), ("m1", m1)):
    random.Random(0).shuffle(rows)
    with open(os.path.join(a.out_dir, name + ".jsonl"), "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("DATA", name, len(rows), dict(Counter(r["trace"] for r in rows)))
