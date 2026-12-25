"""Picks 100 wrong final answers for hand labelling (20 seen, 30 harder, 50 unseen).
python errors.py generations.jsonl labels.jsonl --kit <kit> --out errors.csv"""
import argparse, csv, os, random, sys
from collections import defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from solve import extract_answer, read_rows, vote
ap = argparse.ArgumentParser()
ap.add_argument("generations"); ap.add_argument("labels"); ap.add_argument("--kit", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
sys.path.insert(0, a.kit)
import evaluate as kit
gens, wrong = defaultdict(list), defaultdict(list)
for g in read_rows(a.generations): gens[g["id"]].append(g)
for r in read_rows(a.labels):
    v = vote(gens[r["id"]]); gold = kit.normalize_answer(r["answer"], r["answer_type"])
    if kit.normalize_answer(v, r["answer_type"]) != gold:
        g = min(gens[r["id"]], key=lambda g: g["sample"])
        wrong[r["split"]].append([r["id"], r["split"], r["family"], r["question"], r["answer"], v, " | ".join(extract_answer(x["text"]) or "-" for x in gens[r["id"]]), g["n_tokens"], g["text"], "", ""])
with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow("id split family question correct_answer our_answer all_votes tokens first_solution LABEL NOTE".split())
    for s, n in (("seen", 20), ("harder", 30), ("unseen", 50)):
        rows = wrong[s]; random.Random(0).shuffle(rows); w.writerows(rows[:n])
print("wrong answers per split:", {k: len(v) for k, v in wrong.items()}, "->", a.out)
