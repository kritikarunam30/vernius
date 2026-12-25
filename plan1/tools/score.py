"""Accuracy per family at several vote counts, from one generations.jsonl.
python score.py generations.jsonl labels.jsonl --kit <starter kit dir> [--json out.json]"""
import argparse, json, os, sys
from collections import defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solve import extract_answer, read_rows, vote


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("generations"); ap.add_argument("labels"); ap.add_argument("--kit", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    sys.path.insert(0, a.kit)
    import evaluate as kit  # official scorer
    labels, gens = read_rows(a.labels), read_rows(a.generations)
    by_id = defaultdict(list)
    for g in gens:
        by_id[g["id"]].append(g)
    n_max = max(g["sample"] for g in gens) + 1
    cut = sum(g["n_tokens"] >= 1024 for g in gens) / len(gens)
    no_ans = sum(not extract_answer(g["text"]) for g in gens) / len(gens)
    print(f"{len(labels)} puzzles, {n_max} sample(s), mean {sum(g['n_tokens'] for g in gens)/len(gens):.0f} tokens, "
          f"hit 1024 cap {cut:.1%}, no ANSWER line {no_ans:.1%}")
    res = {"cap": cut, "no_answer": no_ans}
    for n in [k for k in (1, 3, 4, 5, 6, 8) if k <= n_max]:
        preds = {i: vote([g for g in v if g["sample"] < n]) for i, v in by_id.items()}
        obj, split, per = kit.score(preds, labels)
        fams = {f"{s}/{f}": round(c / t, 3) for s, d in per.items() for f, (c, t) in sorted(d.items())}
        res[f"N={n}"] = {"objective": obj, "splits": split, "families": fams}
        print(f"N={n}: score {obj:.4f}  splits { {k: round(v, 4) for k, v in split.items()} }\n   {fams}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
