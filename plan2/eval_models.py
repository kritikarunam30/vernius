"""Scores a model, or adapters at several strengths, with the kit's official scorer.

    python eval_models.py --base MODEL --name noema --out results/                          the model as it is
    python eval_models.py --base MODEL --adapters runs/main/adapter --scales 1 0.5 --out results/

Each model is answered by solve.py exactly as in the final run. Finished models are skipped, so the command can be
repeated. Adds one line per model to <out>/results.jsonl."""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "kit"))
from evaluate import load_predictions, score
from solve import vote


def summarise(name, labels, out, extra):
    obj, split, per = score(load_predictions(f"{out}/predictions.csv"), labels)
    info = json.load(open(f"{out}/run_info.json"))
    assert info.get("finished"), f"{name}: the run did not finish, so its score would be wrong"
    n = {}
    for r in labels:
        s = r.get("split", "all")
        n[s] = n.get(s, 0) + 1
    cut = [json.loads(l)["n_tokens"] >= 1024 for l in open(f"{out}/generations.jsonl", encoding="utf-8")]
    return {"model": name, "objective": round(obj, 4), **{s: round(a, 4) for s, a in sorted(split.items())},
            "standard_error": {s: round(math.sqrt(a * (1 - a) / n[s]), 4) for s, a in split.items()},
            "families": {s: {f: round(c / t, 3) for f, (c, t) in sorted(d.items())} for s, d in per.items()},
            "cut_off": round(sum(cut) / len(cut), 3), "n_params": info.get("n_params"),
            "tokens_per_puzzle": round(info["mean_generated_tokens"], 1), "minutes": round(info["wall_seconds"] / 60, 1), "engine": info["engine"], **extra}


def table(rows):
    print(f"\n{'model':30s} {'objective':>9s} {'seen':>7s} {'harder':>7s} {'unseen':>7s} {'cut off':>8s} {'tokens':>7s} {'min':>5s}  engine")
    for r in sorted(rows, key=lambda r: -r["objective"]):
        print(f"{r['model']:30s} {r['objective']:9.4f} {r.get('seen', 0):7.3f} {r.get('harder', 0):7.3f} {r.get('unseen', 0):7.3f} {r['cut_off']:8.1%} {r['tokens_per_puzzle']:7.0f} {r['minutes']:5.1f}  {r['engine']}")


def by_votes(out, labels):
    """Score after each vote, from the saved answers of one run."""
    gens, info, minutes = {}, json.load(open(f"{out}/run_info.json")), 0
    for l in open(f"{out}/generations.jsonl", encoding="utf-8"):
        g = json.loads(l)
        gens.setdefault(g["id"], []).append(g)
    print("\n" + os.path.basename(out))
    for k, p in enumerate(info["passes"], 1):
        obj, split, _ = score({i: vote(g[:k]) for i, g in gens.items()}, labels)
        minutes += p["seconds"] / 60
        print(f"  up to {k} votes: objective {obj:.4f}  " + "  ".join(f"{s} {v:.3f}" for s, v in sorted(split.items())) + f"  after {minutes:.0f} min for {len(labels)} puzzles")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--name", default="untrained")
    ap.add_argument("--adapters", nargs="*", default=[])
    ap.add_argument("--scales", nargs="*", type=float, default=[1.0])
    ap.add_argument("--thinking", default="0")
    ap.add_argument("--labels", default=f"{HERE}/eval/tune.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-samples", default="1")
    ap.add_argument("--engine", default="auto")
    ap.add_argument("--seed", default="0", help="another seed gives other votes; the first answer stays the same")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    labels = [json.loads(l) for l in open(a.labels, encoding="utf-8")]
    which = os.path.splitext(os.path.basename(a.labels))[0]
    res, inputs = f"{a.out}/results.jsonl", f"{a.out}/inputs_{which}_{os.getpid()}.jsonl"
    with open(inputs, "w", encoding="utf-8") as f:       # solve.py never sees the answers
        f.writelines(json.dumps({"id": r["id"], "question": r["question"]}, ensure_ascii=False) + "\n" for r in labels)
    rows = [json.loads(l) for l in open(res, encoding="utf-8")] if os.path.exists(res) else []
    todo = [(f"{os.path.basename(os.path.dirname(os.path.abspath(ad)))} x{s:g}", ad, s) for ad in a.adapters for s in a.scales] or [(a.name, "", 0.0)]
    for name, ad, s in todo:
        if any((r["model"], r["set"], str(r["max_samples"])) == (name, which, a.max_samples) for r in rows):
            continue
        w = f"/tmp/eval_{os.getpid()}"
        shutil.rmtree(w, ignore_errors=True)
        os.makedirs(w)
        if ad:      # merged on the CPU in a separate process, so its memory is freed
            subprocess.run([sys.executable, f"{HERE}/merge_lora.py", "--base", a.base, "--adapter", ad, "--scale", str(s), "--out", f"{w}/base"], check=True)
        else:
            os.symlink(os.path.abspath(a.base), f"{w}/base")
        out = f"{a.out}/{which}_{name.replace(' ', '_')}_n{a.max_samples}"
        subprocess.run([sys.executable, f"{HERE}/solve.py", "--input", inputs, "--output-dir", out, "--weights-dir", w, "--max-samples", a.max_samples,
                        "--thinking", a.thinking, "--engine", a.engine, "--seed", a.seed], check=True)
        rows.append(summarise(name, labels, out, {"set": which, "max_samples": int(a.max_samples), "thinking": int(a.thinking), "scale": s, "adapter": ad}))
        with open(res, "a", encoding="utf-8") as f:
            f.write(json.dumps(rows[-1]) + "\n")
        if os.path.islink(f"{w}/base"):
            os.unlink(f"{w}/base")
        shutil.rmtree(w, ignore_errors=True)
        table([rows[-1]])
    os.remove(inputs)


if __name__ == "__main__":
    main()
