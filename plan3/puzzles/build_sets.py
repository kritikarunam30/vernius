"""Builds the frozen test sets (../eval) and the training pool (../data/pool.jsonl).

python puzzles/build_sets.py eval           test sets; writes eval/MANIFEST.json with seeds and SHA-256 hashes
python puzzles/build_sets.py pool GSM8K     training pool; GSM8K = path to the GSM8K train.jsonl (MIT licence)

Every generated puzzle is checked by the independent checker before it is written."""
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

sys.dont_write_bytecode = True
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"   # one core per worker
HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(os.environ.get("KIT", os.path.join(HERE, "..", "..", "starter_kit")), "data")      # the organisers' starter kit
EVAL, TRAIN = os.path.join(HERE, "..", "eval"), os.path.join(HERE, "..", "data")
sys.path[:0] = [HERE, os.path.join(HERE, "..", "kit")]
from evaluate import normalize_answer
from heldout_types import LOCKBOX_TYPES, UNSEEN_TYPES
from kit_harder import HARDER_TYPES
from test_types import make, registry
from train_types import TRAIN_TYPES

load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def dump(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def gen_chunk(job):
    group, name, k, levels, seed = job
    gen, check = registry()[group][name]
    rng, out = random.Random(seed), []
    for i in range(k):
        r = make(gen, rng, levels[i % len(levels)])
        got = {normalize_answer(str(x), r["answer_type"]) for x in check(r["question"])}
        assert got == {normalize_answer(r["answer"], r["answer_type"])}, r
        out.append(r)
    return out


def generate(types, per_type, levels, seed, taken):
    """per_type checked puzzles of each type, none of them in `taken`. Blocks run in parallel; the result depends only on the seed."""
    reg, size, out = registry(), 5 if per_type < 200 else 25, []
    group = {t: g for g, d in reg.items() for t in d}
    # spare blocks replace duplicates; scheduling is slow to generate and never repeats, so it needs few
    count = {t: -(-per_type // size) + 1 if t == "scheduling" else 3 * per_type // size + 2 for t in types}
    jobs = [(group[t], t, size, levels, f"{seed}-{t}-{c}") for t in types for c in range(count[t])]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("PUZZLE_WORKERS", max(1, min(10, (os.cpu_count() or 2) - 6))))) as ex:
        blocks = list(ex.map(gen_chunk, jobs))
    for t in types:
        k = 0
        for r in (r for job, b in zip(jobs, blocks) if job[1] == t for r in b):
            if k < per_type and r["question"] not in taken:
                taken.add(r["question"])
                out.append(r)
                k += 1
        assert k == per_type, f"{t}: only {k} distinct puzzles"
    print(f"  {seed}: {len(types)} types x {per_type}", flush=True)
    return out


def by_family(rows, k, rng):
    fam = {}
    for r in rows:
        fam.setdefault(r["family"], []).append(r)
    return [r for f in sorted(fam) for r in rng.sample(fam[f], k)]


def build_eval():
    taken = {r["question"] for r in load(f"{KIT}/train.jsonl")}
    rng = random.Random(2027)
    seen = by_family(load(f"{KIT}/dev.jsonl"), 55, rng)
    tune_seen, lock_seen = [], []
    for i, r in enumerate(seen):
        (tune_seen if i % 55 < 30 else lock_seen).append(r)
    lab = lambda rows, s: [{**{k: r[k] for k in ("id", "family", "difficulty", "answer_type", "question", "answer")}, "split": s} for r in rows]
    tune = (lab(tune_seen, "seen") + lab(generate(HARDER_TYPES, 30, [4], "tune-h", taken), "harder")
            + lab(generate(UNSEEN_TYPES, 80, [1, 2, 3], "tune-u", taken), "unseen"))
    lock = (lab(lock_seen, "seen") + lab(generate(HARDER_TYPES, 25, [4], "lock-h", taken), "harder")
            + lab(generate(LOCKBOX_TYPES, 100, [1, 2, 3], "lock-u", taken), "unseen"))
    # full-size timing rehearsal in the hidden test's proportions: 600 seen-like, 600 harder, 800 other types. Not used for scoring.
    reh = (rng.sample(load(f"{KIT}/dev_unlabeled.jsonl"), 600) + generate(HARDER_TYPES, 75, [4], "reh-h", taken) + generate(UNSEEN_TYPES, 100, [2, 3, 3], "reh-u", taken)
           + generate({k: TRAIN_TYPES[k] for k in ("ranking", "syllogism", "truth_liar", "inequality")}, 50, [4], "reh-t", taken))
    rng.shuffle(tune), rng.shuffle(lock), rng.shuffle(reh)
    inputs = lambda rows: [{"id": r["id"], "question": r["question"]} for r in rows]
    man = {"seed": 2027, "files": {}}
    for name, rows in [("tune.jsonl", tune), ("tune_inputs.jsonl", inputs(tune)), ("lockbox.jsonl", lock), ("lockbox_inputs.jsonl", inputs(lock)), ("rehearsal_2000.jsonl", inputs(reh))]:
        assert len({r["id"] for r in rows}) == len(rows)
        man["files"][name] = {"rows": len(rows), "sha256": dump(f"{EVAL}/{name}", rows)}
    man["overlap_tune_lockbox"] = len({r["question"] for r in tune} & {r["question"] for r in lock})
    man["counts"] = {n: {f"{s}/{f}": c for (s, f), c in sorted(Counter((r["split"], r["family"]) for r in rows).items())} for n, rows in (("tune", tune), ("lockbox", lock))}
    json.dump(man, open(f"{EVAL}/MANIFEST.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps(man, indent=1))


def build_pool(gsm_path):
    taken = {r["question"] for f in ("dev", "dev_unlabeled") for r in load(f"{KIT}/{f}.jsonl")}
    for f in ("tune", "lockbox", "rehearsal_2000"):
        taken |= {r["question"] for r in load(f"{EVAL}/{f}.jsonl")}
    before, rng = set(taken), random.Random(7)
    kit, byfl = [], {}
    for r in load(f"{KIT}/train.jsonl"):
        byfl.setdefault((r["family"], r["difficulty"]), []).append(r)
    for (f, d), rows in sorted(byfl.items()):
        kit += rng.sample(rows, {1: 150, 2: 175, 3: 175}[d])
    own = generate(TRAIN_TYPES, 625, [1, 2, 2, 3, 3], "pool", taken)
    gsm = []
    for r in rng.sample(load(gsm_path), 1500):
        sol, ans = r["answer"].split("####")
        ans = ans.strip().replace(",", "")
        if not re.fullmatch(r"-?\d+", ans) or len(gsm) == 1000:
            continue
        sol = re.sub(r"<<.*?>>", "", sol).strip()
        q = r["question"].strip() + " Answer with just the integer."
        gsm.append({"id": "gsm8k-" + hashlib.sha256(q.encode()).hexdigest()[:12], "family": "gsm8k", "difficulty": 0, "answer_type": "integer", "question": q, "answer": ans,
                    "solution": f"{sol}\nANSWER: {ans}"})
    pool = [{**r, "source": s} for s, rows in (("kit", kit), ("own", own), ("gsm8k", gsm)) for r in rows]
    rng.shuffle(pool)
    assert len({r["id"] for r in pool}) == len(pool) == len({r["question"] for r in pool})
    assert not {r["question"] for r in pool} & before, "training pool overlaps a test set"
    banned = set(UNSEEN_TYPES) | set(LOCKBOX_TYPES)
    assert not {r["family"] for r in pool} & banned
    h = dump(f"{TRAIN}/pool.jsonl", pool)
    info = {"rows": len(pool), "sha256": h, "by_family": dict(sorted(Counter(r["family"] for r in pool).items())), "overlap_with_test_sets": 0}
    json.dump(info, open(f"{TRAIN}/POOL_INFO.json", "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    build_eval() if sys.argv[1] == "eval" else build_pool(sys.argv[2])
