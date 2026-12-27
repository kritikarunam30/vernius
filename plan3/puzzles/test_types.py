"""Generates 500 puzzles per type (levels 1-4) and compares each answer with the independent checker.
   python puzzles/test_types.py [n]          prints one line per type; exit 1 if any type has an error
   python puzzles/test_types.py 500 machine  tests only the named types"""
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kit")]
sys.dont_write_bytecode = True
from evaluate import extract_answer, normalize_answer  # the official scorer's own rules


def make(gen, rng, level, tries=20000):
    for _ in range(tries):
        r = gen(rng, level)
        if r:
            return r
    raise RuntimeError(f"no puzzle found for {gen.__name__} level {level}")


def registry():
    from heldout_types import HELDOUT_TYPES
    from kit_harder import HARDER_TYPES
    from long_types import LONG_TYPES
    from new_types import NEW_TYPES
    from train_types import TRAIN_TYPES
    return {"train": TRAIN_TYPES, "heldout": HELDOUT_TYPES, "harder": HARDER_TYPES, "new": NEW_TYPES, "long": LONG_TYPES}


def test_chunk(job):
    """One independent block of puzzles for one type: [(question, answer, error or None)]"""
    group, name, chunk, n, levels = job
    gen, check = registry()[group][name]
    rng, out = random.Random(f"test-{name}-{chunk}"), []
    for i in range(n):
        r = make(gen, rng, levels[i % len(levels)])
        try:
            got = check(r["question"])
        except Exception as e:
            got = {f"checker error {type(e).__name__}: {e}"}
        g = normalize_answer(r["answer"], r["answer_type"])
        bad = ({normalize_answer(str(x), r["answer_type"]) for x in got} != {g} or g == "" or extract_answer(r["solution"]) != r["answer"]
               or len(r["answer"]) > 64)
        out.append((r["question"], r["answer"], f"checker {got}, generator {r['answer']}" if bad else None))
    return group, name, out


if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"   # one core per worker
    n, only, size = int(sys.argv[1]) if len(sys.argv) > 1 else 500, sys.argv[2:], 25
    levels = {"train": [1, 2, 3, 4], "heldout": [1, 2, 3], "harder": [4], "new": [1, 2, 3], "long": [4]}
    jobs = [(g, t, c, min(size, n - c * size), levels[g]) for g, types in registry().items() for t in types if not only or t in only
            for c in range((n + size - 1) // size)]
    jobs.sort(key=lambda j: j[1] != "scheduling")   # slowest type first
    res, t0 = {}, time.time()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("PUZZLE_WORKERS", max(1, min(10, (os.cpu_count() or 2) - 6))))) as ex:
        for g, t, out in ex.map(test_chunk, jobs):
            res.setdefault((g, t), []).extend(out)
    failed = []
    for (g, t), out in sorted(res.items()):
        bad = [o for o in out if o[2]]
        failed += [t] if bad else []
        top = Counter(a for _, a, _ in out).most_common(1)[0][1] / len(out)
        print(f"{g:8s} {t:16s} n={len(out)} errors={len(bad)} unique={len({q for q, _, _ in out})} top_answer_share={top:.2f}")
        for q, _, e in bad[:2]:
            print("   ", e, "\n   ", q)
    print(f"{'ALL PASS' if not failed else 'FAILED: ' + str(failed)} in {time.time() - t0:.0f}s")
    sys.exit(bool(failed))
