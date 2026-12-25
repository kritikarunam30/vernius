"""Unseen-type tests. These six types must NEVER enter training. Writes eval/unseen_tune.jsonl.
Answers come from exhaustive search or direct simulation. The untouched lockbox types come from other authors' generators."""
import itertools as it, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from puzzles import HINT, NAMES, join


def gridpaths(r):
    m, n = r.randint(3, 5), r.randint(3, 5)
    cells = [(i, j) for i in range(m) for j in range(n) if (i, j) not in ((0, 0), (m - 1, n - 1))]
    bad = set(r.sample(cells, r.randint(0, 2)))
    cnt = lambda i, j: 0 if i >= m or j >= n or (i, j) in bad else 1 if (i, j) == (m - 1, n - 1) else cnt(i + 1, j) + cnt(i, j + 1)
    if not cnt(0, 0): return gridpaths(r)
    b = f" The {'cell' if len(bad) == 1 else 'cells'} at {join(f'row {i+1}, column {j+1}' for i, j in sorted(bad))} cannot be entered." if bad else ""
    return f"A robot starts in the top-left cell of a grid with {m} rows and {n} columns and must reach the bottom-right cell. It can only move one cell right or one cell down at a time.{b} How many different paths are possible?", cnt(0, 0), "integer"


def paintedcube(r):
    n, k, col = r.randint(3, 10), r.randint(0, 3), r.choice(['red', 'blue', 'green', 'yellow'])
    c = sum(sum(x in (0, n - 1) for x in p) == k for p in it.product(range(n), repeat=3))
    return f"A solid cube is painted {col} on all its faces and then cut into {n**3} equal smaller cubes. How many of the smaller cubes have {['no painted face', 'exactly one painted face', 'exactly two painted faces', 'exactly three painted faces'][k]}?", c, "integer"


def dice(r):
    f = r.sample(range(1, 7), 6); opp = {f[i]: f[i + 3] for i in range(3)} | {f[i + 3]: f[i] for i in range(3)}
    views = []
    for _ in range(r.randint(2, 4)):
        t = [r.choice([a, opp[a]]) for a in f[:3]]; r.shuffle(t); views.append(tuple(t))
    ask = r.choice(f)
    sols = set()
    for p in it.permutations(range(1, 7)):
        o = {p[i]: p[i + 3] for i in range(3)} | {p[i + 3]: p[i] for i in range(3)}
        if all(o[a] != b for v in views for a, b in it.permutations(v, 2)): sols.add(o[ask])
    if len(sols) != 1: return dice(r)
    return "The same die, numbered 1 to 6 with one number on each face, is seen from several angles. The three visible faces are: " + "; ".join(f"view {i+1}: {join(v)}" for i, v in enumerate(views)) + f". Which number is on the face opposite {ask}?", sols.pop(), "integer"


def oddcoin(r):
    items = r.sample(["mango", "apple", "guava", "lemon", "melon", "peach"], r.randint(3, 4)); w = {x: r.randint(1, 9) for x in items}
    cl = []
    for _ in range(len(items)):
        a, b = r.sample(items, 2); k = r.randint(1, 3); cl.append((k, a, b, k * w[a] + w[b]))
    ask = r.choice(items)
    sols = {p[items.index(ask)] for p in it.product(range(1, 31), repeat=len(items)) if all(k * p[items.index(a)] + p[items.index(b)] == s for k, a, b, s in cl)} if len(items) == 3 else \
           {p[items.index(ask)] for p in it.product(range(1, 16), repeat=len(items)) if all(k * p[items.index(a)] + p[items.index(b)] == s for k, a, b, s in cl)}
    if len(sols) != 1 or max(s for *_, s in cl) > 30: return oddcoin(r)
    n = lambda k, x: f"{k} {x}{'es' if x == 'peach' else 's'}" if k > 1 else f"1 {x}"
    return "On a balance, fruits of the same kind weigh the same, and every weight is a whole number of units. " + " ".join(f"{n(k, a)} and 1 {b} together weigh {s} units." for k, a, b, s in cl) + f" How many units does one {ask} weigh?", sols.pop(), "integer"


def jugs(r):
    a, b = r.sample(range(3, 12), 2); g = r.randint(1, max(a, b) - 1)
    if g in (a, b): return jugs(r)
    seen, cur, d = {(0, 0)}, [(0, 0)], 0
    while cur:
        if any(g in s for s in cur): break
        nx = []
        for x, y in cur:
            p, q = min(x, b - y), min(y, a - x)
            for s in ((a, y), (x, b), (0, y), (x, 0), (x - p, y + p), (x + q, y - q)):
                if s not in seen: seen.add(s); nx.append(s)
        cur, d = nx, d + 1
    if not cur or not 2 <= d <= 6: return jugs(r)
    return f"You have an empty {a}-litre jug, an empty {b}-litre jug and unlimited water. In one step you can fill a jug completely, empty a jug completely, or pour from one jug into the other until the first is empty or the second is full. What is the smallest number of steps needed to have exactly {g} litre{'s' * (g > 1)} in one of the jugs?", d, "integer"


def alibi(r):
    ps = r.sample(NAMES, r.randint(3, 5)); n = len(ps); k = r.choice([1, n - 1])
    st = [(r.choice([True, False]), r.randrange(n)) for _ in ps]
    ok = [c for c in range(n) if sum((c == j) == pos for pos, j in st) == k]
    if len(ok) != 1: return alibi(r)
    say = [f"{ps[i]} says, \"" + ("I did it" if pos and j == i else "I did not do it" if j == i else f"{ps[j]} did it" if pos else f"{ps[j]} did not do it") + ".\"" for i, (pos, j) in enumerate(st)]
    return f"Exactly one of {join(ps)} broke a window. " + " ".join(say) + (" Exactly one of these statements is true." if k == 1 else " Exactly one of these statements is false.") + " Who broke the window?", ps[ok[0]], "name"


TYPES = {"gridpaths": gridpaths, "paintedcube": paintedcube, "dice": dice, "balance": oddcoin, "jugs": jugs, "alibi": alibi}
if __name__ == "__main__":
    rows = []
    for fam, f in TYPES.items():
        r, seen = random.Random(f"holdout-{fam}"), set()
        for _ in range(3000):
            if len(seen) == 100: break
            q, a, t = f(r)
            if q in seen: continue
            seen.add(q)
            rows.append({"id": f"hold-{fam}-{len(seen)}", "family": fam, "answer_type": t, "question": f"{q} {HINT[t]}", "answer": str(a), "split": "unseen"})
        print(fam, len(seen), "|", q, "->", a)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval", "unseen_tune.jsonl"), "w", encoding="utf-8", newline="\n") as g:
        for x in rows: g.write(json.dumps(x, ensure_ascii=False) + "\n")
