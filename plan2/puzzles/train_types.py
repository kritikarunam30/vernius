"""The 8 puzzle types used for TRAINING. Each type has
     gen_<type>(rng, level)  -> record, or None if this random draw is unsuitable
     check_<type>(question)  -> set of every answer consistent with the TEXT (must be exactly one)
The checkers read only the finished text and use a different method from the generator."""
import itertools
import math
import re
from fractions import Fraction as F
from functools import lru_cache

import numpy as np

from common import NAMES, ORD, WORDNUM, hint, join, num, ordn, pick_which, record

# ------------------------------------------------------------------ 1. ranking
RANK = [
    dict(intro=["{names} are friends, and no two of them have the same height.",
                "The heights of {names} are all different."],
         more="is taller than", less="is shorter than", sup="is the tallest", inf="is the shortest", pl="are taller than",
         ask=lambda k: f"Who is the {'' if k == 1 else ORD[k] + ' '}tallest?", top="tallest", low="shortest"),
    dict(intro=["{names} ran a race and there were no ties.", "{names} took part in a race. All finished at different times."],
         more="finished before", less="finished after", sup="finished first", inf="finished last", pl="finished before",
         ask=lambda k: f"Who finished {ORD[k]}?", top="first", low="last"),
    dict(intro=["{names} wrote a test and all their scores were different.", "In a quiz, {names} got different scores."],
         more="scored more than", less="scored less than", sup="got the highest score", inf="got the lowest score",
         pl="scored more than", ask=lambda k: f"Who got the {'' if k == 1 else ORD[k] + '-'}highest score?",
         top="highest", low="lowest"),
    dict(intro=["{names} are cousins of different ages.", "No two of {names} have the same age."],
         more="is older than", less="is younger than", sup="is the oldest", inf="is the youngest", pl="are older than",
         ask=lambda k: f"Who is the {'' if k == 1 else ORD[k] + '-'}oldest?", top="oldest", low="youngest"),
    dict(intro=["Boxes {names} all have different weights.", "A shelf holds boxes {names}, no two of equal weight."],
         more="is heavier than", less="is lighter than", sup="is the heaviest", inf="is the lightest", pl="are heavier than",
         ask=lambda k: f"Which box is the {'' if k == 1 else ORD[k] + '-'}heaviest?", top="heaviest", low="lightest",
         letters=True),
]


def _rank_ok(clue, pos, n):
    k = clue[0]
    if k == "gt":
        return pos[clue[1]] < pos[clue[2]]
    if k == "sup":
        return pos[clue[1]] == 1
    if k == "inf":
        return pos[clue[1]] == n
    return pos[clue[1]] == clue[2] + 1


def _queue(rng, level):
    x, y = rng.sample(NAMES, 2)
    n = rng.randint(12, 60)
    thing = rng.choice(["students stand in a row", "people are waiting in a straight line", "children stand in a line"])
    sub = rng.choice(["total", "other"] if level == 1 else ["between", "swap"])
    if sub == "total":
        i = rng.randint(3, n - 3)
        j = n - i + 1
        q = (f"Some {thing}. {x} is {ordn(i)} from the left end and {ordn(j)} from the right end. "
             f"How many are in the row altogether? {hint(rng, 'integer')}")
        return record("ranking", level, q, n, "integer",
                      [f"Counting from both ends counts {x} twice.", f"Total = {i} + {j} - 1 = {n}."])
    if sub == "other":
        i = rng.randint(3, n - 3)
        q = (f"Exactly {n} {thing}. {x} is {ordn(i)} from the left end. "
             f"What is {x}'s position counted from the right end? {hint(rng, 'integer')}")
        return record("ranking", level, q, n - i + 1, "integer",
                      [f"People to the right of {x} = {n} - {i} = {n - i}.",
                       f"So the position from the right = {n - i} + 1 = {n - i + 1}."])
    i, pb = rng.sample(range(2, n), 2)
    j = n - pb + 1
    if sub == "between":
        if abs(pb - i) < 2:
            return None
        q = (f"Exactly {n} {thing}. {x} is {ordn(i)} from the left end and {y} is {ordn(j)} from the right end. "
             f"How many stand between {x} and {y}? {hint(rng, 'integer')}")
        a, b = max(i, pb), min(i, pb)
        return record("ranking", level, q, a - b - 1, "integer",
                      [f"{y}'s position from the left = {n} - {j} + 1 = {pb}.", f"{x} is at {i} and {y} is at {pb}.",
                       f"Between them: {a} - {b} - 1 = {a - b - 1}."])
    q = (f"Some {thing}. {x} is {ordn(i)} from the left end and {y} is {ordn(j)} from the right end. "
         f"They swap places, and now {x} is {ordn(pb)} from the left end. "
         f"How many are in the row altogether? {hint(rng, 'integer')}")
    return record("ranking", level, q, n, "integer",
                  [f"After the swap {x} stands where {y} stood.",
                   f"That spot is {ordn(pb)} from the left and {ordn(j)} from the right.", f"Total = {pb} + {j} - 1 = {n}."])


def gen_ranking(rng, level):
    if level < 4 and rng.random() < 0.3:
        return _queue(rng, level)
    n = level + 3
    c = rng.choice(RANK)
    ppl = rng.sample("ABCDEFGHJKLMNPQRST", n) if c.get("letters") else rng.sample(NAMES, n)
    order = ppl[:]
    rng.shuffle(order)
    pos = {p: i + 1 for i, p in enumerate(order)}
    perms = [dict(zip(p, range(1, n + 1))) for p in itertools.permutations(ppl)]
    pool = [("gt", order[i], order[j]) for i in range(n) for j in range(i + 1, n) if j - i <= 2]
    extra = [("sup", order[0]), ("inf", order[-1])] + [("k", p, pos[p] - 1) for p in order[1:-1]]
    rng.shuffle(pool)
    rng.shuffle(extra)
    pool = extra[:rng.randint(0, 2)] + pool
    clues, left = [], perms
    for cl in pool:
        new = [p for p in left if _rank_ok(cl, p, n)]
        if len(new) < len(left):
            clues.append(cl)
            left = new
        if len(left) == 1:
            break
    if len(left) != 1:
        return None
    for cl in clues[:]:  # drop clues that are not needed
        rest = [d for d in clues if d != cl]
        if sum(all(_rank_ok(d, p, n) for d in rest) for p in perms) == 1:
            clues = rest
    rng.shuffle(clues)
    text, rel = [], {}
    for i, cl in enumerate(clues, 1):
        if cl[0] == "gt":
            a, b = cl[1:]
            text.append(f"{a} {c['more']} {b}." if rng.random() < 0.5 else f"{b} {c['less']} {a}.")
            rel[(a, b)] = i
        elif cl[0] in ("sup", "inf"):
            text.append(f"{cl[1]} {c[cl[0]]}.")
        else:
            text.append(f"Exactly {WORDNUM[cl[2]]} of them {c['pl']} {cl[1]}.")
    # worked solution: direct positions, then fill from the top
    steps = [f"Number the places from 1 ({c['top']}) to {n} ({c['low']})."]
    placed = {}
    for i, cl in enumerate(clues, 1):
        if cl[0] == "gt":
            continue
        placed[cl[1]] = {"sup": 1, "inf": n}.get(cl[0], (cl[2] if len(cl) > 2 else 0) + 1)
        steps.append(f"Clue {i}: {cl[1]} is in place {placed[cl[1]]}.")
    if rel:
        steps.append("The other clues give: " + ", ".join(f"{a} above {b}" for a, b in rel) + ".")
    above = {p: {a for a, b in rel if b == p} for p in ppl}
    below = {p: {b for a, b in rel if a == p} for p in ppl}
    for k in range(1, n + 1):
        if k in placed.values():
            continue
        cand, why = [], []
        for p in ppl:
            if p in placed:
                continue
            up = [a for a in above[p] if a not in placed]
            bad = [b for b in below[p] if b in placed and placed[b] < k] + [a for a in above[p] if a in placed and placed[a] > k]
            if up:
                why.append(f"{p} is below {up[0]}")
            elif bad:
                why.append(f"{p} would clash with {bad[0]} in place {placed[bad[0]]}")
            else:
                cand.append(p)
        if len(cand) != 1:
            return None
        placed[cand[0]] = k
        steps.append(f"Place {k}: " + (", ".join(why) + f", so it is {cand[0]}." if why else f"only {cand[0]} is left."))
    if placed != pos:
        return None
    steps.append("Order: " + ", ".join(order) + ".")
    intro = rng.choice(c["intro"]).format(names=join(ppl))
    body = "\n".join(f"{i}. {t}" for i, t in enumerate(text, 1)) if rng.random() < 0.6 else " ".join(text)
    if rng.random() < 0.7:
        k = rng.randint(1, n)
        return record("ranking", level, f"{intro}\n{body}\n{c['ask'](k)} {hint(rng, 'name')}", order[k - 1], "name", steps)
    x = rng.choice(ppl)
    steps.append(f"{x} is in place {pos[x]}, so {pos[x] - 1} come before {x}.")
    return record("ranking", level, f"{intro}\n{body}\nHow many of them {c['pl']} {x}? {hint(rng, 'integer')}",
                  pos[x] - 1, "integer", steps)


def check_ranking(q):
    m = re.search(r"\. (\w+) is (\d+)\w\w from the left end", q)
    if m:
        x, i = m.group(1), int(m.group(2))
        tot = re.search(r"Exactly (\d+) ", q)
        out = set()
        for n in ([int(tot.group(1))] if tot else range(1, 200)):
            row = [None] * (n + 1)
            if i > n:
                continue
            row[i] = x
            m2 = re.search(r"and (?:(\w+) is )?(\d+)\w\w from the right end", q)
            if m2:
                who, p = m2.group(1) or x, n - int(m2.group(2)) + 1
                if p < 1 or (who == x and p != i) or (who != x and p == i):
                    continue
                row[p] = who
            m3 = re.search(r"swap places, and now \w+ is (\d+)\w\w from the left", q)
            if m3:
                if p != int(m3.group(1)):
                    continue
                out.add(str(n))
            elif "between" in q:
                out.add(str(abs(p - i) - 1))
            elif "counted from the right" in q:
                out.add(str(len(row[i:])))
            else:
                out.add(str(n))
        return out
    c = next(c for c in RANK if c["more"] in q or c["less"] in q or f" {c['pl']} " in q or c["sup"] + "." in q or c["inf"] + "." in q)
    first = q.split("\n")[0]
    ppl = [w for w in re.findall(r"\b[A-Z][a-z]*\b", first) if w in NAMES or (c.get("letters") and len(w) == 1 and w != "A" or
           (c.get("letters") and w == "A" and re.search(r"\bA(,| and |\s(?:all|\.)|,)", first) and not first.startswith("A shelf holds boxes A shelf")))]
    if c.get("letters"):
        ppl = re.findall(r"\b[A-Z]\b", re.search(r"[Bb]oxes (.*?)(?: all have|, no two)", first).group(1))
    n = len(ppl)
    ask = q.strip().split("\n")[-1]
    body = q[:q.rindex(ask)]
    cs = []
    for a, b in re.findall(rf"(\w+) {c['more']} (\w+)\.", body):
        if a in ppl:
            cs.append(lambda p, a=a, b=b: p[a] < p[b])
    for a, b in re.findall(rf"(\w+) {c['less']} (\w+)\.", body):
        cs.append(lambda p, a=a, b=b: p[a] > p[b])
    for a in re.findall(rf"(\w+) {c['sup']}\.", body):
        cs.append(lambda p, a=a: p[a] == 1)
    for a in re.findall(rf"(\w+) {c['inf']}\.", body):
        cs.append(lambda p, a=a: p[a] == n)
    for k, a in re.findall(rf"Exactly (\w+) of them {c['pl']} (\w+)\.", body):
        cs.append(lambda p, a=a, k=WORDNUM.index(k): p[a] == k + 1)
    out = set()
    for perm in itertools.permutations(ppl):
        p = {x: i + 1 for i, x in enumerate(perm)}
        if all(f(p) for f in cs):
            m = re.search(rf"How many of them {c['pl']} (\w+)\?", ask)
            if m:
                out.add(str(p[m.group(1)] - 1))
            else:
                k = next((i for i in range(1, 11) if re.search(rf"\b{ORD[i]}\b", ask.split("?")[0])), 1)
                out.add(perm[k - 1])
    return out


# ------------------------------------------------------------------ 2. syllogisms
TERMS = ("pens books lamps chairs rivers clouds singers doctors painters runners tigers birds roses trees coins keys "
         "boats trains cakes mangoes blips zorks wugs daxes teachers farmers stones windows drums kites").split()
QTXT = {"all": "All {a} are {b}", "no": "No {a} are {b}", "some": "Some {a} are {b}", "somenot": "Some {a} are not {b}"}
_M = np.arange(1 << 15)  # a model = which of the 15 kinds of thing (non-empty subsets of 4 groups) exist


@lru_cache(None)
def _holds(kind, i, j):
    mask = 0
    for r in range(1, 16):
        a, b = r >> i & 1, r >> j & 1
        hit = {"all": a and not b, "no": a and b, "some": a and b, "somenot": a and not b, "ne": a}[kind]
        mask |= (1 << (r - 1)) if hit else 0
    return (_M & mask) == 0 if kind in ("all", "no") else (_M & mask) != 0


def _models(prem, nt):
    ok = np.ones(1 << 15, bool)
    for i in range(nt):
        ok &= _holds("ne", i, i)
    for p in prem:
        ok &= _holds(*p)
    if nt < 4:  # nothing belongs to unused groups
        bad = sum(1 << (r - 1) for r in range(1, 16) if r >> nt)
        ok &= (_M & bad) == 0
    return ok


def _derive(prem, t):
    say = lambda f: QTXT[f[0]].format(a=t[f[1]], b=t[f[2]])
    why = {p: None for p in prem}
    for _ in range(5):
        fs, new = list(why), {}
        for f in fs:
            k, i, j = f
            if k in ("some", "no"):
                new.setdefault((k, j, i), (f"{say(f)}, which is the same as {say((k, j, i)).lower()}", [f]))
            if k == "all":
                new.setdefault(("some", i, j), (f"{say(f)}, and there is at least one of the {t[i]}, so {say(('some', i, j)).lower()}", [f]))
            if k == "no":
                new.setdefault(("somenot", i, j), (f"{say(f)}, and there is at least one of the {t[i]}, so {say(('somenot', i, j)).lower()}", [f]))
        for f, g in itertools.product(fs, fs):
            (k, i, j), (h, a, b) = f, g
            res = None
            if j == a and i != b:
                res = {("all", "all"): ("all", i, b), ("some", "all"): ("some", i, b), ("all", "no"): ("no", i, b),
                       ("some", "no"): ("somenot", i, b)}.get((k, h))
            elif k == "somenot" and h == "all" and b == j and a != i:
                res = ("somenot", i, a)
            elif k == "somenot" and h == "all" and a == i and b != j:
                res = ("somenot", b, j)
            if res:
                new.setdefault(res, (f"{say(f)} and {say(g).lower()}, so {say(res).lower()}", [f, g]))
        new = {k: v for k, v in new.items() if k not in why}
        if not new:
            break
        why.update(new)

    def chain(f, seen):
        if why[f] is None or f in seen:
            return []
        seen.add(f)
        return [s for p in why[f][1] for s in chain(p, seen)] + [why[f][0] + "."]
    return why, chain


def gen_syllogism(rng, level):
    nt = 3 if level == 1 else 4
    t = rng.sample(TERMS, nt)
    ns = {1: 2, 2: 3, 3: 3, 4: 4}[level]
    pairs = [(i, i + 1) for i in range(nt - 1)]
    if ns > len(pairs):
        pairs.append(rng.choice([(0, 2), (1, 3), (0, 3)]))
    prem = []
    for i, j in pairs:
        if rng.random() < 0.35:
            i, j = j, i
        prem.append((rng.choices(["all", "some", "no", "somenot"], [5, 3, 2, 0.7])[0], i, j))
    ok = _models(prem, nt)
    if not ok.any():
        return None
    nc = {1: 2, 2: 2, 3: 3, 4: 4}[level]
    allc = [(k, i, j) for k in ("all", "some", "no", "somenot") for i in range(nt) for j in range(nt) if i != j]
    allc = [c for c in allc if c not in prem and (c[0], c[2], c[1]) not in [p for p in prem if p[0] in ("some", "no")]]
    follows = {c: bool(_holds(*c)[ok].all()) for c in allc}
    yes, no = [c for c in allc if follows[c]], [c for c in allc if not follows[c]]
    want = rng.randint(0, nc)
    if len(yes) < want or len(no) < nc - want:
        return None
    # plausible wrong conclusions (positive ones) are more useful than random ones
    rng.shuffle(no)
    no.sort(key=lambda c: (c[0] == "somenot") + (rng.random() < 0.3))
    con = rng.sample(yes, want) + no[:nc - want]
    rng.shuffle(con)
    if len({(c[0], *sorted(c[1:])) if c[0] in ("some", "no") else c for c in con}) < nc:
        return None
    order = prem[:]
    rng.shuffle(order)
    say = lambda f: QTXT[f[0]].format(a=t[f[1]], b=t[f[2]])
    why, chain = _derive(order, t)
    steps = []
    for i, cc in enumerate(con, 1):
        if follows[cc]:
            if cc not in why:
                return None
            steps.append(f"Conclusion {i} ({say(cc)}): " + " ".join(chain(cc, set())) + " It follows.")
        else:
            bad = _M[ok & ~_holds(*cc)]
            best = min(bad.tolist(), key=lambda m: (bin(m).count("1"), sum(bin(r).count("1") for r in range(1, 16) if m >> (r - 1) & 1)))
            kinds = [[t[x] for x in range(nt) if r >> x & 1] for r in range(1, 16) if best >> (r - 1) & 1]
            desc = "; ".join(("one thing" if j == 0 else "another") + " that belongs to " + join(k) + (" only" if len(k) < nt else "")
                             for j, k in enumerate(kinds))
            steps.append(f"Conclusion {i} ({say(cc)}): counterexample: {desc}. All the statements are true here, but the conclusion is "
                         f"false. It does not follow.")
    flags = [follows[c] for c in con]
    opener = rng.choice(["Read the statements and decide which conclusions must be true.",
                         "Take the statements below as true, even if they seem odd.",
                         "Consider these statements about some groups."])
    q = (f"{opener} Assume every group mentioned has at least one member.\nStatements: " + ". ".join(say(p) for p in order)
         + ".\n" + "\n".join(f"Conclusion {i}: {say(cc)}." for i, cc in enumerate(con, 1)))
    if nc == 2:
        ans = pick_which(flags)
        steps.append(f"So the answer is {ans}.")
        return record("syllogism", level, q + "\nWhich conclusions definitely follow? Choose one word from: first, second, both, "
                      f"neither. {hint(rng, 'word')}", ans, "word", steps)
    steps.append(f"Number that follow: {sum(flags)}.")
    return record("syllogism", level, q + f"\nHow many of these conclusions definitely follow? {hint(rng, 'integer')}",
                  sum(flags), "integer", steps)


def check_syllogism(q):
    pat = re.compile(r"(All|No|Some) (\w+) are (not )?(\w+)\.")
    st, co = q.split("Statements: ")[1].split("\nConclusion 1:")
    co = "1:" + co
    ps, cs = pat.findall(st), pat.findall(co)
    terms = sorted({x for p in ps + cs for x in (p[1], p[3])})
    # independent method: search small worlds of up to 5 objects drawn from the allowed kinds
    kinds = [k for k in itertools.product((0, 1), repeat=len(terms)) if any(k)]
    ix = {x: i for i, x in enumerate(terms)}

    def univ_ok(k, p):
        a, b = k[ix[p[1]]], k[ix[p[3]]]
        return not (a and not b) if p[0] == "All" else not (a and b)
    allowed = [k for k in kinds if all(univ_ok(k, p) for p in ps if p[0] in ("All", "No"))]
    wit = lambda k, p: k[ix[p[1]]] and (not k[ix[p[3]]] if p[2] else k[ix[p[3]]])
    needs = [[k for k in allowed if wit(k, p)] for p in ps if p[0] == "Some"] + [[k for k in allowed if k[i]] for i in range(len(terms))]
    assert all(needs)
    res = []
    for c in cs:
        if c[0] == "Some":   # must hold however the witnesses are chosen
            res.append(any(all(wit(k, c) for k in ks) for ks in needs))
        else:
            res.append(all(univ_ok(k, c) for k in allowed))
    return {pick_which(res)} if "Choose one word" in q else {str(sum(res))}


# ------------------------------------------------------------------ 3. truth-tellers and liars
TL = [("truth-teller", "liar", "On an island, truth-tellers always tell the truth and liars always lie."),
      ("knight", "knave", "Every person here is either a knight, who always tells the truth, or a knave, who always lies."),
      ("saint", "trickster", "In a village, saints make only true statements and tricksters make only false statements.")]


def _tl_text(s, T, L, n):
    k = s[0]
    if k == "is":
        return f"{s[1]} is a {T if s[2] else L}"
    if k == "same":
        return f"{s[1]} and {s[2]} are the same type" if s[3] else f"{s[1]} and {s[2]} are different types"
    if k == "count":
        return f"Exactly {WORDNUM[s[1]]} of the {WORDNUM[n]} of us {'is a ' + T if s[1] == 1 else 'are ' + T + 's'}"
    if k == "atleast":
        return f"At least one of {s[1]} and {s[2]} is a {L}"
    return f"{s[1]} and {s[2]} are both {T}s"


def _tl_true(s, v):
    k = s[0]
    if k == "is":
        return v[s[1]] == s[2]
    if k == "same":
        return (v[s[1]] == v[s[2]]) == s[3]
    if k == "count":
        return sum(v.values()) == s[1]
    if k == "atleast":
        return not (v[s[1]] and v[s[2]])
    return v[s[1]] and v[s[2]]


def gen_truth(rng, level):
    n = {1: 3, 2: 3, 3: 4, 4: 5}[level]
    T, L, intro = rng.choice(TL)
    ppl = rng.sample(NAMES, n)
    kinds = ["is"] * 3 + ["same"] if level == 1 else ["is", "is", "same", "count", "atleast", "both"]
    say = {}
    for p in ppl:
        o = [x for x in ppl if x != p]
        k = rng.choice(kinds)
        x, y = rng.sample(o, 2)
        say[p] = {"is": ("is", x, rng.random() < 0.4), "same": ("same", x, y, rng.random() < 0.5),
                  "count": ("count", rng.randint(1, n - 1)), "atleast": ("atleast", x, y), "both": ("both", x, y)}[k]
    if len({str(s) for s in say.values()}) < n:
        return None
    worlds = [dict(zip(ppl, v)) for v in itertools.product((True, False), repeat=n)]
    good = [w for w in worlds if all(_tl_true(say[p], w) == w[p] for p in ppl)]
    if len(good) != 1:
        return None
    sol = good[0]
    nm = lambda b: T if b else L
    txt = {p: _tl_text(say[p], T, L, n) for p in ppl}

    def propagate(known):
        known, lines = dict(known), []
        while True:
            moved = False
            for p in ppl:
                fits = [w for w in worlds if all(w[x] == b for x, b in known.items()) and _tl_true(say[p], w) == w[p]]
                if not fits:
                    truth = "" if p not in known else (f"{p} would be a {nm(known[p])}, but the statement \"{txt[p]}\" would be "
                                                       f"{'false' if known[p] else 'true'}.")
                    return None, lines + [truth or f"{p}'s statement \"{txt[p]}\" then fits neither type."]
                new = {x: fits[0][x] for x in ppl if x not in known and all(w[x] == fits[0][x] for w in fits)}
                if new:
                    res = join([f"{x} is a {nm(b)}" for x, b in new.items()])
                    if p in known:
                        lines.append(f"{p} is a {nm(known[p])}, so \"{txt[p]}\" is {'true' if known[p] else 'false'}: {res}.")
                    elif set(new) == {p}:
                        lines.append(f"\"{txt[p]}\" is {'true' if new[p] else 'false'}, so {res}.")
                    else:
                        lines.append(f"{p}'s statement \"{txt[p]}\" is only possible if {res}.")
                    known.update(new)
                    moved = True
            if not moved:
                return known, lines
    known, steps = propagate({})
    while known is not None and len(known) < n:
        best = None
        for p in ppl:
            if p in known:
                continue
            for b in (True, False):
                r, lines = propagate({**known, p: b})
                if r is None and (best is None or len(lines) < len(best[2])):
                    best = (p, b, lines)
        if not best:
            return None
        p, b, lines = best
        steps.append(f"Suppose {p} is a {nm(b)}. " + " ".join(lines) + f" Contradiction, so {p} is a {nm(not b)}.")
        known, more = propagate({**known, p: not b})
        steps += more
    if known != sol:
        return None
    steps.append("Final types: " + ", ".join(f"{p} {nm(sol[p])}" for p in ppl) + ".")
    head = f"{intro} You meet {join(ppl)}.\n" + "\n".join(f"{p} says, \"{txt[p]}.\"" for p in ppl) + "\n"
    lone = [b for b in (True, False) if sum(v == b for v in sol.values()) == 1]
    r = rng.random()
    if lone and r < 0.45:
        b = lone[0]
        who = next(p for p in ppl if sol[p] == b)
        return record("truth_liar", level, head + f"Who is the only {nm(b)}? {hint(rng, 'name')}", who, "name", steps)
    if r < 0.75:
        return record("truth_liar", level, head + f"How many of them are {T}s? {hint(rng, 'integer')}", sum(sol.values()), "integer", steps)
    x = rng.choice(ppl)
    return record("truth_liar", level, head + f"What is {x}? Choose one word from: {T}, {L}. {hint(rng, 'word')}", nm(sol[x]), "word", steps)


def check_truth(q):
    T, L, _ = next(t for t in TL if t[2] in q)
    ppl = re.split(r", | and ", re.search(r"You meet (.*?)\.\n", q).group(1))
    say = dict(re.findall(r"^(\w+) says, \"(.*?)\.\"$", q, re.M))
    assert set(say) == set(ppl)

    def truth(s, v):
        m = re.fullmatch(rf"(\w+) is a ({T}|{L})", s)
        if m:
            return v[m[1]] == (m[2] == T)
        m = re.fullmatch(r"(\w+) and (\w+) are (the same type|different types)", s)
        if m:
            return (v[m[1]] is v[m[2]]) == (m[3] == "the same type")
        m = re.fullmatch(rf"Exactly (\w+) of the \w+ of us (?:is a|are) {T}s?", s)
        if m:
            return list(v.values()).count(True) == WORDNUM.index(m[1])
        m = re.fullmatch(rf"At least one of (\w+) and (\w+) is a {L}", s)
        if m:
            return False in (v[m[1]], v[m[2]])
        m = re.fullmatch(rf"(\w+) and (\w+) are both {T}s", s)
        return v[m[1]] is True and v[m[2]] is True
    out = set()
    for bits in range(2 ** len(ppl)):
        v = {p: bool(bits >> i & 1) for i, p in enumerate(ppl)}
        if any(truth(say[p], v) != v[p] for p in ppl):
            continue
        if "How many" in q:
            out.add(str(sum(v.values())))
        elif "Who is the only" in q:
            b = f"only {T}?" in q
            w = [p for p in ppl if v[p] == b]
            out.add(w[0] if len(w) == 1 else "??")
        else:
            out.add(T if v[re.search(r"What is (\w+)\?", q)[1]] else L)
    return out


# ------------------------------------------------------------------ 4. input-output machines
def _ops(rng, k):
    out = []
    while len(out) < k:
        o = rng.choice(["add", "subtract", "multiply by", "divide by"])
        if out and o == out[-1][0]:
            continue
        out.append((o, rng.randint(2, 6) if "by" in o else rng.randint(2, 25)))
    return out


def _app(o, x):
    k, n = o
    if k == "divide by":
        return x // n if x % n == 0 else None
    return {"add": x + n, "subtract": x - n, "multiply by": x * n}[k]


SYM = {"add": "+", "subtract": "-", "multiply by": "x", "divide by": "/"}


def gen_machine(rng, level):
    sub = rng.choice({1: ["fwd", "infer"], 2: ["fwd", "back", "sort"], 3: ["back", "cond", "sort"], 4: ["cond", "alt"]}[level])
    if sub in ("fwd", "back"):
        ops, x = _ops(rng, level + 2), rng.randint(2, 40)
        vals = [x]
        for o in ops:
            v = _app(o, vals[-1])
            if v is None or not 0 < v < 2000:
                return None
            vals.append(v)
        lst = ", then ".join(f"{k} {n}" for k, n in ops)
        head = rng.choice(["A number machine carries out these steps in order: ", "A robot does the following to any number, in this order: ",
                           "Think of a number machine that will "]) + lst + "."
        if sub == "fwd":
            return record("machine", level, f"{head} The number {x} is put in. What number comes out? {hint(rng, 'integer')}", vals[-1],
                          "integer", [f"Start with {x}."] + [f"{a} {SYM[o[0]]} {o[1]} = {b}." for a, o, b in zip(vals, ops, vals[1:])])
        inv = {"add": "-", "subtract": "+", "multiply by": "/", "divide by": "x"}
        return record("machine", level, f"{head} The number that came out was {vals[-1]}. What number was put in? {hint(rng, 'integer')}",
                      x, "integer", [f"Work backwards from {vals[-1]}, undoing each step."] +
                      [f"Undo '{o[0]} {o[1]}': {b} {inv[o[0]]} {o[1]} = {a}." for a, o, b in list(zip(vals, ops, vals[1:]))[::-1]])
    if sub == "infer":
        a, b = rng.randint(2, 9), rng.choice([i for i in range(-9, 15) if i])
        xs = rng.sample(range(2, 15), 4)
        if a * min(xs) + b <= 0:
            return None
        ys = [a * x + b for x in xs]
        sg = f"+ {b}" if b > 0 else f"- {-b}"
        x1, x2, y1, y2 = xs[0], xs[1], ys[0], ys[1]
        q = ("A machine multiplies every number by one fixed whole number and then adds or subtracts another fixed whole number. "
             + ", ".join(f"{x} becomes {y}" for x, y in zip(xs[:3], ys)) + f". What does {xs[3]} become? {hint(rng, 'integer')}")
        d1, d2 = abs(y1 - y2), abs(x1 - x2)
        return record("machine", level, q, ys[3], "integer",
                      [f"Inputs {x1} and {x2} differ by {d2}, and the outputs {y1} and {y2} differ by {d1}, so the multiplier is {d1} / {d2} = {a}.",
                       f"{a} x {x1} = {a * x1}, and the output is {y1}, so the rule is: multiply by {a}, then {sg}.",
                       f"Check: {a} x {xs[2]} {sg} = {ys[2]}.", f"{a} x {xs[3]} {sg} = {ys[3]}."])
    if sub == "cond":
        d, add = rng.choice([2, 2, 3]), rng.randint(3, 15)
        if add % d == 0:      # otherwise the number could never become divisible
            return None
        x, rounds = rng.randint(15, 90), level + rng.randint(1, 2)
        vals, steps = [x], []
        for i in range(rounds):
            v = vals[-1]
            if v % d == 0:
                vals.append(v // d)
                steps.append(f"Round {i + 1}: {v} is divisible by {d}, so {v} / {d} = {v // d}.")
            else:
                vals.append(v + add)
                steps.append(f"Round {i + 1}: {v} is not divisible by {d}, so {v} + {add} = {v + add}.")
        if len({v % d == 0 for v in vals[:-1]}) == 1:  # both branches must be used
            return None
        q = (f"In each round, a machine looks at its number. If the number is divisible by {d}, it is divided by {d}; otherwise {add} is added. "
             f"The machine starts with {x}. What is the number after {rounds} rounds? {hint(rng, 'integer')}")
        return record("machine", level, q, vals[-1], "integer", steps)
    n = level + 4
    a = rng.sample(range(10, 99), n)
    s, alt = rng.randint(2, n - 2), sub == "alt"
    row, steps = a[:], ["Start: " + " ".join(map(str, a)) + "."]
    lo, hi = 0, n
    for i in range(1, s + 1):
        rest = row[lo:hi]
        if alt and i % 2 == 0:
            m = max(rest)
            row.remove(m)
            row.insert(hi - 1, m)
            hi -= 1
        else:
            m = min(rest)
            row.remove(m)
            row.insert(lo, m)
            lo += 1
        steps.append(f"Step {i}: move {m}: " + " ".join(map(str, row)) + ".")
    k = rng.randint(1, n)
    rule = ("In every odd step, the smallest number not yet moved goes to the left, directly after those already moved left. In every even step, "
            "the largest number not yet moved goes to the right, directly before those already moved right."
            if alt else "In each step, the smallest number not yet moved is taken out and placed at the left, directly after the numbers already moved.")
    q = (f"A sorting machine rearranges a row of numbers. {rule} The other numbers keep their order.\nInput: {' '.join(map(str, a))}\n"
         f"Which number is {ORD[k]} from the left after step {s}? {hint(rng, 'integer')}")
    return record("machine", level, q, row[k - 1], "integer", steps + [f"The {ORD[k]} number from the left is {row[k - 1]}."])


def check_machine(q):
    if "carries out" in q or "robot" in q or "Think of" in q:
        ops = re.findall(r"(add|subtract|multiply by|divide by) (\d+)", q.split(" The number ")[0])

        def f(x):
            x = F(x)
            for k, n in ops:
                n = int(n)
                x = x + n if k == "add" else x - n if k == "subtract" else x * n if k == "multiply by" else x / n
            return x
        m = re.search(r"The number (\d+) is put in", q)
        if m:
            return {str(f(int(m[1])))}
        t = int(re.search(r"came out was (\d+)", q)[1])
        return {str(x) for x in range(-500, 3000) if f(x) == t}
    if "becomes" in q:
        ps = [(int(a), int(b)) for a, b in re.findall(r"(\d+) becomes (\d+)", q)]
        t = int(re.search(r"What does (\d+) become", q)[1])
        return {str(a * t + b) for a in range(-60, 61) for b in range(-400, 401) if all(a * x + b == y for x, y in ps)}
    if "each round" in q:
        d, add, x, r = map(int, re.search(r"divided by (\d+); otherwise (\d+) is added\. The machine starts with (\d+)\. What is the number after (\d+)", q).groups())
        for _ in range(r):
            x = x + add if x % d else x // d
        return {str(x)}
    row = list(map(int, re.search(r"Input: ([\d ]+)\n", q)[1].split()))
    k, s = re.search(r"Which number is (\w+) from the left after step (\d+)", q).groups()
    left, mid, right = [], row, []
    for i in range(int(s)):
        if "odd step" in q and i % 2:
            right.insert(0, max(mid))
            mid = [x for x in mid if x != right[0]]
        else:
            left.append(min(mid))
            mid = [x for x in mid if x != left[-1]]
    return {str((left + mid + right)[ORD.index(k) - 1])}


# ------------------------------------------------------------------ 5. coded inequalities
MEAN = {">": "greater than", "<": "smaller than", ">=": "greater than or equal to", "<=": "smaller than or equal to", "=": "equal to"}
FLIP = {">": "<", "<": ">", ">=": "<=", "<=": ">=", "=": "="}


def gen_inequality(rng, level):
    n = {1: 3, 2: 4, 3: 4, 4: 5}[level]
    v = rng.sample("ABCDEFGHJKLMNPQRSTUVW", n)
    sym = dict(zip(MEAN, rng.sample("@#$%&*~^", 5)))
    down = rng.random() < 0.5
    rel = []
    for _ in range(n - 1):
        same = rng.random() < 0.8
        rel.append(rng.choice([">", ">=", ">", ">=", "="] if same == down else ["<", "<=", "<", "<=", "="]))
    st = []
    for i, r in enumerate(rel):
        st.append((v[i], r, v[i + 1]) if rng.random() < 0.6 else (v[i + 1], FLIP[r], v[i]))
    order = st[:]
    rng.shuffle(order)
    nc = 2 if level < 3 else 3 if level == 3 else 4
    cons = set()
    while len(cons) < nc:
        a, b = sorted(rng.sample(range(n), 2), key=lambda _: rng.random())
        if abs(a - b) == 1 and rng.random() < 0.7 and n > 2:
            continue
        cons.add((v[a], rng.choice([">", "<", ">=", "<=", "="] if rng.random() < 0.3 else [">", "<", ">=", "<="]), v[b]))
    cons = sorted(cons, key=lambda _: rng.random())
    steps = ["Decode: " + ", ".join(f"{a} {r} {b}" for a, r, b in order) + "."]
    chain = v[0] + "".join(f" {r} {v[i + 1]}" for i, r in enumerate(rel))
    steps.append(f"Join them: {chain}.")
    flags = []
    for i, (a, r, b) in enumerate(cons, 1):
        ia, ib = v.index(a), v.index(b)
        seg = rel[min(ia, ib):max(ia, ib)]
        if ia > ib:
            seg = [FLIP[x] for x in seg][::-1]
        s = set(seg)
        got = "=" if s <= {"="} else (">" if ">" in s else ">=") if s <= {">", ">=", "="} else ("<" if "<" in s else "<=") if s <= {"<", "<=", "="} else None
        ok = got is not None and (r == got or (r == ">=" and got in (">", "=")) or (r == "<=" and got in ("<", "=")))
        flags.append(ok)
        path = a + "".join(f" {x} {v[ia + (k + 1) * (1 if ib > ia else -1)]}" for k, x in enumerate(seg))
        if ok:
            steps.append(f"Conclusion {i} ({a} {r} {b}): {path}" + (f" gives {a} {got} {b}" if len(seg) > 1 or got != r else "") + ". It follows.")
        else:
            steps.append(f"Conclusion {i} ({a} {r} {b}): {path} " + (f"only gives {a} {got} {b}" if got else "fixes no order") + ". It does not follow.")
    mean = list(sym)
    rng.shuffle(mean)
    x, y = rng.choice([("X", "Y"), ("P", "Q")])
    q = ("In a code, symbols stand for comparisons between numbers.\n" + "\n".join(f"{x} {sym[m]} {y} means {x} is {MEAN[m]} {y}." for m in mean)
         + "\nStatements: " + ", ".join(f"{a} {sym[r]} {b}" for a, r, b in order) + ".\n"
         + "\n".join(f"Conclusion {i}: {a} {sym[r]} {b}" for i, (a, r, b) in enumerate(cons, 1))
         + "\nA conclusion follows only if it must be true whenever all the statements are true. ")
    if x in v or y in v:
        return None
    if nc == 2:
        a = pick_which(flags)
        return record("inequality", level, q + f"Which conclusions follow? Choose one word from: first, second, both, neither. {hint(rng, 'word')}",
                      a, "word", steps + [f"So the answer is {a}."])
    return record("inequality", level, q + f"How many of the conclusions follow? {hint(rng, 'integer')}", sum(flags), "integer",
                  steps + [f"Number that follow: {sum(flags)}."])


def check_inequality(q):
    inv = {t: m for m, t in MEAN.items()}
    code = {s: inv[t] for s, t in re.findall(r"^[XP] (\S) [YQ] means [XP] is (.*?) [YQ]\.$", q, re.M)}
    st = re.findall(r"(\w) (\S) (\w)", re.search(r"Statements: (.*)\.\n", q)[1])
    co = re.findall(r"^Conclusion \d: (\w) (\S) (\w)$", q, re.M)
    vs = sorted({x for a, _, b in st + co for x in (a, b)})
    op = {">": lambda a, b: a > b, "<": lambda a, b: a < b, ">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b, "=": lambda a, b: a == b}
    must = [True] * len(co)
    any_ = False
    for val in itertools.product(range(len(vs)), repeat=len(vs)):
        d = dict(zip(vs, val))
        if all(op[code[s]](d[a], d[b]) for a, s, b in st):
            any_ = True
            must = [m and op[code[s]](d[a], d[b]) for m, (a, s, b) in zip(must, co)]
    assert any_
    return {pick_which(must)} if "Choose one word" in q else {str(sum(must))}


# ------------------------------------------------------------------ 6. ages
def gen_ages(rng, level):
    A, B, C = rng.sample(NAMES, 3)
    a, b = rng.randint(6, 60), rng.randint(3, 40)
    if a <= b:
        return None
    la, lb = "a", "b"
    conds = [("diff", a - b), ("sum", a + b)]
    for t in range(1, 16):
        if (a + t) % (b + t) == 0 and 2 <= (a + t) // (b + t) <= 6:
            conds.append(("in", t, (a + t) // (b + t)))
        if b - t >= 1 and (a - t) % (b - t) == 0 and 2 <= (a - t) // (b - t) <= 9:
            conds.append(("ago", t, (a - t) // (b - t)))
    if a % b == 0 and 2 <= a // b <= 6:
        conds.append(("now", 0, a // b))
    g = math.gcd(a, b)
    if g > 1 and a // g <= 9 and b // g > 1:
        conds.append(("ratio", a // g, b // g))
    timed = [c for c in conds if c[0] in ("in", "ago", "now")]
    if level == 1:
        c1, c2 = rng.sample([c for c in conds if c[0] in ("diff", "sum", "now", "ratio")], 2)
    else:
        if not timed:
            return None
        c1 = rng.choice(timed)
        rest = [c for c in conds if c != c1 and c[0] != "ratio" and not (c[0] in ("in", "ago", "now") and c[2] == c1[2])]
        if level >= 3:
            rest = [c for c in rest if c in timed] or rest
        if not rest:
            return None
        c2 = rng.choice(rest)
    TIMES = {2: "twice", 3: "three times", 4: "four times", 5: "five times", 6: "six times", 7: "seven times", 8: "eight times", 9: "nine times"}
    yr = lambda t: "1 year" if t == 1 else f"{t} years"

    def say(c):
        return {"diff": lambda: f"{A} is {yr(c[1])} older than {B}.", "sum": lambda: f"The ages of {A} and {B} add up to {c[1]} years.",
                "in": lambda: f"In {yr(c[1])}, {A} will be {TIMES[c[2]]} as old as {B}.",
                "ago": lambda: f"{yr(c[1])[0].upper() + yr(c[1])[1:]} ago, {A} was {TIMES[c[2]]} as old as {B}.",
                "now": lambda: f"{A} is now {TIMES[c[2]]} as old as {B}.",
                "ratio": lambda: f"The ages of {A} and {B} are in the ratio {c[1]}:{c[2]}."}[c[0]]()

    def lin(c):  # a = m*b + k
        k = c[0]
        if k == "diff":
            return 1, c[1], f"a = b + {c[1]}"
        if k == "sum":
            return -1, c[1], f"a = {c[1]} - b"
        if k == "now":
            return c[2], 0, f"a = {c[2]}b"
        t, m = c[1], c[2]
        if k == "in":
            return m, (m - 1) * t, f"a + {t} = {m}(b + {t}), so a = {m}b + {(m - 1) * t}"
        return m, -(m - 1) * t, f"a - {t} = {m}(b - {t}), so a = {m}b - {(m - 1) * t}"
    steps = [f"Let a and b be the present ages of {A} and {B}."]
    if "ratio" in (c1[0], c2[0]):
        r, o = (c1, c2) if c1[0] == "ratio" else (c2, c1)
        if o[0] not in ("sum", "diff"):
            return None
        p, s = r[1], r[2]
        tot = p + s if o[0] == "sum" else p - s
        steps += [f"From the ratio, a = {p}x and b = {s}x.", f"{p}x {'+' if o[0] == 'sum' else '-'} {s}x = {tot}x = {o[1]}, so x = {g}.",
                  f"a = {p} x {g} = {a} and b = {s} x {g} = {b}."]
    else:
        l1, l2 = lin(c1), lin(c2)
        if l1[0] < l2[0]:
            l1, l2, = l2, l1
        if l1[0] == l2[0]:
            return None
        f = lambda m, k: {1: "b", -1: "-b"}.get(m, f"{m}b") + ("" if k == 0 else f" + {k}" if k > 0 else f" - {-k}") if m != -1 else f"{k} - b"
        dm, dk = l1[0] - l2[0], l2[1] - l1[1]
        steps += [f"First relation: {l1[2]}.", f"Second relation: {l2[2]}.",
                  f"So {f(*l1[:2])} = {f(*l2[:2])}, which gives {'' if dm == 1 else dm}b = {dk}, b = {b}.",
                  f"Then a = {f(*l2[:2]).replace('b', str(b), 1) if l2[0] in (1, -1) else str(l2[0]) + ' x ' + str(b) + ('' if l2[1] == 0 else f' + {l2[1]}' if l2[1] > 0 else f' - {-l2[1]}')} = {a}."]
    text = [say(c1), say(c2)]
    rng.shuffle(text)
    who, val = rng.choice([(A, a), (B, b)])
    if level >= 3:
        d = rng.randint(2, 12)
        base, bv = rng.choice([(A, a), (B, b)])
        if bv - d < 1:
            return None
        older = rng.random() < 0.5
        cval = bv + d if older else bv - d
        text.append(f"{C} is {yr(d)} {'older' if older else 'younger'} than {base}.")
        steps.append(f"{C} is {bv} {'+' if older else '-'} {d} = {cval}.")
        who, val = C, cval
        if level == 4 or rng.random() < 0.3:
            t = rng.randint(2, 10)
            tot = a + b + cval + 3 * t
            steps.append(f"Sum of the three ages now = {a + b + cval}. In {t} years each is {t} older: {a + b + cval} + {3 * t} = {tot}.")
            return record("ages", level, " ".join(text) + f" What will the sum of the ages of {A}, {B} and {C} be in {t} years? {hint(rng, 'integer')}",
                          tot, "integer", steps)
    return record("ages", level, " ".join(text) + rng.choice([f" How old is {who} now?", f" What is {who}'s present age in years?"]) + " "
                  + hint(rng, "integer"), val, "integer", steps)


def check_ages(q):
    T = dict(twice=2, **{f"{w} times": i for i, w in enumerate(WORDNUM) if i > 2})
    cs, ppl = [], []
    for s in re.findall(r"[^.?]+[.?]", q):
        s = s.strip()
        for pat, mk in [
            (r"(\w+) is (\d+) years? older than (\w+)\.", lambda m: (m[1], m[3], lambda a, b, d=int(m[2]): a == b + d)),
            (r"(\w+) is (\d+) years? younger than (\w+)\.", lambda m: (m[1], m[3], lambda a, b, d=int(m[2]): a == b - d)),
            (r"The ages of (\w+) and (\w+) add up to (\d+) years\.", lambda m: (m[1], m[2], lambda a, b, d=int(m[3]): a + b == d)),
            (r"In (\d+) years?, (\w+) will be (.+) as old as (\w+)\.", lambda m: (m[2], m[4], lambda a, b, t=int(m[1]), k=T[m[3]]: a + t == k * (b + t))),
            (r"(\d+) years? ago, (\w+) was (.+) as old as (\w+)\.", lambda m: (m[2], m[4], lambda a, b, t=int(m[1]), k=T[m[3]]: a - t == k * (b - t) and b > t)),
            (r"(\w+) is now (.+) as old as (\w+)\.", lambda m: (m[1], m[3], lambda a, b, k=T[m[2]]: a == k * b)),
            (r"The ages of (\w+) and (\w+) are in the ratio (\d+):(\d+)\.", lambda m: (m[1], m[2], lambda a, b, p=int(m[3]), r=int(m[4]): a * r == b * p)),
        ]:
            m = re.fullmatch(pat, s)
            if m:
                c = mk(m)
                cs.append(c)
                ppl += [x for x in c[:2] if x not in ppl]
                break
    out = set()
    R = range(1, 121)
    if len(ppl) == 2:
        worlds = [{ppl[0]: x, ppl[1]: y} for x in R for y in R if all(c[2]({ppl[0]: x, ppl[1]: y}[c[0]], {ppl[0]: x, ppl[1]: y}[c[1]]) for c in cs)]
    else:
        from collections import Counter
        main = Counter(frozenset(c[:2]) for c in cs).most_common(1)[0][0]
        x, y = sorted(main)
        z = next(p for p in ppl if p not in main)
        worlds = []
        for i in R:
            for j in R:
                w = {x: i, y: j}
                if all(c[2](w[c[0]], w[c[1]]) for c in cs if set(c[:2]) == main):
                    worlds += [dict(w, **{z: k}) for k in R if all(c[2](dict(w, **{z: k})[c[0]], dict(w, **{z: k})[c[1]]) for c in cs)]
    for w in worlds:
        m = re.search(r"sum of the ages of .* be in (\d+) years\?", q)
        if m:
            out.add(str(sum(w.values()) + 3 * int(m[1])))
        else:
            out.add(str(w[re.search(r"How old is (\w+) now|What is (\w+)'s present", q).group(1) or re.search(r"What is (\w+)'s", q)[1]]))
    return out


# ------------------------------------------------------------------ 7. time and work
JOBS = ["paint a hall", "build a wall", "type a report", "dig a trench", "repair a road", "harvest a field"]


def gen_work(rng, level):
    A, B, C = rng.sample(NAMES, 3)
    job = rng.choice(JOBS)
    a, b, c = rng.sample([4, 5, 6, 8, 9, 10, 12, 15, 16, 18, 20, 24, 25, 30, 36, 40], 3)
    sub = rng.choice({1: ["pair", "men", "eff"], 2: ["missing", "drain", "three"], 3: ["leave", "join", "drain"], 4: ["alternate", "leave3"]}[level])
    L = math.lcm(a, b)
    ra, rb = L // a, L // b
    hd = lambda k="decimal": hint(rng, k)
    unit = f"Let the job be {L} units (a common multiple of {a} and {b}). {A} does {L} / {a} = {ra} per day and {B} does {L} / {b} = {rb} per day."
    if sub == "pair":
        t = num(F(L, ra + rb))
        q = f"{A} can {job} in {a} days, and {B} can do the same job in {b} days. Working together, how many days will they take? {hd()}"
        steps = [unit, f"Together: {ra} + {rb} = {ra + rb} per day.", f"Time = {L} / {ra + rb} = {t} days."]
    elif sub == "men":
        m, d = rng.randint(4, 30), rng.randint(4, 30)
        divs = [k for k in range(2, 60) if m * d % k == 0 and k not in (m, d)]
        if not divs:
            return None
        k = rng.choice(divs)
        t = str(m * d // k)
        if rng.random() < 0.5:
            q = f"{m} workers can {job} in {d} days. At the same rate, how many days will {k} workers need for the same job? {hd('integer')}"
            steps = [f"Total work = {m} x {d} = {m * d} worker-days.", f"Days for {k} workers = {m * d} / {k} = {t}."]
        else:
            q = f"{m} workers can {job} in {d} days. At the same rate, how many workers are needed to do the same job in {k} days? {hd('integer')}"
            steps = [f"Total work = {m} x {d} = {m * d} worker-days.", f"Workers needed = {m * d} / {k} = {t}."]
        return record("work", level, q, t, "integer", steps)
    elif sub == "eff":
        k = rng.randint(2, 4)
        t0 = rng.randint(3, 20)
        ask_a = rng.random() < 0.5
        t = num(F(t0 * (k + 1), k if ask_a else 1))
        w = {2: "twice", 3: "three times", 4: "four times"}[k]
        q = (f"{A} works {w} as fast as {B}. Together they can {job} in {t0} days. How many days would {A if ask_a else B} need alone? {hd()}")
        steps = [f"Let {B} do 1 unit per day. Then {A} does {k} units per day.", f"Together: {k + 1} per day, so the job is {k + 1} x {t0} = {(k + 1) * t0} units.",
                 f"{A if ask_a else B} alone: {(k + 1) * t0} / {k if ask_a else 1} = {t} days."]
    elif sub == "missing":
        T = F(a * b, a + b)
        if T.denominator != 1:
            return None
        t = str(b)
        L2 = math.lcm(int(T), a)
        q = f"{A} and {B} together can {job} in {T} days. {A} alone needs {a} days. How many days does {B} need alone? {hd()}"
        steps = [f"Let the job be {L2} units. Together they do {L2} / {T} = {L2 // T} per day, and {A} does {L2} / {a} = {L2 // a} per day.",
                 f"{B} does {L2 // T} - {L2 // a} = {L2 // T - L2 // a} per day.", f"Time = {L2} / {L2 // T - L2 // a} = {t} days."]
    elif sub == "drain":
        r = F(1, a) + F(1, b) - F(1, c)
        if r <= 0:
            return None
        t = num(1 / r)
        L3 = math.lcm(a, b, c)
        x, y, z = L3 // a, L3 // b, L3 // c
        q = (f"One pipe fills an empty tank in {a} hours and a second pipe fills it in {b} hours. A drain empties the full tank in {c} hours. "
             f"If all three are open, how many hours does it take to fill the empty tank? {hd()}")
        steps = [f"Let the tank hold {L3} units. The pipes add {L3} / {a} = {x} and {L3} / {b} = {y} per hour, and the drain removes {L3} / {c} = {z} per hour.",
                 f"Net: {x} + {y} - {z} = {x + y - z} per hour.", f"Time = {L3} / {x + y - z} = {t} hours."]
    elif sub == "three":
        t = num(1 / (F(1, a) + F(1, b) + F(1, c)))
        L3 = math.lcm(a, b, c)
        x, y, z = L3 // a, L3 // b, L3 // c
        q = f"{A}, {B} and {C} can {job} in {a}, {b} and {c} days respectively, working alone. How many days will all three take together? {hd()}"
        steps = [f"Let the job be {L3} units. Daily work: {A} {x}, {B} {y}, {C} {z}.", f"Together: {x} + {y} + {z} = {x + y + z} per day.",
                 f"Time = {L3} / {x + y + z} = {t} days."]
    elif sub in ("leave", "leave3"):
        d = rng.randint(2, 6)
        rest = L - d * (ra + rb)
        if rest <= 0:
            return None
        t = num(F(rest, rb))
        q = (f"{A} can {job} in {a} days and {B} can do it in {b} days. They work together for {d} days, and then {A} leaves. "
             f"How many more days does {B} need to finish the job alone? {hd()}")
        steps = [unit, f"In {d} days together: {d} x ({ra} + {rb}) = {d * (ra + rb)} units.", f"Left: {L} - {d * (ra + rb)} = {rest} units.",
                 f"{B} needs {rest} / {rb} = {t} more days."]
        if sub == "leave3" and t:
            t = num(F(rest, rb) + d)
            q = q.replace(f"How many more days does {B} need to finish the job alone?", f"{B} finishes the job alone. How many days does the whole job take from start to finish?")
            steps.append(f"Whole job: {d} + {num(F(rest, rb))} = {t} days.")
    elif sub == "join":
        d = rng.randint(1, 6)
        rest = L - d * ra
        if rest <= 0:
            return None
        t = num(d + F(rest, ra + rb))
        q = (f"{A} can {job} in {a} days and {B} can do it in {b} days. {A} starts alone, and {B} joins after {d} {'day' if d == 1 else 'days'}. "
             f"How many days does the whole job take from start to finish? {hd()}")
        if t is None:
            return None
        steps = [unit, f"{A} alone for {d}: {d} x {ra} = {d * ra} units. Left: {L} - {d * ra} = {rest}.", f"Together: {rest} / ({ra} + {rb}) = {num(F(rest, ra + rb))} days.",
                 f"Total: {d} + {num(F(rest, ra + rb))} = {t} days."]
    else:
        two = ra + rb
        full = L // two
        rest = L - full * two
        x = F(0) if rest == 0 else (F(rest, ra) if rest <= ra else 1 + F(rest - ra, rb))
        t = num(2 * full + x)
        q = (f"{A} can {job} in {a} days and {B} can do it in {b} days. They work on alternate days, one person each day, with {A} working on the first day. "
             f"How many days does the job take? {hd()}")
        if t is None:
            return None
        steps = [unit, f"Every 2 days they do {ra} + {rb} = {two} units.", f"{full} such pairs of days ({2 * full} days) give {full * two} units, leaving {rest}.",
                 "" if rest == 0 else f"{A} does up to {ra} on the next day" + (f", so {rest} / {ra} = {num(x)} of a day." if rest <= ra else f", leaving {rest - ra}, and {B} needs {rest - ra} / {rb} = {num(x - 1)} of a day."),
                 f"Total = {t} days."]
    if t is None or F(t) > 200:
        return None
    return record("work", level, q, t, "decimal", steps)


def check_work(q):
    I = lambda pat: [int(x) for x in re.search(pat, q).groups()]
    if "One pipe" in q:
        a, b, c = I(r"in (\d+) hours and a second pipe fills it in (\d+) hours\. A drain empties the full tank in (\d+)")
        return {num(1 / (F(1, a) + F(1, b) - F(1, c)))}
    if "respectively" in q:
        return {num(1 / sum(F(1, x) for x in I(r"in (\d+), (\d+) and (\d+) days respectively")))}
    if "At the same rate" in q:
        m, d = I(r"^(\d+) workers can .*? in (\d+) days\.")
        m2 = re.search(r"how many days will (\d+) workers", q)
        k = int(m2[1]) if m2 else I(r"same job in (\d+) days")[0]
        return {str(x) for x in range(1, 2000) if x * k == m * d}
    if "as fast as" in q:
        A, w, B = re.search(r"(\w+) works (.*?) as fast as (\w+)\.", q).groups()
        k = {"twice": 2, "three times": 3, "four times": 4}[w]
        t = I(r" in (\d+) days\. How many")[0]
        rb = F(1, t) / (k + 1)
        return {num(1 / (rb * (k if f"would {A} need" in q else 1)))}
    if "together can" in q:
        t, a = I(r"in (\d+) days\. \w+ alone needs (\d+)")
        return {num(1 / (F(1, t) - F(1, a)))}
    a, b = I(r"in (\d+) days,? and \w+ can do (?:it|the same job) in (\d+) days")
    if "alternate" in q:
        done, day = F(0), 0
        while True:
            r = F(1, a) if day % 2 == 0 else F(1, b)
            if done + r >= 1:
                return {num(day + (1 - done) / r)}
            done += r
            day += 1
    if "joins after" in q:
        d = I(r"joins after (\d+)")[0]
        # solve x/a + (x-d)/b = 1 for the total time x
        return {num((1 + F(d, b)) / (F(1, a) + F(1, b)))}
    if "leaves" in q:
        d = I(r"together for (\d+) days")[0]
        tot = b * (1 - F(d, a))  # B works the whole time
        return {num(tot if "whole job" in q else tot - d)}
    return {num(1 / (F(1, a) + F(1, b)))}


# ------------------------------------------------------------------ 8. Venn counting
VENN = [("students", "study", ["Hindi", "French", "Tamil", "Sanskrit", "German"]), ("people", "drink", ["tea", "coffee", "juice", "milk"]),
        ("members", "play", ["chess", "tennis", "cricket", "hockey"]), ("households", "own", ["a car", "a bicycle", "a scooter"]),
        ("readers", "read", ["novels", "comics", "magazines", "poetry"])]


def gen_venn(rng, level):
    who, verb, things = rng.choice(VENN)
    X, Y, Z = rng.sample(things, 3)
    where = rng.choice(["In a group of", "In a survey of", "Out of"])
    end = "," if where != "Out of" else ""
    if level <= 2:
        oa, ob, ab, no = rng.randint(3, 40), rng.randint(3, 40), rng.randint(2, 25), rng.randint(1, 25)
        N, A, B = oa + ob + ab + no, oa + ab, ob + ab
        if level == 1:
            given = f"{where} {N} {who}, {A} {verb} {X}, {B} {verb} {Y}, and {ab} {verb} both."
            steps = [f"Only {X}: {A} - {ab} = {oa}.", f"Only {Y}: {B} - {ab} = {ob}."]
        else:
            given = f"{where} {N} {who}, {A} {verb} {X}, {B} {verb} {Y}, and {no} {verb} neither."
            steps = [f"At least one: {N} - {no} = {N - no}.", f"Both: {A} + {B} - {N - no} = {ab}."]
        opts = [("neither", f"How many {verb} neither {X} nor {Y}?", no, f"Neither: {N} - ({oa} + {ob} + {ab}) = {no}."),
                ("one", f"How many {verb} exactly one of the two?", oa + ob, f"Exactly one: {oa} + {ob} = {oa + ob}."),
                ("least", f"How many {verb} at least one of the two?", oa + ob + ab, f"At least one: {oa} + {ob} + {ab} = {oa + ob + ab}."),
                ("only", f"How many {verb} {X} but not {Y}?", oa, None)] if level == 1 else [
                ("both", f"How many {verb} both {X} and {Y}?", ab, None),
                ("only", f"How many {verb} {X} but not {Y}?", oa, f"Only {X}: {A} - {ab} = {oa}."),
                ("one", f"How many {verb} exactly one of the two?", oa + ob, f"Exactly one: {N - no} - {ab} = {oa + ob}.")]
        k, ask, ans, st = rng.choice(opts)
        return record("venn", level, f"{given} {ask} {hint(rng, 'integer')}", ans, "integer", (steps[:1] if k == "only" and level == 1 else steps) + ([st] if st else []))
    r = [rng.randint(1, 20) for _ in range(8)]
    a, b, c, ab, bc, ac, abc, no = r
    A, B, C, AB, BC, AC = a + ab + ac + abc, b + ab + bc + abc, c + bc + ac + abc, ab + abc, bc + abc, ac + abc
    N = sum(r)
    base = (f"{where} {N} {who}, {A} {verb} {X}, {B} {verb} {Y} and {C} {verb} {Z}. Of these, {AB} {verb} both {X} and {Y}, {BC} {verb} both {Y} and {Z}, "
            f"and {AC} {verb} both {X} and {Z}.")
    pre = [f"The counts for two items include those with all three, so subtract {abc}: {X} and {Y} only {ab}, {Y} and {Z} only {bc}, {X} and {Z} only {ac}."]
    if level == 3:
        given = base + f" {abc} {verb} all three."
        singles = [f"Only {X}: {A} - {ab} - {ac} - {abc} = {a}.", f"Only {Y}: {B} - {ab} - {bc} - {abc} = {b}.", f"Only {Z}: {C} - {bc} - {ac} - {abc} = {c}."]
        k = rng.randrange(4)
        if k == 0:
            ask, ans, steps = f"How many {verb} none of the three?", no, [f"At least one = {A} + {B} + {C} - {AB} - {BC} - {AC} + {abc} = {N - no}.", f"None: {N} - {N - no} = {no}."]
        elif k == 1:
            ask, ans, steps = f"How many {verb} exactly two of the three?", ab + bc + ac, pre + [f"Exactly two: {ab} + {bc} + {ac} = {ab + bc + ac}."]
        elif k == 2:
            ask, ans, steps = f"How many {verb} exactly one of the three?", a + b + c, pre + singles + [f"Exactly one: {a} + {b} + {c} = {a + b + c}."]
        else:
            ask, ans, steps = f"How many {verb} only {X}?", a, pre + singles[:1]
    else:
        given = base + f" {no} {verb} none of the three."
        s = A + B + C - AB - BC - AC
        steps = [f"At least one: {N} - {no} = {N - no}.", f"{A} + {B} + {C} - {AB} - {BC} - {AC} = {s}.", f"All three: {N - no} - {s} = {abc}."]
        if rng.random() < 0.5:
            ask, ans = f"How many {verb} all three?", abc
        else:
            ask, ans = f"How many {verb} exactly two of the three?", ab + bc + ac
            steps += pre + [f"Exactly two: {ab} + {bc} + {ac} = {ans}."]
    return record("venn", level, f"{given} {ask} {hint(rng, 'integer')}", ans, "integer", steps)


def check_venn(q):
    given, ask = re.match(r"(.*[.]) (How many .*?\?)", q).groups()
    n = list(map(int, re.findall(r"\d+", given)))
    out = set()
    if len(n) == 4:
        N, A, B, k = n
        for both in range(0, min(A, B) + 1):
            oa, ob, no = A - both, B - both, N - (A + B - both)
            if no < 0 or (("neither" in given and no != k) or ("both" in given and both != k)):
                continue
            out.add(str(no if "neither" in ask else oa + ob if "exactly one" in ask else oa + ob + both if "at least" in ask else both if "both" in ask else oa))
        return out
    N, A, B, C, AB, BC, AC, k = n
    for t in range(0, min(AB, BC, AC) + 1):
        reg = dict(a=A - AB - AC + t, b=B - AB - BC + t, c=C - AC - BC + t, ab=AB - t, bc=BC - t, ac=AC - t, abc=t)
        no = N - sum(reg.values())
        if min(reg.values()) < 0 or no < 0 or (no if "none of the three" in given else t) != k:
            continue
        out.add(str(no if "none" in ask else reg["a"] + reg["b"] + reg["c"] if "exactly one" in ask else reg["ab"] + reg["bc"] + reg["ac"] if "exactly two" in ask
                    else t if "all three" in ask else reg["a"]))
    return out


TRAIN_TYPES = {"ranking": (gen_ranking, check_ranking), "syllogism": (gen_syllogism, check_syllogism), "truth_liar": (gen_truth, check_truth),
               "machine": (gen_machine, check_machine), "inequality": (gen_inequality, check_inequality), "ages": (gen_ages, check_ages),
               "work": (gen_work, check_work), "venn": (gen_venn, check_venn)}
