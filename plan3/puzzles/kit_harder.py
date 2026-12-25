"""Harder-than-the-kit puzzles (level 4) for the kit's 8 families. TEST ONLY: used for the local "harder" split.
Same gen/check contract as train_types.py. No worked solutions."""
import datetime as dt
import itertools
import math
import re
from fractions import Fraction as F

import numpy as np

from common import NAMES, ORD, WORDNUM, join, num, ordn, record

INT, NAME, WORD = "Answer with just the integer.", "Answer with just the name.", "Answer with just the word."
DEC = "Answer with just the number, rounded to 2 decimal places if needed."
DIR = "Answer with just the direction (e.g. North, South-West)."


def R(fam, q, ans, at):
    return record(fam, 4, q, ans, at, [])


# ---------------------------------------------------------------- seating: 8 people, row or circle
_P8 = np.array(list(itertools.permutations(range(8))), dtype=np.int8)      # seat of each person
_C8 = _P8[_P8[:, 0] == 0]                                                  # circle: person 0 fixed


def _seat_mask(c, P, circ):
    k, a, b, d = c
    A, B = P[:, a].astype(int), P[:, b].astype(int)
    if k == "right":     # b sits d places to the right of a
        return (A + (-d if circ else d)) % 8 == B if circ else A + d == B
    if k == "nbr":
        return (abs(A - B) == 1) | (circ & (abs(A - B) == 7))
    if k == "notnbr":
        return ~((abs(A - B) == 1) | (circ & (abs(A - B) == 7)))
    if k == "gap":
        return abs(A - B) == d + 1
    if k == "end":
        return A == d
    raise ValueError(k)


def gen_seating(rng, level):
    circ = rng.random() < 0.5
    P = _C8 if circ else _P8
    ppl = rng.sample(NAMES, 8)
    s = P[rng.randrange(len(P))]
    at = {int(x): i for i, x in enumerate(s)}
    cand = []
    for a, b in itertools.permutations(range(8), 2):
        d = int((s[a] - s[b]) % 8) if circ else int(s[b] - s[a])   # clockwise seats seen from above; facing centre, right = anticlockwise
        if 1 <= d <= 3:
            cand.append(("right", a, b, d))
        near = abs(int(s[a]) - int(s[b])) in ((1, 7) if circ else (1,))
        if a < b:
            cand.append(("nbr" if near else "notnbr", a, b, 0))
            if not circ and abs(int(s[a] - s[b])) >= 3:
                cand.append(("gap", a, b, abs(int(s[a] - s[b])) - 1))
    if not circ:
        cand += [("end", at[p], at[p], p) for p in (0, 1, 6, 7)]
    w = {"right": 3, "nbr": 2, "notnbr": 0.5, "gap": 3, "end": 0.7}
    cand.sort(key=lambda c: rng.random() ** (1 / w[c[0]]), reverse=True)
    ok, cl = np.ones(len(P), bool), []
    for c in cand:
        m = ok & _seat_mask(c, P, circ)
        if m.sum() < ok.sum():
            cl.append(c)
            ok = m
        if ok.sum() == 1:
            break
    for c in cl[:]:
        rest = [x for x in cl if x != c]
        if np.logical_and.reduce([_seat_mask(x, P, circ) for x in rest]).sum() == 1:
            cl = rest
    if not 5 <= len(cl) <= 8:
        return None
    rng.shuffle(cl)

    def say(c):
        k, a, b, d = c
        a, b = ppl[a], ppl[b]
        if k == "right":
            o = "immediately" if d == 1 else ORD[d]
            if rng.random() < 0.5:
                return f"{b} sits {o} to the right of {a}."
            return f"{a} sits {o} to the left of {b}."
        if k == "gap":
            return f"There are exactly {WORDNUM[d]} people between {a} and {b}."
        if k == "end":
            return {0: f"{a} sits at the left end of the row.", 7: f"{a} sits at the right end of the row.",
                    1: f"{a} occupies the second seat from the left end.", 6: f"{a} occupies the second seat from the right end."}[d]
        return f"{a} is {'not ' if k == 'notnbr' else ''}an immediate neighbour of {b}."
    if circ:
        head = (f"Eight friends, {join(ppl)}, are sitting around a circular table, equally spaced and all facing the centre. Left and right are from each person's own "
                "point of view as they face the centre. 'Second to the left of X' means two seats away on X's left, with exactly one person in between (similarly for third, and for the right).")
        x, k, side = rng.randrange(8), rng.randint(2, 3), rng.choice(["left", "right"])
        ans = ppl[at[(int(s[x]) + (k if side == "left" else -k)) % 8]]
        ask = f"Who sits {ORD[k]} to the {side} of {ppl[x]}? {NAME}"
        at_ = "name"
    else:
        head = (f"Eight friends, {join(ppl)}, are sitting in a row of 8 seats, all facing {rng.choice(['north', 'south'])}. Left and right are from the point of view of the people "
                "seated, so the left end of the row is the end on their left.")
        if rng.random() < 0.7:
            k, side = rng.randint(1, 4), rng.choice(["left", "right"])
            ans = ppl[at[k - 1 if side == "left" else 8 - k]]
            ask, at_ = (f"Who sits {ORD[k]} from the {side} end? " if k > 1 else f"Who sits at the {side} end of the row? ") + NAME, "name"
        else:
            a, b = rng.sample(range(8), 2)
            ans, at_ = abs(int(s[a] - s[b])) - 1, "integer"
            ask = f"How many people sit between {ppl[a]} and {ppl[b]}? {INT}"
    return R("seating", head + "\n\n" + "\n".join(f"{i}. {say(c)}" for i, c in enumerate(cl, 1)) + "\n\n" + ask, ans, at_)


def check_seating(q):
    ppl = re.split(r", | and ", re.search(r"Eight friends, (.*?), are sitting", q)[1])
    circ = "circular" in q
    cs = []
    for ln in re.findall(r"^\d\. (.*)$", q, re.M):
        m = re.fullmatch(r"(\w+) sits (\w+) to the (left|right) of (\w+)\.", ln)
        if m:
            d = {"immediately": 1, "second": 2, "third": 3}[m[2]] * (1 if m[3] == "right" else -1)
            cs.append((m[1], m[4], lambda x, y, d=d: (x - y) % 8 == d % 8 if circ else x - y == d))
            continue
        m = re.fullmatch(r"There are exactly (\w+) people between (\w+) and (\w+)\.", ln)
        if m:
            cs.append((m[2], m[3], lambda x, y, d=WORDNUM.index(m[1]): abs(x - y) == d + 1))
            continue
        m = re.fullmatch(r"(\w+) is (not )?an immediate neighbour of (\w+)\.", ln)
        if m:
            cs.append((m[1], m[3], lambda x, y, neg=bool(m[2]): ((abs(x - y) == 1) or (circ and abs(x - y) == 7)) != neg))
            continue
        m = re.fullmatch(r"(\w+) (?:sits at|occupies) the (second seat from the )?(left|right) end(?: of the row)?\.", ln)
        p = (1 if m[2] else 0) if m[3] == "left" else (6 if m[2] else 7)
        cs.append((m[1], m[1], lambda x, y, p=p: x == p))
    # seats numbered left to right (row) / in the "to the right" direction (circle)
    order = sorted(ppl, key=lambda p: -sum(p in c[:2] for c in cs))
    sols = []

    def go(i, pos):
        if i == 8:
            sols.append(dict(pos))
            return
        for seat in ([0] if circ and i == 0 else range(8)):
            if seat in pos.values():
                continue
            pos[order[i]] = seat
            if all(f(pos[a], pos[b]) for a, b, f in cs if a in pos and b in pos):
                go(i + 1, pos)
            del pos[order[i]]
    go(0, {})
    ask, out = q.split("\n\n")[-1], set()
    for s in sols:
        inv = {v: k for k, v in s.items()}
        m = re.match(r"Who sits (\w+) to the (left|right) of (\w+)\?", ask)
        if m:
            d = ORD.index(m[1]) * (1 if m[2] == "right" else -1)
            out.add(inv[(s[m[3]] + d) % 8])
        elif "How many" in ask:
            a, b = re.search(r"between (\w+) and (\w+)\?", ask).groups()
            out.add(str(abs(s[a] - s[b]) - 1))
        else:
            k = next((ORD.index(w) for w in ORD[2:5] if f" {w} " in ask), 1)
            out.add(inv[k - 1 if "left end" in ask else 8 - k])
    return out


# ---------------------------------------------------------------- scheduling: 6 people, 6 days, 2 attributes
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
_P6 = np.array(list(itertools.permutations(range(6))), dtype=np.int8)
ROLES = ["Accountant", "Analyst", "Architect", "Designer", "Engineer", "Lawyer", "Editor", "Chemist"]
CITIES = ["Delhi", "Indore", "Jaipur", "Kochi", "Kolkata", "Mumbai", "Pune", "Chennai"]


def gen_sched(rng, level):
    G = [rng.sample(NAMES, 6), sorted(rng.sample(ROLES, 6)), sorted(rng.sample(CITIES, 6))]
    s = [_P6[rng.randrange(720)] for _ in range(3)]
    nm = lambda g, i: [f"{G[0][i]}'s interview", f"the {G[1][i]} interview", f"the interview in {G[2][i]}"][g]
    cand = []
    for g in range(3):
        for i in range(6):
            cand.append((0.35, "on", (g, i), None, int(s[g][i])))
            cand.append((0.7, "noton", (g, i), None, rng.choice([d for d in range(6) if d != s[g][i]])))
            for h in range(3):
                for j in range(6):
                    if (g, i) == (h, j):
                        continue
                    d = int(s[h][j] - s[g][i])
                    if d == 0 and g < h:
                        cand.append((1.2, "same", (g, i), (h, j), 0))
                    if d == 1:
                        cand.append((1.0, "next", (g, i), (h, j), 1))
                    if d >= 2:
                        cand.append((0.25, "before", (g, i), (h, j), 0))
                        cand.append((0.3, "gap", (g, i), (h, j), d - 1))
    cand.sort(key=lambda c: rng.random() ** (1 / c[0]), reverse=True)

    def mask(cl):
        U = [np.ones(720, bool) for _ in range(3)]
        M = {(0, 1): np.ones((720, 720), bool), (0, 2): np.ones((720, 720), bool), (1, 2): np.ones((720, 720), bool)}
        for _, k, a, b, d in cl:
            X = _P6[:, a[1]].astype(int)
            if b is None:
                U[a[0]] &= (X == d) if k == "on" else (X != d)
                continue
            Y = _P6[:, b[1]].astype(int)
            f = {"same": lambda p, r: p == r, "next": lambda p, r: r - p == 1, "before": lambda p, r: p < r, "gap": lambda p, r: abs(p - r) == d + 1}[k]
            if a[0] == b[0]:
                U[a[0]] &= f(X, Y)
            elif a[0] < b[0]:
                M[a[0], b[0]] &= f(X[:, None], Y[None, :])
            else:
                M[b[0], a[0]] &= f(X[None, :], Y[:, None])
        A, B, C = U
        return float(((M[0, 1][A][:, B].astype(np.float32) @ M[1, 2][B][:, C].astype(np.float32)) * M[0, 2][A][:, C]).sum())
    lo = 10
    cl = cand[:lo]
    while mask(cl) != 1:
        lo += 1
        cl = cand[:lo]
        if lo > 24:
            return None
    for c in cl[:]:
        rest = [x for x in cl if x is not c]
        if mask(rest) == 1:
            cl = rest
    if len(cl) > 15:
        return None
    rng.shuffle(cl)
    cap = lambda t: t[0].upper() + t[1:]

    def say(c):
        _, k, a, b, d = c
        x, y = nm(*a), nm(*b) if b else ""
        if k in ("on", "noton"):
            return f"{cap(x)} is {'not ' if k == 'noton' else ''}on {DAYS[d]}."
        if k == "same":
            return f"{cap(x)} is on the same day as {y}."
        if k == "next":
            return f"{cap(y)} is on the day immediately after {x}."
        if k == "before":
            return f"{cap(x)} is some time before {y}."
        return f"There {'is' if d == 1 else 'are'} exactly {WORDNUM[d]} {'day' if d == 1 else 'days'} between {x} and {y}."
    g, h = rng.sample(range(3), 2)
    i = rng.randrange(6)
    if rng.random() < 0.3:
        ans, at, ask = DAYS[int(s[g][i])], "day", f"On which day is {nm(g, i)}? Answer with just the day of the week."
    else:
        j = next(j for j in range(6) if s[h][j] == s[g][i])
        ans, at = G[h][j], "name" if h == 0 else "word"
        ask = [f"Who has {nm(g, i)}? {NAME}", f"Which role is {nm(g, i)} for? {WORD}", f"In which city is {nm(g, i)}? {WORD}"][h]
    q = (f"Six candidates, {join(G[0])}, each have one job interview this week, on six different days from Monday to Saturday (one interview per day). Each candidate interviews for a "
         f"different role: {join(G[1])}. Each interview takes place in a different city: {join(G[2])}.\nIn the clues, \"before\" means on any earlier day, not necessarily the adjacent one; "
         "\"immediately after\" means the very next day; \"exactly k days between\" counts the days strictly in between, in either order.\nClues:\n"
         + "\n".join(f"{n}. {say(c)}" for n, c in enumerate(cl, 1)) + "\n" + ask)
    return R("scheduling", q, ans, at)


def check_sched(q):
    ppl = re.split(r", | and ", re.search(r"Six candidates, (.*?), each have", q)[1])
    roles = re.split(r", | and ", re.search(r"different role: (.*?)\.", q)[1])
    cities = re.split(r", | and ", re.search(r"different city: (.*?)\.", q)[1])
    it = r"((?:\w+'s|[Tt]he \w+) interview|[Tt]he interview in \w+)"

    def key(t):
        m = re.fullmatch(r"(\w+)'s interview", t)
        return m[1] if m else re.fullmatch(r"[Tt]he (?:interview in )?(\w+)(?: interview)?", t)[1]
    cs = []
    for ln in re.findall(r"^\d+\. (.*)$", q, re.M):
        for pat, f in [(rf"{it} is on (\w+day)\.", None), (rf"{it} is not on (\w+day)\.", None), (rf"{it} is on the same day as {it}\.", lambda a, b, k: a == b),
                       (rf"{it} is on the day immediately after {it}\.", lambda a, b, k: a == b + 1), (rf"{it} is some time before {it}\.", lambda a, b, k: a < b)]:
            m = re.fullmatch(pat, ln)
            if m:
                a = key(m[1])
                if f is None:
                    d, neg = DAYS.index(m[2]), " not on " in ln
                    cs.append((a, a, lambda x, y, k, d=d, neg=neg: (x == d) != neg, 0))
                else:
                    cs.append((a, key(m[2]), f, 0))
                break
        else:
            m = re.fullmatch(rf"There (?:is|are) exactly (\w+) days? between {it} and {it}\.", ln)
            cs.append((key(m[2]), key(m[3]), lambda x, y, k: abs(x - y) == k + 1, WORDNUM.index(m[1])))
    grp = {x: g for g, xs in enumerate((ppl, roles, cities)) for x in xs}
    dom = {x: set(range(6)) for x in grp}
    sols = []

    def prune(dom):
        ch = True
        while ch:
            ch = False
            for a, b, f, k in cs:
                na = {x for x in dom[a] if (f(x, x, k) if a == b else any(f(x, y, k) for y in dom[b]))}
                nb = {y for y in dom[b] if (f(y, y, k) if a == b else any(f(x, y, k) for x in na))}
                if na != dom[a] or nb != dom[b]:
                    dom[a], dom[b], ch = na, nb if a != b else na, True
            for x in dom:
                if len(dom[x]) == 1:
                    for y in dom:
                        if y != x and grp[y] == grp[x] and dom[x] <= dom[y]:
                            dom[y] = dom[y] - dom[x]
                            ch = True
            if any(not v for v in dom.values()):
                return False
        return True

    def go(dom):
        if len(sols) > 3 or not prune(dom):
            return
        op = [x for x in dom if len(dom[x]) > 1]
        if not op:
            sols.append({x: next(iter(v)) for x, v in dom.items()})
            return
        x = min(op, key=lambda y: len(dom[y]))
        for v in dom[x]:
            go({**{k: set(w) for k, w in dom.items()}, x: {v}})
    go(dom)
    ask, out = q.split("\n")[-1], set()
    for s in sols:
        t = key(re.search(it, ask)[1])
        if ask.startswith("On which day"):
            out.add(DAYS[s[t]])
        else:
            xs = ppl if ask.startswith("Who") else roles if "role" in ask else cities
            out.add(next(x for x in xs if s[x] == s[t]))
    return out


# ---------------------------------------------------------------- direction: longer walks and turns
D8 = ["North", "North-East", "East", "South-East", "South", "South-West", "West", "North-West"]


def _compass(x, y):
    return D8[{(0, 1): 0, (1, 1): 1, (1, 0): 2, (1, -1): 3, (0, -1): 4, (-1, -1): 5, (-1, 0): 6, (-1, 1): 7}[((x > 0) - (x < 0), (y > 0) - (y < 0))]]


def gen_direction(rng, level):
    n = rng.sample(NAMES, 2)
    if rng.random() < 0.3:
        d = rng.randrange(8)
        s, h = [f"{n[0]} is standing and facing {D8[d]}."], d
        for _ in range(rng.randint(7, 9)):
            t, cw = rng.choice([45, 90, 135, 180, 225, 270]), rng.random() < 0.5
            h = (h + (t if cw else -t) // 45) % 8
            s.append(f"{n[0]} turns {t} degrees {'clockwise' if cw else 'anticlockwise'}.")
        return R("direction", " ".join(s) + f" Which direction is {n[0]} facing now? {DIR}", D8[h], "direction")

    def walk(p, k):
        x = y = 0
        h = rng.randrange(4)
        L = rng.randint(2, 15)
        out = [f"{p} walks {L} km towards the {D8[2 * h]}."]
        for i in range(k):
            x, y = x + L * [0, 1, 0, -1][h], y + L * [1, 0, -1, 0][h]
            if i == k - 1:
                break
            t = rng.choices(["right", "left", "around"], [5, 5, 1])[0]
            h, L = (h + {"right": 1, "left": 3, "around": 2}[t]) % 4, rng.randint(2, 15)
            out.append(f"Then {p} turns {t} and walks {L} km.")
        return " ".join(out), x, y
    two = rng.random() < 0.4
    a, x, y = walk(n[0], rng.randint(5, 6) if two else rng.randint(8, 10))
    if two:
        b, u, v = walk(n[1], rng.randint(4, 5))
        x, y = u - x, v - y
        head = f"{n[0]} and {n[1]} both start from the bus stop. {a} {b}"
        q1, q2 = f"At the end, in which direction is {n[1]} from {n[0]}? ", f"At the end, what is the straight-line distance (in km) between {n[0]} and {n[1]}? "
    else:
        head = f"{n[0]} starts from home. {a}"
        q1, q2 = f"In which direction is {n[0]}'s final position from home? ", f"What is the straight-line distance (in km) between {n[0]}'s final position and home? "
    if (x, y) == (0, 0):
        return None
    r = math.isqrt(x * x + y * y)
    if r * r == x * x + y * y:
        return R("direction", f"{head} {q2}{INT}", r, "integer")
    if rng.random() < 0.75:
        return None  # keep distance questions common enough
    return R("direction", f"{head} {q1}{DIR}", _compass(x, y), "direction")


def check_direction(q):
    m = re.search(r"facing ([\w-]+)\.", q)
    if m and "turns" in q and "walks" not in q:
        a = 45 * D8.index(m[1]) + sum(int(d) * (1 if c == "clockwise" else -1) for d, c in re.findall(r"turns (\d+) degrees (\w+)", q))
        return {D8[a % 360 // 45]}
    pos = {}
    h = {}
    for p, t, l, d in re.findall(r"(\w+) (?:turns (\w+) and )?walks (\d+) km(?: towards the (\w+))?", q):
        h[p] = {"North": 1j, "East": 1, "South": -1j, "West": -1}[d] if d else h[p] * {"left": 1j, "right": -1j, "around": -1}[t]
        pos[p] = pos.get(p, 0) + int(l) * h[p]
    ks = list(pos)
    if len(ks) == 2:
        m = re.search(r"in which direction is (\w+) from (\w+)\?", q)
        z = pos[m[1]] - pos[m[2]] if m else pos[ks[0]] - pos[ks[1]]
    else:
        z = pos[ks[0]]
    return {str(round(abs(z)))} if "distance" in q else {_compass(round(z.real), round(z.imag))}


# ---------------------------------------------------------------- coding: two-step letter rules and number codes
WORDS = ("ORANGE PLANET GARDEN SILVER BRIDGE WINTER MARKET TEMPLE FOREST CASTLE MONSOON PICTURE JOURNEY LIBRARY COMPASS KITCHEN VILLAGE DIAMOND HARVEST BLANKET "
         "LANTERN TROPHY MIRROR POCKET JUNGLE").split()
_sh = lambda ch, k: chr((ord(ch) - 65 + k) % 26 + 65)


def _enc(w, rule):
    rev, a, b = rule
    w = w[::-1] if rev else w
    return "".join(_sh(ch, a if i % 2 == 0 else b) for i, ch in enumerate(w))


def gen_coding(rng, level):
    w1, w2, w3 = rng.sample(WORDS, 3)
    if rng.random() < 0.3:
        m, c = rng.randint(2, 5), rng.randint(-9, 12)
        f = lambda w: m * sum(ord(x) - 64 for x in w) + c * len(w)
        return R("coding", "A number code assigns one number to every word, worked out from the letters of the word. Each letter's alphabet position (A = 1, ..., Z = 26) is multiplied by one fixed whole "
                 f"number and then another fixed whole number is added; the results for all letters are added up. {w1} = {f(w1)} and {w2} = {f(w2)}. Find the code for {w3}. {INT}", f(w3), "integer") \
            if len(w1) * sum(ord(x) - 64 for x in w2) != len(w2) * sum(ord(x) - 64 for x in w1) else None
    rule = (rng.random() < 0.7, rng.choice([-4, -3, -2, -1, 1, 2, 3, 4, 5]), rng.choice([-4, -3, -2, -1, 1, 2, 3, 4, 5]))
    head = (f"A secret code changes each word by one fixed rule. Letters are counted in alphabetical order with wrap-around (after Z comes A, and before A comes Z). "
            f"{w1} is written as {_enc(w1, rule)} and {w2} is written as {_enc(w2, rule)}. ")
    if rng.random() < 0.5:
        return R("coding", head + f"How is {w3} written in that code? Answer with just the term, no spaces.", _enc(w3, rule), "sequence")
    return R("coding", head + f"Which word is written as {_enc(w3, rule)} in that code? Answer with just the word in capital letters.", w3, "word")


def check_coding(q):
    if "number code" in q:
        a, b = re.findall(r"([A-Z]{4,}) = (-?\d+)", q)
        t = re.search(r"code for ([A-Z]+)\.", q)[1]
        s = lambda w: sum("ABCDEFGHIJKLMNOPQRSTUVWXYZ".index(c) + 1 for c in w)
        return {str(m * s(t) + c * len(t)) for m in range(-60, 61) for c in range(-600, 601) if all(m * s(w) + c * len(w) == int(v) for w, v in (a, b))}
    ex = re.findall(r"([A-Z]{4,}) is written as ([A-Z]+)", q)
    # rule family: optional reversal, then a shift that depends on odd/even place, or on vowel/consonant
    AZ, out = "ABCDEFGHIJKLMNOPQRSTUVWXYZ", set()
    t = re.search(r"How is ([A-Z]+) written", q)
    g = None if t else re.search(r"Which word is written as ([A-Z]+)", q)[1]
    for rev in (0, 1):
        for a in range(26):
            for b in range(26):
                def enc(w):
                    w = w[::-1] if rev else w
                    return "".join(AZ[(AZ.index(c) + (b if i % 2 else a)) % 26] for i, c in enumerate(w))
                if all(enc(x) == y for x, y in ex):
                    if t:
                        out.add(enc(t[1]))
                    else:
                        d = "".join(AZ[(AZ.index(c) - (b if i % 2 else a)) % 26] for i, c in enumerate(g))
                        out.add(d[::-1] if rev else d)
    return out


# ---------------------------------------------------------------- series: interleaved, alternating and third-difference rules
def _fits(s):
    """Every next term predicted by the rule family (used by the checker)."""
    out = set()
    d = list(s)
    for order in range(1, 5):
        d = [b - a for a, b in zip(d, d[1:])]
        if len(d) >= 2 and len(set(d)) == 1:
            t, nxt = [list(s)], 0
            while len(t) < order + 1:
                t.append([b - a for a, b in zip(t[-1], t[-1][1:])])
            out.add(sum(r[-1] for r in t))
            break
    for a in range(-6, 7):
        cs = {y - a * x for x, y in zip(s, s[1:])}
        if len(cs) == 1 and a not in (0, 1):
            out.add(a * s[-1] + cs.pop())
    for a in range(2, 6):   # x a, then + b, alternating (either first)
        for st in (0, 1):
            m = [(x, y) for i, (x, y) in enumerate(zip(s, s[1:])) if i % 2 == st]
            p = [(x, y) for i, (x, y) in enumerate(zip(s, s[1:])) if i % 2 != st]
            if all(y == a * x for x, y in m) and len({y - x for x, y in p}) == 1:
                out.add(a * s[-1] if (len(s) - 1) % 2 == st else s[-1] + p[0][1] - p[0][0])
    return out


def gen_series(rng, level):
    k = rng.randrange(3)
    if k == 0:
        a, b, da, m = rng.randint(1, 30), rng.randint(1, 9), rng.randint(2, 12), rng.randint(2, 3)
        add = rng.randint(-1, 4)
        A, B = [a + da * i for i in range(5)], [b]
        while len(B) < 5:
            B.append(B[-1] * m + add)
        s = [x for p in zip(A, B) for x in p]
        s = s[:9] if rng.random() < 0.5 else s[:10]
    elif k == 1:
        m, b, x = rng.randint(2, 3), rng.choice([i for i in range(-6, 10) if i]), rng.randint(2, 12)
        s = [x]
        for i in range(8):
            s.append(s[-1] * m if i % 2 == 0 else s[-1] + b)
    else:
        c, d2, d1, x = rng.randint(1, 4), rng.randint(1, 6), rng.randint(1, 9), rng.randint(1, 20)
        s = [x]
        for _ in range(7):
            s.append(s[-1] + d1)
            d1, d2 = d1 + d2, d2 + c
    if max(map(abs, s)) > 9999 or min(s) < -200:
        return None
    r = R("series", f"What comes next in the series {', '.join(map(str, s[:-1]))}, ...? {INT}", s[-1], "integer")
    return r if check_series(r["question"]) == {r["answer"]} else None


def check_series(q):
    s = list(map(int, re.search(r"series (.*?), \.\.\.", q)[1].split(", ")))
    out = _fits(s)
    tail = s[len(s) % 2::2]
    oth = s[1 - len(s) % 2::2]
    if not out and _fits(tail) and _fits(oth):
        out = _fits(tail)
    return {str(x) for x in out}


# ---------------------------------------------------------------- calendar
MON = "January February March April May June July August September October November December".split()
WD = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
_fd = lambda d: f"{d.day} {MON[d.month - 1]} {d.year}"


def gen_calendar(rng, level):
    k = rng.randrange(3)
    rd = lambda: dt.date(rng.randint(1900, 2095), 1, 1) + dt.timedelta(rng.randrange(365))
    if k == 0:
        a, b, n = rd(), rd(), rng.randint(40, 400)
        fwd = rng.random() < 0.5
        c = b + dt.timedelta(n if fwd else -n)
        return R("calendar", f"{_fd(a)} is a {WD[a.weekday()]}. On which day of the week does the date exactly {n} days {'after' if fwd else 'before'} {_fd(b)} fall? "
                 "Use the Gregorian calendar. Answer with just the day of the week.", WD[c.weekday()], "day")
    if k == 1:
        a, n, w = rd(), rng.randint(60, 300), rng.randrange(7)
        b = a + dt.timedelta(n)
        cnt = sum((a + dt.timedelta(i)).weekday() == w for i in range(n + 1))
        return R("calendar", f"{_fd(a)} is a {WD[a.weekday()]}. How many {WD[w]}s are there from {_fd(a)} to {_fd(b)}, counting both of these dates? {INT}", cnt, "integer")
    g, fast, hrs = rng.choice([2, 3, 4, 5, 6, 8, 10, 12]), rng.random() < 0.5, rng.choice([20, 25, 26, 30, 35, 40, 45, 50])
    st = dt.datetime(2024, 1, 1, rng.randint(5, 20), rng.choice([0, 15, 30, 45]))
    e = st + dt.timedelta(hours=hrs)
    f = e + dt.timedelta(minutes=g * hrs * (1 if fast else -1))
    if e.date() == st.date():
        return None
    return R("calendar", f"A wall clock is set to the correct time at {st:%H:%M} on Monday. It {'gains' if fast else 'loses'} {g} minutes every hour (of correct time). "
             f"What time does the clock show when the correct time is {e:%H:%M} on {WD[e.weekday()]} of the same week? Answer in 24-hour HH:MM format.", f"{f:%H:%M}", "time")


def check_calendar(q):
    def jd(s):  # days since a fixed point, computed without datetime
        d, m, y = s.split()
        d, m, y = int(d), MON.index(m) + 1, int(y)
        a = (14 - m) // 12
        y2, m2 = y + 4800 - a, m + 12 * a - 3
        return d + (153 * m2 + 2) // 5 + 365 * y2 + y2 // 4 - y2 // 100 + y2 // 400 - 32045
    ds = re.findall(r"\d+ (?:" + "|".join(MON) + r") \d{4}", q)
    if "wall clock" in q:
        h, m, H, M, day = re.search(r"at (\d\d):(\d\d) on Monday.*correct time is (\d\d):(\d\d) on (\w+)", q).groups()
        a, b = int(h) * 60 + int(m), 1440 * WD.index(day) + int(H) * 60 + int(M)
        s, g = re.search(r"(gains|loses) (\d+) minutes", q).groups()
        t = F(b - a, 60) * int(g) * (1 if s == "gains" else -1) + b
        assert t.denominator == 1
        return {f"{int(t) % 1440 // 60:02d}:{int(t) % 60:02d}"}
    w0 = WD.index(re.search(r"is a (\w+day)\.", q)[1])
    if "How many" in q:
        t = WD.index(re.search(r"How many (\w+day)s", q)[1])
        return {str(sum((w0 + i) % 7 == t for i in range(jd(ds[2]) - jd(ds[1]) + 1)))}
    n, s = re.search(r"exactly (\d+) days (after|before)", q).groups()
    return {WD[(w0 + jd(ds[1]) - jd(ds[0]) + int(n) * (1 if s == "after" else -1)) % 7]}


# ---------------------------------------------------------------- arithmetic: three-step word problems
def gen_arith(rng, level):
    A, B, C = rng.sample(NAMES, 3)
    k = rng.randrange(4)
    if k == 0:
        cp, up, disc, tax = rng.randrange(400, 9000, 100), rng.choice([20, 25, 30, 40, 50, 60]), rng.choice([5, 10, 15, 20]), rng.choice([5, 10, 12, 18])
        t = num(F(cp) * (100 + up) / 100 * (100 - disc) / 100 * (100 + tax) / 100)
        q = f"A shopkeeper buys a table for ₹{cp:,} and marks it {up}% above cost. {A} gets a discount of {disc}% on the marked price and then pays {tax}% tax on the discounted price. How many rupees does {A} pay in total? {DEC}"
    elif k == 1:
        n, av, r1, r2 = rng.randint(8, 30), rng.randint(25, 60), rng.randint(0, 120), rng.randint(0, 120)
        t = num(F(n * av + r1 + r2, n + 2))
        q = f"{A} has a batting average of {av} after {n} innings (out every time). In the next two innings {A} is out for {r1} and {r2}. What is {A}'s new batting average? {DEC}"
    elif k == 2:
        p, r1, t1, r2, t2 = rng.randrange(2000, 60000, 500), rng.randint(4, 9), rng.randint(2, 4), rng.randint(5, 12), rng.randint(2, 4)
        t = num(F(p) * (100 + r1 * t1 + r2 * t2) / 100)
        q = f"{A} deposits ₹{p:,} at simple interest. The rate is {r1}% per annum for the first {t1} years and {r2}% per annum for the next {t2} years. What is the total amount in rupees at the end? {DEC}"
    else:
        o1, r1, o2, r2, ov = rng.randint(6, 10), F(rng.randint(40, 80), 10), rng.randint(15, 25), F(rng.randint(35, 70), 10), 50
        tar = rng.randint(230, 320)
        t = num((tar - o1 * r1 - o2 * r2) / (ov - o1 - o2))
        if (o1 * r1).denominator != 1 or (o2 * r2).denominator != 1 or t is None or not 1 < F(t) < 15:
            return None
        q = (f"Chasing {tar} runs to win a 50-over match, a team scores at {num(r1)} runs per over for the first {o1} overs and {num(r2)} runs per over for the next {o2} overs. "
             f"What run rate per over is needed in the remaining overs to reach exactly {tar}? {DEC}")
    return None if t is None else R("arith", q, t, "decimal")


def check_arith(q):
    n = [F(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", q.split("? Answer")[0])]
    if "shopkeeper" in q:
        m = n[0] + n[0] * n[1] / 100
        p = m - m * n[2] / 100
        return {num(p + p * n[3] / 100)}
    if "batting" in q:
        return {num((n[0] * n[1] + n[2] + n[3]) / (n[1] + 2))}
    if "deposits" in q:
        return {num(n[0] + n[0] * n[1] * n[2] / 100 + n[0] * n[3] * n[4] / 100)}
    tar, _, r1, o1, r2, o2 = n[:6]
    return {num((tar - r1 * o1 - r2 * o2) / (50 - o1 - o2))}


# ---------------------------------------------------------------- blood relations: long chains
RELS = ("father, mother, son, daughter, brother, sister, grandfather, grandmother, grandson, granddaughter, uncle, aunt, nephew, niece, husband, wife, cousin, father-in-law, mother-in-law, "
        "son-in-law, daughter-in-law, brother-in-law, sister-in-law")
ASSUME = "Assume every marriage is between a man and a woman, nobody has married more than once, there are no step- or half-relations, and there are no family links other than those implied by the statements."
MEN = "Aarav Aditya Arjun Dev Farhan Gaurav Harsh Imran Kabir Karthik Manav Nikhil Omkar Pranav Rahul Ravi Rohan Suresh Tarun Varun Vikram Yash".split()
WOMEN = "Aditi Ananya Asha Bhavna Divya Fatima Harini Isha Kavya Lakshmi Leela Meera Neha Nisha Pooja Priya Riya Shreya Sneha Swati Tanvi Zoya".split()
GEND = {"parent": ("father", "mother"), "child": ("son", "daughter"), "sib": ("brother", "sister"), "spouse": ("husband", "wife")}


def gen_blood(rng, level):
    pools = {True: iter(rng.sample(MEN, len(MEN))), False: iter(rng.sample(WOMEN, len(WOMEN)))}  # like the kit, names suit the roles
    P = {}  # name -> [male, father, mother, spouse]

    def new(male, fa=None, mo=None):
        x = next(pools[male])
        P[x] = [male, fa, mo, None]
        return x

    def marry(x):
        s = new(not P[x][0])
        P[x][3], P[s][3] = s, x
        return s

    def kids(x, k):
        s = P[x][3]
        f, m = (x, s) if P[x][0] else (s, x)
        return [new(rng.random() < 0.5, f, m) for _ in range(k)]
    root = new(True)
    marry(root)
    g1 = kids(root, 3)
    for x in rng.sample(g1, 2):
        marry(x)
        g2 = kids(x, 2)
        y = rng.choice(g2)
        marry(y)
        kids(y, rng.randint(1, 2))
    par = lambda x: {p for p in P[x][1:3] if p}
    sibs = lambda x: {y for y in P if y != x and par(x) and par(y) == par(x)}

    def edge(x, y):
        return "parent" if x in par(y) else "child" if y in par(x) else "sib" if y in sibs(x) else "spouse" if P[x][3] == y else None

    def rel(x, y):  # what x is to y
        ch = lambda z: {w for w in P if z in par(w)}
        up = lambda s: {p for z in s for p in par(z)}
        sp = {P[y][3]} - {None}
        for r, st in [("parent", par(y)), ("child", ch(y)), ("sib", sibs(y)), ("spouse", sp), ("gp", up(par(y))), ("gc", {w for c in ch(y) for w in ch(c)}),
                      ("au", {s for p in par(y) for s in sibs(p)}), ("nn", {c for s in sibs(y) for c in ch(s)}), ("cousin", {c for p in par(y) for s in sibs(p) for c in ch(s)}),
                      ("pil", {p for s in sp for p in par(s)}), ("cil", {P[c][3] for c in ch(y)} - {None}), ("sil", {z for s in sp for z in sibs(s)} | ({P[s][3] for s in sibs(y)} - {None}))]:
            if x in st:
                g = {"gp": ("grandfather", "grandmother"), "gc": ("grandson", "granddaughter"), "au": ("uncle", "aunt"), "nn": ("nephew", "niece"), "cousin": ("cousin", "cousin"),
                     "pil": ("father-in-law", "mother-in-law"), "cil": ("son-in-law", "daughter-in-law"), "sil": ("brother-in-law", "sister-in-law"), **GEND}[r]
                return g[0 if P[x][0] else 1]
        return None
    a = rng.choice(list(P))
    path = [a]
    want = rng.randint(5, 6)
    while len(path) <= want:
        nx = [y for y in P if y not in path and edge(path[-1], y)]
        if not nx:
            return None
        path.append(rng.choice(nx))
    b = path[-1]
    ans = rel(a, b)
    if ans is None or ans in ("father", "mother", "son", "daughter", "husband", "wife"):
        return None
    st, sexed = [], set()
    for x, y in zip(path, path[1:]):
        if rng.random() < 0.5:
            x, y = y, x
        w = GEND[edge(x, y)][0 if P[x][0] else 1]
        sexed.add(x)
        st.append(rng.choice([f"{x} is {y}'s {w}.", f"{x} is the {w} of {y}."]))
    rng.shuffle(st)
    if a not in sexed:
        st.append(f"{a} is {'male' if P[a][0] else 'female'}.")
    return R("blood", f"Read the following facts about a family. {' '.join(st)} {ASSUME} How is {a} related to {b}? Complete the sentence \"{a} is {b}'s ____.\" Choose one word from: {RELS}. {WORD}", ans, "word")


def check_blood(q):
    facts = q.split(" Assume every")[0]
    male, up, uni, n = {}, {}, {}, itertools.count()
    W = {w: (k, i == 0) for k, v in GEND.items() for i, w in enumerate(v)}

    def find(c):
        while up[c] != c:
            c = up[c]
        return c

    def node(d, x):
        if x not in d:
            d[x] = next(n)
            up[d[x]] = d[x]
        return find(d[x])
    born, wed = {}, {}   # couple each person was born to / belongs to
    for x, w, y in [(a, b, c) for a, c, b in re.findall(r"(\w+) is (\w+)'s (\w+)\.", facts)] + re.findall(r"(\w+) is the (\w+) of (\w+)\.", facts):
        k, m = W[w]
        male[x] = m
        p, r = {"parent": (node(wed, x), node(born, y)), "child": (node(born, x), node(wed, y)), "sib": (node(born, x), node(born, y)), "spouse": (node(wed, x), node(wed, y))}[k]
        up[find(p)] = find(r)
    for x, s in re.findall(r"(\w+) is (male|female)\.", facts):
        male[x] = s == "male"
    ppl = set(born) | set(wed)
    B = lambda x: find(born[x]) if x in born else ("b", x)
    M = lambda x: find(wed[x]) if x in wed else ("w", x)
    # facts about unnamed couples: people whose couple node equals another's birth node are the parents
    a, b = re.search(r"How is (\w+) related to (\w+)\?", q).groups()
    out = set()
    inC = lambda c: {x for x in ppl if M(x) == c}       # named members of a couple
    kidsC = lambda c: {x for x in ppl if B(x) == c}     # named children of a couple
    g = lambda m, f: out.add(m if male[a] else f)
    if B(a) == B(b):
        g("brother", "sister")
    if any(B(p) == M(a) for p in inC(B(b))):
        g("grandfather", "grandmother")
    if any(M(p) == B(a) and B(p) == M(b) for p in ppl):
        g("grandson", "granddaughter")
    if any(B(p) == B(a) and p != a for p in inC(B(b))):
        g("uncle", "aunt")
    if any(B(p) == B(b) and p != b for p in inC(B(a))):
        g("nephew", "niece")
    if any(B(p) == B(r) and p != r for p in inC(B(a)) for r in inC(B(b))):
        out.add("cousin")
    if any(s != b and B(s) == M(a) for s in inC(M(b))):
        g("father-in-law", "mother-in-law")
    if any(s != a and B(s) == M(b) for s in inC(M(a))):
        g("son-in-law", "daughter-in-law")
    if any(s != b and B(s) == B(a) and s != a for s in inC(M(b))) or any(s != a and B(s) == B(b) and s != b for s in inC(M(a))):
        g("brother-in-law", "sister-in-law")
    return out


HARDER_TYPES = {"seating": (gen_seating, check_seating), "scheduling": (gen_sched, check_sched), "direction": (gen_direction, check_direction), "coding": (gen_coding, check_coding),
                "series": (gen_series, check_series), "calendar": (gen_calendar, check_calendar), "arith": (gen_arith, check_arith), "blood": (gen_blood, check_blood)}
