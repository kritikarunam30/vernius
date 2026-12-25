"""Puzzle types that must NEVER be used for training. UNSEEN (6 types) is used to choose between models;
LOCKBOX (4 types) is opened once, at the end. Same gen/check contract as train_types.py. No worked solutions."""
import itertools
import math
import re
from fractions import Fraction as F
from functools import reduce

from common import NAMES, WORDNUM, hint, join, record


def R(kind, level, q, ans, at):
    return record(kind, level, q, ans, at, [])


# ---- unseen 1: grid paths
def gen_grid(rng, level):
    r, c = rng.randint(3, 3 + level), rng.randint(3, 3 + level)
    cells = [(i, j) for i in range(1, r + 1) for j in range(1, c + 1)][1:-1]
    bl = sorted(rng.sample(cells, rng.randint(1, level)))
    ways = {(0, 1): 1}
    for i in range(1, r + 1):
        for j in range(1, c + 1):
            ways[i, j] = 0 if (i, j) in bl else ways.get((i - 1, j), 0) + ways.get((i, j - 1), 0)
    if ways[r, c] < 2:
        return None
    txt = join([f"row {i}, column {j}" for i, j in bl])
    q = (f"A robot stands on the top-left square of a board with {r} rows and {c} columns. It may only move one square right or one square down. "
         f"The {'square at' if len(bl) == 1 else 'squares at'} {txt} {'is' if len(bl) == 1 else 'are'} blocked. Rows are counted from the top and columns from the left. "
         f"How many different paths lead to the bottom-right square? {hint(rng, 'integer')}")
    return R("grid_paths", level, q, ways[r, c], "integer")


def check_grid(q):
    r, c = map(int, re.search(r"(\d+) rows and (\d+) columns", q).groups())
    bl = {(int(a), int(b)) for a, b in re.findall(r"row (\d+), column (\d+)", q)}
    n = 0
    for downs in itertools.combinations(range(r + c - 2), r - 1):
        i = j = 1
        ok = True
        for s in range(r + c - 2):
            i, j = (i + 1, j) if s in downs else (i, j + 1)
            ok &= (i, j) not in bl
        n += ok
    return {str(n)}


# ---- unseen 2: heads and legs
def gen_legs(rng, level):
    a, b = rng.choice([(("hens", 2), ("goats", 4)), (("ducks", 2), ("cows", 4)), (("bicycles", 2), ("cars", 4)), (("stools with 3 legs", 3), ("tables with 4 legs", 4)),
                       (("tricycles", 3), ("cars", 4))])
    x, y = rng.randint(3, 10 * level + 5), rng.randint(3, 10 * level + 5)
    veh = a[0] in ("bicycles", "tricycles")
    part = "wheels" if veh else "legs"
    place = "A parking area has only" if veh else "A workshop has only" if "legs" in a[0] else "A farm has only"
    tail = f" (each of the {a[0]} has {a[1]} {part} and each of the {b[0]} has {b[1]})" if "legs" not in a[0] else ""
    who = rng.choice([a, b])
    q = (f"{place} {a[0]} and {b[0]}{tail}. There are {x + y} of them altogether, with {a[1] * x + b[1] * y} {part} in total. "
         f"How many {who[0]} are there? {hint(rng, 'integer')}")
    if level == 3:
        q = (f"{place} {a[0]} and {b[0]}{tail}. There are {a[1] * x + b[1] * y} {part} in total, and there are {abs(x - y)} more {a[0] if x > y else b[0]} than "
             f"{b[0] if x > y else a[0]}. How many {who[0]} are there? {hint(rng, 'integer')}")
        if x == y:
            return None
    return R("heads_legs", level, q, x if who is a else y, "integer")


def check_legs(q):
    m = re.search(r"has only (.*?) and (.*?)(?: \(|\. There)", q)
    A, B = m.groups()
    leg = {"hens": 2, "ducks": 2, "goats": 4, "cows": 4, "bicycles": 2, "tricycles": 3, "cars": 4, "stools with 3 legs": 3, "tables with 4 legs": 4}
    T = int(re.search(r"(\d+) (?:legs|wheels) in total", q)[1])
    n = re.search(r"There are (\d+) of them", q)
    d = re.search(r"there are (\d+) more (.*?) than", q)
    tgt = re.search(r"How many (.*?) are there\?", q)[1]
    return {str(x if tgt == A else y) for x in range(400) for y in range(400) if leg[A] * x + leg[B] * y == T
            and (not n or x + y == int(n[1])) and (not d or (x - y if d[2] == A else y - x) == int(d[1]))}


# ---- unseen 3: find the number from its digits
def gen_digits(rng, level):
    nd = 2 if level < 3 else 3
    n = rng.randint(10 ** (nd - 1), 10 ** nd - 1)
    d = list(map(int, str(n)))
    rev = int(str(n)[::-1])
    fs = [f"The sum of its digits is {sum(d)}."]
    if rev != n and d[-1]:
        fs.append(f"Reversing its digits makes it {'larger' if rev > n else 'smaller'} by {abs(rev - n)}.")
    if level > 1:
        fs.append(f"The product of its digits is {math.prod(d)}.")
        k = rng.choice([3, 4, 7, 9, 11])
        fs.append(f"When it is divided by {k}, the remainder is {n % k}.")
    if nd == 3:
        fs.append(f"Its middle digit is {'equal to' if d[1] == d[0] else str(abs(d[1] - d[0])) + (' more than' if d[1] > d[0] else ' less than')} its first digit.")
    rng.shuffle(fs)
    use = []
    for f in fs:
        use.append(f)
        if len(check_digits(f"I am thinking of a {WORDNUM[nd]}-digit number. " + " ".join(use) + " What")) == 1:
            break
    else:
        return None
    if len(use) < 2:
        return None
    return R("digit_number", level, f"I am thinking of a {WORDNUM[nd]}-digit number. " + " ".join(use) + f" What is the number? {hint(rng, 'integer')}", n, "integer")


def check_digits(q):
    nd = WORDNUM.index(re.search(r"a (\w+)-digit", q)[1])
    out = set()
    for n in range(10 ** (nd - 1), 10 ** nd):
        s = str(n)
        ok = True
        for m in re.finditer(r"sum of its digits is (\d+)", q):
            ok &= sum(map(int, s)) == int(m[1])
        for m in re.finditer(r"product of its digits is (\d+)", q):
            ok &= reduce(lambda a, b: a * int(b), s, 1) == int(m[1])
        for m in re.finditer(r"makes it (larger|smaller) by (\d+)", q):
            ok &= s[-1] != "0" and int(s[::-1]) - n == int(m[2]) * (1 if m[1] == "larger" else -1)
        for m in re.finditer(r"divided by (\d+), the remainder is (\d+)", q):
            ok &= n % int(m[1]) == int(m[2])
        for m in re.finditer(r"middle digit is (equal to|(\d) (more|less) than) its first", q):
            ok &= int(s[1]) - int(s[0]) == (0 if not m[2] else int(m[2]) * (1 if m[3] == "more" else -1))
        if ok:
            out.add(s)
    return out


# ---- unseen 4: rolling a die
def gen_dice(rng, level):
    top, front = rng.sample(range(1, 7), 2)
    if top + front == 7:
        return None
    right = rng.choice([x for x in range(1, 7) if x not in (top, 7 - top, front, 7 - front)])
    st = [top, front, right]
    moves = [rng.choice(["right", "left", "away from you", "towards you"]) for _ in range(level + 1)]
    for m in moves:
        t, f, r = st
        st = {"right": [7 - r, f, t], "left": [r, f, 7 - t], "away from you": [f, 7 - t, r], "towards you": [7 - f, t, r]}[m]
    q = (f"On a die, opposite faces always add up to 7. The die lies on a table with {top} on top, {front} on the side facing you and {right} on the right-hand side. "
         f"It is tipped over one quarter turn at a time in these directions: {', then '.join(moves)}. Which number is on top at the end? {hint(rng, 'integer')}")
    return R("dice_roll", level, q, st[0], "integer")


def check_dice(q):
    t, f, r = map(int, re.search(r"with (\d) on top, (\d) on the side facing you and (\d) on the right", q).groups())
    # faces as unit vectors: x right, y away from the viewer, z up
    face = {(0, 0, 1): t, (0, 0, -1): 7 - t, (0, -1, 0): f, (0, 1, 0): 7 - f, (1, 0, 0): r, (-1, 0, 0): 7 - r}
    rot = {"right": lambda x, y, z: (z, y, -x), "left": lambda x, y, z: (-z, y, x), "away from you": lambda x, y, z: (x, z, -y), "towards you": lambda x, y, z: (x, -z, y)}
    for m in re.search(r"directions: (.*?)\. Which", q)[1].split(", then "):
        face = {rot[m](*k): v for k, v in face.items()}
    return {str(face[0, 0, 1])}


# ---- unseen 5: shortest route
def gen_route(rng, level):
    n = level + 3
    v = rng.sample("ABCDEFGHJKLMNP", n)
    e = {}
    for i in range(1, n):
        e[frozenset((v[i], v[rng.randrange(i)]))] = rng.randint(2, 20)
    while len(e) < n + level:
        e.setdefault(frozenset(rng.sample(v, 2)), rng.randint(2, 20))
    s, t = rng.sample(v, 2)
    if frozenset((s, t)) in e:
        return None
    dist = {x: math.inf for x in v}
    dist[s] = 0
    for _ in v:
        for p, w in e.items():
            a, b = p
            dist[a], dist[b] = min(dist[a], dist[b] + w), min(dist[b], dist[a] + w)
    rows = [f"{'-'.join(sorted(p))} {w} km" for p, w in e.items()]
    rng.shuffle(rows)
    q = (f"Two-way roads join some towns: {', '.join(rows)}. There are no other roads. What is the length in km of the shortest route from {s} to {t}? {hint(rng, 'integer')}")
    return R("shortest_route", level, q, dist[t], "integer")


def check_route(q):
    e = {}
    for a, b, w in re.findall(r"([A-Z])-([A-Z]) (\d+) km", q):
        e[a, b] = e[b, a] = int(w)
    s, t = re.search(r"from ([A-Z]) to ([A-Z])\?", q).groups()
    best = []

    def walk(x, seen, d):
        if x == t:
            best.append(d)
        for (a, b), w in e.items():
            if a == x and b not in seen:
                walk(b, seen | {b}, d + w)
    walk(s, {s}, 0)
    return {str(min(best))}


# ---- unseen 6: coin combinations
def gen_coins(rng, level):
    cs = sorted(rng.sample([1, 2, 5, 10, 20], 2 if level == 1 else 3))
    amt = rng.randint(6, 10 + 12 * level)
    ways = [1] + [0] * amt
    for c in cs:
        for i in range(c, amt + 1):
            ways[i] += ways[i - c]
    if not 2 <= ways[amt] <= 30:
        return None
    q = (f"A shop accepts only coins of {join([str(c) for c in cs])} rupees. You have plenty of each kind. In how many different ways can you pay exactly {amt} rupees, "
         f"if the order of the coins does not matter? {hint(rng, 'integer')}")
    return R("coin_ways", level, q, ways[amt], "integer")


def check_coins(q):
    cs = list(map(int, re.findall(r"\d+", re.search(r"coins of (.*?) rupees", q)[1])))
    amt = int(re.search(r"exactly (\d+) rupees", q)[1])
    return {str(sum(1 for k in itertools.product(*[range(amt // c + 1) for c in cs]) if sum(a * b for a, b in zip(k, cs)) == amt))}


# ---- lockbox 1: balance scale
def gen_balance(rng, level):
    th = rng.sample(["cubes", "balls", "cones", "rings", "bricks", "marbles"], level + 2 if level < 3 else 4)
    pairs = [(rng.randint(1, 4), rng.randint(2, 6)) for _ in th[1:]]
    if any(math.gcd(a, b) > 1 for a, b in pairs):
        return None
    ratio = math.prod(F(b, a) for a, b in pairs)
    k = rng.randint(2, 12)
    ans = ratio * k
    if ans.denominator != 1 or ans > 400:
        return None
    one = {"cubes": "cube", "balls": "ball", "cones": "cone", "rings": "ring", "bricks": "brick", "marbles": "marble"}
    nm = lambda n, t: f"{n} {one[t] if n == 1 else t}"
    s = [f"{nm(a, x)} {'balances' if a == 1 else 'balance'} {nm(b, y)}." for (a, b), x, y in zip(pairs, th, th[1:])]
    rng.shuffle(s)
    q = f"On a pair of scales, all objects of the same kind weigh the same. {' '.join(s)} How many {th[-1]} balance {nm(k, th[0])}? {hint(rng, 'integer')}"
    return R("balance_scale", level, q, ans, "integer")


def check_balance(q):
    norm = lambda t: t.rstrip("s")
    eq = [(int(a), norm(x), int(b), norm(y)) for a, x, b, y in re.findall(r"(\d+) (\w+) balances? (\d+) (\w+)\.", q)]
    y, k, x = re.search(r"How many (\w+) balance (\d+) (\w+)\?", q).groups()
    w = {norm(x): F(1)}
    while len(w) < len(eq) + 1:
        for a, p, b, r in eq:
            if p in w:
                w[r] = w[p] * a / b
            elif r in w:
                w[p] = w[r] * b / a
    return {str(int(k) * w[norm(x)] / w[norm(y)])}


# ---- lockbox 2: number bases
def _tob(n, b):
    s = ""
    while n:
        s, n = str(n % b) + s, n // b
    return s


def gen_base(rng, level):
    b = 2 if level == 1 else rng.choice([2, 3, 4, 5, 6, 7, 8])
    n = rng.randint(6, [0, 40, 150, 400][level])
    nm = f"base {b}" + (" (binary)" if b == 2 else "")
    k = rng.randrange(3) if level > 1 else rng.randrange(2)
    if k == 0:
        return R("number_base", level, f"The number {_tob(n, b)} is written in {nm}. What is its value in ordinary decimal (base 10) notation? {hint(rng, 'integer')}", n, "integer")
    if k == 1:
        return R("number_base", level, f"Write the decimal number {n} in {nm}. {hint(rng, 'integer')}", _tob(n, b), "integer")
    m = rng.randint(5, 100)
    return R("number_base", level, f"The numbers {_tob(n, b)} and {_tob(m, b)} are both written in {nm}. What is their sum, written in base {b}? {hint(rng, 'integer')}", _tob(n + m, b), "integer")


def check_base(q):
    b = int(re.search(r"base (\d)(?!\d)", q)[1])
    if "ordinary decimal" in q:
        return {str(int(re.search(r"number (\d+)", q)[1], b))}
    if "Write the decimal" in q:
        n = int(re.search(r"number (\d+)", q)[1])
    else:
        n = sum(int(x, b) for x in re.search(r"numbers (\d+) and (\d+)", q).groups())
    ds = [str(i) for i in range(b)]
    p = 0
    while b ** (p + 1) <= n:
        p += 1
    s = ""
    for i in range(p, -1, -1):
        s += ds[n // b ** i]
        n %= b ** i
    return {s}


# ---- lockbox 3: counting matches and meetings
def gen_count(rng, level):
    k = rng.choice([["shake", "ko"], ["groups", "league2", "couples"], ["groups_ko", "find"]][level - 1])
    n = rng.randint(5, 24)
    h = hint(rng, "integer")
    if k == "shake":
        return R("match_count", level, f"At a meeting, {n} people each shake hands once with every other person. How many handshakes take place? {h}", n * (n - 1) // 2, "integer")
    if k == "ko":
        n = rng.randint(9, 90)
        return R("match_count", level, f"In a knockout tournament with {n} players, the loser of each match is out and there are no draws. Some players may get a free pass in a round. How many matches are needed to find the winner? {h}", n - 1, "integer")
    if k == "league2":
        return R("match_count", level, f"In a league of {n} teams, every team plays every other team twice. How many matches are played? {h}", n * (n - 1), "integer")
    if k == "couples":
        c = rng.randint(3, 10)
        return R("match_count", level, f"At a party there are {c} married couples. Everyone shakes hands once with everyone except their own spouse. How many handshakes take place? {h}", c * (2 * c - 2), "integer")
    g, s = rng.randint(2, 6), rng.randint(3, 7)
    if k == "groups":
        return R("match_count", level, f"A tournament has {g} groups of {s} teams. Within each group, every team plays every other team once. How many group matches are there in total? {h}", g * s * (s - 1) // 2, "integer")
    if k == "groups_ko":
        g = rng.choice([2, 4, 8])
        return R("match_count", level, f"A tournament has {g} groups of {s} teams. Within each group, every team plays every other team once. The top two of each group then play a knockout stage, where the loser of each match is out, until one winner is left. How many matches are played in the whole tournament? {h}", g * s * (s - 1) // 2 + 2 * g - 1, "integer")
    return R("match_count", level, f"At a meeting, every person shook hands once with every other person. There were {n * (n - 1) // 2} handshakes. How many people were there? {h}", n, "integer")


def check_count(q):
    n = list(map(int, re.findall(r"\d+", q)))
    pairs = lambda k: len(list(itertools.combinations(range(k), 2)))
    if "How many people were" in q:
        return {str(k) for k in range(1, 300) if pairs(k) == n[0]}
    if "couples" in q:
        return {str(sum(1 for a, b in itertools.combinations(range(2 * n[0]), 2) if a // 2 != b // 2))}
    if "groups" in q:
        return {str(sum(pairs(n[1]) for _ in range(n[0])) + (2 * n[0] - 1 if "knockout stage" in q else 0))}
    if "knockout" in q:
        k, m = n[0], 0
        while k > 1:
            m += k // 2
            k -= k // 2
        return {str(m)}
    return {str(pairs(n[0]) * (2 if "twice" in q else 1))}


# ---- lockbox 4: swapped arithmetic signs
def gen_swap(rng, level):
    names = {"+": "+", "-": "-", "x": "x", "/": "/"}
    s = list(names)
    to = s[:]
    rng.shuffle(to)
    if any(a == b for a, b in zip(s, to)):
        return None
    mp = dict(zip(s, to))
    nums = [rng.randint(2, 20) for _ in range(level + 2)]
    ops = [rng.choice(s) for _ in nums[1:]]
    # two passes: x and / first, then + and -
    vals, pend = [F(nums[0])], []
    for o, n in zip(ops, nums[1:]):
        r = mp[o]
        if r == "x":
            vals[-1] *= n
        elif r == "/":
            vals[-1] /= n
        else:
            pend.append(r)
            vals.append(F(n))
    tot = vals[0]
    for r, v in zip(pend, vals[1:]):
        tot = tot + v if r == "+" else tot - v
    if tot.denominator != 1 or len(set(ops)) < 2 or abs(tot) > 2000 or any(v.denominator != 1 for v in vals):
        return None
    expr = str(nums[0]) + "".join(f" {o} {n}" for o, n in zip(ops, nums[1:]))
    q = (f"Suppose the signs change their meaning: {join([f'{a} means {mp[a]}' for a in s])}. Using the new meanings and the usual order of operations "
         f"(multiplication and division before addition and subtraction), what is the value of {expr}? {hint(rng, 'integer')}")
    return R("sign_swap", level, q, int(tot), "integer")


def check_swap(q):
    mp = dict(re.findall(r"([+\-x/]) means ([+\-x/])", q))
    ex = re.search(r"what is the value of (.*?)\?", q)[1].split()
    code = "".join({"x": "*"}.get(mp[t], mp[t]) if t in mp else f"F({t})" for t in ex)
    return {str(eval(code, {"F": F}))}  # our own generated text, build-time only


UNSEEN_TYPES = {"grid_paths": (gen_grid, check_grid), "heads_legs": (gen_legs, check_legs), "digit_number": (gen_digits, check_digits),
                "dice_roll": (gen_dice, check_dice), "shortest_route": (gen_route, check_route), "coin_ways": (gen_coins, check_coins)}
LOCKBOX_TYPES = {"balance_scale": (gen_balance, check_balance), "number_base": (gen_base, check_base), "match_count": (gen_count, check_count),
                 "sign_swap": (gen_swap, check_swap)}
HELDOUT_TYPES = {**UNSEEN_TYPES, **LOCKBOX_TYPES}
