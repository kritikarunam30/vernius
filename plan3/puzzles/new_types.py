"""10 more aptitude puzzle types for TRAINING (experiment B, 27 Dec). None of them is close to an "unseen" type of tune, of
the lockbox or of Plan 1's own tests. Same rules as train_types.py: gen_<type>(rng, level) writes a puzzle, and
check_<type>(question) reads only the finished text and finds every possible answer with a different method."""
import itertools
import math
import re
from fractions import Fraction as F

from common import NAMES, ORD, WORDNUM, hint, join, num, ordn, record

ints = lambda s: [int(x) for x in re.findall(r"\d+", s.replace(",", ""))]
TIME = "Answer in 24-hour HH:MM format."
clock = lambda m: f"{m // 60 % 24:02d}:{m % 60:02d}"


# ------------------------------------------------------------------ 1. motion: trains, meeting, catching up, boats
def gen_motion(rng, level):
    kind = rng.choice({1: ["pole", "meet"], 2: ["platform", "meet", "catch"], 3: ["platform", "catch", "boat", "round"]}[level])
    if kind in ("pole", "platform"):
        v, t = rng.randint(2, 6) * 5, rng.randint(8, 36)          # metres per second, seconds
        kmh = v * 18 // 5
        if kind == "pole":
            L, thing = v * t, rng.choice(["a pole", "a signal post", "a man standing beside the track"])
            if rng.random() < 0.5:
                q = f"A train {L} metres long passes {thing} in {t} seconds. What is the speed of the train in km/h?"
                return record("motion", level, f"{q} {hint(rng, 'integer')}", kmh, "integer",
                              [f"To pass {thing}, the train covers its own length: {L} m.", f"Speed = {L} / {t} = {v} m/s.", f"{v} x 18/5 = {kmh} km/h."])
            q = f"A train running at {kmh} km/h passes {thing} in {t} seconds. How long is the train in metres?"
            return record("motion", level, f"{q} {hint(rng, 'integer')}", L, "integer",
                          [f"{kmh} km/h = {kmh} x 5/18 = {v} m/s.", f"Length = {v} x {t} = {L} m."])
        L = rng.randint(8, 24) * 10
        P = v * t - L
        if P < 50:
            return None
        place = rng.choice(["platform", "bridge", "tunnel"])
        if rng.random() < 0.5:
            q = f"A train {L} metres long runs at {kmh} km/h. It crosses a {place} completely in {t} seconds. How long is the {place} in metres?"
            return record("motion", level, f"{q} {hint(rng, 'integer')}", P, "integer",
                          [f"{kmh} km/h = {v} m/s.", f"Distance covered = {v} x {t} = {v * t} m. This is the train plus the {place}.", f"{v * t} - {L} = {P} m."])
        q = f"A train {L} metres long runs at {kmh} km/h. How many seconds does it need to cross a {place} of {P} metres completely?"
        return record("motion", level, f"{q} {hint(rng, 'integer')}", t, "integer",
                      [f"{kmh} km/h = {v} m/s.", f"Distance = {L} + {P} = {v * t} m.", f"Time = {v * t} / {v} = {t} seconds."])
    a, b = rng.sample(NAMES, 2)
    if kind == "meet":
        u, v = rng.sample(range(4, 16) if level == 1 else range(30, 81, 2), 2)
        t = rng.randint(2, 7)
        D = (u + v) * t
        start = f"Two towns are {D} km apart. {a} leaves the first town and {b} leaves the second town at the same time, moving towards each other at {u} km/h and {v} km/h."
        if level == 1:
            return record("motion", level, f"{start} After how many hours do they meet? {hint(rng, 'integer')}", t, "integer",
                          [f"Together they cover {u} + {v} = {u + v} km each hour.", f"Time = {D} / {u + v} = {t} hours."])
        return record("motion", level, f"{start} How many km from the first town do they meet? {hint(rng, 'integer')}", u * t, "integer",
                      [f"Together they cover {u} + {v} = {u + v} km each hour.", f"They meet after {D} / {u + v} = {t} hours.", f"{a} has covered {u} x {t} = {u * t} km."])
    if kind == "catch":
        u, gain, head = rng.randint(20, 50), rng.randint(2, 12) * 2, rng.randint(1, 5)
        if u * head % gain:
            return None
        t = u * head // gain
        if t > 24:
            return None
        q = (f"{a} starts cycling along a road at {u} km/h. {b} starts from the same place {head} hour{'s' * (head > 1)} later and follows on a scooter at {u + gain} km/h. "
             f"How many hours after {b} starts does {b} catch up with {a}?")
        return record("motion", level, f"{q} {hint(rng, 'integer')}", t, "integer",
                      [f"When {b} starts, {a} is {u} x {head} = {u * head} km ahead.", f"{b} gains {u + gain} - {u} = {gain} km each hour.", f"Time = {u * head} / {gain} = {t} hours."])
    if kind == "boat":
        s, w, k = rng.randint(6, 20), rng.randint(1, 5), rng.randint(1, 3)
        D = math.lcm(s + w, s - w) * k
        t1, t2 = D // (s + w), D // (s - w)
        if D > 400 or t2 > 24:
            return None
        ask, ans = rng.choice([("the speed of the boat in still water", s), ("the speed of the stream", w)])
        q = f"A boat covers {D} km downstream in {t1} hours and the same distance upstream in {t2} hours. What is {ask} in km/h?"
        return record("motion", level, f"{q} {hint(rng, 'integer')}", ans, "integer",
                      [f"Downstream speed = {D} / {t1} = {s + w} km/h. Upstream speed = {D} / {t2} = {s - w} km/h.",
                       f"Boat = ({s + w} + {s - w}) / 2 = {s}. Stream = ({s + w} - {s - w}) / 2 = {w}."])
    u, v = rng.sample(range(10, 91, 2), 2)
    ans = num(round(F(2 * u * v, u + v) * 100) / F(100))
    q = f"{a} drives from home to the office at {u} km/h and returns along the same road at {v} km/h. What is the average speed for the whole trip in km/h?"
    return record("motion", level, f"{q} {hint(rng, 'decimal')}", ans, "decimal",
                  ["The distances are equal, so the average speed is 2uv / (u + v).", f"2 x {u} x {v} / ({u} + {v}) = {2 * u * v} / {u + v} = {ans}."])


def check_motion(q):
    n = ints(q)
    if "seconds" in q and "train" in q:
        ms = lambda kmh: F(kmh * 1000, 3600)
        if "What is the speed" in q:
            return {str(k) for k in range(1, 400) if ms(k) * n[1] == n[0]}
        if "How long is the train" in q:
            return {str(L) for L in range(1, 3000) if F(L) / ms(n[0]) == n[1]}
        if "How long is the" in q:
            return {str(P) for P in range(1, 3000) if F(n[0] + P) / ms(n[1]) == n[2]}
        return {str(t) for t in range(1, 500) if ms(n[1]) * t == n[0] + n[2]}
    if "towards each other" in q:
        D, u, v = n[:3]
        t = next(t for t in range(1, 100) if u * t >= D - v * t)
        assert u * t == D - v * t
        return {str(t if "After how many hours" in q else u * t)}
    if "catch up" in q:
        u, head, v = n[:3]
        return {str(t) for t in range(1, 200) if v * t == u * (t + head)}
    if "downstream" in q:
        D, t1, t2 = n[:3]
        return {str(s if "still water" in q else w) for s in range(1, 200) for w in range(1, s) if (s + w) * t1 == D and (s - w) * t2 == D}
    u, v = n[:2]
    d = u * v          # any distance gives the same average
    return {num(round(F(2 * d) / (F(d, u) + F(d, v)) * 100) / F(100))}


# ------------------------------------------------------------------ 2. profit, loss and discounts
THINGS = ["a bicycle", "a watch", "a table", "a fan", "a mobile phone", "a chair", "a radio", "a sewing machine", "a school bag", "a camera"]


def gen_profit(rng, level):
    a, thing = rng.choice(NAMES), rng.choice(THINGS)
    it = thing.split(" ", 1)[1]
    if level == 1:
        c, p = rng.randint(4, 60) * 100, rng.choice([5, 8, 10, 12, 15, 20, 25, 30, 40])
        up = rng.random() < 0.6
        s = c * (100 + p) // 100 if up else c * (100 - p) // 100
        w = "profit" if up else "loss"
        if rng.random() < 0.5:
            q = f"{a} buys {thing} for ₹{c} and sells it for ₹{s}. What is the {w} in percent?"
            return record("profit", level, f"{q} {hint(rng, 'integer')}", p, "integer", [f"{w.capitalize()} = {abs(s - c)}.", f"{abs(s - c)} / {c} x 100 = {p}%."])
        q = f"{a} buys {thing} for ₹{c} and sells it at a {w} of {p}%. What is the selling price in rupees?"
        return record("profit", level, f"{q} {hint(rng, 'integer')}", s, "integer", [f"{p}% of {c} = {abs(s - c)}.", f"Selling price = {c} {'+' if up else '-'} {abs(s - c)} = {s}."])
    c, p, d = rng.randint(4, 60) * 100, rng.choice([8, 10, 12, 15, 20, 25, 30, 35]), rng.choice([5, 10, 12, 20, 25, 30])
    m = F(c * (100 + p), 100 - d)
    if level == 2:
        if m.denominator != 1:
            return None
        m, s = int(m), c * (100 + p) // 100
        if rng.random() < 0.5:
            q = f"A shopkeeper marks {thing} at ₹{m}. After a discount of {d}% there is still a profit of {p}%. How much did the shopkeeper pay for the {it} in rupees?"
            return record("profit", level, f"{q} {hint(rng, 'integer')}", c, "integer",
                          [f"Selling price = {m} x {100 - d}/100 = {s}.", f"This is {100 + p}% of the cost.", f"Cost = {s} x 100/{100 + p} = {c}."])
        q = f"A shopkeeper buys {thing} for ₹{c} and wants a profit of {p}% after giving a discount of {d}%. At what price in rupees should the {it} be marked?"
        return record("profit", level, f"{q} {hint(rng, 'integer')}", m, "integer",
                      [f"Selling price = {c} x {100 + p}/100 = {s}.", f"This is {100 - d}% of the marked price.", f"Marked price = {s} x 100/{100 - d} = {m}."])
    if rng.random() < 0.5:
        d2 = rng.choice([5, 10, 15, 20])
        eq = num(100 - F((100 - d) * (100 - d2), 100))
        q = f"A shop gives two discounts one after the other, first {d}% and then {d2}%. Which single discount in percent is equal to both together?"
        return record("profit", level, f"{q} {hint(rng, 'decimal')}", eq, "decimal",
                      [f"After the first discount {100 - d}% of the price is left.", f"After the second: {100 - d} x {100 - d2}/100 = {num(F((100 - d) * (100 - d2), 100))}%.",
                       f"Single discount = 100 - {num(F((100 - d) * (100 - d2), 100))} = {eq}%."])
    s = F(c * 1)
    g, l = rng.choice([(20, 20), (10, 10), (25, 25), (25, 20), (20, 10), (50, 25), (20, 25)])
    c1, c2 = s * 100 / (100 + g), s * 100 / (100 - l)
    if c1.denominator != 1 or c2.denominator != 1:
        return None
    diff = int(2 * s - c1 - c2)
    if diff == 0:
        return None
    w = "gain" if diff > 0 else "loss"
    q = f"{a} sells two old phones for ₹{c} each. On one the gain is {g}% and on the other the loss is {l}%. What is the total {w} in rupees?"
    return record("profit", level, f"{q} {hint(rng, 'integer')}", abs(diff), "integer",
                  [f"First cost = {c} x 100/{100 + g} = {c1}. Second cost = {c} x 100/{100 - l} = {c2}.", f"Total cost = {c1 + c2}, total sales = {2 * c}.", f"Total {w} = {abs(diff)}."])


def check_profit(q):
    n = ints(q)
    if "in percent?" in q and "buys" in q:
        c, s = n[:2]
        return {str(p) for p in range(1, 100) if (c * p == (s - c) * 100 if "profit" in q else c * p == (c - s) * 100)}
    if "selling price" in q:
        c, p = n[:2]
        return {str(s) for s in range(1, 3 * c) if 100 * s == c * (100 + p if "profit" in q else 100 - p)}
    if "How much did the shopkeeper pay" in q:
        m, d, p = n[:3]
        return {str(c) for c in range(1, m + 1) if F(m * (100 - d), 100) - c == F(c * p, 100)}
    if "be marked" in q:
        c, p, d = n[:3]
        return {str(m) for m in range(c, 5 * c) if F(m * (100 - d), 100) - c == F(c * p, 100)}
    if "single discount" in q:
        x = F(1000)
        for d in n[:2]:
            x -= x * d / 100
        return {num((1000 - x) / 10)}
    s, g, l = n[:3]
    one = [c for c in range(1, 2 * s) if c * g == (s - c) * 100]
    two = [c for c in range(1, 4 * s) if c * l == (c - s) * 100]
    return {str(abs(2 * s - x - y)) for x in one for y in two if (2 * s - x - y > 0) == ("total gain" in q)}


# ------------------------------------------------------------------ 3. shares: ratios and partnerships
def gen_shares(rng, level):
    p = rng.sample(NAMES, 3)
    if level == 1:
        k = rng.choice([2, 3, 3])
        r = rng.sample(range(1, 10), k)
        if math.gcd(*r) > 1:
            return None
        u = rng.randint(4, 60) * 10
        i = rng.randrange(k)
        q = f"₹{u * sum(r)} is divided among {join(p[:k])} in the ratio {':'.join(map(str, r))}. How much does {p[i]} get in rupees?"
        return record("shares", level, f"{q} {hint(rng, 'integer')}", u * r[i], "integer",
                      [f"Parts: {' + '.join(map(str, r))} = {sum(r)}.", f"One part = {u * sum(r)} / {sum(r)} = {u}.", f"{p[i]} gets {r[i]} x {u} = {u * r[i]}."])
    if level == 2:
        inv, mon = [rng.randint(2, 12) * 1000 for _ in range(2)], [12, rng.randint(3, 11)]
        w = [a * b // 1000 for a, b in zip(inv, mon)]
        g = math.gcd(*w)
        w = [x // g for x in w]
        T = sum(w) * rng.randint(2, 30) * 10
        i = rng.randrange(2)
        a, b = p[:2]
        q = (f"{a} starts a business with ₹{inv[0]}. {b} joins {12 - mon[1]} month{'s' * (mon[1] != 11)} later with ₹{inv[1]}. After one year from the start the profit is ₹{T}. "
             f"It is shared in proportion to the money invested and the time. What is {p[i]}'s share in rupees?")
        return record("shares", level, f"{q} {hint(rng, 'integer')}", T * w[i] // sum(w), "integer",
                      [f"{a}: {inv[0]} x 12 = {inv[0] * 12}. {b}: {inv[1]} x {mon[1]} = {inv[1] * mon[1]}.", f"Ratio {w[0]}:{w[1]}, together {sum(w)} parts.",
                       f"One part = {T} / {sum(w)} = {T // sum(w)}.", f"{p[i]}'s share = {w[i]} x {T // sum(w)} = {T * w[i] // sum(w)}."])
    m, extra, c = rng.randint(2, 4), rng.randint(1, 30) * 10, rng.randint(5, 80) * 10
    b = c + extra
    a = m * b
    i = rng.randrange(3)
    v = [a, b, c][i]
    times = {2: "twice", 3: "three times", 4: "four times"}[m]
    q = f"{join(p)} share ₹{a + b + c}. {p[0]} gets {times} as much as {p[1]}, and {p[1]} gets ₹{extra} more than {p[2]}. How much does {p[i]} get in rupees?"
    return record("shares", level, f"{q} {hint(rng, 'integer')}", v, "integer",
                  [f"Let {p[2]} get x. Then {p[1]} gets x + {extra} and {p[0]} gets {m}(x + {extra}).", f"Sum: {m + 2}x + {(m + 1) * extra} = {a + b + c}, so x = {c}.",
                   f"{p[1]} gets {b} and {p[0]} gets {a}.", f"{p[i]} gets {v}."])


def check_shares(q):
    n = ints(q)
    if "in the ratio" in q:
        names = re.split(r", | and ", re.search(r"among (.*?) in the ratio", q)[1])
        r = list(map(int, re.search(r"ratio ([\d:]+)", q)[1].split(":")))
        i = names.index(re.search(r"does (\w+) get", q)[1])
        return {str(x) for x in range(1, n[0]) if x * sum(r) == n[0] * r[i]}
    if "business" in q:
        a, late, b, T = int(n[0]), int(n[1]), int(n[2]), int(n[3])
        first = re.match(r"(\w+) starts", q)[1] == re.search(r"What is (\w+)'s", q)[1]
        month = [(a, b if m >= late else 0) for m in range(12)]
        wa, wb = sum(x for x, _ in month), sum(y for _, y in month)
        return {str(x) for x in range(1, T) if x * (wa + wb) == T * (wa if first else wb)}
    names = re.split(r", | and ", re.match(r"(.*?) share", q)[1])
    m = {"twice": 2, "three times": 3, "four times": 4}[re.search(r"gets (twice|three times|four times)", q)[1]]
    T, extra = n[:2]
    i = names.index(re.search(r"does (\w+) get", q)[1])
    return {str([m * b, b, b - extra][i]) for b in range(extra + 1, T) if m * b + b + b - extra == T}


# ------------------------------------------------------------------ 4. missing number in a table of rows
RULES = {"a x b + k": lambda a, b, k: a * b + k, "k x a + b": lambda a, b, k: k * a + b, "a + k x b": lambda a, b, k: a + k * b, "k x (a + b)": lambda a, b, k: k * (a + b),
         "a x a + b + k": lambda a, b, k: a * a + b + k, "a + b + k": lambda a, b, k: a + b + k, "k x a - b": lambda a, b, k: k * a - b, "a x a - b + k": lambda a, b, k: a * a - b + k}


def gen_table(rng, level):
    names = {1: ["a + b + k", "k x (a + b)"], 2: ["a x b + k", "k x a + b", "a + k x b"], 3: ["a x a + b + k", "a x a - b + k", "k x a - b", "a x b + k"]}[level]
    r, k = rng.choice(names), rng.randint(2, 6)
    ab = [(rng.randint(2, 12), rng.randint(2, 12)) for _ in range(3 if level == 1 else 4)]
    if len(set(ab)) < len(ab):
        return None
    c = [RULES[r](a, b, k) for a, b in ab]
    if min(c) <= 0:
        return None
    rows = "\n".join(f"{a}, {b}, {v if i < len(ab) - 1 else '?'}" for i, ((a, b), v) in enumerate(zip(ab, c)))
    q = rng.choice(["In each row, the third number is worked out from the first two by the same rule.", "The same rule turns the first two numbers of every row into the third number."])
    q = f"{q}\n{rows}\nWhich number replaces the question mark? {hint(rng, 'integer')}"
    if check_table(q) != {str(c[-1])}:
        return None
    say = lambda a, b: r.replace("k", str(k)).replace("a", str(a)).replace("b", str(b))
    return record("table", level, q, c[-1], "integer", [f"Rule: third number = {r.replace('k', str(k))}, with a and b the first two numbers."]
                  + [f"Row {i + 1}: {say(a, b)} = {v}." + ("" if i == len(ab) - 1 else " It fits.") for i, ((a, b), v) in enumerate(zip(ab, c))])


def check_table(q):
    rows = [list(map(int, m)) for m in re.findall(r"^(\d+), (\d+), (\d+)$", q, re.M)]
    a, b = map(int, re.search(r"^(\d+), (\d+), \?$", q, re.M).groups())
    more = [lambda a, b, k: a * b - k, lambda a, b, k: k * (a - b), lambda a, b, k: k * (b - a), lambda a, b, k: k * b - a, lambda a, b, k: b * b + a + k, lambda a, b, k: b * b - a + k,
            lambda a, b, k: a * a + b * b + k, lambda a, b, k: a + b - k, lambda a, b, k: k * a * b, lambda a, b, k: a * a + k * b, lambda a, b, k: k * a + (k + 1) * b, lambda a, b, k: a * a - b - k]
    return {str(f(a, b, k)) for f in list(RULES.values()) + more for k in range(0, 13) if all(f(x, y, k) == z for x, y, z in rows)}


# ------------------------------------------------------------------ 5. code lock: which digits are right?
def _marks(code, guess):
    place = sum(x == y for x, y in zip(code, guess))
    return place, len(set(code) & set(guess)) - place


def _say_marks(m):
    place, other = m
    d = lambda k: f"{WORDNUM[k]} digit{'s' * (k > 1)}"
    if m == (0, 0):
        return "no digit is right"
    if not other:
        return f"{d(place)} right and in the right place, the others are wrong"
    if not place:
        return f"{d(other)} right but in the wrong place, the others are wrong"
    return f"{d(place)} right and in the right place, and {d(other)} right but in the wrong place"


def gen_code(rng, level):
    digits = "0123456789" if level == 3 else "123456"
    codes = ["".join(p) for p in itertools.permutations(digits, 3)]
    code = rng.choice(codes)
    left, clues = codes, []
    for _ in range(40):
        g = "".join(rng.sample(digits, 3))
        m = _marks(code, g)
        new = [c for c in left if _marks(c, g) == m]
        if g != code and sum(m) < 3 and len(new) < len(left):
            clues.append((g, m))
            left = new
        if len(left) == 1:
            break
    if len(left) != 1 or not 2 <= len(clues) <= level + 3:
        return None
    first = [c for c in codes if all(_marks(c, g) == m for g, m in clues[:2])]
    q = (f"A lock opens with a code of three different digits{' from 1 to 6' if level < 3 else ''}. These attempts were made:\n" + "\n".join(f"{g}: {_say_marks(m)}." for g, m in clues)
         + "\nWhat is the code? " + rng.choice(["Answer with just the three digits.", "Give only the three digits, without spaces."]))
    return record("code", level, q, code, "sequence", [f"Attempts 1 and 2 leave {len(first)} possible codes" + (f": {', '.join(first)}." if len(first) <= 12 else "."),
                                                      f"Checking them against every attempt, only {code} fits."] + [f"{g} against {code}: {_say_marks(m)}." for g, m in clues])


def check_code(q):
    digits = "123456" if "from 1 to 6" in q else "0123456789"
    clues = re.findall(r"^(\d{3}): (.*)\.$", q, re.M)
    ok = set()
    for a in digits:
        for b in digits:
            for c in digits:
                code = a + b + c
                if len({a, b, c}) == 3 and all(_say_marks((sum(code[i] == g[i] for i in range(3)), sum(code[i] != g[i] and g[i] in code for i in range(3)))) == t for g, t in clues):
                    ok.add(code)
    return ok


# ------------------------------------------------------------------ 6. matching people with things
SETS = [("has", "a different pet", ["cat", "dog", "parrot", "rabbit", "goldfish"], "the {}"), ("plays", "a different sport", ["cricket", "hockey", "tennis", "chess", "football"], "{}"),
        ("comes from", "a different city", ["Delhi", "Mumbai", "Chennai", "Kolkata", "Jaipur"], "{}"), ("likes", "a different fruit", ["mango", "apple", "banana", "guava", "papaya"], "the {}"),
        ("drives", "a different vehicle", ["car", "bus", "truck", "van", "tractor"], "the {}")]


def gen_matching(rng, level):
    n = {1: 3, 2: 4, 3: 4}[level]
    ppl, sets = rng.sample(NAMES, n), rng.sample(SETS, 1 if level < 3 else 2)
    things = [rng.sample(s[2], n) for s in sets]
    truth = [dict(zip(ppl, rng.sample(t, n))) for t in things]
    worlds = [[dict(zip(ppl, p)) for p in itertools.permutations(t)] for t in things]
    worlds = [list(w) for w in itertools.product(*worlds)]
    clues = []
    for k, (s, t) in enumerate(zip(sets, truth)):
        th = lambda x, s=s: s[3].format(x)
        for p in ppl:
            clues += [(f"{p} does not {({'has': 'have', 'plays': 'play', 'comes from': 'come from', 'likes': 'like', 'drives': 'drive'})[s[0]]} {th(x)}.", lambda w, k=k, p=p, x=x: w[k][p] != x) for x in t.values() if t[p] != x]
            if rng.random() < (0.35 if level > 1 else 0.15):
                clues.append((f"{p} {s[0]} {th(t[p])}.", lambda w, k=k, p=p, x=t[p]: w[k][p] == x))
    if level == 3:
        (s1, s2), (t1, t2) = sets, truth
        for p in ppl:
            clues += [(f"The person who {s1[0]} {s1[3].format(t1[p])} also {s2[0]} {s2[3].format(t2[p])}.", lambda w, x=t1[p], y=t2[p]: any(w[0][z] == x and w[1][z] == y for z in ppl))] * 4
    rng.shuffle(clues)
    left, used = worlds, []
    for c in clues:
        new = [w for w in left if c[1](w)]
        if len(new) < len(left):
            used.append(c)
            left = new
        if len(left) == 1:
            break
    if len(left) != 1:
        return None
    for c in used[:]:
        rest = [d for d in used if d is not c]
        if sum(all(d[1](w) for d in rest) for w in worlds) == 1:
            used = rest
    if len(used) < 2:
        return None
    rng.shuffle(used)
    k = rng.randrange(len(sets))
    p = rng.choice(ppl)
    q = f"{join(ppl)} are friends. " + " ".join(f"Each of them {s[0]} {s[1]}: {join([s[3].format(x) for x in t], 'or')}." for s, t in zip(sets, things)) + "\n" + "\n".join(f"{i}. {c[0]}" for i, c in enumerate(used, 1))
    ask = {"has": "Who has", "plays": "Who plays", "comes from": "Who comes from", "likes": "Who likes", "drives": "Who drives"}[sets[k][0]]
    q += f"\n{ask} {sets[k][3].format(truth[k][p])}? {hint(rng, 'name')}"
    steps = []
    for s, t in zip(sets, truth):
        steps.append("The clues leave only this assignment: " + ", ".join(f"{x} {s[0]} {s[3].format(t[x])}" for x in ppl) + ".")
    return record("matching", level, q, p, "name", steps)


def check_matching(q):
    head, body = q.split("\n", 1)
    ppl = re.split(r", | and ", head.split(" are friends")[0])
    groups = [[x.removeprefix("the ") for x in re.split(r", | or ", g)] for g in re.findall(r": ([^:.]*)\.", head)]
    clues, ask = re.findall(r"^\d+\. (.*)\.$", body, re.M), re.search(r"^Who .*?(\w+)\?", body, re.M)[1]
    where = {x: i for i, g in enumerate(groups) for x in g}
    out = set()
    for w in itertools.product(*[itertools.permutations(ppl) for _ in groups]):       # who[thing], the other way round
        who = {x: p for g, perm in zip(groups, w) for x, p in zip(g, perm)}
        ok = True
        for c in clues:
            things = [x for x in re.findall(r"\w+", c) if x in where]
            if c.startswith("The person"):
                ok = who[things[0]] == who[things[1]]
            else:
                ok = (who[things[0]] == c.split()[0]) != ("does not" in c)
            if not ok:
                break
        if ok:
            out.add(who[ask])
    return out


# ------------------------------------------------------------------ 7. tracking: things that change places
def gen_tracking(rng, level):
    n, k = {1: (4, 3), 2: (5, 4), 3: (6, 6)}[level]
    things = rng.choice([("books", rng.sample(["red", "blue", "green", "yellow", "black", "white", "brown"], n)), ("cards", rng.sample("ABCDEFGHKLMN", n)), ("children", rng.sample(NAMES, n))])
    row = list(things[1])
    pos = {x: i for i, x in enumerate(row)}       # the generator follows positions, the checker rebuilds the list
    kind, moves, steps = things[0], [], [f"Start: {', '.join(row)}."]
    nm = lambda x: f"the {x} book" if kind == "books" else f"card {x}" if kind == "cards" else x
    for _ in range(k):
        m = rng.choice(["swap", "swap", "end"] + (["ends", "reverse"] if level > 1 and not any("row" in x for x in moves) else []))
        if m == "swap":
            x, y = rng.sample(row, 2)
            pos[x], pos[y] = pos[y], pos[x]
            moves.append(f"{nm(x)} and {nm(y)} change places")
        elif m == "ends":
            moves.append("the first and the last in the row change places")
            inv = {i: x for x, i in pos.items()}
            pos[inv[0]], pos[inv[n - 1]] = n - 1, 0
        elif m == "end":
            x, left = rng.choice(row), rng.random() < 0.5
            old = pos[x]
            pos = {y: (i + 1 if i < old else i) if left else (i - 1 if i > old else i) for y, i in pos.items()}
            pos[x] = 0 if left else n - 1
            moves.append(f"{nm(x)} moves to the {'left' if left else 'right'} end")
        else:
            pos = {y: n - 1 - i for y, i in pos.items()}
            moves.append("the whole row is reversed")
        steps.append(f"{moves[-1][0].upper() + moves[-1][1:]}: {', '.join(sorted(pos, key=pos.get))}.")
    now = sorted(pos, key=pos.get)
    verb = {"books": f"{n} books stand on a shelf, from left to right: {', '.join(row)}.", "cards": f"{n} cards lie in a row, from left to right: {', '.join(row)}.", "children": f"{n} children stand in a line, from left to right: {', '.join(row)}."}[kind]
    seq = ["First", "Then", "After that", "Next", "Then", "Finally"]
    text = " ".join(f"{seq[i] if i < k - 1 or k == 1 else 'Finally'}, {m}." for i, m in enumerate(moves))
    i, side = rng.randrange(n), rng.choice(["left", "right"])
    ans = now[i] if side == "left" else now[n - 1 - i]
    ask = {"books": "Which book", "cards": "Which card", "children": "Who"}[kind]
    q = f"{verb} {text} {ask} is {ORD[i + 1]} from the {side} now? " + ({"books": "Answer with just the colour.", "cards": "Answer with just the letter.", "children": hint(rng, "name")}[kind])
    return record("tracking", level, q, ans, "word" if kind == "books" else "sequence" if kind == "cards" else "name", steps + [f"{ordn(i + 1)} from the {side}: {ans}."])


def check_tracking(q):
    row = re.search(r"from left to right: (.*?)\.", q)[1].split(", ")
    for m in re.findall(r"(?:First|Then|After that|Next|Finally), (.*?)\.", q):
        hit = [w for w in re.findall(r"\w+", m) if w in row]
        if "first and the last" in m:
            row = [row[-1]] + row[1:-1] + [row[0]]
        elif "change places" in m:
            a, b = hit
            row = [b if x == a else a if x == b else x for x in row]
        elif "reversed" in m:
            row = row[::-1]
        else:
            rest = [x for x in row if x != hit[0]]
            row = [hit[0]] + rest if "left end" in m else rest + [hit[0]]
    w, side = re.search(r"is (\w+) from the (left|right) now", q).groups()
    return {(row if side == "left" else row[::-1])[ORD.index(w) - 1]}


# ------------------------------------------------------------------ 8. climbing and slipping
def gen_climb(rng, level):
    up, down = rng.randint(3, 12), rng.randint(1, 8)
    if down >= up:
        return None
    who, hole = rng.choice([("snail", "wall"), ("frog", "well"), ("monkey", "pole"), ("caterpillar", "tree")])
    if level == 1:
        d = rng.randint(3, 12)
        h = (up - down) * d
        q = f"A {who} climbs {up} metres each day and slips back {down} metre{'s' * (down > 1)} each night. It starts at the bottom of a very high {hole} on the first morning. How many metres above the start is it after {d} full days and nights?"
        return record("climb", level, f"{q} {hint(rng, 'integer')}", h, "integer", [f"Each day and night it gains {up} - {down} = {up - down} metres.", f"After {d} days and nights: {d} x {up - down} = {h} metres."])
    H = rng.randint(up + 2, 60)
    d = -(-(H - up) // (up - down)) + 1
    if d > 40:
        return None
    if level == 2:
        q = f"A {who} is at the bottom of a {hole} {H} metres high. Each day it climbs {up} metres, and each night it slips back {down} metre{'s' * (down > 1)}. On which day does it reach the top for the first time? Give the number of the day."
        return record("climb", level, f"{q} {hint(rng, 'integer')}", d, "integer",
                      [f"On the last day it does not slip back, so before that day it must be at {H} - {up} = {H - up} metres or higher.", f"It gains {up - down} metres per day and night: {H - up} / {up - down} rounded up = {d - 1}.", f"It reaches the top on day {d - 1} + 1 = {d}."])
    leak, fill, V = down, up, H * 5
    t = -(-(V - fill) // (fill - leak))
    q = f"A tank holds {V} litres and is empty. In every odd minute a pump adds {fill} litres, and in every even minute {leak} litre{'s' * (leak > 1)} leak{'' if leak > 1 else 's'} out. In which minute does the tank become full for the first time? Give the number of the minute."
    m = 2 * t + 1
    return record("climb", level, f"{q} {hint(rng, 'integer')}", m, "integer",
                  [f"Every two minutes the tank gains {fill} - {leak} = {fill - leak} litres.", f"Before the last filling it must hold at least {V} - {fill} = {V - fill} litres.", f"That takes {V - fill} / {fill - leak}, rounded up = {t} pairs of minutes.", f"It is full in minute 2 x {t} + 1 = {m}."])


def check_climb(q):
    n = ints(q)
    if "full days and nights" in q:
        h = 0
        for _ in range(n[2]):
            h += n[0]
            h -= n[1]
        return {str(h)}
    H, up, down = n[:3]
    h = t = 0
    odd = "odd minute" in q
    while True:
        t += 1
        h += up
        if h >= H:
            return {str(2 * t - 1 if odd else t)}
        h -= down


# ------------------------------------------------------------------ 9. things that happen together
def gen_bells(rng, level):
    k = 2 if level == 1 else 3
    iv = rng.sample([4, 5, 6, 8, 9, 10, 12, 15, 16, 18, 20, 24, 25, 30, 36, 40, 45], k)
    L = math.lcm(*iv)
    if L in iv or L > 720:
        return None
    s = rng.randint(6, 12) * 60 + rng.choice([0, 0, 15, 30])
    thing, does, do = rng.choice([("bells", "rings", "ring"), ("lights", "flashes", "flash"), ("buses", "leaves the station", "leave the station"), ("alarms", "goes off", "go off")])
    base = f"{WORDNUM[k].capitalize()} {thing} {do} together at {clock(s)}. " + " ".join(f"The {ORD[i + 1]} one {does} every {v} minutes." for i, v in enumerate(iv))
    if level < 3:
        q = f"{base} At what time do they {do} together next? {TIME}"
        return record("bells", level, q, clock(s + L), "time", [f"They are together again after the least common multiple of {join(iv)}, which is {L} minutes.", f"{clock(s)} + {L // 60} h {L % 60} min = {clock(s + L)}."])
    H = rng.randint(4, 14)
    c = H * 60 // L + 1
    if c < 2:
        return None
    q = f"{base} How many times do they {do} together in the {H} hours from {clock(s)}, counting the start{' and the end' if H * 60 % L == 0 else ''}? {hint(rng, 'integer')}"
    return record("bells", level, q, c, "integer", [f"The least common multiple of {join(iv)} is {L}, so they are together every {L} minutes.", f"{H} hours = {H * 60} minutes, and {H * 60} / {L} rounded down = {c - 1}.", f"With the start: {c - 1} + 1 = {c}."])


def check_bells(q):
    iv = [int(x) for x in re.findall(r"every (\d+) minutes", q)]
    h, m = map(int, re.search(r"at (\d\d):(\d\d)", q).groups())
    hits = [t for t in range(0, 24 * 60 + 1) if all(t % v == 0 for v in iv)]
    if "At what time" in q:
        return {clock(h * 60 + m + hits[1])}
    H = int(re.search(r"in the (\d+) hours", q)[1])
    return {str(sum(t <= H * 60 for t in hits))}


# ------------------------------------------------------------------ 10. gaps: posts, cuts, floors and strokes
def gen_gaps(rng, level):
    kind = rng.choice({1: ["trees", "cut"], 2: ["round", "both", "floors", "cut2"], 3: ["strike", "square", "cut2", "strike"]}[level])
    d, n = rng.randint(2, 15), rng.randint(5, 40)
    rec = lambda q, a, st: record("gaps", level, f"{q} {hint(rng, 'integer')}", a, "integer", st)
    what = rng.choice(["trees", "lamp posts", "flags"])
    if kind == "trees":
        if rng.random() < 0.5:
            return rec(f"{what.capitalize()} stand along one side of a straight road {d * n} metres long, {d} metres apart, with one at each end. How many {what} are there?", n + 1, [f"Gaps = {d * n} / {d} = {n}.", f"One more than the gaps: {n + 1}."])
        return rec(f"{n + 1} {what} stand in a straight line at equal distances. The distance between two neighbours is {d} metres. How many metres is it from the first to the last?", d * n, [f"{n + 1} {what} have {n} gaps.", f"{n} x {d} = {d * n} metres."])
    if kind == "both":
        return rec(f"{what.capitalize()} are to stand along both sides of a straight road {d * n} metres long, {d} metres apart, with one at each end of each side. How many {what} are needed?", 2 * (n + 1), [f"One side: {d * n} / {d} = {n} gaps, so {n + 1} {what}.", f"Both sides: 2 x {n + 1} = {2 * n + 2}."])
    if kind == "round":
        return rec(f"{what.capitalize()} stand around a circular lake, {d} metres apart. The path around the lake is {d * n} metres long. How many {what} are there?", n, [f"Around a closed path there are as many {what} as gaps.", f"{d * n} / {d} = {n}."])
    if kind == "square":
        s = rng.randint(4, 25)
        return rec(f"Posts stand along the four sides of a square field, with one post at each corner. Each side has {s} posts, counting the corners. How many posts are there altogether?", 4 * s - 4, [f"4 x {s} = {4 * s} counts each corner twice.", f"{4 * s} - 4 = {4 * s - 4}."])
    if kind == "cut":
        p, t = rng.randint(3, 15), rng.randint(2, 9)
        return rec(f"A carpenter needs {t} minutes to saw once through a log. How many minutes does it take to saw the log into {p} pieces?", t * (p - 1), [f"{p} pieces need {p - 1} cuts.", f"{p - 1} x {t} = {t * (p - 1)} minutes."])
    if kind == "cut2":
        p, p2, t = rng.randint(3, 9), rng.randint(4, 15), rng.randint(2, 9)
        if p == p2:
            return None
        return rec(f"A carpenter saws a log into {p} pieces in {t * (p - 1)} minutes. How many minutes does it take to saw a log of the same thickness into {p2} pieces at the same speed?", t * (p2 - 1), [f"{p} pieces need {p - 1} cuts, so one cut takes {t * (p - 1)} / {p - 1} = {t} minutes.", f"{p2} pieces need {p2 - 1} cuts: {p2 - 1} x {t} = {t * (p2 - 1)} minutes."])
    if kind == "floors":
        a, b, t = rng.randint(3, 8), rng.randint(4, 15), rng.randint(3, 20)
        if a == b:
            return None
        return rec(f"A lift goes from the 1st floor to the {ordn(a)} floor in {t * (a - 1)} seconds without stopping. At the same speed, how many seconds does it need from the 1st floor to the {ordn(b)} floor?", t * (b - 1), [f"From floor 1 to floor {a} there are {a - 1} storeys, so one takes {t * (a - 1)} / {a - 1} = {t} seconds.", f"To floor {b}: {b - 1} x {t} = {t * (b - 1)} seconds."])
    a, b = rng.sample(range(3, 13), 2)
    t = rng.randint(1, 6)
    return rec(f"A clock strikes {a} times at {a} o'clock, and {t * (a - 1)} seconds pass from the first stroke to the last. The pauses are always equal. How many seconds pass from the first stroke to the last at {b} o'clock?", t * (b - 1), [f"{a} strokes have {a - 1} pauses, so one pause is {t * (a - 1)} / {a - 1} = {t} seconds.", f"{b} strokes have {b - 1} pauses: {b - 1} x {t} = {t * (b - 1)} seconds."])


def check_gaps(q):
    n = ints(q)
    if "circular" in q:
        d, L = n[:2]
        return {str(len({x * d % L for x in range(5000)}))}
    if "one side of a straight road" in q or "both sides" in q:
        L, d = n[:2]
        return {str(len(range(0, L + 1, d)) * (2 if "both sides" in q else 1))}
    if "from the first to the last?" in q and "metres" in q:
        return {str([i * n[1] for i in range(n[0])][-1])}
    if "square field" in q:
        s = n[0] - 1
        return {str(len({(x, y) for x in range(s + 1) for y in range(s + 1) if x in (0, s) or y in (0, s)}))}
    if "saw once" in q:
        return {str(sum(n[0] for _ in range(1, n[1])))}
    if "lift" in q:
        a, t, b = n[1], n[2], n[4]
    elif "strikes" in q:
        a, t, b = n[0], n[2], n[3]
    else:
        a, t, b = n[:3]
    return {str(x) for x in range(1, 5000) if F(x, b - 1) == F(t, a - 1)}


NEW_TYPES = {"motion": (gen_motion, check_motion), "profit": (gen_profit, check_profit), "shares": (gen_shares, check_shares), "table": (gen_table, check_table),
             "code": (gen_code, check_code), "matching": (gen_matching, check_matching), "tracking": (gen_tracking, check_tracking), "climb": (gen_climb, check_climb),
             "bells": (gen_bells, check_bells), "gaps": (gen_gaps, check_gaps)}
