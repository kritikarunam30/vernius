"""Longer versions of four starter-kit types, each with a worked solution (27 Dec). Used only to BUILD training data.

Our best model knows the method for these types but slips in long chains. These puzzles are longer than the kit's level 3. The longest
puzzles in our tests (`harder` in tune and lockbox) stay longer than any of these, so the tests still measure something new:

              kit, level 3                    here                              our tests
  direction   4-6 turns, 6 walks, 4+3 walks   5-8 turns, 7-9 walks, 5+4 walks   7-9 turns, 8-10 walks, up to 6+5 walks
  blood       3-4 links                       4-5 links                         5-6 links
  coding      one or two simple steps         two or three steps                reversal and alternating shifts, number codes
  calendar    clock error within one day      12-30 hours, dates 3 years apart  20-50 hours, dates up to 195 years apart

Every generator has its own checker, which reads only the question and works the answer out in a different way."""
import datetime as dt
import itertools
import os
import random
import re
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from common import record
from kit_harder import ASSUME, GEND, MEN, MON, RELS, WD, WOMEN, WORDS, check_blood, check_calendar, check_direction, _compass, _fd

DIRS = ["North", "North-East", "East", "South-East", "South", "South-West", "West", "North-West"]
ASK_DIR, ASK_INT = "Answer with just the direction (e.g. North, South-West).", "Answer with just the integer."
PLACES = ["home", "the library", "the school gate", "the temple", "the market"]
AZ = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CODE_WORDS = ("ANCHOR AUTUMN BASKET BOTTLE BUTTON CANDLE CARPET CIRCLE COFFEE CORNER COTTON DESERT DINNER DRAGON ENGINE FABRIC FATHER FLOWER FROZEN GALAXY GENTLE GINGER GUITAR "
              "HAMMER HELMET ISLAND JACKET LADDER LEMONS MAGNET MARBLE MEADOW MOTHER NEEDLE OYSTER PALACE PARADE PENCIL PEPPER PILLOW RABBIT RIBBON SADDLE SHADOW SPIDER STREAM SUMMER TICKET TUNNEL TURKEY VIOLET WALNUT WINDOW YELLOW "
              "BALCONY BICYCLE CABINET CAPTAIN CHICKEN COTTAGE CRYSTAL CURTAIN DOLPHIN EVENING FEATHER GALLERY HOLIDAY JASMINE LEATHER MORNING MUSTARD ORCHARD PAINTER PYRAMID RAINBOW SANDALS SCHOLAR STATION THUNDER TRUMPET VILLAIN WEATHER").split()
CODE_WORDS = [w for w in CODE_WORDS if w not in WORDS]      # the words of our own tests are not used here


# ---------------------------------------------------------------- direction
def gen_direction(rng, level):
    n = rng.sample(MEN + WOMEN, 2)
    if rng.random() < 0.4:
        d = h = rng.randrange(8)
        qs, steps = [], ["Number the directions clockwise in steps of 45 degrees: North 0, North-East 1, East 2, South-East 3, South 4, South-West 5, West 6, North-West 7. Clockwise adds, anticlockwise subtracts (mod 8).",
                         f"Start: {DIRS[d]} = {d}."]
        for _ in range(rng.randint(5, 8)):
            k, cw = rng.randint(1, 6), rng.random() < 0.5
            new = h + k if cw else h - k
            wrap = f" -> {new % 8}" if new != new % 8 else ""
            steps.append(f"{45 * k} degrees {'clockwise' if cw else 'anticlockwise'} = {k} steps: {h} {'+' if cw else '-'} {k} = {new}{wrap}, {DIRS[new % 8]}.")
            h = new % 8
            qs.append(f"{n[0]} turns {45 * k} degrees {'clockwise' if cw else 'anticlockwise'}.")
        return record("direction", level, f"{n[0]} is standing and facing {DIRS[d]}. {' '.join(qs)} Which direction is {n[0]} facing now? {ASK_DIR}", DIRS[h], "direction", steps)
    place = rng.choice(PLACES)

    def walk(p, k):
        x = y = 0
        h, L = rng.randrange(4), rng.randint(2, 15)
        q, s = [f"{p} walks {L} km towards the {DIRS[2 * h]}."], []
        for i in range(k):
            x, y = x + L * (0, 1, 0, -1)[h], y + L * (1, 0, -1, 0)[h]
            s.append((f"Walk {L} km {DIRS[2 * h]}" if i == 0 else f"Turn {t}, now facing {DIRS[2 * h]}; walk {L} km") + f": position ({x}, {y}).")
            if i < k - 1:
                t = rng.choices(["right", "left", "around"], [5, 5, 1])[0]
                h, L = (h + {"right": 1, "left": 3, "around": 2}[t]) % 4, rng.randint(2, 15)
                q.append(f"Then {p} turns {t} and walks {L} km.")
        return " ".join(q), s, x, y
    two = rng.random() < 0.5
    q, s, x, y = walk(n[0], rng.randint(4, 5) if two else rng.randint(7, 9))
    steps = [f"Place {place} at (0, 0) with North as +y and East as +x."]
    if two:
        q2, s2, u, v = walk(n[1], 4)
        steps += [f"{n[0]}:"] + s + [f"{n[1]}:"] + s2 + [f"{n[1]}'s position relative to {n[0]}: ({u} - ({x}), {v} - ({y})) = ({u - x}, {v - y})."]
        x, y, head = u - x, v - y, f"{n[0]} and {n[1]} both start from {place}. {q} {q2}"
        ask = (f"At the end, in which direction is {n[1]} from {n[0]}?", f"What is the straight-line distance (in km) between {n[0]} and {n[1]} at the end?")
    else:
        steps += s
        head = f"{n[0]} starts from {place}. {q}"
        ask = (f"In which direction is {n[0]}'s final position from {place}?", f"What is the straight-line distance (in km) between {n[0]}'s final position and {place}?")
    if (x, y) == (0, 0):
        return None
    r = round((x * x + y * y) ** 0.5)
    if r * r == x * x + y * y:
        return record("direction", level, f"{head} {ask[1]} {ASK_INT}", r, "integer", steps + [f"Distance = sqrt({abs(x)}^2 + {abs(y)}^2) = sqrt({x * x + y * y}) = {r}."])
    if rng.random() < 0.7:
        return None      # keeps distance questions common enough
    c = _compass(x, y)
    return record("direction", level, f"{head} {ask[0]} {ASK_DIR}", c, "direction", steps + [f"The offset ({x}, {y}) points {c}."])


# ---------------------------------------------------------------- blood relations: a chain of 4 or 5 links, solved link by link
NEUTRAL = {"parent": "parent", "child": "child", "sib": "sibling", "spouse": "spouse"}


def gen_blood(rng, level):
    pools = {True: iter(rng.sample(MEN, len(MEN))), False: iter(rng.sample(WOMEN, len(WOMEN)))}
    P = {}       # name -> [male, father, mother, husband or wife]

    def new(male, f=None, m=None):
        x = next(pools[male])
        P[x] = [male, f, m, None]
        return x

    def marry(x):
        s = new(not P[x][0])
        P[x][3], P[s][3] = s, x
        return s

    def children(x, k):
        s = P[x][3]
        f, m = (x, s) if P[x][0] else (s, x)
        return [new(rng.random() < 0.5, f, m) for _ in range(k)]
    root = new(True)
    marry(root)
    for x in rng.sample(children(root, 3), 2):
        marry(x)
        y = rng.choice(children(x, 2))
        marry(y)
        children(y, 1)
    par = lambda x: {p for p in P[x][1:3] if p}
    kids = lambda x: {c for c in P if x in par(c)}
    sibs = lambda x: {y for y in P if y != x and par(x) and par(y) == par(x)}
    sp = lambda x: {P[x][3]} - {None}
    many = lambda f, s: {z for x in s for z in f(x)}

    def edge(x, y):
        return next((k for k, s in (("parent", par(y)), ("child", kids(y)), ("sib", sibs(y)), ("spouse", sp(y))) if x in s), None)

    def rel(x, y):       # what x is to y, in one word
        g = 0 if P[x][0] else 1
        if edge(x, y):
            return GEND[edge(x, y)][g]
        for s, w in ((many(par, par(y)), ("grandfather", "grandmother")), (many(kids, kids(y)), ("grandson", "granddaughter")), (many(sibs, par(y)), ("uncle", "aunt")),
                     (many(kids, sibs(y)), ("nephew", "niece")), (many(kids, many(sibs, par(y))), ("cousin", "cousin")), (many(par, sp(y)), ("father-in-law", "mother-in-law")),
                     (many(sp, kids(y)), ("son-in-law", "daughter-in-law")), (many(sibs, sp(y)) | many(sp, sibs(y)), ("brother-in-law", "sister-in-law"))):
            if x in s:
                return w[g]
        return None
    a = rng.choice(list(P))
    path, want = [a], rng.randint(4, 5)
    while len(path) <= want:
        nx = [y for y in P if y not in path and edge(path[-1], y)]
        if not nx:
            return None
        path.append(rng.choice(nx))
    b, rels = path[-1], [rel(a, y) for y in path[1:]]
    if None in rels or rels[-1] in ("father", "mother", "son", "daughter", "husband", "wife"):
        return None
    facts, sexed = [], set()
    for x, y in zip(path, path[1:]):
        x, y = (y, x) if rng.random() < 0.5 else (x, y)
        w = GEND[edge(x, y)][0 if P[x][0] else 1]
        sexed.add(x)
        facts.append(rng.choice([f"{x} is {y}'s {w}.", f"{x} is the {w} of {y}."]))
    rng.shuffle(facts)
    if a not in sexed:
        facts.append(f"{a} is {'male' if P[a][0] else 'female'}.")
    steps = [f"Chain of links: {' - '.join(path)}.", f"{a} is {path[1]}'s {rels[0]}."]
    for i in range(1, len(path) - 1):
        x, y = path[i], path[i + 1]
        w = GEND[edge(x, y)][0 if P[x][0] else 1] if x in sexed else NEUTRAL[edge(x, y)]
        steps.append(f"{a} is {x}'s {rels[i - 1]} and {x} is {y}'s {w}, so {a} is {y}'s {rels[i]}.")
    intro = rng.choice(["Read the following facts about a family.", "Consider these statements about the members of a joint family.", "Here is what we know about a family."])
    ask = rng.choice([f"How is {a} related to {b}?", f"What is {a} to {b}?", f"Which relation does {a} bear to {b}?"])
    return record("blood", level, f"{intro} {' '.join(facts)} {ASSUME} {ask} Complete the sentence \"{a} is {b}'s ____.\" Choose one word from: {RELS}. Answer with just the word.", rels[-1], "word", steps)


def check_long_blood(q):
    a, b = re.search(r'sentence "(\w+) is (\w+)\'s ____', q).groups()
    return check_blood(re.sub(r"(How is|What is|Which relation does) \w+ [^?]*\?", f"How is {a} related to {b}?", q))


# ---------------------------------------------------------------- coding: two or three steps
_sg = lambda k: f"+{k}" if k >= 0 else str(k)
_opp = lambda w: "".join(AZ[25 - AZ.index(c)] for c in w)
_diff = lambda x, y: [(AZ.index(d) - AZ.index(c) + 12) % 26 - 12 for c, d in zip(x, y)]
_move = lambda w, ks: "".join(AZ[(AZ.index(c) + k) % 26] for c, k in zip(w, ks))


def _shifts(kind, p, n):
    return [p[0]] * n if kind == "same" else [p[i % 2] for i in range(n)] if kind == "alternate" else [p[0] + p[1] * i for i in range(n)]


def _pattern(ks):
    if len(set(ks)) == 1:
        return "same", (ks[0],)
    if len(set(ks[::2])) == len(set(ks[1::2])) == 1:
        return "alternate", (ks[0], ks[1])
    if len({b - a for a, b in zip(ks, ks[1:])}) == 1:
        return "growing", (ks[0], ks[1] - ks[0])
    return None


def _say(kind, p):
    way = lambda k: f"{abs(k)} place{'s' * (abs(k) != 1)} {'forward' if k > 0 else 'backward'}"
    return "no further shift" if p == (0,) else f"move each letter {way(p[0])}" if kind == "same" else f"shift the letters alternately by {_sg(p[0])} and {_sg(p[1])}" if kind == "alternate" \
        else f"shift the letters by {', '.join(_sg(p[0] + p[1] * i) for i in range(3))} and so on"


def gen_coding(rng, level):
    words = rng.sample(CODE_WORDS, 3)
    rev, opp = rng.choice([(1, 0), (1, 0), (0, 1), (1, 1)])
    kind = rng.choice(["alternate", "growing"]) if not opp else rng.choice(["same", "same", "alternate"])
    k = lambda: rng.choice([-4, -3, -2, -1, 1, 2, 3, 4, 5])
    p = (rng.choice([-3, -2, -1, 0, 1, 2, 3]),) if kind == "same" else (k(), k()) if kind == "alternate" else (rng.choice([1, 2, 3]), 1) if rng.random() < 0.5 else (rng.choice([-1, -2]), -1)
    if kind == "alternate" and p[0] == p[1]:
        return None
    pre = lambda w, r=rev, o=opp: (_opp(w[::-1]) if o else w[::-1]) if r else _opp(w) if o else w
    enc = lambda w: _move(pre(w), _shifts(kind, p, len(w)))
    (w1, w2, w3), decode = words, rng.random() < 0.45
    c1, c2, c3 = map(enc, words)
    show = lambda x, y: ", ".join(f"{a}->{b} ({_sg(d)})" for a, b, d in zip(x, y, _diff(x, y)))
    names = {(0, 0): None, (1, 0): "the word backwards", (0, 1): "opposite letters (A<->Z, B<->Y, ...)", (1, 1): "the word backwards with opposite letters"}
    steps = [f"Work out the rule from {w1} -> {c1}."]
    for r, o in names:       # the tries in a fixed order, the right one last
        x = pre(w1, r, o)
        how = "Compare directly" if not (r or o) else f"Try {names[r, o]}, {x}"
        if (r, o) == (rev, opp):
            steps.append(f"{how}: {show(x, c1)}. The pattern fits: {_say(kind, p)}.")
            break
        if _pattern(_diff(x, c1)):
            return None      # a simpler rule also explains the first word
        steps.append(f"{how}: {show(x[:4], c1[:4])}. No pattern." if not _pattern(_diff(x[:4], c1[:4])) else f"{how}: {show(x, c1)}. No pattern.")
    first = {(1, 0): "write the word backwards", (0, 1): "replace each letter by its opposite", (1, 1): "write the word backwards and replace each letter by its opposite"}[rev, opp]
    steps += [f"Check with {w2}: {pre(w2)}, then the shifts give {c2}, as given.", f"Rule: {first}, then {_say(kind, p)}."]
    ks = _shifts(kind, p, len(w3))
    if decode:
        y = _move(c3, [-j for j in ks])
        steps.append(f"Undo the shifts for {c3}: " + ", ".join(f"{a}{_sg(-j)}={b}" for a, j, b in zip(c3, ks, y)) + f", giving {y}.")
        if opp:
            steps.append(f"Opposite letters of {y}: {_opp(y)}.")
            y = _opp(y)
        if rev:
            steps.append(f"Read {y} backwards: {y[::-1]}.")
        ask, ans, typ = rng.choice([f"Which word is written as {c3} in that code?", f"Using the same rule, decode {c3}."]) + " Answer with just the word in capital letters.", w3, "word"
    else:
        x = w3
        if rev:
            steps.append(f"{x} backwards: {x[::-1]}.")
            x = x[::-1]
        if opp:
            steps.append(f"Opposite letters of {x}: {_opp(x)}.")
            x = _opp(x)
        steps.append(f"Shift {x}: " + ", ".join(f"{a}{_sg(j)}={b}" for a, j, b in zip(x, ks, c3)) + f", giving {c3}.")
        ask, ans, typ = rng.choice([f"How is {w3} written in that code?", f"Using the same rule, what is the code for {w3}?"]) + " Answer with just the term, no spaces.", c3, "sequence"
    head = rng.choice(["In a certain code language, every word is coded by applying the same rule to its letters.", "A secret code changes each word letter by letter using one fixed rule.",
                       "In a code, words are written in a disguised form, always following the same rule."])
    return record("coding", level, f"{head} Letters are counted in alphabetical order with wrap-around (after Z comes A, and before A comes Z). {w1} is written as {c1} and {w2} is written as {c2}. {ask}", ans, typ, steps)


def check_coding(q):
    """Tries every rule of the family on both examples and collects all answers that fit."""
    ex = re.findall(r"([A-Z]{4,}) is written as ([A-Z]+)", q)
    m = re.search(r"(?:How is|the code for) ([A-Z]{4,})", q)
    g = None if m else re.search(r"(?:written as|decode) ([A-Z]{4,})(?: in that code\?|\.)", q.split(ex[1][1] + ".", 1)[1])[1]
    num, out = lambda w: [ord(c) - 65 for c in w], set()
    for rev, opp in itertools.product((0, 1), (0, 1)):
        def start(w):
            v = num(w)[::-1] if rev else num(w)
            return [25 - x for x in v] if opp else v
        for a, b in itertools.product(range(26), range(26)):
            for f in (lambda i: (a, b)[i % 2], lambda i: a + (b if b < 13 else b - 26) * i):      # alternating (a = b: the same shift everywhere), growing
                if all(len(x) == len(y) and all((s + f(i)) % 26 == t for i, (s, t) in enumerate(zip(start(x), num(y)))) for x, y in ex):
                    if m:
                        out.add("".join(chr(65 + (s + f(i)) % 26) for i, s in enumerate(start(m[1]))))
                    else:
                        v = [(t - f(i)) % 26 for i, t in enumerate(num(g))]
                        v = [25 - x for x in v] if opp else v
                        out.add("".join(chr(65 + x) for x in (v[::-1] if rev else v)))
    return out


# ---------------------------------------------------------------- calendar
_leap = lambda y: y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)
_day = lambda d: WD[d.weekday()]


def _count_days(a, b):
    """'30 (rest of Mar) + 30 (Apr) + 4 (May)' and the total, for dates a < b less than a year apart."""
    parts, d = [], a
    while (d.year, d.month) != (b.year, b.month):
        nxt = dt.date(d.year + d.month // 12, d.month % 12 + 1, 1)
        n = (nxt - d).days - (1 if d == a else 0)
        parts.append((n, ("rest of " if d == a else "") + MON[d.month - 1][:3]))
        d = nxt
    parts.append(((b - a).days - sum(n for n, _ in parts), MON[b.month - 1][:3]))
    return " + ".join(f"{n} ({m})" for n, m in parts), (b - a).days


def gen_calendar(rng, level):
    a = dt.date(rng.randint(1950, 2090), 1, 1) + dt.timedelta(rng.randrange(365))
    k = rng.randrange(3)
    if k == 0:                                      # a wrong clock, read on the next day
        g, fast, hrs = rng.choice([2, 3, 4, 5, 6, 8, 10, 12]), rng.random() < 0.5, rng.randint(12, 30)
        i = rng.randrange(6)
        st = dt.datetime(2024, 1, 1 + i, rng.randint(5, 22), rng.choice([0, 10, 15, 20, 30, 45]))
        e = st + dt.timedelta(hours=hrs)
        if e.date() == st.date() or (e.date() - st.date()).days > 1:
            return None
        f, m, x, y = e + dt.timedelta(minutes=g * hrs * (1 if fast else -1)), g * hrs, WD[i], _day(e)
        rest = hrs - 24
        how = f"{st:%H:%M} on {x} to {st:%H:%M} on {y} is 24 hours" + (f"; {e:%H:%M} is {abs(rest)} hour{'s' * (abs(rest) != 1)} {'later' if rest > 0 else 'earlier'}: 24 {'+' if rest > 0 else '-'} {abs(rest)} = {hrs} hours." if rest else ".")
        hm = f"{m} minutes" + (f" = {m // 60} h {m % 60} min" if m >= 60 else "")
        return record("calendar", level, f"A wall clock is set to the correct time at {st:%H:%M} on {x}. It {'gains' if fast else 'loses'} {g} minutes every hour (of correct time). What time does the clock show when the correct time is "
                      f"{e:%H:%M} on {y}, the next day? Answer in 24-hour HH:MM format.", f"{f:%H:%M}", "time",
                      [f"Correct time elapsed: {how}", f"The clock {'gains' if fast else 'loses'} {hrs} x {g} = {hm}.", f"Clock shows {e:%H:%M} {'+' if fast else '-'} {m // 60} h {m % 60} min = {f:%H:%M}."])
    if k == 1:                                      # a date up to 3 years away, then some days more
        years, n, fwd = rng.randint(1, 3), rng.randint(10, 60), rng.random() < 0.5
        if (a.month, a.day) == (2, 29):
            return None
        same = dt.date(a.year + years, a.month, a.day)
        b = same + dt.timedelta(rng.randint(20, 200))
        c = b + dt.timedelta(n if fwd else -n)
        feb = [y for y in range(a.year, same.year + 1) if _leap(y) and a < dt.date(y, 2, 29) <= same]
        parts, days = _count_days(same, b)
        tot = years + len(feb) + days + (n if fwd else -n)
        return record("calendar", level, f"{_fd(a)} is a {_day(a)}. On which day of the week does the date exactly {n} days {'after' if fwd else 'before'} {_fd(b)} fall? Use the Gregorian calendar. Answer with just the day of the week.", _day(c), "day",
                      [f"From {_fd(a)} to {_fd(same)}: {years} year{'s' * (years > 1)}, with {len(feb)} leap day{'s' * (len(feb) != 1)}{' (' + ', '.join(f'29 Feb {y}' for y in feb) + ')' if feb else ''}, so {years} + {len(feb)} = {years + len(feb)} odd days.",
                       f"From {_fd(same)} to {_fd(b)}: {parts} = {days} days.",
                       f"Then {n} days {'after' if fwd else 'before'}: {years + len(feb)} + {days} {'+' if fwd else '-'} {n} = {tot}; {tot} mod 7 = {tot % 7}.",
                       f"{tot % 7} day{'s' * (tot % 7 != 1)} after {_day(a)} is {_day(c)}."])
    n, w = rng.randint(30, 120), rng.randrange(7)   # how often a weekday comes up between two dates
    b = a + dt.timedelta(n)
    parts, days = _count_days(a, b)
    full, rest = divmod(n + 1, 7)
    left = [WD[(a.weekday() + i) % 7] for i in range(rest)]
    cnt = full + (WD[w] in left)
    return record("calendar", level, f"{_fd(a)} is a {_day(a)}. How many {WD[w]}s are there from {_fd(a)} to {_fd(b)}, counting both of these dates? {ASK_INT}", cnt, "integer",
                  [f"Days from {_fd(a)} to {_fd(b)}: {parts} = {days}. Counting both dates: {days} + 1 = {n + 1} days.", f"{n + 1} = {full} full weeks + {rest} day{'s' * (rest != 1)}. The full weeks give {full} {WD[w]}s.",
                   (f"The extra day{'s are' if rest > 1 else ' is'} {', '.join(left)}, " + (f"which includes one more {WD[w]}: {full} + 1 = {cnt}." if WD[w] in left else f"with no {WD[w]}, so the total is {cnt}.")) if rest else f"No days are left over, so the total is {cnt}."])


def check_long_calendar(q):
    m = re.search(r"at (\d\d):(\d\d) on (\w+)\. It (gains|loses) (\d+) minutes.*correct time is (\d\d):(\d\d) on (\w+)", q)
    if not m:
        return check_calendar(q)
    a, b = int(m[1]) * 60 + int(m[2]), int(m[6]) * 60 + int(m[7]) + 1440 * ((WD.index(m[8]) - WD.index(m[3])) % 7)
    t = 60 * b + (b - a) * int(m[5]) * (1 if m[4] == "gains" else -1)
    assert t % 60 == 0
    return {f"{t // 60 % 1440 // 60:02d}:{t // 60 % 60:02d}"}


LONG_TYPES = {"direction": (gen_direction, check_direction), "blood": (gen_blood, check_long_blood), "coding": (gen_coding, check_coding), "calendar": (gen_calendar, check_long_calendar)}
