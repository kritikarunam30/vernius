"""Our own puzzle generators: 12 types, levels 1-4 (level 4 is never trained on; it is the 'harder' test).

Each generator returns (question, answer, answer_type, steps, check). The answer and steps come from the forward
construction; `check` is an independent brute-force or simulation solver that must agree and prove uniqueness.
"""
import itertools as it, math, random
from fractions import Fraction as F
from math import comb, gcd

NAMES = ("Aarav Aditi Ananya Arjun Asha Bhavna Divya Farhan Gaurav Imran Ishaan Kabir Kavya Leela Manav Meera Neha "
         "Nikhil Nisha Pooja Pranav Priya Rahul Rohan Sana Siddharth Swati Tarun Vikram Zoya").split()
WORDS = ("planet garden silver market bridge candle forest window rocket pencil butter school orange travel monkey "
         "singer castle danger flower hunter island jacket kitten ladder mirror needle output pocket quartz rabbit "
         "signal temple unique velvet winter yellow basket copper dragon engine").split()
HINT = {"name": "Answer with just the name.", "integer": "Answer with just the integer.",
        "decimal": "Answer with just the number, rounded to 2 decimal places if needed.",
        "word": "Answer with just the word.", "sequence": "Answer with just the term, no spaces."}


def join(xs, last="and"):
    xs = list(map(str, xs))
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + f" {last} " + xs[-1]


def nth(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def num(x):
    """Exact fraction -> answer string, rounded half-up to 2 decimals like the kit."""
    x = F(x)
    if x.denominator == 1:
        return str(x.numerator)
    c = math.floor(abs(x) * 100 + F(1, 2))
    s = f"{c // 100}.{c % 100:02d}".rstrip("0").rstrip(".")
    return ("-" if x < 0 else "") + s


# 1 ---------------------------------------------------------------- ranking
def ranking(r, lv):
    if lv <= 2 and r.random() < 0.6:
        a, b = r.sample(NAMES, 2)
        kind = r.choice(["total", "other_end", "between"] if lv == 2 else ["total", "other_end"])
        place = r.choice(["a row of students", "a queue at a ticket counter", "a class ranking list"])
        left, right = {"a r": ("from the left end", "from the right end"), "a q": ("from the front", "from the back"),
                       "a c": ("from the top", "from the bottom")}[place[:3]]
        if kind == "total":
            x, y = r.randint(4, 30), r.randint(4, 30)
            q = f"In {place}, {a} is {nth(x)} {left} and {nth(y)} {right}. How many people are there in total?"
            return q, str(x + y - 1), "integer", [f"{a} is counted in both positions, so total = {x} + {y} - 1 = {x+y-1}."], \
                lambda: [n for n in range(1, 100) if n - x + 1 == y]
        if kind == "other_end":
            n = r.randint(15, 50); x = r.randint(3, n - 3)
            q = f"In {place} with {n} people, {a} is {nth(x)} {left}. What is {a}'s position {right}? Give the number only."
            return q, str(n - x + 1), "integer", [f"Position {right} = {n} - {x} + 1 = {n-x+1}."], \
                lambda: [list(range(n, 0, -1)).index(x) + 1]
        n = r.randint(20, 50); x = r.randint(2, n // 2 - 3); y = r.randint(2, n // 2 - 3)
        pb = n - y + 1
        q = (f"In {place} with {n} people, {a} is {nth(x)} {left} and {b} is {nth(y)} {right}. "
             f"How many people are between {a} and {b}?")
        return q, str(pb - x - 1), "integer", [f"{b}'s position {left} = {n} - {y} + 1 = {pb}.",
               f"People between = {pb} - {x} - 1 = {pb-x-1}."], lambda: [sum(1 for i in range(1, n + 1) if x < i < n + 1 - y)]
    n = {1: 4, 2: 5, 3: 6, 4: 8}[lv]
    order = r.sample(NAMES, n)                       # order[0] = highest
    more, less, top, bot = r.choice([("taller", "shorter", "tallest", "shortest"), ("older", "younger", "oldest", "youngest"),
                                     ("heavier", "lighter", "heaviest", "lightest"), ("faster", "slower", "fastest", "slowest")])
    pairs = [(order[i], order[i + 1]) for i in range(n - 1)]
    extra = [(order[i], order[j]) for i in range(n) for j in range(i + 2, n)]
    clues = pairs + r.sample(extra, min(lv - 1, len(extra)))
    r.shuffle(clues)
    said = [f"{a} is {more} than {b}." if r.random() < .5 else f"{b} is {less} than {a}." for a, b in clues]
    k = r.randint(1, n)
    ask = (f"Who is the {top}?" if k == 1 else f"Who is the {bot}?" if k == n else
           f"Who is the {nth(k)} {top}?" if r.random() < .5 or k == n - 1 and False else f"Who is the {nth(n-k+1)} {bot}?")
    listed = r.sample(order, n)
    q = f"{join(listed)} are compared with each other, and no two are equal. " + " ".join(said) + " " + ask
    steps = [f"Write each clue as 'greater > smaller': " + ", ".join(f"{a} > {b}" for a, b in clues) + ".",
             f"Link them into one chain: {' > '.join(order)}."]
    if ask.endswith(f"{bot}?") and 1 < k < n:
        steps.append(f"The {nth(n-k+1)} {bot} is number {n-k+1} from the right: {order[k-1]}.")
    else:
        steps.append(f"{ask[7:-1].capitalize()} is number {k} from the left: {order[k-1]}.")
    return q, order[k - 1], "name", steps, lambda: {p[k - 1] for p in it.permutations(listed)
                                                    if all(p.index(a) < p.index(b) for a, b in clues)}


# 2 ---------------------------------------------------------------- syllogisms (conclusion must hold in every case)
NOUNS = ("roses lamps poets rivers engines singers tables clouds bakers mirrors pilots drums kites actors stones "
         "books wolves chairs doctors coins").split()


def _syll_holds(stmts, concl, terms):
    """Classical check over every set of inhabited 'element types'; every category is assumed non-empty."""
    ix = {t: i for i, t in enumerate(terms)}
    cells = [c for c in range(1, 2 ** len(terms))]
    has = lambda c, t: c >> ix[t] & 1
    cells = [c for c in cells if all(not (q == "All" and has(c, a) and not has(c, b)) and
                                     not (q == "No" and has(c, a) and has(c, b)) for q, a, b in stmts)]
    need = [lambda c, t=t: has(c, t) for t in terms]
    for q, a, b in stmts:
        if q == "Some": need.append(lambda c, a=a, b=b: has(c, a) and has(c, b))
        if q == "Some-not": need.append(lambda c, a=a, b=b: has(c, a) and not has(c, b))
    if any(not any(n(c) for c in cells) for n in need):
        return None                                   # statements contradict each other
    q, a, b = concl
    if q in ("All", "No"):                            # fails if some allowed cell violates it
        return not any(has(c, a) and (has(c, b) if q == "No" else not has(c, b)) for c in cells)
    good = lambda c: has(c, a) and (has(c, b) if q == "Some" else not has(c, b))
    rest = [c for c in cells if not good(c)]          # can the conclusion be avoided?
    return any(not any(n(c) for c in rest) for n in need)


def _counter(stmts, concl, terms):
    """Smallest concrete case that fits every statement and breaks the conclusion, written out."""
    ix = {t: i for i, t in enumerate(terms)}
    def true(s, model):
        q, a, b = s
        inb = [c >> ix[b] & 1 for c in model if c >> ix[a] & 1]
        return {"All": all(inb), "No": not any(inb), "Some": any(inb), "Some-not": not all(inb)}[q]
    cells = [c for c in range(1, 2 ** len(terms)) if all(s[0] == "Some" or true(s, [c]) for s in stmts)]
    for size in range(1, 6):
        for m in it.combinations(cells, size):
            if all(any(c >> i & 1 for c in m) for i in range(len(terms))) and all(true(s, m) for s in stmts) and not true(concl, m):
                things = ["in " + join(t for t in terms if c >> ix[t] & 1) if bin(c).count("1") > 1 else "only in " + terms[c.bit_length() - 1] for c in m]
                return (f"take just {['one thing', 'two things', 'three things', 'four things', 'five things'][size-1]}: " + "; ".join(f"{'one' if size > 1 else 'it is'} {x}" for x in things) +
                        f". Every statement holds, but '{_say(concl).lower()}' is false")
    raise AssertionError("no counterexample found")


def _say(s):
    q, a, b = s
    return {"All": f"All {a} are {b}", "No": f"No {a} are {b}", "Some": f"Some {a} are {b}",
            "Some-not": f"Some {a} are not {b}"}[q]


def _syll_why(stmts, concl):
    """One-line reason by chaining 'All' statements; None when no short proof is found."""
    up = lambda t: _reach(t, stmts)
    q, a, b = concl
    path = lambda x, y: up(x).get(y)
    if q == "All" and path(a, b): return f"{path(a, b)}, so all {a} are {b}"
    for s in stmts:
        if q in ("Some", "Some-not") and s[0] == "Some":
            for x, y in ((s[1], s[2]), (s[2], s[1])):
                if path(x, a) is not None:
                    if q == "Some" and path(y, b) is not None:
                        extra = "; ".join(p for p in (path(x, a), path(y, b)) if p)
                        return f"{_say(s)}" + (f"; {extra}" if extra else "") + f", so some {a} are {b}"
                    if q == "Some-not":
                        for m in stmts:
                            if m[0] == "No":
                                for u, v in ((m[1], m[2]), (m[2], m[1])):
                                    if path(y, u) is not None and path(b, v) is not None:
                                        extra = "; ".join(p for p in (path(x, a), path(y, u), path(b, v)) if p)
                                        return f"{_say(s)}; {_say(m)}" + (f"; {extra}" if extra else "") + f", so some {a} are not {b}"
        if q in ("No", "Some-not") and s[0] == "No":
            for u, v in ((s[1], s[2]), (s[2], s[1])):
                if path(a, u) is not None and path(b, v) is not None:
                    extra = "; ".join(p for p in (path(a, u), path(b, v)) if p)
                    return f"{_say(s)}" + (f"; {extra}" if extra else "") + f", so no {a} are {b}" + (f" and some {a} are not {b}" if q == "Some-not" else "")
        if q == "Some-not" and s[0] == "Some-not" and path(s[1], a) is not None and s[2] == b:
            return f"{_say(s)}" + (f"; {path(s[1], a)}" if path(s[1], a) else "") + f", so some {a} are not {b}"
    if q == "Some":
        for t in {x for s in stmts for x in s[1:]}:
            if path(t, a) is not None and path(t, b) is not None:
                extra = "; ".join(p for p in (path(t, a), path(t, b)) if p)
                return f"{extra}, and there is at least one of the {t}, so some {a} are {b}"
    return None


def _reach(t, stmts):
    out, todo = {t: ""}, [t]
    while todo:
        x = todo.pop(0)
        for q, a, b in stmts:
            if q == "All" and a == x and b not in out:
                out[b] = (out[x] + "; " if out[x] else "") + f"all {a} are {b}"
                todo.append(b)
    return out


def syllogism(r, lv):
    n = {1: 3, 2: 3, 3: 4, 4: 5}[lv]
    while True:
        terms = r.sample(NOUNS, n)
        stmts = []
        for i in range(n - 1):
            a, b = terms[i], terms[i + 1]
            q = r.choices(["All", "Some", "No"], [6, 3, 2])[0]
            stmts.append((q, a, b) if r.random() < .8 else (q, b, a))
        pool = [(q, a, b) for q in ("All", "Some", "No", "Some-not") for a, b in it.permutations(terms, 2)
                if (q, a, b) not in stmts and abs(terms.index(a) - terms.index(b)) >= (1 if lv == 1 else 2)]
        two = r.sample(pool, 2)
        vals = [_syll_holds(stmts, c, terms) for c in two]
        if None in vals: continue
        why = [_syll_why(stmts, c) if v else "" for c, v in zip(two, vals)]
        if None in why: continue
        ans = {(True, False): "I", (False, True): "II", (True, True): "both", (False, False): "neither"}[tuple(vals)]
        if ans == "neither" and r.random() < .7: continue   # keep the four answers roughly balanced
        break
    q = ("Assume the statements are true and that each group has at least one member. Statements: " +
         " ".join(_say(s) + "." for s in stmts) + f" Conclusions: I. {_say(two[0])}. II. {_say(two[1])}. "
         "Which conclusion definitely follows? Choose one word from: I, II, both, neither.")
    steps = []
    for lab, c, v, w in zip(("I", "II"), two, vals, why):
        steps.append(f"Conclusion {lab}: {w}. It follows." if v else f"Conclusion {lab}: {_counter(stmts, c, terms)}. It does not follow.")

    def check():     # explicit models: up to 5 individuals, each any combination of memberships
        ix = {t: i for i, t in enumerate(terms)}
        def true(s, model):
            q, a, b = s
            A = [c for c in model if c >> ix[a] & 1]
            inb = [c >> ix[b] & 1 for c in A]
            return {"All": all(inb), "No": not any(inb), "Some": any(inb), "Some-not": not all(inb)}[q]
        cells = [c for c in range(1, 2 ** n) if all(not (s[0] in ("All", "No")) or true(s, [c]) for s in stmts)]
        got = [True, True]
        for size in range(1, min(len(cells), 5) + 1):
            for m in it.combinations(cells, size):
                if all(any(c >> i & 1 for c in m) for i in range(n)) and all(true(s, m) for s in stmts):
                    got = [g and true(c, m) for g, c in zip(got, two)]
        return [{(True, False): "I", (False, True): "II", (True, True): "both", (False, False): "neither"}[tuple(got)]]
    return q, ans, "word", steps, check


# 3 ---------------------------------------------------------------- truth-tellers and liars
def truth(r, lv):
    n = {1: 2, 2: 3, 3: 4, 4: 5}[lv]
    while True:
        ps = r.sample(NAMES, n)
        st = []
        for i in range(n):
            j = r.choice([k for k in range(n) if k != i])
            kind = r.choices(["liar", "truth", "same", "diff", "count"], [4, 3, 2, 2, 1 if n > 2 else 0])[0]
            st.append((kind, j if kind != "count" else r.randint(0, n)))
        def val(i, w):
            k, j = st[i]
            return {"liar": not w[j], "truth": w[j], "same": w[i] == w[j], "diff": w[i] != w[j], "count": sum(w) == j}[k] \
                if k != "count" else sum(w) == j
        sols = [w for w in it.product([True, False], repeat=n) if all(val(i, w) == w[i] for i in range(n))]
        if len(sols) == 1 and 0 < sum(sols[0]) < n: break
    w = sols[0]
    text = {"liar": lambda i, j: f"{ps[j]} is a liar", "truth": lambda i, j: f"{ps[j]} always tells the truth",
            "same": lambda i, j: f"{ps[j]} and I are of the same type", "diff": lambda i, j: f"{ps[j]} and I are of different types",
            "count": lambda i, j: f"exactly {j} of us {'is a truth-teller' if j == 1 else 'are truth-tellers'}"}
    says = [text[k](i, j) for i, (k, j) in enumerate(st)]
    q = (f"On an island, every person is either a truth-teller, who always tells the truth, or a liar, who always lies. "
         f"You meet {join(ps)}. " + " ".join(f"{ps[i]} says, \"{says[i][0].upper() + says[i][1:]}.\"" for i in range(n)) + " ")
    role = lambda b: "a truth-teller" if b else "a liar"
    # reasoning: assume each type for the first person and follow forced consequences
    def follow(first):
        kn, log = {0: first}, [f"Suppose {ps[0]} is {role(first)}."]
        while True:
            worlds = [x for x in it.product([True, False], repeat=n) if all(x[i] == v for i, v in kn.items())]
            prog = False
            for i in range(n):
                ok = [x for x in worlds if val(i, x) == x[i]]
                if not ok:
                    log.append(f"But then {ps[i]}'s statement, \"{says[i]}\", cannot fit. Contradiction.")
                    return log, False
                new = [k for k in range(n) if k not in kn and len({x[k] for x in ok}) == 1]
                if new:
                    for k in new: kn[k] = ok[0][k]
                    log.append(f"From {ps[i]}'s statement, " + join(f"{ps[k]} is {role(kn[k])}" for k in new) + ".")
                    prog = True
                    break
            if not prog:
                return log, len(kn) == n
    bad, b_ok = follow(not w[0]); good, g_ok = follow(w[0])
    if b_ok or not bad[-1].endswith("Contradiction.") or not g_ok:
        return truth(r, lv)
    steps = [" ".join(bad), f"So {ps[0]} is {role(w[0])}. " + " ".join(good[1:]),
             "Every statement now fits: " + ", ".join(f"{p} {'T' if x else 'L'}" for p, x in zip(ps, w)) + "."]
    mode = r.choice(["count"] + (["who"] * 3 if 1 in (sum(w), n - sum(w)) else []))
    if mode == "who":
        want = r.choice([b for b in (True, False) if list(w).count(b) == 1])
        a = ps[w.index(want)]
        return q + f"Who is the only {'truth-teller' if want else 'liar'}?", a, "name", steps, \
            lambda: {ps[x.index(want)] for x in it.product([True, False], repeat=n) if all(val(i, x) == x[i] for i in range(n))}
    return q + "How many of them are liars?", str(n - sum(w)), "integer", steps + [f"Number of liars = {n - sum(w)}."], \
        lambda: {n - sum(x) for x in it.product([True, False], repeat=n) if all(val(i, x) == x[i] for i in range(n))}


# 4 ---------------------------------------------------------------- Venn / set counting
def venn(r, lv):
    A, B, C = r.choice([("tea", "coffee", "juice"), ("cricket", "football", "hockey"), ("Hindi", "English", "Tamil"),
                        ("chess", "carrom", "ludo")])
    verb = {"tea": "drink", "cricket": "play", "Hindi": "speak", "chess": "play"}[A]
    who = r.choice(["people", "students", "employees", "club members"])
    if lv <= 2:
        a, b, ab, none = r.randint(5, 40), r.randint(5, 40), r.randint(3, 25), r.randint(0, 20) if lv == 2 else 0
        tot = a + b + ab + none
        base = f"In a group of {tot} {who}, {a+ab} {verb} {A} and {b+ab} {verb} {B}. "
        base += f"{none} {verb} neither. " if none else f"Everyone {verb}s at least one of the two. "
        k = r.choice(["both", "only", "exact"] if lv == 2 else ["both", "only"])
        s = [f"At least one = {tot} - {none} = {tot-none}.", f"Both = {a+ab} + {b+ab} - {tot-none} = {ab}."]
        chk = lambda f: lambda: {f(x) for x in range(tot + 1) if (a + ab) + (b + ab) - x == tot - none}
        if k == "both": return base + f"How many {verb} both?", str(ab), "integer", s, chk(lambda x: x)
        if k == "only": return base + f"How many {verb} only {A}?", str(a), "integer", s + [f"Only {A} = {a+ab} - {ab} = {a}."], chk(lambda x: a + ab - x)
        return base + f"How many {verb} exactly one of the two?", str(a + b), "integer", \
            s + [f"Exactly one = {tot-none} - {ab} = {a+b}."], chk(lambda x: a + b + 2 * ab - 2 * x)
    hi = 25 if lv == 3 else 90
    a, b, c, ab, bc, ca, abc = (r.randint(2, hi) for _ in range(7)); none = r.randint(1, hi)
    nA, nB, nC, nAB, nBC, nCA = a+ab+ca+abc, b+ab+bc+abc, c+bc+ca+abc, ab+abc, bc+abc, ca+abc
    un = a+b+c+ab+bc+ca+abc; tot = un + none
    base = (f"Among {tot} {who}, {nA} {verb} {A}, {nB} {verb} {B} and {nC} {verb} {C}. {nAB} {verb} both {A} and {B}, {nBC} {verb} both "
            f"{B} and {C}, and {nCA} {verb} both {A} and {C}. ")
    k = r.choice(["none", "all", "only", "exact2"] if lv == 3 else ["only_hidden", "exact1_hidden", "exact2_hidden"])
    S, P = nA + nB + nC, nAB + nBC + nCA
    known = f"{abc} {verb} all three. "
    hidden = f"{none} {verb} none of them. "
    sol3 = [f"At least one = {tot} - {none} = {un}.", f"All three = {un} - ({nA} + {nB} + {nC}) + ({nAB} + {nBC} + {nCA}) = {un} - {S} + {P} = {abc}."]
    chk = lambda f: lambda: {f(x) for x in range(min(nAB, nBC, nCA) + 1) if S - P + x == un}
    if k == "none": return base + known + f"How many {verb} none of the three?", str(none), "integer", \
        [f"At least one = {S} - {P} + {abc} = {un}.", f"None = {tot} - {un} = {none}."], lambda: [tot - sum((a, b, c, ab, bc, ca, abc))]
    if k == "all": return base + hidden + f"How many {verb} all three?", str(abc), "integer", sol3, chk(lambda x: x)
    pre = [] if not k.endswith("hidden") else sol3
    base += known if not pre else hidden
    if k.startswith("only"): return base + f"How many {verb} only {A}?", str(a), "integer", \
        pre + [f"Only {A} = {nA} - {nAB} - {nCA} + {abc} = {a}."], chk(lambda x: nA - nAB - nCA + x)
    if k.startswith("exact2"): return base + f"How many {verb} exactly two of the three?", str(ab+bc+ca), "integer", \
        pre + [f"Exactly two = ({nAB} + {nBC} + {nCA}) - 3 x {abc} = {P} - {3*abc} = {ab+bc+ca}."], chk(lambda x: P - 3 * x)
    return base + f"How many {verb} exactly one of the three?", str(a+b+c), "integer", \
        pre + [f"Exactly one = {S} - 2 x {P} + 3 x {abc} = {a+b+c}."], chk(lambda x: S - 2 * P + 3 * x)


# 5 ---------------------------------------------------------------- input-output machine
def machine(r, lv):
    n = {1: 5, 2: 6, 3: 7, 4: 9}[lv]
    nums = r.random() < .5
    items = r.sample(range(11, 99), n) if nums else r.sample(WORDS, n)
    mode = r.choice(["small", "large"] + (["alt"] if lv >= 2 else []))
    small, large = ("smallest number", "largest number") if nums else ("word that comes first in alphabetical order", "word that comes last in alphabetical order")
    thing = "numbers" if nums else "words"
    rule = {"small": f"In each step, the {small} among those not yet arranged moves to the leftmost unarranged position, and the others shift right without changing their order.",
            "large": f"In each step, the {large} among those not yet arranged moves to the leftmost unarranged position, and the others shift right without changing their order.",
            "alt": f"In step 1 the {small} among those not yet arranged moves to the leftmost unarranged position, in step 2 the {large} among those not yet arranged does the same, and the steps keep alternating in this way. The others shift right without changing their order."}[mode]
    k = r.randint(1, 2) if lv == 1 else r.randint(2, min(n - 2, lv + 1))
    cur, steps = list(items), []
    for s in range(k):
        rest = cur[s:]
        pick = max(rest) if mode == "large" or (mode == "alt" and s % 2) else min(rest)
        rest.remove(pick); cur = cur[:s] + [pick] + rest
        steps.append(f"Step {s+1}: move {pick}: {' '.join(map(str, cur))}")
    p = r.randint(1, n)
    q = (f"A machine rearranges a line of {thing} step by step. {rule} A step is counted even if nothing changes place. "
         f"Input: {' '.join(map(str, items))}. Which {thing[:-1]} is {nth(p)} from the left after step {k}?")
    steps.append(f"The {nth(p)} from the left is {cur[p-1]}.")

    def check():     # closed form: chosen items first, then the untouched rest in original order
        s = sorted(items); chosen = []
        for i in range(k): chosen.append(s.pop(-1 if mode == "large" or (mode == "alt" and i % 2) else 0))
        return [(chosen + [x for x in items if x in s])[p - 1]]
    return q, str(cur[p - 1]), "integer" if nums else "word", steps, check


# 6 ---------------------------------------------------------------- coded inequalities
def inequality(r, lv):
    n = {1: 3, 2: 4, 3: 5, 4: 7}[lv]
    syms = dict(zip(r.sample(["@", "#", "$", "%", "&", "*"], 5), [">", "<", "=", ">=", "<="]))
    code = {v: k for k, v in syms.items()}
    phrase = {">": "greater than", "<": "smaller than", "=": "equal to", ">=": "greater than or equal to", "<=": "smaller than or equal to"}
    vs = r.sample("ABCDEFGHKLMNPQRT", n)
    dirn = r.choice([[">", ">=", "="], ["<", "<=", "="]])
    while True:
        rel = [r.choice(dirn) if r.random() < .8 else r.choice(list(phrase)) for _ in range(n - 1)]
        i, j = sorted(r.sample(range(n), 2))
        if j - i >= min(2, lv): break
    seg = rel[i:j]
    ups, downs = any(x in (">", ">=") for x in seg), any(x in ("<", "<=") for x in seg)
    strict = any(x in (">", "<") for x in seg)
    if ups and downs: ans, why = "none", "the signs point in opposite directions, so nothing definite follows"
    elif not ups and not downs: ans, why = "equal", "all signs are '=', so they are equal"
    elif strict: ans, why = ("greater" if ups else "smaller"), "all signs point the same way and at least one is strict"
    else: ans, why = "none", "all signs point the same way but none is strict, so they could also be equal"
    q = ("In a code, " + join(f"'P {s} Q' means P is {phrase[m]} Q" for s, m in syms.items()) + ". Given: " +
         ", ".join(f"{vs[k]} {code[rel[k]]} {vs[k+1]}" for k in range(n - 1)) +
         f". What is definitely true of {vs[i]} compared with {vs[j]}? Choose one word from: greater, smaller, equal, none "
         "(use none if neither greater, smaller nor equal is certain).")
    chain = " ".join([vs[0]] + [f"{rel[k]} {vs[k+1]}" for k in range(n - 1)])
    part = " ".join([vs[i]] + [f"{rel[k]} {vs[k+1]}" for k in range(i, j)])
    steps = [f"Decode: {chain}.", f"From {vs[i]} to {vs[j]}: {part}; {why}.", f"So the answer is {ans}."]
    ops = {">": lambda x, y: x > y, "<": lambda x, y: x < y, "=": lambda x, y: x == y, ">=": lambda x, y: x >= y, "<=": lambda x, y: x <= y}

    def check():     # reachable sign set of v_i - v_j over all integer assignments, by dynamic programming
        out, m = set(), n + 1
        for start in range(m):
            cur = {start}
            for o in seg: cur = {y for x in cur for y in range(m) if ops[o](x, y)}
            out |= {(start > y) - (start < y) for y in cur}
        return ["none" if len(out) > 1 else {1: "greater", -1: "smaller", 0: "equal"}[out.pop()]]
    return q, ans, "word", steps, check


# 7 ---------------------------------------------------------------- ages
def ages(r, lv):
    while True:
        a, b, c = r.sample(NAMES, 3)
        x, y = r.randint(4, 40), r.randint(4, 70)
        if x >= y: continue
        t = r.randint(2, 15)
        if lv == 1:
            d = y - x
            return (f"{b} is {d} years older than {a}. The sum of their ages is {x+y} years. How old is {a} in years?", str(x), "integer",
                    [f"Let {a} be x. Then x + (x + {d}) = {x+y}.", f"2x = {x+y-d}, so x = {x}."],
                    lambda: {p for p in range(1, 120) if p + p + d == x + y})
        if lv == 2:
            if y % x or y == x or (y + t) % (x + t) or (y + t) // (x + t) < 2: continue
            m, k = y // x, (y + t) // (x + t)
            return (f"{b} is {m} times as old as {a}. In {t} years, {b} will be {k} times as old as {a}. How old is {b} now in years?", str(y), "integer",
                    [f"Let {a} be x and {b} be {m}x.", f"{m}x + {t} = {k}(x + {t}) = {k}x + {k*t}.",
                     f"{m-k}x = {k*t-t}, so x = {x}.", f"{b} = {m} x {x} = {y}."],
                    lambda: {m * p for p in range(1, 120) if m * p + t == k * (p + t)})
        if x <= t: continue
        g, h = gcd(x - t, y - t), gcd(x + t, y + t)
        p, q_, u, v = (x - t) // g, (y - t) // g, (x + t) // h, (y + t) // h
        if max(p, q_, u, v) > 12 or p * v == q_ * u: continue
        sent = (f"{t} years ago, the ratio of the ages of {a} and {b} was {p}:{q_}. {t} years from now, the ratio will be {u}:{v}. ")
        st = [f"Let the ages {t} years ago be {p}k and {q_}k.", f"({p}k + {2*t}) / ({q_}k + {2*t}) = {u}/{v}.",
              f"{v*p}k + {2*t*v} = {u*q_}k + {2*t*u}, so {abs(v*p-u*q_)}k = {abs(2*t*u-2*t*v)} and k = {g}.",
              f"{a} is now {p*g} + {t} = {x} and {b} is {q_*g} + {t} = {y}."]
        sols = lambda: [(i, j) for i in range(t + 1, 150) for j in range(t + 1, 150) if (i-t)*q_ == (j-t)*p and (i+t)*v == (j+t)*u]
        if lv == 3:
            return sent + f"How old is {a} now in years?", str(x), "integer", st, lambda: {i for i, _ in sols()}
        d, s = r.randint(2, 9), r.randint(3, 12)
        return (sent + f"{c} is {d} years younger than {b}. What will be the sum of the ages of all three {s} years from now?",
                str(x + y + y - d + 3 * s), "integer", st + [f"{c} = {y} - {d} = {y-d}.",
                f"Sum now = {x} + {y} + {y-d} = {x+2*y-d}; in {s} years add 3 x {s} = {3*s}: {x+2*y-d+3*s}."],
                lambda: {i + 2 * j - d + 3 * s for i, j in sols()}) if y > d else ages(r, lv)


# 8 ---------------------------------------------------------------- symbol-swap arithmetic
def symbols(r, lv):
    ops = ["+", "-", "x", "/"]
    k = {1: 2, 2: 3, 3: 4, 4: 6}[lv]
    while True:
        perm = r.sample(ops, 4)
        if sum(a != b for a, b in zip(ops, perm)) < 2: continue
        real = [r.choice(ops) for _ in range(k)]
        ns = [r.randint(2, 20) for _ in range(k + 1)]
        val, tr = _eval_steps(ns, real)
        if val is None or abs(val) > 2000 or len(set(real)) < 2: continue
        break
    m = dict(zip(ops, perm))                     # written symbol -> real meaning
    inv = {v: s for s, v in m.items()}
    name = {"+": "addition", "-": "subtraction", "x": "multiplication", "/": "division"}
    expr = " ".join([str(ns[0])] + [f"{inv[o]} {n}" for o, n in zip(real, ns[1:])])
    dec = " ".join([str(ns[0])] + [f"{o} {n}" for o, n in zip(real, ns[1:])])
    q = ("In a puzzle, " + join(f"'{s}' means {name[m[s]]}" for s in ops) +
         f". Using the usual order of operations, find the value of {expr}.")
    return q, str(val), "integer", [f"Replace the symbols: {dec}."] + tr + [f"The value is {val}."], \
        lambda: [eval(dec.replace("x", "*").replace("/", "//"))]


def _eval_steps(ns, ops):
    ns, ops, tr = list(ns), list(ops), []
    for group in (("x", "/"), ("+", "-")):
        i = 0
        while i < len(ops):
            if ops[i] in group:
                a, b = ns[i], ns[i + 1]
                if ops[i] == "/" and a % b: return None, None
                v = {"x": a * b, "/": a // b if b else 0, "+": a + b, "-": a - b}[ops[i]]
                ns[i:i + 2] = [v]; o = ops.pop(i)
                tr.append(f"{a} {o} {b} = {v}" + (f", giving {' '.join([str(ns[0])] + [f'{p} {n}' for p, n in zip(ops, ns[1:])])}." if ops else "."))
            else: i += 1
    return ns[0], tr


# 9 ---------------------------------------------------------------- time and work, pipes
def work(r, lv):
    a, b, c = r.sample(NAMES, 3)
    x, y, z = r.sample([3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18, 20, 21, 24, 25, 28, 30, 35, 36, 40, 42, 45, 48, 50, 60], 3)
    job = r.choice(["paint a wall", "finish a project", "build a fence", "type a report"])
    L = math.lcm(x, y)
    if lv == 1:
        t = F(x * y, x + y)
        return (f"{a} can {job} alone in {x} days and {b} can do it alone in {y} days. How many days will they take working together?",
                num(t), "decimal", [f"Take the work as {L} units. {a} does {L//x} per day and {b} does {L//y} per day.",
                f"Together {L//x + L//y} per day, so the time = {L}/{L//x + L//y} = {num(t)} days."], lambda: [num(1 / (F(1, x) + F(1, y)))])
    if lv == 2:
        lo, hi = min(x, y), max(x, y); t = F(lo * hi, hi - lo)
        return (f"A pipe fills a tank in {lo} hours, and a leak empties the full tank in {hi} hours. If the tank is empty and both are open, how many hours will it take to fill?",
                num(t), "decimal", [f"Take the tank as {L} units. The pipe adds {L//lo} per hour and the leak removes {L//hi}.",
                f"Net {L//lo - L//hi} per hour, so the time = {L}/{L//lo - L//hi} = {num(t)} hours."], lambda: [num(1 / (F(1, lo) - F(1, hi)))])
    d = r.randint(1, 3 if lv == 3 else 2)
    if lv == 3:
        left = 1 - d * (F(1, x) + F(1, y))
        if left <= 0: return work(r, lv)
        U = left * L; t = left * y
        return (f"{a} can {job} alone in {x} days and {b} in {y} days. They work together for {d} day{'s' * (d > 1)}, then {a} leaves. How many more days will {b} need to finish?",
                num(t), "decimal", [f"Take the work as {L} units. {a} does {L//x} per day and {b} does {L//y} per day.",
                f"In {d} day{'s' * (d > 1)} they do {d} x {L//x + L//y} = {d*(L//x+L//y)}, leaving {num(U)}.", f"{b} needs {num(U)}/{L//y} = {num(t)} days."],
                lambda: [num((L - d * (L // x + L // y)) / F(L // y))])
    L = math.lcm(x, y, z); ra, rb, rc = L // x, L // y, L // z; e = r.randint(1, 3)
    left = L - d * (ra + rb + rc) - e * (rb + rc)
    if left <= 0: return work(r, lv)
    return (f"{a}, {b} and {c} can {job} alone in {x}, {y} and {z} days. They start together, {a} leaves after {d} day{'s' * (d > 1)}, and {b} leaves {e} day{'s' * (e > 1)} after {a}. "
            f"How many days in total does the job take?", num(d + e + F(left, rc)), "decimal",
            [f"Take the work as {L} units. Per day: {a} {ra}, {b} {rb}, {c} {rc}.",
             f"All three for {d}: {d} x {ra+rb+rc} = {d*(ra+rb+rc)}. {b} and {c} for {e}: {e} x {rb+rc} = {e*(rb+rc)}.",
             f"Left = {L} - {d*(ra+rb+rc)} - {e*(rb+rc)} = {left}. {c} alone needs {left}/{rc} = {num(F(left, rc))}.",
             f"Total = {d} + {e} + {num(F(left, rc))} = {num(d+e+F(left, rc))} days."],
            lambda: [num(d + e + (1 - F(d + 0, x) - F(d + e, y) - F(d + e, z)) * z)])


# 10 --------------------------------------------------------------- mixtures and averages
def mixture(r, lv):
    if lv == 1:
        n1, n2, m1, m2 = r.randint(5, 40), r.randint(5, 40), r.randint(30, 80), r.randint(30, 80)
        v = F(n1 * m1 + n2 * m2, n1 + n2)
        return (f"The average mark of {n1} students is {m1} and that of another {n2} students is {m2}. What is the average mark of all the students together?",
                num(v), "decimal", [f"Totals: {n1} x {m1} = {n1*m1} and {n2} x {m2} = {n2*m2}.", f"Average = {n1*m1+n2*m2}/{n1+n2} = {num(v)}."],
                lambda: [num(F(sum([m1] * n1 + [m2] * n2), n1 + n2))])
    if lv == 2:
        n, o, w_ = r.randint(5, 30), r.randint(30, 70), r.randint(1, 4); d = r.choice([-1, 1]) * w_; old = r.randint(40, 80); new = old + n * d
        if new < 15 or new > 150: return mixture(r, lv)
        return (f"The average weight of {n} people is {o} kg. One person weighing {old} kg is replaced by a new person, and the average becomes {o+d} kg. What is the weight of the new person in kg?",
                str(new), "integer", [f"The total changes by {n} x ({d}) = {n*d} kg.", f"New person = {old} + ({n*d}) = {new} kg."],
                lambda: [p for p in range(1, 300) if n * o - old + p == n * (o + d)])
    p, w = r.choice([(3, 1), (2, 1), (3, 2), (4, 1), (5, 3), (7, 2)]); k = r.randint(3, 15); M, W = p * k, w * k
    if lv == 3:
        cand = [(a, b, add) for add in range(1, 40) for a in [M // gcd(M, W + add)] for b in [(W + add) // gcd(M, W + add)] if a + b <= 12]
        if not cand: return mixture(r, lv)
        a, b, add = r.choice(cand)
        return (f"A {M+W}-litre mixture contains milk and water in the ratio {p}:{w}. How many litres of water must be added to make the ratio {a}:{b}?",
                str(add), "integer", [f"Milk = {M} litres and water = {W} litres.", f"Milk stays {M}, so water must be {M} x {b}/{a} = {W+add}.", f"Add {W+add} - {W} = {add} litres."],
                lambda: [q for q in range(200) if M * b == a * (W + q)])
    V = r.choice([20, 25, 40, 50, 60, 80, 100]); x = r.choice([d for d in (2, 4, 5, 8, 10, 20) if d < V / 2]); t = r.randint(2, 3)
    left = F(V) * F(V - x, V) ** t
    amts = [F(V) * F(V - x, V) ** i for i in range(t + 1)]
    return (f"A vessel holds {V} litres of pure milk. {x} litres are taken out and replaced with water, and this is done {t} times in total. How many litres of milk remain?",
            num(left), "decimal", [f"Each time, the milk is multiplied by ({V} - {x})/{V} = {float(F(V-x, V)):g}."] +
            [f"After round {i+1}: {float(amts[i+1]):g} litres." for i in range(t)] + [f"Rounded to 2 decimals: {num(left)}."],
            lambda: [num(_replace(V, x, t))])


def _replace(V, x, t):
    milk = F(V)
    for _ in range(t): milk -= milk / V * x
    return milk


# 11 --------------------------------------------------------------- letter positions in a string
def letters(r, lv):
    n = {1: 8, 2: 11, 3: 14, 4: 20}[lv]
    s = "".join(r.choice("ABCDEFGHJKLMNPRSTUVWXYZ" if r.random() < .65 else "23456789") for _ in range(n))
    sp = " ".join(s)
    kind = r.choice(["rel", "end"] if lv == 1 else ["rel", "drop", "count"])
    if kind in ("rel", "end"):
        side, start = r.choice(["left", "right"]), r.choice(["left", "right"])
        p = r.randint(3, n - 2); d = r.randint(1, 4) if kind == "rel" else 0
        pos = p if start == "left" else n + 1 - p
        tgt = pos + (d if side == "right" else -d)
        if not 1 <= tgt <= n: return letters(r, lv)
        at = f"{nth(p)} from the {start} end"
        q = f"Study this arrangement: {sp}. " + (f"Which element is {nth(d)} to the {side} of the element that is {at}?" if d else f"Which element is {at}?")
        st = [f"There are {n} elements." + (f" {nth(p)} from the right is {nth(pos)} from the left ({n} - {p} + 1)." if start == "right" else "")]
        st += [f"Position {pos} is {s[pos-1]}."]
        if d: st += [f"Moving {d} to the {side}: position {pos} {'+' if side == 'right' else '-'} {d} = {tgt}, which is {s[tgt-1]}."]
        idx = lambda: [([*s] if start == "left" else [*s][::-1])[p - 1 + (d if (side == start) is False else -d)]]
        return q, s[tgt - 1], "sequence", st, idx
    if kind == "drop":
        what = r.choice(["digits", "vowels", "letters"]); test = {"digits": str.isdigit, "vowels": lambda c: c in "AEIOU", "letters": str.isalpha}[what]
        kept = "".join(c for c in s if not test(c))
        if len(kept) < 3 or len(kept) == n: return letters(r, lv)
        p = r.randint(1, len(kept)); e = r.choice(["left", "right"]); ans = kept[p - 1] if e == "left" else kept[-p]
        return (f"Study this arrangement: {sp}. If all the {what} are removed, which element is {nth(p)} from the {e} end of what remains?", ans, "sequence",
                [f"Without the {what}: {' '.join(kept)} ({len(kept)} left).", f"The {nth(p)} from the {e} end is {ans}."],
                lambda: [[c for c in (s if e == "left" else s[::-1]) if not test(c)][p - 1]])
    cond = r.choice([("letter", "followed", "digit"), ("digit", "followed", "letter"), ("digit", "preceded", "digit"), ("letter", "followed", "letter")])
    is_ = {"letter": str.isalpha, "digit": str.isdigit}
    hits = [i for i in range(n) if is_[cond[0]](s[i]) and 0 <= i + (1 if cond[1] == "followed" else -1) < n and is_[cond[2]](s[i + (1 if cond[1] == "followed" else -1)])]
    pairs = [(s[i] + s[i + 1]) if cond[1] == "followed" else s[i - 1] + s[i] for i in hits]
    return (f"Study this arrangement: {sp}. How many {cond[0]}s are immediately {cond[1]} by a {cond[2]}?", str(len(hits)), "integer",
            [f"Matching neighbour pairs: {', '.join(pairs) if pairs else 'none'}.", f"Count = {len(hits)}."],
            lambda: [sum(is_[cond[0]](y if cond[1] == "preceded" else x) and is_[cond[2]](x if cond[1] == "preceded" else y) for x, y in zip(s, s[1:]))])


# 12 --------------------------------------------------------------- counting
def counting(r, lv):
    n = r.randint(5, 45) if lv <= 2 else r.randint(8, 40)
    if lv == 1:
        ev, w = r.choice([("shakes hands exactly once with every other person", "handshakes"), ("plays exactly one match against every other person", "matches"),
                          ("exchanges exactly one phone call with every other person", "phone calls"), ("is joined to every other person by one ribbon", "ribbons")])
        place = r.choice(["at an event", "in a club", "at a reunion", "in a training camp", "at a conference"])
        return (f"There are {n} people {place}, and each one {ev}. How many {w} are there in total?", str(comb(n, 2)), "integer",
                [f"Each pair is counted once: {n} x {n-1} / 2 = {comb(n, 2)}."], lambda: [len(list(it.combinations(range(n), 2)))])
    if lv == 2:
        t = comb(n, 2)
        ctx = r.choice([("At a party", "guest", "shook hands exactly once with", "handshakes"), ("In a chess league", "player", "played exactly one game against", "games"),
                        ("In a team", "member", "had exactly one meeting with", "meetings"), ("In a tournament", "team", "played exactly one match against", "matches")])
        return (f"{ctx[0]}, every {ctx[1]} {ctx[2]} every other {ctx[1]}, and there were {t} {ctx[3]}. How many {ctx[1]}s were there?", str(n), "integer",
                [f"n(n - 1)/2 = {t}, so n(n - 1) = {2*t} = {n} x {n-1}.", f"n = {n}."], lambda: [k for k in range(2, 100) if k * (k - 1) // 2 == t])
    if lv == 3:
        if r.random() < .5:
            c = r.randint(2, n // 2); tot = comb(n, 2) - c
            return (f"At a meeting there are {c} married couples and {n-2*c} single people. Everyone shakes hands once with every other person except their own spouse. How many handshakes are there?" if n > 2*c else
                    f"At a meeting there are {c} married couples and nobody else. Everyone shakes hands once with every other person except their own spouse. How many handshakes are there?",
                    str(tot), "integer", [f"There are {n} people, so all pairs = {n} x {n-1} / 2 = {comb(n, 2)}.", f"Remove {c} couples: {tot}."],
                    lambda: [sum(not (j == i + 1 and i % 2 == 0 and i < 2 * c) for i, j in it.combinations(range(n), 2))])
        m = r.randint(9, 250)
        return (f"{m} players enter a knockout tournament. The loser of each match is out and there are no draws. How many matches are needed to find the winner?", str(m - 1), "integer",
                [f"Each match removes exactly one player, and {m} - 1 = {m-1} must be removed."], lambda: [_knock(m)])
    b, g = r.randint(4, 7), r.randint(3, 6); k = r.randint(3, 4); lo = r.randint(1, 2)
    terms = [(i, comb(g, i) * comb(b, k - i)) for i in range(lo, min(k, g) + 1)]
    tot = sum(v for _, v in terms)
    return (f"A committee of {k} is to be chosen from {b} boys and {g} girls. In how many ways can this be done if it must have at least {lo} girl{'s' * (lo > 1)}?", str(tot), "integer",
            [f"{i} girl{'s' * (i > 1)}: C({g},{i}) x C({b},{k-i}) = {comb(g,i)} x {comb(b,k-i)} = {v}." for i, v in terms] + [f"Total = {' + '.join(str(v) for _, v in terms)} = {tot}."],
            lambda: [sum(sum(p >= b for p in c) >= lo for c in it.combinations(range(b + g), k))])


def _knock(m):
    games = 0
    while m > 1: games += m // 2; m -= m // 2
    return games


TYPES = {f.__name__: f for f in (ranking, syllogism, truth, venn, machine, inequality, ages, symbols, work, mixture, letters, counting)}


def make(family, level, seed):
    """One verified puzzle in the kit's format. Raises if the independent check disagrees."""
    q, ans, typ, steps, check = TYPES[family](random.Random(f"{family}-{level}-{seed}"), level)
    got = {str(x) for x in check()}
    if got != {ans}:
        raise AssertionError(f"{family} L{level} seed {seed}: answer {ans}, checker {got}\n{q}")
    return {"id": f"own-{family}-{level}-{seed}", "family": family, "difficulty": level, "answer_type": typ,
            "question": f"{q} {HINT[typ]}", "answer": ans, "solution": "\n".join(steps) + f"\nANSWER: {ans}"}
