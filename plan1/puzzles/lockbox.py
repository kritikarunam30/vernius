"""eval/lockbox.jsonl: 4 x 125 puzzles from another author's generators (Reasoning Gym 0.1.25, Apache-2.0). Never trained or tuned on; opened once.
Every answer is recomputed here by a separate checker, and a disagreement stops the script."""
import json, os, re
import reasoning_gym as rg
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CFG = {"color_cube_rotation": ("word", {}), "aiw": ("integer", {}), "base_conversion": ("sequence", {}), "leg_counting": ("integer", dict(max_animals=5))}
HINT = {"integer": "Answer with just the integer.", "word": "Answer with just the word.", "sequence": "Answer with just the term, no spaces."}
LEGS = {**dict.fromkeys("human bird chicken duck".split(), 2), **dict.fromkeys("cat dog cow horse sheep goat elephant tiger lion giraffe deer".split(), 4),
        **dict.fromkeys("insect ant butterfly beetle bee wasp grasshopper cricket cockroach praying_mantis firefly".split(), 6),
        **dict.fromkeys("spider scorpion".split(), 8), **dict.fromkeys("crab lobster shrimp".split(), 10),
        "praying mantis": 6, "sea slug": 0, "woodlouse": 14, "starfish": 5, **dict.fromkeys("snail slug jellyfish flatworm leech snake fish worm".split(), None)}


def cube(q):
    f = {s: c for c, s in re.findall(r"- an? (\w+) (\w+) side", q)}
    move = {"front": dict(top="front", back="top", bottom="back", front="bottom"), "back": dict(top="back", front="top", bottom="front", back="bottom"),
            "left": dict(top="left", right="top", bottom="right", left="bottom"), "right": dict(top="right", left="top", bottom="left", right="bottom"),
            "bottom": dict(top="bottom", bottom="top", front="back", back="front"), "top": {}}
    text = q[q.rindex("side\n") + 5:q.index("What is now")]
    for part in [p for p in text.split("\n") if p.strip()]:
        side = [w for w in re.findall(r"\b(front|back|left|right|top|bottom)\b", part)][0]
        f = {**f, **{k: f[v] for k, v in move[side].items()}}
    return f[re.search(r"color of the (\w+) side", q).group(1)]


def base(q):
    q = re.sub(r"\bbinary\b", "base-2", re.sub(r"\bhexadecimal\b", "base-16", q))
    a, n, b = re.search(r"base-(\d+) number (\w+) to base-(\d+)", q).groups()
    v, out = int(n, int(a)), ""
    while v: v, r = divmod(v, int(b)); out = "0123456789abcdefghijklmnopqrstuvwxyz"[r] + out
    return out or "0"


def legs(q):
    total = 0
    for n, a in re.findall(r"(\d+) ([a-z ]+?)(?=,|\?)", q[q.index("if you have"):]):
        k = LEGS.get(a, LEGS.get(a[:-1], LEGS.get(a[:-2], "?")))
        if k == "?": raise KeyError(a)
        total += int(n) * (k or 0)
    return str(total)


def aiw(q):
    """Only two clear wordings are used. The "colleagues" one has a debatable answer and one siblings wording names an unknown person."""
    m = re.fullmatch(r"(\w+) has \d+ male friends and she also has (\d+) female friends\. They all are friends .* a male friend of \1, have\?", q) \
        or re.fullmatch(r"(\w+) has \d+ brothers and she also has (\d+) sisters\. How many sisters does \1's brother have\?", q)
    return str(int(m[2]) + 1) if m else None                # her female friends or sisters, plus herself


CHECK = {"color_cube_rotation": cube, "base_conversion": base, "leg_counting": legs, "aiw": aiw}
if __name__ == "__main__":
    rows = []
    for fam, (typ, cfg) in CFG.items():
        seen = set()
        for x in rg.create_dataset(fam, size=1500, seed=20261225, **cfg):
            q, ans = x["question"].strip(), str(x["answer"])
            if q in seen or len(seen) == 125: continue
            mine = CHECK[fam](q)
            if mine is None: continue
            assert mine == ans, (fam, q, ans, mine)
            seen.add(q)
            q = re.sub(r"\s*Provide only the color as your final answer\.", "", q)
            q = q if q[-1] in ".?" else q + "."
            rows.append({"id": f"lock-{fam}-{len(seen)}", "family": fam, "answer_type": typ, "question": f"{q} {HINT[typ]}", "answer": ans, "split": "lockbox"})
        print(fam, len(seen))
    with open(ROOT + "/eval/lockbox.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
