"""500 puzzles per type and level: the independent checker must agree and the official scorer must accept the answer."""
import os, sys, time
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, sys.argv[1])
import evaluate as kit
from puzzles import TYPES, make
bad = 0
for fam in (sys.argv[2].split(',') if len(sys.argv) > 2 else TYPES):
    for lv in (1, 2, 3, 4):
        t, ans, L = time.time(), Counter(), []
        for s in range(500):
            try:
                x = make(fam, lv, 5 * 10 ** 6 + s)
            except Exception as e:
                bad += 1
                if bad < 12: print(type(e).__name__, fam, lv, s, str(e)[:500])
                continue
            assert kit.normalize_answer(kit.extract_answer(x["solution"]), x["answer_type"]) == kit.normalize_answer(x["answer"], x["answer_type"]) != "", x
            ans[x["answer"]] += 1; L.append(len(x["solution"]))
        print(f"{fam:11s} L{lv} ok={sum(ans.values())} top={ans.most_common(3)} mean_chars={sum(L)//max(1,len(L))} max={max(L or [0])} {time.time()-t:.1f}s")
print("FAILURES", bad)
