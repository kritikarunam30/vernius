"""Builds kaggle/final_check.ipynb: the fixed solve.py on the packaged weights with outside connections blocked, and both full runs rescored."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "build_pack.py"), encoding="utf-8").read()
ns = {"__file__": os.path.join(HERE, "build_pack.py")}
exec(src[:src.index('MERGE = ')], ns)
md, code, nb, ENV, find = (ns[k] for k in ("md", "code", "nb", "ENV", "find"))
i, j = find.index('found["the output of final_a'), find.index("missing = [k")
find = find[:i] + '''found["the output of pack (weights, out_a2, out_untrained)"] = [d for d, f in ALL if all(os.path.exists(f"{d}/{p}") for p in ("weights/base/model.safetensors", "out_a2/generations.jsonl", "out_untrained/generations.jsonl"))]
''' + find[j:]
find = find.replace("ADAPTER", "PACK")

SCORE = '''!cd {PACK}/weights/base && sha256sum model.safetensors
for n in ("a2", "untrained"):
    for e in ("proxy", "lockbox"):
        r = subprocess.run([sys.executable, f"{C}/tools/score.py", f"{PACK}/out_{n}/generations.jsonl", f"{C}/eval/{e}.jsonl", "--kit", KIT, "--json", f"{W}/score_{n}_{e}.json"], capture_output=True, text=True)
        print(f"##### {n} {e}"); print(r.stdout, r.stderr[-1500:] if r.returncode else "")
if os.path.exists(f"{PACK}/errors_to_label.csv"): shutil.copyfile(f"{PACK}/errors_to_label.csv", f"{W}/errors_to_label.csv")
shutil.copyfile(f"{C}/solve.py", f"{W}/solve.py")'''

BLOCK = '''# Python connections to anything outside this machine fail, as they would with no internet, and are logged.
os.makedirs("/tmp/block", exist_ok=True)
open("/tmp/block/sitecustomize.py", "w").write("""
import socket, ipaddress
_c, _x, _g = socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo
def _mine():
    try: return {i[4][0] for i in _g(socket.gethostname(), None)}
    except OSError: return set()
MINE = _mine()
def ok(h):
    h = (h.decode() if isinstance(h, bytes) else h) or "localhost"
    if h in ("localhost", socket.gethostname()) or h in MINE: return True
    try: return ipaddress.ip_address(h.split("%")[0]).is_loopback or h in ("0.0.0.0", "::")
    except ValueError: return False
def deny(h):
    with open("/tmp/blocked.txt", "a") as f: f.write(str(h) + chr(10))
def connect(s, a):
    if isinstance(a, tuple) and not ok(a[0]): deny(a[0]); raise OSError(101, "Network is unreachable")
    return _c(s, a)
def connect_ex(s, a):
    if isinstance(a, tuple) and not ok(a[0]): deny(a[0]); return 101
    return _x(s, a)
def getaddrinfo(h, *a, **k):
    if not ok(h): deny(h); raise socket.gaierror(-3, "Temporary failure in name resolution")
    return _g(h, *a, **k)
socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo = connect, connect_ex, getaddrinfo
""")
for p in ("/tmp/blocked.txt",):
    if os.path.exists(p): os.remove(p)
E = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONPATH="/tmp/block")
r = subprocess.run([PY, "-c", "import urllib.request as u; u.urlopen('https://pypi.org', timeout=5)"], env=E, capture_output=True, text=True)
print("block works:", r.returncode != 0); os.path.exists("/tmp/blocked.txt") and os.remove("/tmp/blocked.txt")
rows = [json.loads(l) for l in open(f"{KIT}/data/dev_unlabeled.jsonl", encoding="utf-8")][:300]
open("/tmp/in.jsonl", "w", encoding="utf-8").writelines(json.dumps(x, ensure_ascii=False) + "\\n" for x in rows)
r = subprocess.run([PY, f"{W}/solve.py", "--input", "/tmp/in.jsonl", "--output-dir", f"{W}/out_check", "--weights-dir", f"{PACK}/weights", "--samples", "2"], env=E, capture_output=True, text=True)
v = subprocess.run([PY, f"{KIT}/validate.py", f"{W}/out_check/predictions.csv", "/tmp/in.jsonl", f"{W}/out_check/generations.jsonl"], capture_output=True, text=True)
info = json.load(open(f"{W}/out_check/run_info.json")) if os.path.exists(f"{W}/out_check/run_info.json") else {}
good = r.returncode == 0 and v.returncode == 0 and info.get("engine") == "vllm" and info.get("n_answered") == 300
print("OFFLINE-STYLE TEST", "PASSED" if good else "FAILED", {k: info.get(k) for k in ("engine", "n_params", "n_answered", "wall_seconds")}); print(v.stdout[-300:])
print("blocked connections:", sorted(set(open("/tmp/blocked.txt").read().split())) if os.path.exists("/tmp/blocked.txt") else "none")
if not good: print(r.stdout[-2500:], r.stderr[-2500:])
print(f"total {(time.time()-T0)/60:.0f} min")'''
SCORE = "import sys\n" + SCORE
nb("final_check.ipynb", [
    md("# Final check\\nAccelerator **GPU T4 x2**, internet **on** (only the installation uses it). Attach the starter kit, **Qwen 3 / transformers / 1.7b**, `sbbr-code-v4` and the **output of pack**.\\n\\n**Run it with Save Version, then Save & Run All (Commit).**".replace(chr(92) + "n", chr(10))),
    code(find), md("## 1. Rescore both full runs"), code(SCORE), code(ENV), md("## 2. Fixed solve.py with outside connections blocked"), code(BLOCK)])
print("ok")
