"""Builds kaggle/pack.ipynb: merge A2 into the submission weights, test the offline and fallback paths, then a full 2,000-puzzle
run on one T4 for A2 and (on the other T4) for the untrained model. 1,500 proxy puzzles + 500 lockbox puzzles, so the same run gives the final scores."""
import base64, hashlib, io, json, os, sys, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
src = open(os.path.join(HERE, "build_final.py"), encoding="utf-8").read()
ns = {"__file__": os.path.join(HERE, "build_final.py")}
exec(src[:src.index("buf = io.BytesIO()")], ns)              # reuse the find and environment cells, without rebuilding the training notebooks
md, code, nb, FIND, ENV = (ns[k] for k in ("md", "code", "nb", "FIND", "ENV"))
SHA = "4fcff9a912b8d43f1a3831b9cd183c16d0aeaa7322c4262293d064ad66c66837"

buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for p in ("solve.py", "train/merge.py", "tools/score.py", "tools/errors.py", "eval/lockbox.jsonl"): z.write(os.path.join(ROOT, p), p)
sha = lambda p: hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()[:12]
find = FIND.replace("__POOLS__", '["pool_r1.jsonl"]').replace("__CODE__", base64.b64encode(buf.getvalue()).decode()).replace("__R1__", sha("data/pool_r1.jsonl")).replace("__EV__", sha("eval/proxy.jsonl"))
def swap(a, b):
    global find
    assert find.count(a) == 1, a
    find = find.replace(a, b)
swap('missing = [k', '''found["the output of final_a (runs/a2/adapter)"] = [d for d, f in ALL if "adapter_model.safetensors" in f and "adapter_config.json" in f
    and subprocess.run(["sha256sum", d + "/adapter_model.safetensors"], capture_output=True, text=True).stdout.startswith("''' + SHA + '''")]
missing = [k''')
swap("MODEL, KIT, SRC = ", "MODEL, KIT, SRC, ADAPTER = ")
swap('print(MODEL, KIT, SRC, sep', 'print(MODEL, KIT, SRC, ADAPTER, sep')

MERGE = '''r = subprocess.run([PY, f"{C}/train/merge.py", "--model", MODEL, "--adapter", ADAPTER, "--scale", "1.0", "--out", f"{W}/weights/base"], capture_output=True, text=True)
print(r.stdout, r.stderr[-1500:] if r.returncode else ""); assert r.returncode == 0, "merge failed"
shutil.copytree(ADAPTER, f"{W}/adapter_a2", dirs_exist_ok=True); shutil.copyfile(f"{C}/solve.py", f"{W}/solve.py")
!ls -la {W}/weights/base && cd {W}/weights/base && sha256sum * | tee {W}/weights_sha256.txt
rows = [json.loads(l) for p in ("proxy", "lockbox") for l in open(f"{C}/eval/{p}.jsonl", encoding="utf-8")]
assert len(rows) == len({r["id"] for r in rows}) == 2000
def write_inputs(path, part):
    with open(path, "w", encoding="utf-8") as f:
        for r in part: f.write(json.dumps({"id": r["id"], "question": r["question"]}, ensure_ascii=False) + "\\n")
write_inputs("/tmp/full.jsonl", rows); write_inputs("/tmp/small.jsonl", rows[::42])
SOLVE = f"{PY} {W}/solve.py --weights-dir {W}/weights"
env = lambda g, **k: dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), **k)'''

TESTS = '''os.makedirs("/tmp/broken", exist_ok=True); open("/tmp/broken/vllm.py", "w").write("raise RuntimeError('vLLM broken on purpose')")
open("/tmp/lo.py", "w").write("""import fcntl, socket, struct
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
fcntl.ioctl(s, 0x8914, struct.pack('16sh', b'lo', 0x1 | 0x40))      # bring the local interface up, nothing else
try: socket.create_connection(('1.1.1.1', 443), 3); print('NETWORK REACHABLE')
except OSError: print('NO NETWORK: confirmed')
""")
can = subprocess.run("unshare -n true", shell=True, capture_output=True).returncode == 0
t = time.time()
jobs = {"fallback": (f"{SOLVE} --input /tmp/small.jsonl --output-dir /tmp/t_fallback", env(1, PYTHONPATH="/tmp/broken"))}
if can: jobs["offline"] = (f"unshare -n bash -c 'python3 /tmp/lo.py; {SOLVE} --input /tmp/small.jsonl --output-dir /tmp/t_offline --samples 2'", env(0))
else: print("offline test skipped: Kaggle does not allow a network-free process here")
ps = {n: subprocess.Popen(c, shell=True, env=e, stdout=open(f"{W}/test_{n}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True) for n, (c, e) in jobs.items()}
for n, p in ps.items():
    try: p.wait(timeout=max(1, 1500 - (time.time() - t)))
    except subprocess.TimeoutExpired: os.killpg(p.pid, 9); print(n, "TIMED OUT")
    v = subprocess.run([PY, f"{KIT}/validate.py", f"/tmp/t_{n}/predictions.csv", "/tmp/small.jsonl", f"/tmp/t_{n}/generations.jsonl"], capture_output=True, text=True)
    ok = os.path.exists(f"/tmp/t_{n}/run_info.json"); info = json.load(open(f"/tmp/t_{n}/run_info.json")) if ok else {}
    good = v.returncode == 0 and info.get("n_answered") == 48 and info.get("engine") == ("transformers" if n == "fallback" else "vllm")
    print("TEST", n, "PASSED" if good else "FAILED", {k: info.get(k) for k in ("engine", "n_answered", "wall_seconds", "mean_generated_tokens")}, v.stdout[-300:])
    if not good: print(open(f"{W}/test_{n}.log").read()[-2500:])
    if n == "offline": subprocess.run(f"grep -h NETWORK {W}/test_offline.log", shell=True)'''

FULL = '''os.makedirs("/tmp/untrained", exist_ok=True)
if not os.path.exists("/tmp/untrained/base"): os.symlink(MODEL, "/tmp/untrained/base")
runs = {"a2": f"{SOLVE} --input /tmp/full.jsonl --output-dir {W}/out_a2", "untrained": f"{PY} {W}/solve.py --weights-dir /tmp/untrained --input /tmp/full.jsonl --output-dir {W}/out_untrained"}
ps = {n: subprocess.Popen(c, shell=True, env=env(g), stdout=open(f"{W}/run_{n}.log", "w"), stderr=subprocess.STDOUT) for g, (n, c) in enumerate(runs.items())}
last = time.time()
while any(p.poll() is None for p in ps.values()):
    time.sleep(10)
    if time.time() - last < 900: continue
    last = time.time()
    for n in runs:
        tail = subprocess.run(f"grep -E '^.(vllm|main|hf). ' {W}/run_{n}.log | tail -1", shell=True, capture_output=True, text=True).stdout.strip()
        print(f"[{(time.time()-T0)/60:.0f} min] {n}: {tail}", flush=True)
print({n: p.returncode for n, p in ps.items()})'''

END = '''for n in ("a2", "untrained"):
    o = f"{W}/out_{n}"
    print(f"\\n##### {n}")
    if not os.path.exists(o + "/run_info.json"): print("NO RESULT", open(f"{W}/run_{n}.log").read()[-3000:]); continue
    subprocess.run(f"grep -E '^.(vllm|main|hf). ' {W}/run_{n}.log", shell=True)
    v = subprocess.run([PY, f"{KIT}/validate.py", o + "/predictions.csv", "/tmp/full.jsonl", o + "/generations.jsonl"], capture_output=True, text=True); print(v.stdout, v.stderr[-500:])
    info = json.load(open(o + "/run_info.json")); print(f"WALL {info['wall_seconds']/60:.1f} min of 120;", {k: x for k, x in info.items() if k != "wall_seconds"})
    for e in ("proxy", "lockbox"):
        r = subprocess.run([PY, f"{C}/tools/score.py", o + "/generations.jsonl", f"{C}/eval/{e}.jsonl", "--kit", KIT, "--json", f"{o}/score_{e}.json"], capture_output=True, text=True)
        print(f"--- {e}"); print(r.stdout, r.stderr[-1500:] if r.returncode else "")
r = subprocess.run([PY, f"{C}/tools/errors.py", f"{W}/out_a2/generations.jsonl", f"{C}/eval/proxy.jsonl", "--kit", KIT, "--out", f"{W}/errors_to_label.csv"], capture_output=True, text=True)
print(r.stdout, r.stderr[-1500:])
!cat {W}/weights_sha256.txt
print(f"total {(time.time()-T0)/3600:.2f} h")'''

nb("pack.ipynb", [
    md("# Package and full timed run\nAccelerator **GPU T4 x2**, internet **on** (only the installation uses it). Attach the starter kit, **Qwen 3 / transformers / 1.7b**, `sbbr-code-v4` and the **output of final_a**.\n\n"
       "**Run it with Save Version, then Save & Run All (Commit).**"),
    code(find), code(ENV), md("## 1. Merge A2 into the submission weights"), code(MERGE), md("## 2. Offline test and forced vLLM failure"), code(TESTS),
    md("## 3. Full 2,000-puzzle run, one T4 per model"), code(FULL), md("## Results: copy everything this cell prints"), code(END)])
print("ok")
