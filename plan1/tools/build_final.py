"""Builds kaggle/final_a.ipynb (harder data, final candidates A2) and kaggle/final_b.ipynb (A1 again plus its ablations).
Our scripts are embedded in the notebooks, so the attached dataset only has to supply the puzzle files."""
import base64, io, json, os, zipfile
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}

FIND = '''import os, json, shutil, subprocess, time
T0 = time.time()
INPUT = "/kaggle/input"; W = "/kaggle/working"; C = "/tmp/code"; UNPACKED = "/tmp/unpacked"
POOLS = __POOLS__
shutil.rmtree(UNPACKED, ignore_errors=True)
for d, _, files in os.walk(INPUT, followlinks=True):          # unpack archives Kaggle left packed
    for x in files:
        if x.lower().endswith((".zip", ".tar", ".tar.gz", ".tgz")):
            out = os.path.join(UNPACKED, os.path.relpath(os.path.join(d, x), INPUT).replace(os.sep, "_")); os.makedirs(out, exist_ok=True)
            try: shutil.unpack_archive(os.path.join(d, x), out)
            except Exception as e: print("could not unpack", os.path.join(d, x), repr(e))
ALL = [(d, f) for r in (INPUT, UNPACKED) if os.path.isdir(r) for d, _, f in os.walk(r, followlinks=True)]
def is_17b(d):
    c = json.load(open(d + "/config.json"))
    return c.get("model_type") == "qwen3" and c.get("hidden_size") == 2048 and c.get("num_hidden_layers") == 28
found = {
    "Qwen 3 / transformers / 1.7b (the model)": [d for d, f in ALL if "config.json" in f and any(x.endswith(".safetensors") for x in f) and is_17b(d) and "base" not in d.lower()],
    "the starter kit": [d for d, f in ALL if "evaluate.py" in f and "def score" in open(d + "/evaluate.py", encoding="utf-8", errors="ignore").read()],
    "the sbbr-code dataset with " + " and ".join(POOLS): [d for d, f in ALL if os.path.exists(d + "/eval/proxy.jsonl") and all(os.path.exists(f"{d}/data/{p}") for p in POOLS)]}
missing = [k for k, v in found.items() if not v]
if missing:
    print("Files that ARE attached:")
    for d, f in ALL:
        for x in sorted(f)[:15]: print("  ", os.path.join(d, x))
    raise FileNotFoundError("Not attached: " + "; ".join(missing) + ". Use Add Input, then run this cell again.")
MODEL, KIT, SRC = [v[0] for v in found.values()]
import base64, hashlib, io, zipfile
for p in ("data", "eval"): shutil.copytree(f"{SRC}/{p}", f"{C}/{p}", dirs_exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode("__CODE__"))).extractall(C)      # our scripts: solve.py, train/, tools/
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:12]
assert sha(f"{C}/data/pool_r1.jsonl") == "__R1__" and sha(f"{C}/eval/proxy.jsonl") == "__EV__", "the dataset has different puzzle files from ours"
lines = lambda p: sum(1 for l in open(p, encoding="utf-8") if l.strip())
os.makedirs(f"{W}/gen", exist_ok=True)
print(MODEL, KIT, SRC, sep="\\n")
if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") == "Interactive":
    raise SystemExit("ALL INPUTS FOUND. Do not run the rest here, because the files would be lost when the session ends. Click Save Version, choose Save & Run All (Commit), then stop this session.")
!nvidia-smi --query-gpu=name,driver_version --format=csv'''

ENV = '''!pip install -q uv && uv venv -q --clear --python 3.14 /tmp/v
!uv pip install -q --python /tmp/v/bin/python vllm==0.32.0 torch==2.13.0 transformers==5.19.0 peft==0.22.0 accelerate
!timeout 600 /tmp/v/bin/vllm download-kernels 2>&1 | tail -2
PY = "/tmp/v/bin/python"
r = subprocess.run([PY, "-c", "import torch, transformers, peft, vllm; assert torch.cuda.is_available(); print(torch.__version__, transformers.__version__, peft.__version__)"], capture_output=True, text=True)
print(r.stdout, r.stderr[-1500:]); assert r.returncode == 0, "environment failed"'''

SMOKE = '''r = subprocess.run(f"CUDA_VISIBLE_DEVICES=0 {PY} {C}/train/train_lora.py --model {MODEL} --train {C}/data/pool_r1.jsonl --longest 160 --max-steps 6 --out /tmp/smoke", shell=True, capture_output=True, text=True)
print(r.stdout[-2500:]); print(r.stderr[-3000:] if r.returncode else "")
assert r.returncode == 0, "smoke test failed"
print("SMOKE TEST PASSED")'''

BOTH = '''def both(name, cmds):
    ps = [subprocess.Popen(c, shell=True, stdout=open(f"{W}/gen/{name}{g}.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))) for g, c in enumerate(cmds)]
    codes = [p.wait() for p in ps]
    print(name, "exit codes", codes, f"{(time.time()-T0)/60:.0f} min since start", flush=True)
def collect(G, self_min, teach_min, passes):
    both("self", [f"{G} --model {MODEL} --shard {g}/2 --minutes {self_min} --max-seqs {m} --out {W}/gen/self{g}.jsonl" for g, m in ((0, 128), (1, 256))])
    kept = [p for p in (f"{W}/gen/self0.jsonl", f"{W}/gen/self1.jsonl") if os.path.exists(p) and os.path.getsize(p)]
    assert kept, open(f"{W}/gen/self0.log").read()[-3000:]
    subprocess.run([PY, "-c", "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-8B-AWQ', local_dir='/tmp/teacher')"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if os.path.exists("/tmp/teacher/config.json"):
        both("teacher", [f"{G} --model /tmp/teacher --tag teacher --passes {passes} --chunk 400 --max-seqs 64 --shard {g}/2 --minutes {teach_min} --prior {' '.join(kept)} --out {W}/gen/teacher{g}.jsonl" for g in (0, 1)])
    else: print("teacher download failed: continuing without it")
    return kept + [p for p in (f"{W}/gen/teacher0.jsonl", f"{W}/gen/teacher1.jsonl") if os.path.exists(p)]
'''
GEN_A = BOTH + '''# interleave the easier (round 1) and harder (round 2) puzzles evenly
r1, r2 = ([l for l in open(f"{C}/data/{p}", encoding="utf-8")] for p in ("pool_r1.jsonl", "pool_r2.jsonl"))
mix = sorted([(i / len(r1), 0, l) for i, l in enumerate(r1)] + [(i / len(r2), 1, l) for i, l in enumerate(r2)])
open(f"{W}/gen/pool_mix.jsonl", "w", encoding="utf-8").writelines(l for _, _, l in mix)
KEPT = collect(f"{PY} {C}/train/selfgen.py --pool {W}/gen/pool_mix.jsonl --kit {KIT} --quota kit=550,own=400,gsm8k=600 --max-tokens 800", 75, 40, 1)
r = subprocess.run([PY, f"{C}/train/build_a2.py", "--kept", *KEPT, "--out", f"{W}/gen/a2.jsonl"], capture_output=True, text=True)
print(r.stdout, r.stderr[-1500:]); assert r.returncode == 0
assert lines(f"{W}/gen/a2.jsonl") > 4000, "too few solutions: see the logs in gen/"'''
GEN_B = BOTH + '''# same settings as last night
KEPT = collect(f"{PY} {C}/train/selfgen.py --pool {C}/data/pool_r1.jsonl --kit {KIT}", 100, 50, 2)
r = subprocess.run([PY, f"{C}/train/build_a.py", "--pool", f"{C}/data/pool_r1.jsonl", "--kept", *KEPT, "--out-dir", f"{W}/gen"], capture_output=True, text=True)
print(r.stdout, r.stderr[-1500:]); assert r.returncode == 0
A1 = f"{W}/gen/a1.jsonl"; assert lines(A1) > 4000, "too few solutions: see the logs in gen/"'''

RUN = '''T = f"{PY} {C}/train/train_lora.py --model {MODEL}"
S = f"{PY} {C}/tools/sweep.py --model {MODEL} --eval {C}/eval/proxy.jsonl --kit {KIT}"
__JOBS__
ps = []
for g, script in enumerate((gpu0, gpu1)):
    open(f"/tmp/gpu{g}.sh", "w").write(script)
    ps.append(subprocess.Popen(["bash", f"/tmp/gpu{g}.sh"], stdout=open(f"{W}/gpu{g}.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))))
last = time.time()
while any(p.poll() is None for p in ps):
    time.sleep(20)
    if time.time() - last < 600: continue
    last = time.time()
    for g in (0, 1):
        tail = subprocess.run(f"tr '\\\\r' '\\\\n' < {W}/gpu{g}.log | grep -v '^$' | grep -v WARNING | tail -1 | cut -c1-160", shell=True, capture_output=True, text=True).stdout.strip()
        print(f"[{(time.time()-T0)/60:.0f} min] gpu{g}: {tail}", flush=True)'''

JOBS_A = '''gpu0 = f"""{T} --train {W}/gen/a2.jsonl --n 10000 --out {W}/runs/a2
{S} --adapter {W}/runs/a2/adapter --scales 1.0,0.75 --out {W}/sweep/a2"""
gpu1 = f"""{T} --train {W}/gen/a2.jsonl --n 10000 --lr 1e-4 --out {W}/runs/a2_lr1e4
{S} --adapter {W}/runs/a2_lr1e4/adapter --scales 1.0,0.75 --out {W}/sweep/a2_lr1e4"""'''

JOBS_B = '''KITFAM = {"seating", "blood", "scheduling", "direction", "coding", "series", "calendar", "arith"}
with open("/tmp/a1_kit.jsonl", "w", encoding="utf-8") as f:
    f.writelines(l for l in open(A1, encoding="utf-8") if json.loads(l)["family"] in KITFAM)
print("kit-family rows:", lines("/tmp/a1_kit.jsonl"))
gpu0 = f"""{T} --train {A1} --out {W}/runs/a1
{S} --adapter {W}/runs/a1/adapter --scales 1.0 --out {W}/sweep/a1
{T} --train /tmp/a1_kit.jsonl --max-steps 368 --out {W}/runs/a1_kitfam
{S} --adapter {W}/runs/a1_kitfam/adapter --scales 1.0 --out {W}/sweep/a1_kitfam"""
gpu1 = f"""{T} --train {A1} --mask-ppl 2.5 --out {W}/runs/a1_mask
{S} --adapter {W}/runs/a1_mask/adapter --scales 1.0 --out {W}/sweep/a1_mask
{T} --train {A1} --seed 1 --out {W}/runs/a1_seed1
{S} --adapter {W}/runs/a1_seed1/adapter --scales 1.0 --out {W}/sweep/a1_seed1"""'''

END = '''!grep -hE -A4 "^#####" {W}/gpu0.log {W}/gpu1.log
!grep -hsE "DONE" {W}/gen/*.log
!grep -hE "examples,|masked " {W}/gpu0.log {W}/gpu1.log
!grep -hE "Error|FAILED" {W}/gpu0.log {W}/gpu1.log | tail -5
!tail -n +1 {W}/runs/*/logs/run_summary.json
!rm -rf {W}/runs/*/ckpt
print(f"total {(time.time()-T0)/3600:.2f} h")'''


def nb(name, cells):
    json.dump({"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
               "nbformat": 4, "nbformat_minor": 4}, open(os.path.join(ROOT, "kaggle", name), "w", encoding="utf-8"), indent=1, ensure_ascii=False)


buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for p in ("solve.py", "train/selfgen.py", "train/build_a.py", "train/build_a2.py", "train/train_lora.py", "train/merge.py", "tools/sweep.py", "tools/score.py"):
        z.write(os.path.join(ROOT, p), p)
def find(pools):
    import hashlib
    sha = lambda p: hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()[:12]
    return FIND.replace("__POOLS__", repr(pools)).replace("__CODE__", base64.b64encode(buf.getvalue()).decode()).replace("__R1__", sha("data/pool_r1.jsonl")).replace("__EV__", sha("eval/proxy.jsonl"))
SM = md("**Smoke test (about 5 minutes).** If this cell fails, stop the run and send us the output.")
HOW = "\n\n**Run it with Save Version, then Save & Run All (Commit).** Files from an open session are lost when it ends."
nb("final_a.ipynb", [
    md("# Final training (A2), Ajay\nAccelerator **GPU T4 x2**, internet **on**. Attach the starter kit, **Qwen 3 / transformers / 1.7b** and `sbbr-code-v4`." + HOW),
    code(find(["pool_r1.jsonl", "pool_r2.jsonl"])), code(ENV), SM, code(SMOKE), md("## 1. Collect verified solutions, easy and hard"), code(GEN_A),
    md("## 2. Train two candidates and score them"), code(RUN.replace("__JOBS__", JOBS_A)), md("## Results: copy everything this cell prints"), code(END)])
nb("final_b.ipynb", [
    md("# A1 again, with its comparison runs, Kriti\nAccelerator **GPU T4 x2**, internet **on**. Attach the starter kit, **Qwen 3 / transformers / 1.7b** and the existing `sbbr-code` dataset." + HOW +
       "\n\nGPU 0: A1, then A1 on the 8 kit families only. GPU 1: A1 with the mask, then A1 with another seed."),
    code(find(["pool_r1.jsonl"])), code(ENV), SM, code(SMOKE), md("## 1. Collect verified solutions"), code(GEN_B),
    md("## 2. Train and score"), code(RUN.replace("__JOBS__", JOBS_B)), md("## Results: copy everything this cell prints"), code(END)])
