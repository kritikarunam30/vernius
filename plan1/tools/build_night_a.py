"""Builds kaggle/night_a.ipynb: track A round 1 (verified model-written solutions) plus the mixed candidate M1."""
import json, os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
md("# Track A, overnight run\nAccelerator **GPU T4 x2**, internet **on**. Attach the starter kit, **Qwen 3 / transformers / 1.7b** and our `sbbr-code` dataset.\n\n"
   "1. The untrained model solves the pool; only verified answers are kept. 2. A teacher (Qwen3-8B-AWQ) covers what it misses. 3. GPU 0 trains A1 (model-written only), GPU 1 trains M1 (topped up with code-written solutions).")
code('''import os, glob, json, shutil, subprocess, time
T0 = time.time()
def is_17b(d):
    c = json.load(open(d + "/config.json"))
    return c.get("model_type") == "qwen3" and c.get("hidden_size") == 2048 and c.get("num_hidden_layers") == 28
MODEL = [d for d, _, f in os.walk("/kaggle/input") if "config.json" in f and any(x.endswith(".safetensors") for x in f) and is_17b(d) and "base" not in d.lower()][0]
KIT = os.path.dirname(glob.glob("/kaggle/input/**/evaluate.py", recursive=True)[0])
SRC = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/train/train_lora.py", recursive=True)[0]))
W = "/kaggle/working"; C = "/tmp/code"
shutil.copytree(SRC, C, dirs_exist_ok=True)
print(MODEL, KIT, SRC, sep="\\n")
!nvidia-smi --query-gpu=name,driver_version --format=csv''')
code('''!pip install -q uv && uv venv -q --python 3.14 /tmp/v
!uv pip install -q --python /tmp/v/bin/python vllm==0.32.0 torch==2.13.0 transformers==5.19.0 peft==0.22.0 accelerate
!timeout 600 /tmp/v/bin/vllm download-kernels 2>&1 | tail -2
PY = "/tmp/v/bin/python"
r = subprocess.run([PY, "-c", "import torch, transformers, peft; assert torch.cuda.is_available(); print(torch.__version__, transformers.__version__, peft.__version__)"], capture_output=True, text=True)
print(r.stdout, r.stderr[-1500:]); assert r.returncode == 0, "environment failed"''')
md("**Smoke test (about 5 minutes).** If this cell fails, stop the run and send us the output.")
code('''r = subprocess.run(f"CUDA_VISIBLE_DEVICES=0 {PY} {C}/train/train_lora.py --model {MODEL} --train {C}/data/pool_r1.jsonl --longest 160 --max-steps 12 --mask-ppl 2.5 --out /tmp/smoke", shell=True, capture_output=True, text=True)
print(r.stdout[-3500:]); print(r.stderr[-3000:] if r.returncode else "")
assert r.returncode == 0, "smoke test failed"
losses = [json.loads(l).get("loss") for l in open("/tmp/smoke/logs/log_history.jsonl")]
losses = [float(x) for x in losses if x is not None]
assert losses and all(x == x and x < 20 for x in losses), losses
print("SMOKE TEST PASSED", losses)''')
md("## 1. Collect verified solutions (at most about 2 h 45 min)")
code('''os.makedirs(f"{W}/gen", exist_ok=True)
def both(name, cmds):
    ps = [subprocess.Popen(c, shell=True, stdout=open(f"{W}/gen/{name}{g}.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))) for g, c in enumerate(cmds)]
    codes = [p.wait() for p in ps]
    print(name, "exit codes", codes, f"{(time.time()-T0)/60:.0f} min since start", flush=True)
    subprocess.run(f"grep -hE '^.(self|teacher) ' {W}/gen/{name}*.log | grep -E 'DONE|pass 0' | tail -40", shell=True)
    return codes
G = f"{PY} {C}/train/selfgen.py --pool {C}/data/pool_r1.jsonl --kit {KIT}"
# different batch limits per GPU, so this run also tells us which one is faster
codes = both("self", [f"{G} --model {MODEL} --shard {g}/2 --minutes 100 --max-seqs {m} --out {W}/gen/self{g}.jsonl" for g, m in ((0, 128), (1, 256))])
KEPT = [f"{W}/gen/self{g}.jsonl" for g in (0, 1) if os.path.exists(f"{W}/gen/self{g}.jsonl")]
assert KEPT, open(f"{W}/gen/self0.log").read()[-3000:]
subprocess.run([PY, "-c", "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-8B-AWQ', local_dir='/tmp/teacher')"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
if os.path.exists("/tmp/teacher/config.json"):
    both("teacher", [f"{G} --model /tmp/teacher --tag teacher --passes 2 --chunk 400 --max-seqs 64 --shard {g}/2 --minutes 50 --prior {' '.join(KEPT)} --out {W}/gen/teacher{g}.jsonl" for g in (0, 1)])
else: print("teacher download failed: continuing without it")
KEPT += [p for p in (f"{W}/gen/teacher0.jsonl", f"{W}/gen/teacher1.jsonl") if os.path.exists(p)]
r = subprocess.run([PY, f"{C}/train/build_a.py", "--pool", f"{C}/data/pool_r1.jsonl", "--kept", *KEPT, "--out-dir", f"{W}/gen"], capture_output=True, text=True)
print(r.stdout, r.stderr[-1500:]); assert r.returncode == 0''')
md("## 2. Train and score")
code('''T = f"{PY} {C}/train/train_lora.py --model {MODEL}"
S = f"{PY} {C}/tools/sweep.py --model {MODEL} --eval {C}/eval/proxy.jsonl --kit {KIT}"
gpu0 = f"""{T} --train {W}/gen/a1.jsonl --out {W}/runs/a1
{S} --adapter {W}/runs/a1/adapter --scales 1.0,0.5,0.75 --out {W}/sweep/a1"""
gpu1 = f"""{T} --train {W}/gen/m1.jsonl --mask-ppl 2.5 --out {W}/runs/m1
{S} --adapter {W}/runs/m1/adapter --scales 1.0,0.5,0.75 --out {W}/sweep/m1"""
ps = []
for g, script in enumerate((gpu0, gpu1)):
    open(f"/tmp/gpu{g}.sh", "w").write(script)
    ps.append(subprocess.Popen(["bash", f"/tmp/gpu{g}.sh"], stdout=open(f"{W}/gpu{g}.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))))
while any(p.poll() is None for p in ps):
    time.sleep(600)
    for g in (0, 1):
        tail = subprocess.run(f"tr '\\\\r' '\\\\n' < {W}/gpu{g}.log | grep -v '^$' | tail -1 | cut -c1-200", shell=True, capture_output=True, text=True).stdout.strip()
        print(f"[{(time.time()-T0)/60:.0f} min] gpu{g}: {tail}", flush=True)''')
md("## Results: copy everything this cell prints")
code('''!grep -hE -A4 "^#####" {W}/gpu0.log {W}/gpu1.log
!grep -hE "DONE" {W}/gen/*.log
!grep -h "tok/s" {W}/gen/self0.log | tail -1
!grep -h "tok/s" {W}/gen/self1.log | tail -1
!grep -hE "examples,|masked " {W}/gpu0.log {W}/gpu1.log
!cat {W}/runs/*/logs/run_summary.json
!rm -rf {W}/runs/*/ckpt
print(f"total {(time.time()-T0)/3600:.2f} h")''')
json.dump({"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
           "nbformat": 4, "nbformat_minor": 4}, open(os.path.join(ROOT, "kaggle", "night_a.ipynb"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
