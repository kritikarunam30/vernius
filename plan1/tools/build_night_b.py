"""Builds kaggle/night_b.ipynb: track B round 1 (code-written solutions, surprising tokens masked) plus two ablations."""
import json, os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
md("# Track B, overnight run\nAccelerator **GPU T4 x2**, internet **on**. Attach the starter kit, **Qwen 3 / transformers / 1.7b** and our `sbbr-code` dataset.\n\n"
   "GPU 0: B1 (masked), then scores. GPU 1: kit-only at lr 2e-4 (the organisers' setup), then B1 without the mask, then scores.")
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
code('''POOL = f"head -n 6000 {C}/data/pool_r1.jsonl > /tmp/b_r1.jsonl"
subprocess.run(POOL, shell=True, check=True)
T = f"{PY} {C}/train/train_lora.py --model {MODEL}"
S = f"{PY} {C}/tools/sweep.py --model {MODEL} --eval {C}/eval/proxy.jsonl --kit {KIT}"
gpu0 = f"""{T} --train /tmp/b_r1.jsonl --mask-ppl 2.5 --out {W}/runs/b1
{S} --adapter {W}/runs/b1/adapter --scales 0,1.0,0.5,0.75,0.25 --out {W}/sweep/b1"""
gpu1 = f"""{T} --train {C}/data/kit_only_r1.jsonl --lr 2e-4 --alpha 32 --out {W}/runs/kit_only
{S} --adapter {W}/runs/kit_only/adapter --scales 1.0 --out {W}/sweep/kit_only
{T} --train /tmp/b_r1.jsonl --out {W}/runs/b1_nomask
{S} --adapter {W}/runs/b1_nomask/adapter --scales 1.0,0.5 --out {W}/sweep/b1_nomask"""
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
!grep -hE "examples,|masked " {W}/gpu0.log {W}/gpu1.log
!cat {W}/runs/*/logs/run_summary.json
!rm -rf {W}/runs/*/ckpt
print(f"total {(time.time()-T0)/3600:.2f} h")''')
json.dump({"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
           "nbformat": 4, "nbformat_minor": 4}, open(os.path.join(ROOT, "kaggle", "night_b.ipynb"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
