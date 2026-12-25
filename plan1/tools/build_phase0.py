"""Builds kaggle/phase0.ipynb, a self-contained notebook (our scripts are embedded in it)."""
import json, os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
def embed(path):
    s = open(os.path.join(ROOT, path), encoding="utf-8").read()
    code(f"%%writefile /kaggle/working/{os.path.basename(path)}\n{s}")

md("# Phase 0: untrained Qwen3-1.7B baseline, dry-run package and vLLM speed\n"
   "Accelerator **GPU T4 x2**, internet **on**. Attach the starter kit and **Qwen 3 / transformers / 1.7b**. Run all.")
code('''import os, glob, json, subprocess, time
hits = [d for d, _, f in os.walk("/kaggle/input") if "config.json" in f and any(x.endswith(".safetensors") for x in f)]
def is_17b(d):
    c = json.load(open(d + "/config.json"))
    return c.get("model_type") == "qwen3" and c.get("hidden_size") == 2048 and c.get("num_hidden_layers") == 28
MODEL = [d for d in hits if is_17b(d)]
assert MODEL, f"Attach Qwen 3 / transformers / 1.7b. Found: {hits}"
MODEL = next((d for d in MODEL if "base" not in d.lower()), MODEL[0])
assert "base" not in MODEL.lower(), "This is the -base variant. Attach plain 1.7b instead."
KIT = os.path.dirname(glob.glob("/kaggle/input/**/evaluate.py", recursive=True)[0])
DATA = os.path.dirname(glob.glob("/kaggle/input/**/dev.jsonl", recursive=True)[0])
os.makedirs("/kaggle/working/weights", exist_ok=True)
if not os.path.exists("/kaggle/working/weights/base"):
    os.symlink(MODEL, "/kaggle/working/weights/base")
rows = [json.loads(l) for l in open(DATA + "/dev.jsonl")]
with open("/kaggle/working/dev_inputs.jsonl", "w") as f:
    for r in rows: f.write(json.dumps({"id": r["id"], "question": r["question"]}) + "\\n")
print("MODEL", MODEL, "\\nKIT", KIT, "\\nDATA", DATA, len(rows))
!nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv''')
md("## 1. Dry-run package check\nThe kit's own `solve.py`, unchanged, running in the background on GPU 0.")
code('''env0 = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
hf = subprocess.Popen(["python", KIT + "/solve.py", "--input", "/kaggle/working/dev_inputs.jsonl", "--output-dir",
                       "/kaggle/working/out_kit", "--weights-dir", "/kaggle/working/weights"],
                      stdout=open("/kaggle/working/kit.log", "w"), stderr=subprocess.STDOUT, env=env0)
print("started")''')
md("## 2. vLLM in its own environment")
embed("solve.py"); embed("tools/score.py")
code('''t = time.time()
!pip install -q uv && uv venv -q --python 3.14 /tmp/v
!uv pip install -q --python /tmp/v/bin/python vllm==0.32.0 torch==2.13.0 transformers==5.19.0 peft==0.22.0 accelerate
!timeout 600 /tmp/v/bin/vllm download-kernels 2>&1 | tail -3
!/tmp/v/bin/python -c "import vllm, torch, transformers; print(vllm.__version__, torch.__version__, transformers.__version__, torch.cuda.is_available())"
print(f"install took {time.time() - t:.0f}s")''')
md("## 3. Our solve.py on GPU 1: one greedy answer plus 7 sampled ones")
code('''!cd /kaggle/working && CUDA_VISIBLE_DEVICES=1 /tmp/v/bin/python solve.py --input dev_inputs.jsonl --output-dir out_ours --weights-dir weights > ours.log 2>&1
!grep -E "^\\[(vllm|main|hf)\\]|Error|error" /kaggle/working/ours.log | tail -30''')
md("## 4. Results: copy everything this cell prints")
code('''hf.wait()
W = "/kaggle/working"
print("=== KIT solve.py ==="); print(subprocess.run(f"tail -4 {W}/kit.log", shell=True, capture_output=True, text=True).stdout)
!python {KIT}/evaluate.py {W}/out_kit/predictions.csv {DATA}/dev.jsonl --details
!python {KIT}/validate.py {W}/out_kit/predictions.csv {W}/dev_inputs.jsonl {W}/out_kit/generations.jsonl
print("=== OUR solve.py ===")
!grep -E "^\\[(vllm|main)\\]" {W}/ours.log
!cat {W}/out_ours/run_info.json
!python {W}/score.py {W}/out_ours/generations.jsonl {DATA}/dev.jsonl --kit {KIT} --json {W}/base_dev.json
!python {KIT}/validate.py {W}/out_ours/predictions.csv {W}/dev_inputs.jsonl {W}/out_ours/generations.jsonl
!rm -f {W}/weights/base''')
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
json.dump(nb, open(os.path.join(ROOT, "kaggle", "phase0.ipynb"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("ok", len(cells), "cells")
