"""Helpers shared by the Kaggle notebooks: package environments, model downloads, and running jobs on both GPUs."""
import glob
import json
import os
import signal
import subprocess
import sys
import time

W, HERE = "/kaggle/working", os.path.dirname(os.path.abspath(__file__))

# Versions are pinned, so every run and the organisers' check use the same files.
MODELS = {
    "qwen3": {"repo": "Qwen/Qwen3-1.7B", "rev": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", "env": "main"},
    "noema": {"repo": "NoemaAI-labs/Noema-2B", "rev": "3e2a7a57625ba45f0b6070e318b9f0b2214bdb13", "env": "main"},
    "qwen35": {"repo": "Qwen/Qwen3.5-2B", "rev": "15852e8c16360a2fea060d615a32b45270f8a8fc", "env": "main", "text_only": True},
    "lfm3": {"repo": "LiquidAI/LFM3-1.7B", "rev": "f72dfe953f534820b0cbbbff63b003fd2d43ced5", "env": "lfm3"},
    "tutor": {"repo": "Qwen/Qwen3-4B-Instruct-2507", "rev": "cdbee75f17c01a7cc42f958dc650907174af0554", "env": "main"},
}
PACKAGES = {"main": "vllm==0.32.0 torch==2.13.0 transformers==5.19.0 peft==0.22.0 accelerate==1.16.0",        # the organisers' versions
            "lfm3": "vllm==0.34.0 torch==2.14.0 transformers==5.19.0 peft==0.22.0 accelerate==1.16.0"}        # LFM3 needs vLLM 0.34
python = lambda env: f"/tmp/env_{env}/bin/python"


def setup(*envs):
    """Installs the environments at the same time (about 10 minutes)."""
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    jobs = {}
    for e in envs:
        v = f"/tmp/env_{e}"
        cmd = f"uv venv -q --clear --python 3.14 {v} && uv pip install -q --python {v}/bin/python {PACKAGES[e]} && (timeout 600 {v}/bin/vllm download-kernels || true)"
        if e == "main":     # fast linear attention for training Qwen3.5-type models; training still works without it
            cmd += f" && (uv pip install -q --python {v}/bin/python flash-linear-attention==0.6.2 || echo 'fast linear attention not available')"
        jobs[e] = subprocess.Popen(cmd, shell=True, stdout=open(f"{W}/setup_{e}.txt", "w"), stderr=subprocess.STDOUT)
    ok = []
    for e, p in jobs.items():
        good = p.wait() == 0
        r = subprocess.run([python(e), "-c", "import torch, transformers, peft, vllm; assert torch.cuda.is_available(); print(torch.__version__, transformers.__version__, peft.__version__, vllm.__version__)"], capture_output=True, text=True) if good else None
        if good and r.returncode == 0:
            print(f"environment {e}: OK ({r.stdout.strip().splitlines()[-1]})", flush=True)
            ok.append(e)
        else:
            print(f"environment {e}: FAILED\n" + open(f"{W}/setup_{e}.txt").read()[-1500:] + (r.stderr[-1500:] if r else ""), flush=True)
    return ok


def get_model(key):
    """Downloads a model from Hugging Face at its pinned version and returns its folder."""
    m, d = MODELS[key], f"/tmp/models/{key}"
    if not glob.glob(f"{d}/*.safetensors*"):
        from huggingface_hub import snapshot_download
        snapshot_download(m["repo"], revision=m["rev"], local_dir=d, ignore_patterns=["*.gguf", "assets/*", "*.bin"])
    if m.get("text_only"):
        t = f"/tmp/models/{key}_text/base"
        if not glob.glob(f"{t}/*.safetensors"):
            subprocess.run([python(m["env"]), f"{HERE}/merge_lora.py", "--base", d, "--out", t], check=True)
        d = t
    print("model ready:", key, d, flush=True)
    return d


def link_weights(model_dir, name):
    w = f"/tmp/weights_{name}"
    os.makedirs(w, exist_ok=True)
    if not os.path.exists(f"{w}/base"):
        os.symlink(model_dir, f"{w}/base")
    return w


def find(suffix):
    """A file or folder in the attached inputs or in this notebook's own output."""
    hits = sorted(glob.glob(f"{W}/{suffix}")) or sorted(glob.glob(f"/kaggle/input/**/{suffix}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"{suffix} not found: attach the notebook output that contains it (Add Input -> Your Work -> Notebook Output)")
    return hits[0]


def run_parallel(jobs, hours):
    """jobs: {gpu: [command, ...]}. Each GPU runs its own list in order; a failing command does not stop the rest.
    After `hours` everything still running is stopped, so the notebook ends and Kaggle saves the files made so far."""
    procs = {}
    for g, cmds in jobs.items():
        log = f"{W}/log_gpu{g}.txt"
        body = "\n".join(f"echo '>>> job {i + 1} of {len(cmds)}'; date; ( {c} ) || echo '!!! JOB {i + 1} FAILED'" for i, c in enumerate(cmds))
        procs[g] = (subprocess.Popen(["bash", "-c", body], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUTF8="1", TOKENIZERS_PARALLELISM="false"),
                                     stdout=open(log, "a"), stderr=subprocess.STDOUT, start_new_session=True), log)
    t, shown = time.time(), 0
    while any(p.poll() is None for p, _ in procs.values()):
        time.sleep(15)
        if time.time() - t > hours * 3600:
            print(f"time limit of {hours} hours reached: stopping", flush=True)
            for p, _ in procs.values():
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGKILL)
            subprocess.run("pkill -9 -f solve.py; pkill -9 -f distill.py; pkill -9 -f gen_traces.py; pkill -9 -f VLLM::", shell=True)      # their workers run in sessions of their own
            time.sleep(5)
            break
        if time.time() - shown > 300:
            shown = time.time()
            for g, (_, log) in procs.items():
                tail = [l for l in open(log, errors="replace").read().replace("\r", "\n").split("\n") if l.strip() and "WARNING" not in l][-1:]
                print(f"{(time.time() - t) / 60:4.0f} min  GPU {g}: {tail[0][:170] if tail else ''}", flush=True)
    for g, (_, log) in procs.items():
        text = open(log, errors="replace").read().replace("\r", "\n")
        if "!!! JOB" in text:
            i = text.index("!!! JOB")
            print(f"\n!!!!! A job failed on GPU {g}. The lines before the failure:\n" + "\n".join(text[:i].split("\n")[-30:]), flush=True)


def read_results(pattern):
    return [json.loads(l) for p in sorted(glob.glob(pattern)) for l in open(p, encoding="utf-8")]
