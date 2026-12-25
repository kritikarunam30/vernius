"""Scores one adapter at several strengths on the proxy test (scale 0 = untrained base).
python sweep.py --model <base> --adapter runs/b1/adapter --scales 0.5,1.0 --eval proxy.jsonl --kit <kit> --out sweep/b1 [--samples 1]"""
import argparse, json, os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
ap = argparse.ArgumentParser()
for k in ("--model", "--eval", "--kit", "--out"): ap.add_argument(k, required=True)
ap.add_argument("--adapter"); ap.add_argument("--scales", default="0.5,1.0"); ap.add_argument("--samples", default="1")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
inputs = os.path.join(a.out, "inputs.jsonl")
with open(inputs, "w", encoding="utf-8") as f:
    for l in open(a.eval, encoding="utf-8"):
        r = json.loads(l); f.write(json.dumps({"id": r["id"], "question": r["question"]}, ensure_ascii=False) + "\n")
for s in map(float, a.scales.split(",")):
    tmp = f"/tmp/merged_{os.path.basename(os.path.normpath(a.out))}_{s}"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    try:
        if s == 0: os.symlink(os.path.abspath(a.model), tmp + "/base")
        else: subprocess.run([sys.executable, ROOT + "/train/merge.py", "--model", a.model, "--adapter", a.adapter, "--scale", str(s), "--out", tmp + "/base"], check=True)
        o = os.path.join(a.out, f"scale_{s}")
        subprocess.run([sys.executable, ROOT + "/solve.py", "--input", inputs, "--output-dir", o, "--weights-dir", tmp, "--samples", a.samples], check=True)
        print(f"##### {a.out} scale {s}", flush=True)
        subprocess.run([sys.executable, HERE + "/score.py", o + "/generations.jsonl", a.eval, "--kit", a.kit, "--json", o + "/score.json"], check=True)
    except subprocess.CalledProcessError as e:
        print(f"##### {a.out} scale {s} FAILED: {e}", flush=True)       # one failure must not stop the night run
    shutil.rmtree(tmp, ignore_errors=True)
