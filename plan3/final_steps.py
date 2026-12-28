"""Steps shared by the last three notebooks: A (test of the mix), B (timed run of "rest") and C (final model)."""
import glob
import json
import os
import shutil
import subprocess
import sys
import zipfile

from kaggle_env import HERE, MODELS, W, python, run_parallel
from solve import count_params, sha256

PARTS = ("longer", "rest", "rest_more")        # the mix is one third of each
REST_SHA = "541b5a0a32741ad1fcf890bdc7da55c2a036ab9615f9e7f107850ed1dc36b88b"      # "rest" as it was scored in notebook 9
PARAMETERS = 1_720_574_976
LENGTH = (0.88, 0.92)          # expected length of the mixed change, compared with the average of the three
VOTES = 9                      # the most votes per puzzle; solve.py uses as many as fit in the time limit
MAX_MINUTES = 107              # solve.py stops itself at 105; the limit is 120


def run(script, *args):
    p = subprocess.run([python("main"), f"{HERE}/{script}", *map(str, args)], capture_output=True, text=True)
    print(p.stdout + (p.stderr[-3000:] if p.returncode else ""), flush=True)
    assert p.returncode == 0, "CHECK FAILED: " + (p.stderr.strip().split("\n") or [""])[-1]


def build(name, qwen):
    """Builds "rest" or "mix" from the untrained model and our adapters and checks it. Returns its folder and SHA-256.
    A copy with the vote settings goes to /kaggle/working/weights, ready for the download link."""
    adapter, coached, rest, out = f"{HERE}/start/{{}}".format, "/tmp/coached/base", "/tmp/rest", f"/tmp/{name}"
    run("merge_lora.py", "--base", qwen, "--adapter", adapter("coached"), "--scale", 0.5, "--out", coached)
    run("merge_lora.py", "--base", coached, "--adapter", adapter("rest"), "--scale", 1, "--out", f"{rest}/base")
    got = sha256(f"{rest}/base/model.safetensors")
    assert got == REST_SHA, f'CHECK FAILED: this "rest" is not the model we scored in notebook 9: {got}'
    print('CHECK OK: "rest" is exactly the model scored in notebook 9', flush=True)
    if name == "mix":
        run("mix_lora.py", "--base", coached, "--adapters", *[adapter("rest")] * 3, "--out", "/tmp/three_copies/base", "--same-as", f"{rest}/base")
        shutil.rmtree("/tmp/three_copies")
        print('CHECK OK: mixing three copies of "rest" gives "rest"', flush=True)
        run("mix_lora.py", "--base", coached, "--adapters", *map(adapter, PARTS), "--out", f"{out}/base", "--length", *LENGTH)
        print("CHECK OK: same base and layers for all three, length of the mixed change as expected", flush=True)
    n, sha = count_params(out), sha256(f"{out}/base/model.safetensors")
    assert n == PARAMETERS, f"CHECK FAILED: {n:,} parameters instead of {PARAMETERS:,}"
    shutil.copytree(f"{out}/base", f"{W}/weights/base", dirs_exist_ok=True)
    with open(f"{W}/weights/base/run_settings.json", "w") as f:        # solve.py reads its settings from here
        json.dump({"max_samples": VOTES, "thinking": 0}, f)
    print(f'model "{name}" is ready and saved: {n:,} parameters, SHA-256 {sha}', flush=True)
    return out, sha


def score_command(base, name, labels, votes, out):
    """Scores a finished model with solve.py and the official scorer."""
    return f"{python('main')} {HERE}/eval_models.py --base {base} --name {name} --labels {HERE}/eval/{labels}.jsonl --max-samples {votes} --engine vllm --out {out}"


def pack(name):
    """Everything except the large model, in one small file."""
    with zipfile.ZipFile(f"{W}/{name}", "w", zipfile.ZIP_DEFLATED) as z:
        for p in glob.glob(f"{W}/*.txt") + [p for d in ("out", "results*", "repo_files") for p in glob.glob(f"{W}/{d}/**/*", recursive=True)]:
            if os.path.isfile(p):
                z.write(p, os.path.relpath(p, W))
    print(f"{name}: {os.path.getsize(f'{W}/{name}') / 1e6:.1f} MB", flush=True)


def timed_run(name, sha):
    """The organisers' exact command on 2,000 puzzles, on one T4. Saves all results and returns True if it passed."""
    out, data = f"{W}/out", f"{HERE}/eval/rehearsal_2000.jsonl"
    command = f"{python('main')} {HERE}/solve.py --input {data} --output-dir {out}/ --weights-dir {W}/weights/"
    blocked = subprocess.run("unshare -n sh -c 'ip link set lo up'", shell=True).returncode == 0       # really cut the internet, if Kaggle allows it
    if blocked:
        command = f"unshare -n sh -c 'ip link set lo up && {command}'"
    print("internet blocked for the timed run:", blocked, flush=True)
    run_parallel({0: [command]}, hours=2.5)
    if not os.path.exists(f"{out}/run_info.json"):
        print("TIMED RUN FAILED: solve.py wrote no results. See log_gpu0.txt")
        pack("timed_run.zip")
        return False
    p = subprocess.run([sys.executable, f"{HERE}/kit/validate.py", f"{out}/predictions.csv", data, f"{out}/generations.jsonl"], capture_output=True, text=True)
    print("validator:", p.stdout + p.stderr)
    with open(f"{out}/run_info.json") as f:
        info = json.load(f)
    print(json.dumps(info, indent=1))
    minutes, hashes = info.get("wall_seconds", 1e9) / 60, info.get("weight_sha256", {})
    checks = {"valid output": p.returncode == 0, "finished": bool(info.get("finished")), f"at most {MAX_MINUTES} minutes": minutes <= MAX_MINUTES,
              "parameters": info.get("n_params") == PARAMETERS, "vLLM": info.get("engine") == "vllm", "right weights": sha in hashes.values()}
    good = all(checks.values())
    print(f"TIMED RUN {'PASSED' if good else 'FAILED'}: {minutes:.1f} minutes in total (limit 120), {info.get('n_answered')}/2000 answered", "" if good else [k for k, v in checks.items() if not v])
    final = {"plan": 3, "model": name, "parameters": info.get("n_params"), "sha256": hashes, "base_model": MODELS["qwen3"]["repo"], "solve_py_sha256": sha256(f"{HERE}/solve.py"),
             "settings": {k: info.get(k) for k in ("max_samples", "thinking", "seed")}, "timed_run_minutes": round(minutes, 1), "timed_run_passed": good, "internet_blocked": blocked, "gpus": info.get("gpus")}
    logs = f"{W}/repo_files/logs"          # for the repository: hardware, time and the SHA-256 of the weights
    os.makedirs(f"{logs}/rehearsal", exist_ok=True)
    with open(f"{logs}/final_weights.json", "w") as f:
        json.dump(final, f, indent=1)
    shutil.copy(f"{out}/run_info.json", f"{logs}/rehearsal/run_info.json")
    shutil.copy(f"{W}/log_gpu0.txt", f"{logs}/rehearsal/solve_log.txt")
    print("FOR THE FORM:", json.dumps(final, indent=1))
    pack("timed_run.zip")
    return good
