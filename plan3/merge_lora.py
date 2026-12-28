"""Merges a LoRA adapter into the base model at a chosen strength and saves fp16 weights.

    python merge_lora.py --base BASE --adapter runs/main/adapter --scale 1.0 --out weights/base

scale 1.0 = the adapter as trained, 0.5 = half-way back to the untrained model. Without --adapter it only re-saves the
base model; for Qwen3.5-2B that keeps the text part (1.88B) and drops the vision part, which would break the 2.0B limit."""
import argparse
import glob
import json
import os
import shutil
import sys

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solve import count_params, sha256


def load(base):
    return AutoModelForCausalLM.from_pretrained(base, device_map={"": "cpu"}, dtype=torch.float32, trust_remote_code=True)


def merge(base, adapter, scale, out):
    model = load(base)
    if adapter and scale:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        n = 0
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.data *= scale
                n += 1
        assert n, "no LoRA weights found"
        model = model.merge_and_unload()
    return save(model, base, out, {"base": base, "adapter": adapter, "scale": scale if adapter else 0})


def save(model, base, out, info):
    """Saves the finished model in fp16 with all files that solve.py needs."""
    os.makedirs(out, exist_ok=True)
    model.half().save_pretrained(out)
    skip = ("config.json", "preprocessor_config.json", "video_preprocessor_config.json", "README.md")
    for p in glob.glob(f"{base}/*"):        # tokenizer, chat template, licence and, for LFM3, the model's own code
        f = os.path.basename(p)
        if os.path.isfile(p) and "safetensors" not in f and f not in skip and not f.endswith((".bin", ".pt", ".gguf")):
            shutil.copy(p, f"{out}/{f}")
    info["weight_sha256"] = {os.path.basename(p): sha256(p) for p in sorted(glob.glob(f"{out}/*.safetensors"))}
    if os.path.basename(os.path.abspath(out)) == "base":
        info["n_params"] = count_params(os.path.dirname(os.path.abspath(out)))
        assert info["n_params"] <= 2_000_000_000, f"{info['n_params']:,} parameters is over the limit"
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", required=True, help="should end in /base")
    a = ap.parse_args()
    print(json.dumps(merge(a.base, a.adapter, a.scale, a.out), indent=1))
