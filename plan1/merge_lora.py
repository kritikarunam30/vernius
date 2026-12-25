"""Merge an adapter into the base at a chosen strength and save fp16 with tied weights.
python merge_lora.py --model <base> --adapter runs/a1/adapter --scale 0.5 --out weights/base"""
import argparse, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
ap = argparse.ArgumentParser()
for k in ("--model", "--adapter", "--out"): ap.add_argument(k, required=True)
ap.add_argument("--scale", type=float, default=1.0)
a = ap.parse_args()
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32)   # merge in fp32, then round once
m = PeftModel.from_pretrained(m, a.adapter)
for mod in m.modules():
    if isinstance(getattr(mod, "scaling", None), dict):
        for k in mod.scaling: mod.scaling[k] *= a.scale
m = m.merge_and_unload()
m.tie_weights(); m = m.half()
n = sum(p.numel() for p in m.parameters())
assert n <= 2_000_000_000, n
m.save_pretrained(a.out, safe_serialization=True); AutoTokenizer.from_pretrained(a.model).save_pretrained(a.out)
print(f"saved {a.out}: scale {a.scale}, {n:,} parameters")
