"""Averages the changes of several LoRA adapters that were trained from the same model, and saves fp16 weights.

    python mix_lora.py --base coached/base --adapters runs/longer/adapter runs/rest/adapter runs/rest_more/adapter --out weights/base

An adapter changes a weight matrix by B x A x scaling. The average of these full changes is added to the base model in
fp32 and converted to fp16 once, at the end. Averaging the A and B parts separately would give a wrong result.

--length LOW HIGH   stops unless the mixed change is LOW to HIGH times as long as the average single change
--same-as FOLDER    stops unless the result equals the model in FOLDER (a test: three copies of one adapter must give
                    the same weights as that adapter alone)"""
import argparse
import json
import os

import torch
from safetensors.torch import load_file

from merge_lora import load, save

SAME = ("base_model_name_or_path", "peft_type", "r", "lora_alpha", "target_modules", "bias", "fan_in_fan_out", "use_rslora", "use_dora", "rank_pattern", "alpha_pattern", "modules_to_save", "layers_to_transform")


def read(folder):
    c = json.load(open(f"{folder}/adapter_config.json", encoding="utf-8"))
    c["target_modules"] = sorted(c["target_modules"])
    assert not (c["use_dora"] or c["use_rslora"] or c["fan_in_fan_out"] or c["rank_pattern"] or c["alpha_pattern"] or c["modules_to_save"] or c["bias"] != "none"), f"{folder}: only plain LoRA is supported"
    return {k: c.get(k) for k in SAME}, load_file(f"{folder}/adapter_model.safetensors")


def mix(base, folders, out, length=None):
    configs, adapters = zip(*map(read, folders))
    for f, c, a in zip(folders, configs, adapters):
        diff = [k for k in SAME if c[k] != configs[0][k]]
        assert not diff, f"{f} and {folders[0]} were trained differently: {diff}"
        assert {k: v.shape for k, v in a.items()} == {k: v.shape for k, v in adapters[0].items()}, f"{f} and {folders[0]} change different layers"
    scaling, model = configs[0]["lora_alpha"] / configs[0]["r"], load(base)
    names = [k[:-len(".lora_A.weight")] for k in adapters[0] if k.endswith(".lora_A.weight")]
    assert names and len(names) * 2 == len(adapters[0]), "the adapters contain more than A and B parts"
    single, mixed = [0.0] * len(folders), 0.0
    for name in names:
        weight = model.get_submodule(name.removeprefix("base_model.model.")).weight
        total = torch.zeros(weight.shape, dtype=torch.float64)
        for i, a in enumerate(adapters):
            change = (a[f"{name}.lora_B.weight"].float() @ a[f"{name}.lora_A.weight"].float()) * scaling
            single[i] += change.double().pow(2).sum().item()
            total += change
        total /= len(folders)
        mixed += total.pow(2).sum().item()
        weight.data += total.float()
    single, mixed = [s ** 0.5 for s in single], mixed ** 0.5
    ratio = mixed / (sum(single) / len(single))
    print(f"{len(names)} layers; length of each change {[round(s, 3) for s in single]}, of the mix {mixed:.3f}: {ratio:.4f} times the average", flush=True)
    if length:
        assert length[0] <= ratio <= length[1], f"the length of the mixed change is {ratio:.4f} times the average, expected {length[0]} to {length[1]}"
    return save(model, base, out, {"base": base, "adapters": list(folders), "weight_of_each": f"1/{len(folders)}", "length_ratio": round(ratio, 4)})


def same(a, b):
    """Compares two fp16 models. Rounding may differ by one fp16 step in a few weights; anything more is an error."""
    x, y = load_file(f"{a}/model.safetensors"), load_file(f"{b}/model.safetensors")
    assert x.keys() == y.keys(), "the two models have different layers"
    n = other = worst = 0
    for k in x:
        assert x[k].dtype == y[k].dtype == torch.float16 and x[k].shape == y[k].shape, k
        p, q = (torch.where(i < 0, -(i & 0x7FFF), i) for i in (t[k].view(torch.int16).int() for t in (x, y)))       # neighbouring fp16 numbers differ by 1
        d = (p - q).abs()
        n, other, worst = n + d.numel(), other + int((d > 0).sum()), max(worst, int(d.max()))
    assert worst <= 1 and other <= n * 1e-4, f"the models differ: {other:,} of {n:,} weights, by up to {worst} fp16 steps"
    print(f"same weights as {b}: {other:,} of {n:,} differ" + (" by one rounding step" if other else ""), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapters", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="should end in /base")
    ap.add_argument("--length", nargs=2, type=float)
    ap.add_argument("--same-as", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print(json.dumps(mix(a.base, a.adapters, a.out, a.length), indent=1))
    if a.same_as:
        same(a.out, a.same_as)
