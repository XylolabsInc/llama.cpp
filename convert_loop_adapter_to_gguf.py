#!/usr/bin/env python3
"""Convert a v3 Looped-Qwen4Exp checkpoint to a standalone F32 adapter."""
import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from safetensors import safe_open

if 'NO_LOCAL_GGUF' not in os.environ:
    sys.path.insert(1, str(Path(__file__).parent / 'gguf-py'))
import gguf


def metadata(doc):
    c = doc["loop_config"]

    def real(key):
        value = c[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite JSON number")
        return float(value)

    meta = dict(version=doc["version"], start=c["core_start"], end=c["core_end"], count=c["num_passes"],
                max_passes=c["max_passes"], max_trained_passes=c["max_trained_passes"], horizon_slots=7,
                mode=c["mode"], mixer_source=c.get("mixer_source", "core_exit"),
                s_hat_mode=c.get("s_hat_mode", "mul_ref_rms"), coda_lora_layers=c["coda_lora_layers"],
                lora_alpha=real("lora_alpha"), per_pass_conditioning=c["per_pass_conditioning"],
                cd_omega=real("loop_cd_omega"), cd_ref=c["loop_cd_ref"],
                cd_rms_mode=c.get("loop_cd_rms_mode", "global"))
    expected = dict(version=3, start=16, end=32, count=2, max_passes=8, max_trained_passes=9,
                    mode="gated_workspace", mixer_source="core_exit", s_hat_mode="mul_ref_rms",
                    coda_lora_layers=8, per_pass_conditioning=True, cd_omega=0., cd_ref="prev", cd_rms_mode="global")
    for k, v in expected.items():
        if type(meta[k]) is not type(v) or meta[k] != v:
            raise ValueError(f"unsupported {k}={meta[k]!r}")
    layers = list(range(meta["start"], meta["end"]))
    if "mixer_layers" in c and (not isinstance(c["mixer_layers"], list) or
            any(type(layer) is not int for layer in c["mixer_layers"]) or sorted(c["mixer_layers"]) != layers):
        raise ValueError("expected mixer_layers to cover every physical core layer once")
    for params, fields in ((c, ("hc_count", "hidden_size", "entry_rank", "mixer_rank", "lora_rank", "coda_lora_rank",
                                "router_lora_rank", "coda_router_lora_rank")),
                           (doc, ("num_parameters", "num_tensors", "T_max"))):
        for key in fields:
            if type(params[key]) is not int or params[key] <= 0:
                raise ValueError(f"{key} must be a positive JSON integer")
    if c["hc_count"] != 4 or c["lora_moe_router"] is not True or doc["T_max"] != meta["max_trained_passes"]:
        raise ValueError("inconsistent v3 adapter configuration")
    if any(c[k] * 2 != meta["lora_alpha"] for k in ("lora_rank", "coda_lora_rank", "router_lora_rank", "coda_router_lora_rank")):
        raise ValueError("expected LoRA alpha/rank = 2")
    return meta


def schema(doc, tensors, base):
    c = doc["loop_config"]
    h = c["hidden_size"]
    d = h * c["hc_count"]
    r, e, m, s = c["lora_rank"], c["entry_rank"], c["mixer_rank"], 7

    def shape(k):
        return tensors.get_slice(k).get_shape()

    if base is None:
        def out(proj, layer=0):
            return shape(f"core_steps.{layer}.layer.{proj}.lora_b")[0]
        qkv, z, heads = (out("linear_attn.in_proj_" + p) for p in ("qkv", "z", "a"))
        q, kv = (out("self_attn." + p + "_proj", 3) for p in ("q", "k"))
        experts, shared = out("mlp.gate"), out("mlp.shared_expert.up_proj")
    else:
        b = base.get("text_config", base)
        if b["model_type"] not in ("qwen4_exp", "qwen4_exp_text") or (b["hidden_size"], b["hc_count"], b["num_hidden_layers"]) != (h, 4, 48):
            raise ValueError("base architecture, hidden width, stream count or depth mismatch")
        types = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(48)]
        layer_types = ["full_attention" if t == "indexed_attention" else t for t in b["layer_types"]]
        if layer_types != types:
            raise ValueError("base attention layer types mismatch")
        qsa = ("indexer_n_heads", "indexer_kv_heads", "indexer_head_dim", "indexer_budget", "indexer_compress_ratio")
        if any(type(b.get(key)) is not int or b[key] <= 0 for key in qsa):
            raise ValueError("adapted full-attention layers require a complete positive QSA indexer configuration")
        ratio = b["indexer_compress_ratio"]
        rotary_dim = int(b["head_dim"] * (b.get("rope_parameters") or {}).get("partial_rotary_factor", 1.0))
        if ratio <= 1 or b["indexer_budget"] % ratio or b["indexer_kv_heads"] != 1 or rotary_dim > b["indexer_head_dim"]:
            raise ValueError("incompatible QSA block budget, KV head count or indexer head width")
        heads = b["linear_num_value_heads"]
        z = heads * b["linear_value_head_dim"]
        qkv = 2 * b["linear_num_key_heads"] * b["linear_key_head_dim"] + z
        q, kv = 2*b["num_attention_heads"]*b["head_dim"], b["num_key_value_heads"]*b["head_dim"]
        experts, shared = b["num_experts"], b["shared_expert_intermediate_size"]

    def group(src, dst, leaves):
        for leaf, dims in leaves.items():
            yield src + "." + leaf, dst + "." + leaf, dims

    yield from group("workspace_entry", "loop.workspace_entry", {
        "entry_a": (e, 2*d), "entry_b": (d, e), "norm_a.weight": (d,), "norm_s.weight": (d,),
        **{f"g_{g}_{part}": (d,) if part == "base" else (s, d)
           for g in ("state", "mix") for part in ("base", "pass", "rem")}})
    for i in range(16, 40):
        core = i < 32
        src = f"core_steps.{i-16}" if core else f"coda.{i-32}"
        dst = f"blk.{i}.loop"
        if core:
            yield from group(src + ".mixer", dst + ".mixer", {
                "mix_a": (m, d), "mix_b": (d, m), "gamma": (d,), "delta_kappa": (d,), "norm.weight": (d,),
                **{f"{g}_{part}": (s, d) for g in ("gamma", "dkappa") for part in ("pass", "rem")}})
            src += ".layer"
        else:
            dst += ".coda"
        projections = {"mlp.gate": (h, experts), "mlp.shared_expert.gate_proj": (h, shared),
                       "mlp.shared_expert.up_proj": (h, shared), "mlp.shared_expert.down_proj": (shared, h)}
        if i % 4 == 3:
            projections.update({"self_attn." + p + "_proj": dims for p, dims in
                                (("q", (h, q)), ("k", (h, kv)), ("v", (h, kv)), ("o", (q//2, h)))})
        else:
            projections.update({"linear_attn." + p: dims for p, dims in
                                (("in_proj_qkv", (h, qkv)), ("in_proj_z", (h, z)), ("in_proj_a", (h, heads)),
                                 ("in_proj_b", (h, heads)), ("out_proj", (z, h)))})
        for p, (din, dout) in projections.items():
            leaves = {"lora_a": (r, din), "lora_b": (dout, r)}
            if core:
                leaves.update(pass_delta=(s, r), rem_delta=(s, r))
            yield from group(f"{src}.{p}", f"{dst}.{p}", leaves)
    bridge = shape("dflash_bridges.layer_25.proj_a")[0]
    for i in (25, 35, 45):
        p = f"dflash_bridges.layer_{i}"
        yield from group(p, "loop." + p, {"norm.weight": (h,), "proj_a": (bridge, h), "proj_b": (h, bridge)})


def convert(checkpoint, config, outfile, base):
    doc = json.loads(config.read_text())
    with safe_open(checkpoint, framework="numpy") as tensors:
        meta = metadata(doc)
        layout = list(schema(doc, tensors, base))
        expected = {k for k, _, _ in layout}
        found = set(tensors.keys())
        if found != expected:
            raise ValueError(f"missing tensors {sorted(expected - found)}, unknown tensors {sorted(found - expected)}")
        total = sum(math.prod(dims) for _, _, dims in layout)
        if len(layout) != 863 or len(layout) != doc["num_tensors"] or total != doc["num_parameters"]:
            raise ValueError("tensor or parameter count disagrees with the v3 checkpoint")
        writer = gguf.GGUFWriter(outfile, "qwen4exp")
        writer.add_type("adapter")
        writer.add_string("adapter.type", "loop")
        for k, v in meta.items():
            {bool: writer.add_bool, int: writer.add_uint32, float: writer.add_float32,
             str: writer.add_string}[type(v)]("qwen4exp.loop." + k, v)
        for src, dst, dims in layout:
            a = tensors.get_tensor(src)
            if a.dtype != np.float32 or a.shape != dims or min(dims) <= 0:
                raise ValueError(f"{src}: expected F32 {dims}, got {a.dtype} {a.shape}")
            if not np.isfinite(a).all():
                raise ValueError(f"non-finite loop tensor {src}")
            writer.add_tensor(dst, a)
        with tempfile.TemporaryDirectory(prefix=".loop-gguf-", dir=outfile.parent) as tmp:
            staged = Path(tmp) / outfile.name
            try:
                writer.write_header_to_file(staged)
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
            finally:
                writer.close()
            staged.replace(outfile)
    print(f"{outfile}: {len(layout)} F32 tensors, {total} scalars")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path, help="ckpt_final.safetensors")
    ap.add_argument("--config", type=Path, help="default: sibling ckpt_final.json")
    ap.add_argument("--base-config", type=Path)
    ap.add_argument("--outfile", type=Path, required=True)
    args = ap.parse_args()
    convert(args.checkpoint, args.config or args.checkpoint.with_suffix(".json"), args.outfile,
            json.loads(args.base_config.read_text()) if args.base_config else None)
