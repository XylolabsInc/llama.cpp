#!/usr/bin/env python3
"""Prints the table for test_ling3vl_decoder_pos in test-mtmd-impl.cpp from the original code (needs torch):

    python3 tests/gen-ling3vl-positions.py modeling_bailing_moe_v3_vl.py config.json

Both files are in the Hugging Face repo of a Ling 3 VL model. get_rope_index is taken out of the file and called unchanged.
"""
import ast
import json
import sys
from types import SimpleNamespace
from typing import Optional

import torch

GRIDS = [(1, 1), (2, 1), (1, 2), (2, 2), (7, 7), (8, 8), (32, 1), (1, 32), (40, 15), (19, 44), (20, 15), (23, 11), (75, 53), (64, 64)]  # nx, ny in tokens
STARTS = [0, 4, 1000]

tree = ast.parse(open(sys.argv[1]).read())
fn = [m for c in tree.body if isinstance(c, ast.ClassDef) for m in c.body if isinstance(m, ast.FunctionDef) and m.name == "get_rope_index"]
assert len(fn) == 1
ns = {"torch": torch, "Optional": Optional}
exec(compile(ast.Module(fn, []), sys.argv[1], "exec"), ns)

cfg = json.load(open(sys.argv[2]))
image, start = cfg["image_token_id"], cfg["vision_start_token_id"]
model = SimpleNamespace(_vl_config=SimpleNamespace(
    vision_config=SimpleNamespace(spatial_merge_size=2), text_config=SimpleNamespace(use_interleaved_frame_timestamp=True),
    image_token_id=image, video_token_id=cfg["video_token_id"], vision_start_token_id=start, video_start_token_id=cfg["video_start_token_id"]))

for nx, ny in GRIDS:
    for pos_0 in STARTS:
        # get_rope_index finds images by the start token in front of them, so an image can't be at position 0: subtract the offset
        text = max(pos_0, 1)
        ids = [1] * (text - 1) + [start] + [image] * (nx * ny) + [1]
        pos = ns["get_rope_index"](model, torch.tensor([ids]), image_grid_thw=torch.tensor([[1, 2 * ny, 2 * nx]]))[0][:, 0].T - (text - pos_0)
        img = pos[text:-1].tolist()
        fnv = 14695981039346656037
        for v in (x for p in img for x in p):  # t, h, w of every token
            fnv = ((fnv ^ (v & 0xffffffff)) * 1099511628211) & 0xffffffffffffffff
        nxt = pos[-1].tolist()
        assert nxt[0] == nxt[1] == nxt[2]
        a, b = ("{%s}" % ", ".join("%d" % x for x in p) for p in (img[0], img[-1]))
        print(f"        {{ {nx:2d}, {ny:2d}, {pos_0:4d}, {a}, {b}, {nxt[0]:4d}, 0x{fnv:016x}ull }},")
