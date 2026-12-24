"""Row order of the rotary channels when converting Ling 3 VL (conversion/bailingmoe3.py); no GPU or model downloads required.

The original model turns rope pairs (2i, 2i+1), llama.cpp's M-RoPE turns (i, i + n/2). After the conversion both must give the
same attention products.

Run from the repository root:
    python -m unittest discover -s tests -p 'test_conversion_ling3vl_rope.py' -v
"""

from __future__ import annotations

import unittest
from unittest import mock

import torch

from conversion.bailingmoe3 import BailingMoeV3Model, BailingMoeV3VLModel

N_HEAD, NOPE, ROPE, LORA, N_IN = 3, 128, 64, 512, 40


def make_model(**kwargs) -> BailingMoeV3VLModel:
    model = BailingMoeV3VLModel.__new__(BailingMoeV3VLModel)
    model.hparams = {
        "num_hidden_layers": 12, "layer_group_size": 6, "num_attention_heads": N_HEAD,
        "qk_nope_head_dim": NOPE, "qk_rope_head_dim": ROPE, "kv_lora_rank": LORA, **kwargs,
    }
    return model


def convert(model: BailingMoeV3VLModel, weight: torch.Tensor, name: str, bid: int) -> torch.Tensor:
    # what the model class does to a tensor before the shared code maps its name
    with mock.patch.object(BailingMoeV3Model, "modify_tensors", lambda self, data, name, bid: [(name, data)]):
        [(_, result)] = model.modify_tensors(weight, name, bid)
    return result


def rotate(x: torch.Tensor, pos: int, neox: bool) -> torch.Tensor:
    angle = pos / 6e6 ** (torch.arange(0, ROPE, 2, dtype=torch.float64) / ROPE)
    cos, sin = angle.cos(), angle.sin()
    a, b = (x[..., : ROPE // 2], x[..., ROPE // 2 :]) if neox else (x[..., ::2], x[..., 1::2])
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)


class TestLing3VLRope(unittest.TestCase):
    def test_same_products_as_original(self):
        torch.manual_seed(1)
        model = make_model()
        q = torch.randn(N_HEAD * (NOPE + ROPE), N_IN, dtype=torch.float64)
        kv = torch.randn(LORA + ROPE, N_IN, dtype=torch.float64)
        x, y = torch.randn(N_IN, dtype=torch.float64), torch.randn(N_IN, dtype=torch.float64)

        def products(q, kv, neox):
            qr = (q @ x).view(N_HEAD, NOPE + ROPE)[:, NOPE:]
            kr = (kv @ y)[LORA:]
            return rotate(qr, 900, neox) @ rotate(kr, 17, neox)

        expected = products(q, kv, neox=False)
        self.assertFalse(torch.allclose(products(q, kv, neox=True), expected))  # what an unpermuted file gives

        # layer 5 has rope, layer 12 is the MTP layer
        for bid, q_name in ((5, "q_proj"), (5, "q_b_proj"), (12, "q_proj")):
            with self.subTest(bid=bid, q_name=q_name):
                prefix = f"model.layers.{bid}.attention."
                q2 = convert(model, q, f"{prefix}{q_name}.weight", bid)
                kv2 = convert(model, kv, f"{prefix}kv_a_proj_with_mqa.weight", bid)
                self.assertTrue(torch.allclose(products(q2, kv2, neox=True), expected))

                # the channels without rope stay where they are
                self.assertTrue(torch.equal(q2.view(N_HEAD, NOPE + ROPE, N_IN)[:, :NOPE], q.view(N_HEAD, NOPE + ROPE, N_IN)[:, :NOPE]))
                self.assertTrue(torch.equal(kv2[:LORA], kv[:LORA]))

    def test_left_alone(self):
        cases = [
            ("model.layers.4.attention.q_proj.weight", 4, {}),                          # linear attention, no rope
            ("model.layers.5.attention.dense.weight", 5, {}),                           # another tensor of a layer with rope
            ("model.layers.5.attention.q_proj.weight", 5, {"rope_interleave": False}),  # already in llama.cpp's order
        ]
        for name, bid, hparams in cases:
            with self.subTest(name=name, hparams=hparams):
                weight = torch.randn(N_HEAD * (NOPE + ROPE), N_IN)
                self.assertIs(convert(make_model(**hparams), weight, name, bid), weight)


if __name__ == "__main__":
    unittest.main()
