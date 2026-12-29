from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import MmprojModel, ModelBase, TextModel, gguf, logger


def _unpermute_for_rope(tensor: "Tensor", n_heads: int) -> "Tensor":
    """Invert transformers' `_permute_for_rope`: HF stores Q/K in rotate_half layout,
    llama.cpp consumes the interleaved (NORM) layout."""
    if tensor.ndim == 2:
        dim1, dim2 = tensor.shape
        return tensor.view(n_heads, 2, dim1 // n_heads // 2, dim2).transpose(1, 2).reshape(dim1, dim2)
    if tensor.ndim == 1:
        (dim1,) = tensor.shape
        return tensor.view(n_heads, 2, dim1 // n_heads // 2).transpose(1, 2).reshape(dim1)
    raise ValueError(f"_unpermute_for_rope: unexpected shape {tuple(tensor.shape)}")


@ModelBase.register("MuseGlimmerForConditionalGeneration")
@ModelBase.example("meta-models/Muse-Glimmer-30B")
class MuseGlimmerModel(TextModel):
    model_arch = gguf.MODEL_ARCH.MUSE_GLIMMER

    def norm_shift(self, name: str) -> float:
        # All four layer norms use 1, the final norm uses 0.
        return 1.0 if name.endswith("layernorm.weight") else 0.0

    def set_vocab(self):
        self._set_vocab_gpt2()

        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(self.dir_model)
        assert tok is not None
        eot_id = tok.convert_tokens_to_ids("<|eot|>")
        if isinstance(eot_id, int) and eot_id >= 0:
            self.gguf_writer.add_eot_token_id(eot_id)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hparams = self.hparams

        self.gguf_writer.add_final_logit_softcapping(hparams["final_logit_softcapping"])
        self.gguf_writer.add_logit_scale(hparams["output_multiplier"])
        self.gguf_writer.add_sliding_window(hparams["sliding_window"])
        self.gguf_writer.add_sliding_window_pattern([t == "sliding_attention" for t in hparams["layer_types"]])

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        shift = self.norm_shift(name)
        if shift != 0.0:
            data_torch = data_torch + shift

        # Invert transformers' `_permute_for_rope` on Q/K, we keep ggml's NORM (interleaved) rope
        if ".self_attn.q_proj." in name:
            data_torch = _unpermute_for_rope(data_torch, int(self.hparams["num_attention_heads"]))
        elif ".self_attn.k_proj." in name:
            data_torch = _unpermute_for_rope(data_torch, int(self.hparams["num_key_value_heads"]))

        # Synthesize QK-norm weights to absorb qk_scale_factor.
        # MuseGlimmer implementation: scaleless RMSNorm followed by qk_scale_factor..
        if bid is not None and name.endswith(f"model.layers.{bid}.self_attn.q_proj.weight"):
            head_dim = self.hparams["head_dim"]
            q_scale = float(self.hparams["qk_scale_factor"])
            yield (
                self.map_tensor_name(f"model.layers.{bid}.self_attn.q_norm.weight"),
                torch.full((head_dim,), q_scale, dtype=torch.float32),
            )
            yield (
                self.map_tensor_name(f"model.layers.{bid}.self_attn.k_norm.weight"),
                torch.ones((head_dim,), dtype=torch.float32),
            )

        yield from super().modify_tensors(data_torch, name, bid)


def _is_mobius_checkpoint(dir_model: Path) -> bool:
    path = dir_model / "decision_config.json"
    if not path.is_file():
        return False
    with path.open(encoding="utf-8") as f:
        decision = json.load(f)
    return decision.get("format_id") == "d4-code-readout-v1" and decision.get("base_family") == "muse_glimmer"


@ModelBase.register_hparams_loader(_is_mobius_checkpoint)
def _load_mobius_hparams(dir_model: Path) -> dict[str, Any]:
    logger.info("gguf: detected mobius-1; skipping vision and box, track, span, relation, extract, verify extensions")
    hparams = ModelBase.load_hparams(dir_model, False, guess=False)
    hparams["architectures"] = ["MobiusModel"]
    with (dir_model / "decision_config.json").open(encoding="utf-8") as f:
        hparams["decision"] = json.load(f)
    return hparams


@ModelBase.register("MobiusModel")
class MobiusModel(MuseGlimmerModel):
    model_arch = gguf.MODEL_ARCH.MUSE_GLIMMER

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        decision = self.hparams["decision"]
        if decision["mode"] != "prefix_bidir" or decision["layout"]["kind"] != "state-once" or decision["header"] != "light":
            raise ValueError("unsupported mobius-1 prompt or attention layout")
        if decision["mask"]["window"] != self.hparams["sliding_window"]:
            raise ValueError("mobius-1 sliding window does not match the text config")
        if decision["logit_transform"] != {
            "multiplier": self.hparams["output_multiplier"], "softcap": self.hparams["final_logit_softcapping"],
        }:
            raise ValueError("mobius-1 readout transform does not match the text config")
        codes = decision["codes"]
        ids = decision["code_token_ids"]
        if not (len(set(codes)) == len(codes) == len(set(ids)) == len(ids) == decision["max_options"] == 255):
            raise ValueError("mobius-1 needs 255 distinct option codes and token IDs")
        self.hparams["max_position_embeddings"] = decision["engine"]["cap"]

    @classmethod
    def filter_tensors(cls, item):
        if not item[0].startswith("model.language_model."):
            return None
        return super().filter_tensors(item)

    def set_vocab(self):
        super().set_vocab()
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.dir_model, local_files_only=True)
        decision = self.hparams["decision"]
        if [tokenizer.encode(code, add_special_tokens=False) for code in decision["codes"]] != [
            [i] for i in decision["code_token_ids"]
        ]:
            raise ValueError("mobius-1 option codes do not match the tokenizer")

        # Render the fixed text-only chat wrapper with the same arguments as mobius_prompt.chat.
        marker = "MOBIUS_USER_PROMPT"
        chat = tokenizer.apply_chat_template(
            [{"role": "system", "content": decision["layout"]["system_prompt"]},
             {"role": "user", "content": marker}],
            tokenize=False, add_generation_prompt=True, reasoning_effort="low", current_date=None,
        )
        if chat.count(marker) != 1 or not chat.endswith("<|start|>assistant"):
            raise ValueError("unexpected mobius-1 chat template")
        prefix, suffix = chat.split(marker)
        template = (
            prefix + decision["layout"]["header_title"]
            + "{% for text in header %}{{ '\\n' }}{{ loop.index }}. {{ text }}{% endfor %}"
            "{{ '\\n\\nState:\\n' }}{{ state }}"
            "{{ '\\n\\nQuestion:\\n' }}{{ instructions }}{{ '\\n\\nOptions:' }}"
            "{% for o in options %}{{ '\\n' }}{{ o.label }}: {{ o.text }}{% endfor %}"
            "{{ '\\n\\nReply with only the code of the best option.' }}"
            + suffix + " to=user<|message|>"
        )
        self.gguf_writer.add_chat_template([{"name": "systemone", "template": template}])

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        decision = self.hparams["decision"]
        self.gguf_writer.add_causal_attention(False)
        self.gguf_writer.add_isolated_prefix(True)
        self.gguf_writer.add_decision_type(gguf.DecisionType.MOBIUS)
        self.gguf_writer.add_decision_labels(decision["codes"])

        temperatures = decision["temperature"]
        for kind in ("choice", "score", "noul"):
            value = temperatures.get(kind, temperatures.get("default", 1.0)) if isinstance(temperatures, dict) else temperatures
            by_count = value if isinstance(value, dict) else {"default": value}
            for bucket, temperature in {"default": 1.0, **by_count}.items():
                if not math.isfinite(temperature) or temperature <= 0:
                    raise ValueError(f"invalid mobius-1 {kind} temperature: {temperature}")
                name = kind if bucket == "default" else f"{kind}.{bucket}"
                self.gguf_writer.add_decision_temperature(name, temperature)

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        yield from super().generate_extra_tensors()
        from safetensors.torch import load_file

        readout = load_file(self.dir_model / "readout.safetensors")["readout"]
        if tuple(readout.shape) != (len(self.hparams["decision"]["codes"]), self.hparams["hidden_size"]):
            raise ValueError(f"unexpected mobius-1 readout shape: {tuple(readout.shape)}")
        yield "mobius_readout.weight", readout.float()

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        if self.match_model_tensor_name(new_name, gguf.MODEL_TENSOR.DECISION_READOUT, bid):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)


@ModelBase.register("MuseGlimmerForConditionalGeneration")
@ModelBase.example("meta-models/Muse-Glimmer-30B")
class MuseGlimmerVisionModel(MmprojModel):
    def get_vision_config(self) -> dict[str, Any] | None:
        c = self.global_config.get("vision_config")
        if not c:
            return None
        # MuseGlimmer actually uses dynamic size, initialize with nominal size
        image_size = c["pos_emb_height"] * c["patch_size"] * c["merge_size"]
        return {**c, "image_size": image_size}

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        assert self.hparams_vision is not None
        c = self.hparams_vision  # enriched vision_config from get_vision_config()

        is_1_5 = c.get("use_ij_pos_encoding", False)
        ratio = 4 if is_1_5 else 1
        if int(c.get("video_compression_ratio", ratio)) != ratio:
            raise ValueError(f"Expected video_compression_ratio={ratio}, got {c['video_compression_ratio']}")
        proj = gguf.VisionProjectorType.MUSE_GLIMMER_1_5 if is_1_5 else gguf.VisionProjectorType.MUSE_GLIMMER
        self.gguf_writer.add_clip_vision_projector_type(proj)
        self.gguf_writer.add_vision_attention_layernorm_eps(float(c["layer_norm_eps"]))
        self.gguf_writer.add_vision_spatial_merge_size(int(c["merge_size"]))

    @classmethod
    def filter_tensors(cls, item):
        name, gen = item
        keep = ("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")
        if not any(name.startswith(k) for k in keep):
            return None
        return super().filter_tensors((name, gen))

    # 3-layer projector MLP
    _MM_MLP_MAP = {
        "model.vision_adapter.fc1": (gguf.MODEL_TENSOR.V_MMPROJ, 0),
        "model.vision_adapter.fc2": (gguf.MODEL_TENSOR.V_MMPROJ, 1),
        "model.vision_projection":  (gguf.MODEL_TENSOR.V_MMPROJ, 2),
    }

    def modify_tensors(self, data_torch, name, bid):
        assert self.hparams_vision is not None
        if ".attn.q_proj." in name or ".attn.k_proj." in name:
            n_heads = int(self.hparams_vision["num_attention_heads"])
            data_torch = _unpermute_for_rope(data_torch, n_heads)
        # Split the pt=2 temporal slabs of the patch embedding into v.patch_embd.weight (.0) and
        # v.patch_embd.weight.1 for exact Conv3d(kt=2) temporal merging on video frame pairs
        # (for still images, build_inp_temporal_merge() sums both conv2d slices identically).
        if name.endswith("patch_embedder.patch_embedding.weight"):
            n_embd = data_torch.shape[0]
            pt = int(self.hparams_vision["patch_temporal"])
            ps = int(self.hparams_vision["patch_size"])
            slabs = data_torch.view(n_embd, pt, 3, ps, ps)
            base_name = self.map_tensor_name(name)
            if pt == 2:
                yield (base_name, slabs[:, 0].contiguous())
                yield (base_name + ".1", slabs[:, 1].contiguous())
                return
            data_torch = slabs.sum(dim=1)  # fallback for pt != 2
        stem, _, suffix = name.rpartition(".")
        if stem in self._MM_MLP_MAP:
            tensor_key, idx = self._MM_MLP_MAP[stem]
            yield (self.format_tensor_name(tensor_key, bid=idx, suffix="." + suffix), data_torch)
            return
        yield (self.map_tensor_name(name), data_torch)


@ModelBase.register("MuseGlimmerAssistantModel")
@ModelBase.example("meta-models/Muse-Glimmer-30B-assistant")
class MuseGlimmerAssistantModel(TextModel):
    model_arch = gguf.MODEL_ARCH.DFLASH

    def set_vocab(self):
        if self.target_model_dir is None:
            raise ValueError(
                "MuseGlimmerAssistant (DFlash drafter) requires --target-model-dir pointing to the "
                "target MuseGlimmer HF directory"
            )

        original_dir = self.dir_model
        self.dir_model = self.target_model_dir

        from . import get_model_class
        with open(self.target_model_dir / "config.json", "r", encoding="utf-8") as f:
            target_arch = json.load(f)["architectures"][0]
        target_cls = get_model_class(target_arch)
        if target_cls is not type(self):
            target_cls.set_vocab(self)  # ty: ignore[missing-attribute]
        else:
            super().set_vocab()

        self.dir_model = original_dir

        mask_token_id = self.hparams.get("mask_token_id")
        if mask_token_id is not None:
            self.gguf_writer.add_mask_token_id(int(mask_token_id))

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        h = self.hparams

        self.gguf_writer.add_block_size(int(h["block_size"]))

        # dflash.target_layers[k] refers to the inputs going into the ith layer, which come from the (i-1)th layer's output.
        # The transformers configuration refers to the outputs being recorded.
        self.gguf_writer.add_target_layers([int(x) + 1 for x in h["target_layer_ids"]])

        if h.get("sliding_window") and h.get("layer_types"):
            self.gguf_writer.add_sliding_window(int(h["sliding_window"]))
            self.gguf_writer.add_sliding_window_pattern([t == "sliding_attention" for t in h["layer_types"]])

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # DFlash defaults to NEOX (rotate_half) rope, matching transformers HF layout for Q/K, QK-norms
        # no permutation needed.
        yield (self.map_tensor_name(name), data_torch)
