from __future__ import annotations

import json
import logging
import math
import re

from typing import Callable, Iterable, Iterator, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, MmprojModel, TextModel, gguf

from .qwen3vl import Qwen3VLVisionModel

logger = logging.getLogger("hf-to-gguf")


@ModelBase.register("BailingMoeV3ForCausalLM")
@ModelBase.example("inclusionAI/Ling-3.0-tiny", "inclusionAI/Ling-3.0-flash")
class BailingMoeV3Model(TextModel):
    model_arch = gguf.MODEL_ARCH.BAILINGMOE3
    supports_mtp_export = True

    # Ling 3.3 indexer tensors, relative to model.layers.{bid}.attention.
    INDEXER_TENSORS: dict[str, gguf.MODEL_TENSOR] = {
        "indexer.wq_b":         gguf.MODEL_TENSOR.INDEXER_ATTN_Q_B,
        "indexer.wk":           gguf.MODEL_TENSOR.INDEXER_ATTN_K,
        "indexer.k_norm":       gguf.MODEL_TENSOR.INDEXER_K_NORM,
        "indexer.weights_proj": gguf.MODEL_TENSOR.INDEXER_PROJ,
        "indexer.wk_gate":      gguf.MODEL_TENSOR.INDEXER_KPOOL_GATE,
        "indexer.wk_gate_ape":  gguf.MODEL_TENSOR.INDEXER_KPOOL_APE,
    }

    UNSUPPORTED_FLAGS = (
        "use_nGPT", "use_latent_moe", "use_attention_residual", "value_norm", "up_proj_norm", "mtp_use_kda",
        "use_power_adaptive_activation", "use_qkv_bias",
    )

    _experts: list[dict[str, Tensor]] | None = None
    _layer_counts: tuple[int, int] | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        quant = self.hparams.get("quantization_config") or {}
        if self.hparams.get("index_compress_ratio", 1) > 1 and quant.get("quant_method") == "fp8" and quant.get("weight_block_size") == [128, 128]:
            self._preserve_fp8 = False
        nextn_layers = self.hparams.get("num_nextn_predict_layers", 0) or 0
        if self.no_mtp:
            nextn_layers = 0
        self.block_count = self.hparams["num_hidden_layers"] + nextn_layers
        self.tensor_map = gguf.get_tensor_name_map(self.model_arch, self.block_count)

    def index_tensors(self, remote_hf_model_id: str | None = None):
        n_layers = self.hparams["num_hidden_layers"]
        n_nextn = self.hparams.get("num_nextn_predict_layers") or 0
        if self.mtp_only and n_nextn <= 0:
            raise ValueError("BailingMoeV3 --mtp requires NextN layers")
        has_csa = self.hparams.get("index_compress_ratio", 1) > 1
        if has_csa and not self.hparams.get("index_weighted_pooling", False):
            raise ValueError("BailingMoeV3 CSA requires index_weighted_pooling=True")

        type(self)._layer_counts = n_layers, n_layers + n_nextn
        tensors = super().index_tensors(remote_hf_model_id=remote_hf_model_id)
        if has_csa:
            for bid in range(n_layers):
                if not self.is_full_attention(bid):
                    continue
                for suffix in ("wk_gate.weight", "wk_gate_ape"):
                    name = f"model.layers.{bid}.attention.indexer.{suffix}"
                    if name not in tensors:
                        raise ValueError(f"BailingMoeV3 requires tensor {name} for index_weighted_pooling=True")
        return tensors

    def set_vocab(self):
        self._set_vocab_gpt2()

    def is_full_attention(self, bid: int) -> bool:
        n_layer = self.hparams["num_hidden_layers"]
        layer_group_size = self.hparams["layer_group_size"]
        if isinstance(layer_group_size, list):
            # one entry per layer: 1 is KDA, 0 is full attention
            if len(layer_group_size) != n_layer or set(layer_group_size) - {0, 1}:
                raise ValueError(f"unexpected layer_group_size {layer_group_size}")
            return bid >= n_layer or layer_group_size[bid] == 0
        if not isinstance(layer_group_size, int) or layer_group_size < 1:
            raise ValueError(f"unexpected layer_group_size {layer_group_size}")
        if self.hparams.get("index_compress_ratio", 1) > 1:
            return bid >= n_layer - 1 or (bid + 1) % layer_group_size == 0
        return bid >= n_layer or (bid + 1) % layer_group_size == 0 or bid >= n_layer // layer_group_size * layer_group_size

    def _validate_csa(self, index_topk: int | None, ratio: int):
        rope_dim = self.hparams["qk_rope_head_dim"]
        index_dim = self.hparams["index_head_dim"]
        if (ratio <= 1 or index_topk is None or index_topk <= 0 or index_topk % ratio or rope_dim <= 0 or rope_dim % 2 or
                index_dim < rope_dim or index_dim % 2 or (self.hparams.get("index_n_heads") or 0) <= 0 or (self.hparams.get("q_lora_rank") or 0) <= 0):
            raise ValueError("BailingMoeV3 has invalid CSA dimensions")

        for key, supported in (
            ("hidden_act", "silu"), ("score_function", "sigmoid"), ("scoring_func", "sigmoid"),
            ("topk_method", "noaux_tc"), ("router_dtype", "fp32"), ("moe_router_enable_expert_bias", True),
            ("index_k_norm_type", "LayerNorm"), ("indexer_rope_interleave", True),
            ("index_kpool_always_select_tail", True), ("rope_interleave", True), ("rope_scaling", None),
            ("num_shared_experts", 1),
        ):
            if self.hparams.get(key, supported) != supported:
                raise ValueError(f"BailingMoeV3 CSA requires {key}={supported!r}")

        if not self.no_mtp and self.hparams.get("num_nextn_predict_layers", 0):
            raise ValueError("BailingMoeV3 CSA with MTP is unsupported, convert with --no-mtp")
        if self.hparams["routed_scaling_factor"] <= 0:
            raise ValueError("BailingMoeV3 requires a positive routed_scaling_factor")

    def set_gguf_parameters(self):
        # Ling checkpoints use both spellings of the KDA LoRA switch.
        if self.hparams.get("use_kda_lora", False) or not self.hparams.get("no_kda_lora", "use_kda_lora" in self.hparams):
            raise ValueError("BailingMoeV3 KDA LoRA projections are not supported")
        if not self.hparams.get("kda_safe_gate", False):
            raise ValueError("BailingMoeV3 non-safe KDA gates are not supported")
        if self.hparams.get("gated_attention_proj_granularity_type") != "head_wise":
            raise ValueError("BailingMoeV3 requires head-wise attention gates")
        if flags := [flag for flag in self.UNSUPPORTED_FLAGS if self.hparams.get(flag)]:
            raise ValueError(f"BailingMoeV3 flags not supported: {flags}")

        self.hparams["num_key_value_heads"] = 1
        super().set_gguf_parameters()

        n_head_kv = [1 if self.is_full_attention(il) else 0 for il in range(self.block_count)]
        self.gguf_writer.add_head_count_kv(n_head_kv)

        self.gguf_writer.add_vocab_size(self.hparams["vocab_size"])
        self.gguf_writer.add_ssm_conv_kernel(self.hparams["short_conv_kernel_size"])
        self.gguf_writer.add_kda_head_dim(self.hparams["head_dim"])
        self.gguf_writer.add_kda_safe_gate(self.hparams["kda_safe_gate"])
        self.gguf_writer.add_kda_gate_lower_bound(self.hparams["kda_lower_bound"])

        kv_lora_rank = self.hparams["kv_lora_rank"]
        qk_nope_head_dim = self.hparams["qk_nope_head_dim"]
        qk_rope_head_dim = self.hparams["qk_rope_head_dim"]
        index_topk = self.hparams.get("index_topk")
        index_ratio = self.hparams.get("index_compress_ratio", 1)
        has_indexer = index_topk is not None or index_ratio > 1
        if (q_lora_rank := self.hparams.get("q_lora_rank")) is not None:
            self.gguf_writer.add_q_lora_rank(q_lora_rank)
        self.gguf_writer.add_kv_lora_rank(kv_lora_rank)
        self.gguf_writer.add_rope_dimension_count(qk_rope_head_dim)
        self.gguf_writer.add_key_length(kv_lora_rank + qk_rope_head_dim)
        self.gguf_writer.add_key_length_mla(qk_nope_head_dim + qk_rope_head_dim)
        self.gguf_writer.add_value_length_mla(self.hparams["v_head_dim"])

        if has_indexer:
            self._validate_csa(index_topk, index_ratio)
            assert index_topk is not None
            self.gguf_writer.add_indexer_head_count(self.hparams["index_n_heads"])
            self.gguf_writer.add_indexer_key_length(self.hparams["index_head_dim"])
            self.gguf_writer.add_indexer_top_k(index_topk)
            self.gguf_writer.add_indexer_kpool(index_ratio)
            self.gguf_writer.add_indexer_kpool_select_tail(True)
            self.gguf_writer.add_layer_norm_eps(self.hparams.get("index_k_norm_eps") or self.hparams["rms_norm_eps"])

        self.gguf_writer.add_expert_feed_forward_length(self.hparams["moe_intermediate_size"])
        self.gguf_writer.add_expert_shared_feed_forward_length(self.hparams["moe_shared_expert_intermediate_size"])
        self.gguf_writer.add_expert_shared_count(self.hparams.get("num_shared_experts", 1))
        self.gguf_writer.add_leading_dense_block_count(self.hparams["first_k_dense_replace"])
        self.gguf_writer.add_expert_weights_scale(self.hparams["routed_scaling_factor"])
        # The CSA publisher normalizes routed weights whenever more than one expert is selected.
        norm_topk_prob = self.hparams["num_experts_per_tok"] > 1 if has_indexer else self.hparams["norm_topk_prob"]
        self.gguf_writer.add_expert_weights_norm(norm_topk_prob)

        def clamp_limits(key: str) -> list[float] | None:
            values = self.hparams.get(key)
            if values is None:
                return None
            values = [0.0 if value is None else float(value) for value in values[:self.block_count]]
            return values + [0.0] * (self.block_count - len(values))

        if (values := clamp_limits("expert_swiglu_limit_list")) is not None:
            self.gguf_writer.add_swiglu_clamp_exp(values)
        if (values := clamp_limits("share_expert_swiglu_limit_list")) is not None:
            self.gguf_writer.add_swiglu_clamp_shexp(values)

        if not self.no_mtp and (nextn_layers := self.hparams.get("num_nextn_predict_layers", 0)):
            self.gguf_writer.add_nextn_predict_layers(nextn_layers)

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        if ".indexer." in new_name or ".indexer_compressor_" in new_name:
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def prepare_metadata(self, vocab_only: bool):
        from_dir = self.fname_out.is_dir()
        super().prepare_metadata(vocab_only=vocab_only)

        if not self.mtp_only or not from_dir:
            return

        output_type: str = self.ftype.name.partition("_")[2]
        fname_default: str = gguf.naming_convention(
            self.metadata.name, self.metadata.basename, self.metadata.finetune,
            self.metadata.version, size_label=None, output_type=output_type, model_type=None)
        self.fname_out = self.fname_out.parent / f"mtp-{fname_default}.gguf"

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        if name.endswith(".expert_bias"):
            name += ".bias"

        if cls._layer_counts is None:
            return super().filter_tensors((name, gen))

        m = re.match(r"model\.layers\.(\d+)\.", name)
        n_layers, n_layers_all = cls._layer_counts
        bid = int(m.group(1)) if m is not None else -1

        if cls.no_mtp and bid >= n_layers:
            return None
        if cls.mtp_only and not n_layers <= bid < n_layers_all and name not in (
            "model.word_embeddings.weight", "model.norm.weight", "lm_head.weight",
        ):
            return None

        return super().filter_tensors((name, gen))

    def dequant_model(self):
        quant = self.hparams.get("quantization_config") or {}
        if self.hparams.get("index_compress_ratio", 1) > 1 and quant.get("quant_method") == "fp8":
            if quant.get("fmt", "e4m3") != "e4m3" or quant.get("weight_block_size") != [128, 128]:
                raise ValueError("BailingMoeV3 FP8 requires E4M3 with 128 x 128 block scales")
            for name, load in self.model_tensors.items():
                if name.endswith("_scale_inv"):
                    if not name.endswith(".weight_scale_inv"):
                        raise ValueError(f"Unknown BailingMoeV3 FP8 scale {name}")
                    weight_name = name.removesuffix("_scale_inv")
                    if weight_name not in self.model_tensors:
                        raise ValueError(f"FP8 scale {name} has no weight")
                    weight = self.model_tensors[weight_name]()
                    if weight.dtype != torch.float8_e4m3fn or weight.ndim != 2:
                        raise ValueError(f"FP8 scale {name} requires a 2D E4M3 weight")
                    scale = load()
                    if scale.dtype not in (torch.float32, torch.bfloat16, torch.float16) or scale.shape != tuple((n + 127) // 128 for n in weight.shape):
                        raise ValueError(f"Invalid FP8 block scale {name} with shape {scale.shape}")
                elif load().dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and name + "_scale_inv" not in self.model_tensors:
                    raise ValueError(f"Missing FP8 block scale for {name}")
        super().dequant_model()

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name.endswith((".q_conv1d.weight", ".k_conv1d.weight", ".v_conv1d.weight")) and data_torch.ndim in (2, 3):
            d_inner = data_torch.shape[0]
            d_conv = data_torch.shape[-1]
            data_torch = data_torch.reshape(1, d_inner, 1, d_conv)

        if name.endswith(".A_log"):
            data_torch = torch.exp(data_torch).reshape(-1, 1)

        if name.endswith(".dt_bias"):
            name = name.rpartition(".dt_bias")[0] + ".dt_proj.bias"

        attn_name = name.removeprefix(f"model.layers.{bid}.attention.")
        if bid is not None and attn_name.startswith("index"):
            key, _, suffix = attn_name.rpartition(".")
            if attn_name == "indexer.wk_gate_ape":
                key, suffix = attn_name, "weight"
            elif key == "indexer.wk_gate_ape" or (suffix != "weight" and (key, suffix) != ("indexer.k_norm", "bias")):
                raise ValueError(f"unknown indexer tensor {name}")
            if key not in self.INDEXER_TENSORS or not self.is_full_attention(bid):
                raise ValueError(f"unknown indexer tensor {name}")
            tensor = self.INDEXER_TENSORS[key]
            yield from super().modify_tensors(data_torch, self.format_tensor_name(tensor, bid, f".{suffix}"), bid)
            return

        if bid is not None and attn_name in ("w_kc", "w_vc"):
            n_head = self.hparams["num_attention_heads"]
            rank = self.hparams["kv_lora_rank"]
            if attn_name == "w_kc":
                shape = (n_head, self.hparams["qk_nope_head_dim"], rank)
                tensor = gguf.MODEL_TENSOR.ATTN_K_B
            else:
                shape = (n_head, rank, self.hparams["v_head_dim"])
                tensor = gguf.MODEL_TENSOR.ATTN_V_B
            if data_torch.shape != shape or not self.is_full_attention(bid):
                raise ValueError(f"unexpected {name} with shape {data_torch.shape}, expected {shape} on full attention")
            # ggml_mul_mat contracts ne[0]: q over the no-RoPE width, context over the latent rank.
            yield from super().modify_tensors(data_torch.transpose(1, 2), self.format_tensor_name(tensor, bid), bid)
            return

        if name.endswith(".attention.f_proj.weight"):
            assert bid is not None
            if self.is_full_attention(bid):
                raise ValueError(f"unexpected f_proj on full-attention layer {bid}")
            name = self.format_tensor_name(gguf.MODEL_TENSOR.SSM_F_A, bid)

        if name.endswith(".attention.g_proj.weight"):
            assert bid is not None
            tensor = gguf.MODEL_TENSOR.ATTN_GATE if self.is_full_attention(bid) else gguf.MODEL_TENSOR.SSM_G_A
            name = self.format_tensor_name(tensor, bid)

        if ".mlp.experts." in name:
            n_experts = self.hparams["num_experts"]
            assert bid is not None

            if self._experts is None:
                self._experts = [{} for _ in range(self.block_count)]

            self._experts[bid][name] = data_torch
            if len(self._experts[bid]) >= n_experts * 3:
                for weight_name in ("down_proj", "gate_proj", "up_proj"):
                    tensors = []
                    for expert_id in range(n_experts):
                        expert_name = f"model.layers.{bid}.mlp.experts.{expert_id}.{weight_name}.weight"
                        tensors.append(self._experts[bid].pop(expert_name))
                    merged_name = f"model.layers.{bid}.mlp.experts.{weight_name}.weight"
                    yield from super().modify_tensors(torch.stack(tensors, dim=0), merged_name, bid)
            return

        if name.endswith(".attention.kv_b_proj.weight"):
            assert bid is not None
            n_head = self.hparams["num_attention_heads"]
            v_head_dim = self.hparams["v_head_dim"]
            qk_nope_head_dim = self.hparams["qk_nope_head_dim"]
            assert data_torch.shape[0] == n_head * (v_head_dim + qk_nope_head_dim)
            kv_b = data_torch.view(n_head, v_head_dim + qk_nope_head_dim, data_torch.shape[-1])
            k_b, v_b = torch.split(kv_b, [qk_nope_head_dim, v_head_dim], dim=1)
            name_k = self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_K_B, bid)
            name_v = self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_V_B, bid)
            yield from super().modify_tensors(k_b.transpose(1, 2), name_k, bid)
            yield from super().modify_tensors(v_b, name_v, bid)
            return

        yield from super().modify_tensors(data_torch, name, bid)

    def prepare_tensors(self):
        super().prepare_tensors()
        if self._experts is not None:
            experts = [name for layer in self._experts for name in layer]
            if experts:
                raise ValueError(f"Unprocessed experts: {experts}")


@ModelBase.register("BailingMoeV3VLForConditionalGeneration")
@ModelBase.example("inclusionAI/Ling-3.0-flash-VL")
class BailingMoeV3VLModel(BailingMoeV3Model):
    model_arch = gguf.MODEL_ARCH.BAILINGMOE3

    def index_tensors(self, remote_hf_model_id: str | None = None):
        # hoist text_config before the shared BailingMoeV3 logic runs:
        # ModelBase.__init__ calls this with the raw VL config, where the text
        # dims still live under text_config
        if "text_config" in self.hparams:
            self.hparams = {**self.hparams, **self.hparams["text_config"]}
        return super().index_tensors(remote_hf_model_id=remote_hf_model_id)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        mrope_section = self.hparams.get("mrope_section")
        if mrope_section is None:
            raise ValueError("BailingMoeV3VL requires mrope_section in the config")
        if (len(mrope_section) != 3 or min(mrope_section) <= 0 or mrope_section[1] != mrope_section[2] or
                sum(mrope_section) * 2 != self.hparams["qk_rope_head_dim"]):
            raise ValueError(
                f"mrope_section {mrope_section} must have three positive entries and equal height/width sections,"
                f" summing to qk_rope_head_dim / 2 = {self.hparams['qk_rope_head_dim'] // 2}"
            )
        # mrope_section is [t, h, w]; pad to the 4-wide sections array
        self.gguf_writer.add_rope_dimension_sections(list(mrope_section) + [0])

    @staticmethod
    def _normal_to_neox_tail(weights: Tensor, n_head: int, nope_dim: int, rope_dim: int) -> Tensor:
        orig_shape = weights.shape
        if len(orig_shape) == 1:
            weights = weights.unsqueeze(1)
        if len(weights.shape) != 2:
            raise ValueError(f"Only 1D and 2D tensors are supported, got shape {orig_shape}")
        head_dim = nope_dim + rope_dim
        if weights.shape[0] != n_head * head_dim:
            raise ValueError(f"Unexpected shape {orig_shape}, expected first dim {n_head * head_dim}")
        if rope_dim % 2 != 0:
            raise ValueError(f"qk_rope_head_dim must be even, got {rope_dim}")
        if nope_dim == 0:
            result = weights.reshape(n_head, rope_dim // 2, 2, -1).swapaxes(1, 2).reshape(weights.shape)
        else:
            # Split along dim=0 and cat 2D chunks along dim=0 so LoraTorchTensor works too.
            chunks = weights.split([nope_dim, rope_dim] * n_head, dim=0)
            reordered = [
                chunk if idx % 2 == 0 else chunk.reshape(rope_dim // 2, 2, -1).swapaxes(0, 1).reshape(rope_dim, -1)
                for idx, chunk in enumerate(chunks)
            ]
            result = torch.cat(reordered, dim=0)
        return result if len(orig_shape) != 1 else result.squeeze(1)

    def _permute_mla_rope_if_needed(self, data_torch: Tensor, name: str, bid: int | None) -> Tensor:
        if self.hparams.get("rope_interleave", True) and bid is not None and self.is_full_attention(bid):
            qk_rope_head_dim = self.hparams["qk_rope_head_dim"]
            # llama.cpp M-RoPE uses NeoX ordering, so permute the trailing rope channels here
            if name.endswith((".attention.q_proj.weight", ".attention.q_proj.bias",
                              ".attention.q_b_proj.weight", ".attention.q_b_proj.bias")):
                return self._normal_to_neox_tail(
                    data_torch,
                    self.hparams["num_attention_heads"],
                    self.hparams["qk_nope_head_dim"],
                    qk_rope_head_dim,
                )
            if name.endswith((".attention.kv_a_proj_with_mqa.weight", ".attention.kv_a_proj_with_mqa.bias")):
                return self._normal_to_neox_tail(
                    data_torch,
                    1,
                    self.hparams["kv_lora_rank"],
                    qk_rope_head_dim,
                )
        return data_torch

    def _repack_nvfp4(self, name: str, weight: Tensor, scale: Tensor, scale2: Tensor, input_scale: Tensor):
        # Mirror the MLA Q/K M-RoPE permutation in modify_tensors; the NVFP4 path bypasses it.
        bid = next((int(part) for part in name.split(".") if part.isdecimal()), None)
        weight = self._permute_mla_rope_if_needed(weight, name, bid)
        scale = self._permute_mla_rope_if_needed(scale, name, bid)
        super()._repack_nvfp4(name, weight, scale, scale2, input_scale)

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item

        # Skip projector tensors; the vision tower is skipped by TextModel.filter_tensors
        if name.startswith("linear_proj"):
            return None

        return super().filter_tensors(item)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        data_torch = self._permute_mla_rope_if_needed(data_torch, name, bid)
        yield from super().modify_tensors(data_torch, name, bid)


class Ling3DSparkModel(BailingMoeV3VLModel):
    model_arch = gguf.MODEL_ARCH.DFLASH

    _ROOT_TENSORS = {
        "dspark.target_proj.weight":          (gguf.MODEL_TENSOR.FC, ".weight"),
        "dspark.target_norm.weight":          (gguf.MODEL_TENSOR.ENC_OUTPUT_NORM, ".weight"),
        "dspark.final_layernorm.weight":      (gguf.MODEL_TENSOR.OUTPUT_NORM, ".weight"),
        "dspark.markov_head.markov_w1.weight": (gguf.MODEL_TENSOR.DSPARK_MARKOV_W1, ".weight"),
        "dspark.markov_head.markov_w2.weight": (gguf.MODEL_TENSOR.DSPARK_MARKOV_W2, ".weight"),
        "dspark.confidence_head.proj.weight": (gguf.MODEL_TENSOR.DSPARK_CONF_PROJ, ".weight"),
        "dspark.confidence_head.proj.bias":   (gguf.MODEL_TENSOR.DSPARK_CONF_PROJ, ".bias"),
    }

    def __init__(self, dir_model, *args, target_model_dir=None, **kwargs):
        if target_model_dir is None:
            raise ValueError("Ling DSpark requires --target-model-dir with the target config and tokenizer")
        if kwargs.get("fuse_gate_up_exps"):
            raise ValueError("Ling DSpark requires separate expert gate and up tensors")

        bundle = json.loads((dir_model / "config.json").read_text(encoding="utf-8"))
        draft = bundle.get("dspark_config", {})
        if (bundle.get("dspark_bundle_format") != "namespaced_safetensors"
                or bundle.get("dspark_bundle_version") != 1
                or draft.get("architectures") != ["LingV3ForCausalLMDSparkMLA"]):
            raise ValueError("Expected a version 1 namespaced Ling DSpark bundle")

        target = json.loads((target_model_dir / "config.json").read_text(encoding="utf-8"))
        target_text = target.get("text_config", target)
        text = bundle["text_config"]
        for key in ("hidden_size", "vocab_size", "num_hidden_layers", "rope_theta", "mrope_section"):
            if text[key] != target_text.get(key):
                raise ValueError(f"Ling DSpark target config differs in {key!r}")

        config = {**text, **draft, "index_compress_ratio": 1}
        if (config["attention_type"] != "mla" or config["layer_group_size"] != 1
                or config["first_k_dense_replace"] != 0 or config["num_nextn_predict_layers"] != 0
                or config.get("quantization_config") or config.get("use_mla_nope") or config.get("no_rope_layers")
                or config.get("use_bias") or config["gated_attention_proj_granularity_type"] != "head_wise"
                or any(config.get(flag) for flag in self.UNSUPPORTED_FLAGS)):
            raise ValueError("Ling DSpark requires plain MLA with head-wise gates and MoE on every layer")

        if (config["markov_head_type"] != "vanilla" or not config["confidence_head_with_markov"]
                or not config.get("sample_from_anchor", True) or not config.get("enable_confidence_head", True)
                or config.get("draft_vocab_size", config["vocab_size"]) != config["vocab_size"]):
            raise ValueError("Ling DSpark requires anchor sampling, a full vocabulary and vanilla Markov with confidence")

        if (config["rope_theta"] <= 0 or config.get("rope_scaling")
                or (config.get("rope_parameters") or {}).get("rope_type", "default") != "default"):
            raise ValueError("Ling DSpark requires unscaled Bailing M-RoPE")
        sections = config["mrope_section"]
        if (len(sections) != 3 or min(sections) <= 0 or sections[1] != sections[2]
                or 2 * sum(sections) != config["qk_rope_head_dim"]):
            raise ValueError("Invalid Ling DSpark M-RoPE sections")

        groups = config["n_group"]
        experts = config["num_experts"]
        if (config["hidden_act"] != "silu" or config["score_function"] != "sigmoid"
                or config.get("router_dtype", "fp32") != "fp32" or not config["norm_topk_prob"]
                or not config["moe_router_enable_expert_bias"] or config["num_shared_experts"] != 1
                or not math.isfinite(config["routed_scaling_factor"]) or config["routed_scaling_factor"] <= 0
                or not 1 < groups < experts or experts % groups != 0
                or not 0 < config["topk_group"] < groups
                or not 0 < config["num_experts_per_tok"] <= config["topk_group"] * (experts // groups)):
            raise ValueError("Unsupported Ling DSpark grouped sigmoid router configuration")

        taps = config["target_layer_ids"]
        if (config["num_target_layers"] != text["num_hidden_layers"] or not taps or sorted(set(taps)) != taps
                or not all(0 <= layer < config["num_target_layers"] for layer in taps)
                or not 0 <= config["mask_token_id"] < config["vocab_size"]
                or config["block_size"] < 2 or config["swa_window_size"] <= 0):
            raise ValueError("Invalid Ling DSpark target layers, mask token, block size or sliding window")

        # Heads in the GGUF cache are latent MQA heads. MLA projections still use num_attention_heads.
        config["num_key_value_heads"] = 1
        config.pop("head_dim", None)
        config.pop("intermediate_size", None)
        config.pop("rope_parameters", None)
        super().__init__(dir_model, *args, hparams=config, target_model_dir=target_model_dir, **kwargs)

    def index_tensors(self, remote_hf_model_id: str | None = None):
        if remote_hf_model_id is not None:
            raise ValueError("Ling DSpark requires a local Safetensors bundle")
        index = self.dir_model / "draft_model.safetensors.index.json"
        weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map or set(weight_map.values()) != {"draft_model.safetensors"}:
            raise ValueError("Ling DSpark index must name draft_model.safetensors for every tensor")

        self._expected_shapes = self._draft_tensor_shapes()
        tensors = self.index_local_tensors("draft_model")
        if tensors.keys() != self._expected_shapes.keys():
            missing = sorted(self._expected_shapes.keys() - tensors.keys())
            unknown = sorted(tensors.keys() - self._expected_shapes.keys())
            raise ValueError(f"Ling DSpark tensors missing: {missing}; unknown: {unknown}")
        return tensors

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]]:
        return item

    def _draft_tensor_shapes(self) -> dict[str, tuple[int, ...]]:
        h = self.hparams
        embd, vocab, heads = h["hidden_size"], h["vocab_size"], h["num_attention_heads"]
        q_rank, kv_rank = h["q_lora_rank"], h["kv_lora_rank"]
        nope, rope, value = h["qk_nope_head_dim"], h["qk_rope_head_dim"], h["v_head_dim"]
        rank = h["markov_rank"]
        experts, ffn, shared = h["num_experts"], h["moe_intermediate_size"], h["moe_shared_expert_intermediate_size"]
        tensors = {
            "dspark.target_proj.weight":          (embd, len(h["target_layer_ids"]) * embd),
            "dspark.target_norm.weight":          (embd,),
            "dspark.final_layernorm.weight":      (embd,),
            "dspark.markov_head.markov_w1.weight": (vocab, rank),
            "dspark.markov_head.markov_w2.weight": (vocab, rank),
            "dspark.confidence_head.proj.weight": (1, embd + rank),
            "dspark.confidence_head.proj.bias":   (1,),
        }
        per_layer = {
            "input_layernorm.weight":            (embd,),
            "post_attention_layernorm.weight":   (embd,),
            "attention.q_a_proj.weight":         (q_rank, embd),
            "attention.q_a_layernorm.weight":    (q_rank,),
            "attention.q_b_proj.weight":         (heads * (nope + rope), q_rank),
            "attention.kv_a_proj_with_mqa.weight": (kv_rank + rope, embd),
            "attention.kv_a_layernorm.weight":   (kv_rank,),
            "attention.kv_b_proj.weight":        (heads * (nope + value), kv_rank),
            "attention.g_proj.weight":           (heads, embd),
            "attention.dense.weight":            (embd, heads * value),
            "mlp.gate.weight":                   (experts, embd),
            "mlp.gate.expert_bias":              (experts,),
            "mlp.shared_experts.gate_proj.weight": (shared, embd),
            "mlp.shared_experts.up_proj.weight":   (shared, embd),
            "mlp.shared_experts.down_proj.weight": (embd, shared),
        }
        for expert in range(experts):
            per_layer[f"mlp.experts.{expert}.gate_proj.weight"] = (ffn, embd)
            per_layer[f"mlp.experts.{expert}.up_proj.weight"]   = (ffn, embd)
            per_layer[f"mlp.experts.{expert}.down_proj.weight"] = (embd, ffn)

        for layer in range(h["num_hidden_layers"]):
            tensors.update((f"dspark.layers.{layer}.{name}", shape) for name, shape in per_layer.items())
        return tensors

    def get_tensors(self) -> Iterator[tuple[str, Tensor]]:
        for name, tensor in super().get_tensors():
            shape = self._expected_shapes[name]
            dtype = torch.float32 if name.endswith(".expert_bias") else torch.bfloat16
            if tensor.shape != shape or tensor.dtype != dtype:
                raise ValueError(f"{name} has shape/type {tuple(tensor.shape)}/{tensor.dtype}, expected {shape}/{dtype}")
            yield name, tensor

    def set_gguf_parameters(self):
        TextModel.set_gguf_parameters(self)
        h = self.hparams
        writer = self.gguf_writer
        writer.add_string("dflash.backbone", "ling3_mla")
        writer.add_vocab_size(h["vocab_size"])
        writer.add_q_lora_rank(h["q_lora_rank"])
        writer.add_kv_lora_rank(h["kv_lora_rank"])
        writer.add_key_length(h["kv_lora_rank"] + h["qk_rope_head_dim"])
        writer.add_value_length(h["kv_lora_rank"])
        writer.add_key_length_mla(h["qk_nope_head_dim"] + h["qk_rope_head_dim"])
        writer.add_value_length_mla(h["v_head_dim"])
        writer.add_rope_dimension_count(h["qk_rope_head_dim"])
        writer.add_rope_dimension_sections([*h["mrope_section"], 0])
        writer.add_rope_scaling_type(gguf.RopeScalingType.NONE)
        writer.add_sliding_window(h["swa_window_size"])
        writer.add_causal_attention(False)
        writer.add_block_size(h["block_size"])
        writer.add_target_layers([layer + 1 for layer in h["target_layer_ids"]])
        writer.add_sample_from_anchor(True)
        writer.add_has_confidence_head(True)
        if h.get("logit_scale", 1.0) != 1.0:
            writer.add_logit_scale(h["logit_scale"])
        writer.add_expert_feed_forward_length(h["moe_intermediate_size"])
        writer.add_expert_shared_feed_forward_length(h["moe_shared_expert_intermediate_size"])
        writer.add_expert_shared_count(h["num_shared_experts"])
        writer.add_expert_weights_scale(h["routed_scaling_factor"])
        writer.add_expert_weights_norm(h["norm_topk_prob"])

        for key, add in (
            ("expert_swiglu_limit_list", writer.add_swiglu_clamp_exp),
            ("share_expert_swiglu_limit_list", writer.add_swiglu_clamp_shexp),
        ):
            limits = h.get(key) or []
            limits = [float(limit or 0) for limit in limits[:self.block_count]]
            if any(limit < 0 or not math.isfinite(limit) for limit in limits):
                raise ValueError(f"Invalid Ling DSpark {key}")
            add(limits + [0.0] * (self.block_count - len(limits)))

    def set_vocab(self):
        original_dir = self.dir_model
        self.dir_model = self.target_model_dir
        try:
            super().set_vocab()
        finally:
            self.dir_model = original_dir
        self.gguf_writer.add_mask_token_id(self.hparams["mask_token_id"])

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name in self._ROOT_TENSORS:
            tensor, suffix = self._ROOT_TENSORS[name]
            name = self.format_tensor_name(tensor, suffix=suffix)
        else:
            name = "model." + name.removeprefix("dspark.")
            if name.endswith(".expert_bias"):
                name += ".bias"
        yield from super().modify_tensors(data_torch, name, bid)

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        if (self.match_model_tensor_name(new_name, gguf.MODEL_TENSOR.ATTN_GATE, bid)
                or self.match_model_tensor_name(new_name, gguf.MODEL_TENSOR.DSPARK_CONF_PROJ, bid)):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)


@ModelBase.register("BailingMoeV3VLForConditionalGeneration")
@ModelBase.example("inclusionAI/Ling-3.0-flash-VL")
class BailingMoeV3VLVisionModel(Qwen3VLVisionModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.hparams_vision is not None

        if self.hparams_vision.get("disable_merger_proj") is not True:
            raise ValueError("BailingMoeV3VL requires disable_merger_proj=true")

        # out_hidden_size is the vision encoder output (post spatial merge, pre linear_proj)
        self.image_emb_dim = self.hparams_vision.get("out_hidden_size")
        if self.image_emb_dim is None:
            raise ValueError("BailingMoeV3VL vision config requires out_hidden_size")

    def set_gguf_parameters(self):
        assert self.hparams_vision is not None
        MmprojModel.set_gguf_parameters(self)  # skip Qwen3VLVisionModel parameters
        self.gguf_writer.add_clip_projector_type(gguf.VisionProjectorType.LING3VL)
        self.gguf_writer.add_vision_use_gelu(True)

        if "min_pixels" in self.preprocessor_config:
            self.gguf_writer.add_vision_min_pixels(int(self.preprocessor_config["min_pixels"]))
        if "max_pixels" in self.preprocessor_config:
            self.gguf_writer.add_vision_max_pixels(int(self.preprocessor_config["max_pixels"]))

        merge_size = self.hparams_vision.get("spatial_merge_size")
        if merge_size is not None:
            self.gguf_writer.add_vision_spatial_merge_size(int(merge_size))

        rms_norm_eps = self.global_config.get("text_config", {}).get("rms_norm_eps", 1e-6)
        self.gguf_writer.add_vision_attention_layernorm_eps(rms_norm_eps)

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item

        if name.startswith("lm_head."):
            return None

        if name.startswith("linear_proj"):
            # top-level projector MLP: linear_proj.0 -> mm.0, linear_proj.2 -> mm.2
            parts = name.split(".")
            if len(parts) != 3:
                raise ValueError(f"Unexpected linear_proj tensor: {name}")
            idx, suffix = int(parts[1]), parts[2]
            name = f"mm.{idx}.{suffix}"
            # the qwen3vl filter keeps only visual.*; skip it for the renamed projector tensors
            return MmprojModel.filter_tensors((name, gen))

        if name.startswith("model.visual."):
            name = name.replace("model.visual.", "visual.", 1)

        if not name.startswith("visual."):
            return None

        return super().filter_tensors((name, gen))

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        assert self.hparams_vision is not None

        if name.startswith("mm.0.") or name.startswith("mm.2."):
            # top-level projector MLP (linear_proj.0 / linear_proj.2, renamed by filter_tensors)
            yield (name, data_torch)
            return

        if name == "visual.merger.norm.weight" or name == "visual.merger.norm.bias":
            # the merger is norm-only for Ling: per-patch LayerNorm before the spatial merge
            new_name = f"mm.input_norm.{name.split('.')[-1]}"
            yield (new_name, data_torch)
            return

        # Ling has no patch bias; the Conv3D split below matches the stock qwen3vl path
        yield from Qwen3VLVisionModel.modify_tensors(self, data_torch, name, bid)
