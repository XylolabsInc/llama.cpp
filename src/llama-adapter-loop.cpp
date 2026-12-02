#include "llama-adapter-loop.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

ggml_tensor * llama_loop_tensors::add(const std::string & name, int64_t width, int64_t rows,
                                      ggml_backend_buffer_type_t type, size_t capacity) {
    auto & ctx = contexts[type];
    if (!ctx) {
        ctx.reset(ggml_init({capacity * ggml_tensor_overhead(), nullptr, true}));
        if (!ctx) {
            throw std::bad_alloc();
        }
    }
    auto * t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, rows);
    ggml_set_name(t, name.c_str());
    by_name.emplace(name, t);
    return t;
}

void llama_loop_tensors::allocate() {
    for (auto & item : contexts) {
        buffers.emplace_back(ggml_backend_alloc_ctx_tensors_from_buft(item.second.get(), item.first));
        if (!buffers.back()) {
            throw std::bad_alloc();
        }
        ggml_backend_buffer_set_usage(buffers.back().get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
}

// The GGUF keeps HF order. The base converter tiles GDN value heads by key head.
static void loop_reorder_gdn(std::vector<float> & values, ggml_tensor * t, const llama_hparams & hp, const std::string & name) {
    const int nk = hp.ssm_n_group;
    const int nv = hp.ssm_dt_rank;
    if (nk == 1 || nk == nv || name.find(".linear_attn.") == std::string::npos) {
        return;
    }
    const bool cols = name.find(".out_proj.lora_a") != std::string::npos;
    if (!cols && (name.find(".in_proj_") == std::string::npos || name.find(".lora_b") == std::string::npos)) {
        return;
    }
    const int dim = name.find(".in_proj_a.") != std::string::npos || name.find(".in_proj_b.") != std::string::npos ? 1 : hp.ssm_d_state;
    const int start = name.find(".in_proj_qkv.") != std::string::npos ? 2 * nk * dim : 0;
    const int repeat = nv / nk;
    const auto source = values;
    for (int head = 0; head < nv; ++head) {
        const int dst = start + head * dim;
        const int src = start + ((head % nk)*repeat + head/nk)*dim;
        if (cols) {
            for (int row = 0; row < t->ne[1]; ++row) {
                std::copy_n(source.data() + row*t->ne[0] + src, dim, values.data() + row*t->ne[0] + dst);
            }
        } else {
            std::copy_n(source.data() + src*t->ne[0], dim*t->ne[0], values.data() + dst*t->ne[0]);
        }
    }
}

llama_loop_state::llama_loop_state(const llama_model & model, const char * path) : model(model) {
    const auto & hp = model.hparams;
    if (model.arch != LLM_ARCH_QWEN4EXP || hp.n_layer() != 48 || hp.dsv4_hc_mult != 4 ||
        model.layers.size() < hp.n_layer() || hp.ssm_n_group == 0 || hp.ssm_dt_rank % hp.ssm_n_group != 0 || hp.ssm_d_inner != hp.ssm_dt_rank*hp.ssm_d_state) {
        throw std::runtime_error("expected a 48-layer, four-stream qwen4exp base");
    }

    std::unique_ptr<FILE, int (*)(FILE *)> stream(ggml_fopen(path, "rb"), fclose);
    if (!stream) {
        throw std::runtime_error(std::string("cannot open loop adapter ") + path);
    }
    ggml_context * raw = nullptr;
    gguf_context_ptr meta(gguf_init_from_file_ptr(stream.get(), {true, &raw}));
    ggml_context_ptr headers(raw);
    if (!meta || gguf_get_n_tensors(meta.get()) != 863) {
        throw std::runtime_error("expected 863 tensors in the loop GGUF");
    }
    auto key = [&](const std::string & name, gguf_type type) {
        auto i = gguf_find_key(meta.get(), name.c_str());
        if (i < 0 || gguf_get_kv_type(meta.get(), i) != type) {
            throw std::runtime_error("missing or mistyped " + name);
        }
        return i;
    };
    auto str = [&](const std::string & name, const std::string & value) {
        if (value != gguf_get_val_str(meta.get(), key(name, GGUF_TYPE_STRING))) {
            throw std::runtime_error("unsupported " + name);
        }
    };
    const std::string k = "qwen4exp.loop.";
    auto integer = [&](const char * name, uint32_t expected) {
        if (gguf_get_val_u32(meta.get(), key(k + name, GGUF_TYPE_UINT32)) != expected) {
            throw std::runtime_error("unsupported " + k + name);
        }
        return (int) expected;
    };
    str("general.architecture", "qwen4exp");
    str("general.type", "adapter");
    str("adapter.type", "loop");
    str(k + "mode", "gated_workspace");
    str(k + "mixer_source", "core_exit");
    str(k + "s_hat_mode", "mul_ref_rms");
    str(k + "cd_ref", "prev");
    str(k + "cd_rms_mode", "global");
    integer("version", 3);
    start = integer("start", 16);
    end   = integer("end", 32);
    count = integer("count", 2);
    max_passes = integer("max_passes", 8);
    max_trained_passes = integer("max_trained_passes", 9);
    slots = integer("horizon_slots", 7);
    coda  = integer("coda_lora_layers", 8);
    alpha = gguf_get_val_f32(meta.get(), key(k + "lora_alpha", GGUF_TYPE_FLOAT32));
    if (!gguf_get_val_bool(meta.get(), key(k + "per_pass_conditioning", GGUF_TYPE_BOOL)) ||
        gguf_get_val_f32(meta.get(), key(k + "cd_omega", GGUF_TYPE_FLOAT32)) != 0) {
        throw std::runtime_error("loop v3 requires per-pass conditioning and cd_omega = 0");
    }

    auto tensor = [&](const std::string & name) {
        auto * t = ggml_get_tensor(headers.get(), name.c_str());
        if (!t || t->type != GGML_TYPE_F32 || t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] != 1 || t->ne[3] != 1) {
            throw std::runtime_error("missing or invalid loop tensor " + name);
        }
        return t;
    };
    llama_file file(stream.get());
    int il = start;
    auto validate = [&](const std::string & name, int64_t width, int64_t rows) {
        auto * t = tensor(name);
        if (t->ne[0] != width || t->ne[1] != rows) {
            throw std::runtime_error(format("loop tensor %s: expected [%lld,%lld]", name.c_str(), (long long) width, (long long) rows));
        }
        const size_t base = gguf_get_data_offset(meta.get());
        const size_t offset = gguf_get_tensor_offset(meta.get(), gguf_find_tensor(meta.get(), name.c_str()));
        if (base > file.size() || offset > file.size()-base || ggml_nbytes(t) > file.size()-base-offset) {
            throw std::runtime_error("truncated loop tensor " + name);
        }
    };
    auto take = [&](const std::string & name, int64_t width, int64_t rows = 1) {
        validate(name, width, rows);
        weights.add(name, width, rows, ggml_backend_dev_buffer_type(model.dev_layer(il)), 863);
    };
    auto take_host = [&](const std::string & name, int64_t width, int64_t rows = 1) {
        validate(name, width, rows);
        host.emplace(name, host_tensor{ggml_backend_dev_buffer_type(model.dev_layer(il)), {}});
    };
    const int64_t h = hp.n_embd, d = 4*h, z = hp.ssm_d_inner, heads = hp.ssm_dt_rank;
    const std::string w = "loop.workspace_entry.";
    const int64_t e = tensor(w + "entry_a")->ne[1];
    take(w + "entry_a", 2*d, e);
    take(w + "entry_b", e, d);
    take(w + "norm_a.weight", d);
    take(w + "norm_s.weight", d);
    for (const std::string gate : {"g_state", "g_mix"}) {
        take_host(w + gate + "_base", d);
        take_host(w + gate + "_pass", d, slots);
        take_host(w + gate + "_rem",  d, slots);
    }
    const auto m = tensor("blk.16.loop.mixer.mix_a")->ne[1];
    const auto r = tensor("blk.16.loop.mlp.gate.lora_a")->ne[1];
    if (alpha != 2.0f*r) {
        throw std::runtime_error("expected loop LoRA alpha/rank = 2");
    }
    for (il = 0; il < (int) hp.n_layer(); ++il) {
        if (hp.is_recr(il) != (il % 4 != 3)) {
            throw std::runtime_error("incompatible qwen4exp layer types");
        }
        if (il < start || il >= end + coda) {
            continue;
        }
        const bool core = il < end;
        std::string p = format("blk.%d.loop.", il);
        if (core) {
            const std::string b = p + "mixer.";
            take(b + "mix_a", d, m);
            take(b + "mix_b", m, d);
            take(b + "norm.weight", d);
            take_host(b + "gamma", d);
            take_host(b + "delta_kappa", d);
            for (const char * leaf : {"gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"}) {
                take_host(b + leaf, d, slots);
            }
        } else {
            p += "coda.";
        }
        auto proj = [&](const std::string & name, int64_t in, int64_t out) {
            const std::string b = p + name + ".";
            take(b + "lora_a", in, r);
            take(b + "lora_b", r, out);
            if (core) {
                take_host(b + "pass_delta", r, slots);
                take_host(b + "rem_delta",  r, slots);
            }
        };
        if (hp.is_recr(il)) {
            proj("linear_attn.in_proj_qkv", h, 2*hp.ssm_d_state*hp.ssm_n_group + z);
            proj("linear_attn.in_proj_z", h, z);
            proj("linear_attn.in_proj_a", h, heads);
            proj("linear_attn.in_proj_b", h, heads);
            proj("linear_attn.out_proj", z, h);
        } else {
            const auto & layer = model.layers[il];
            const uint32_t ratio = hp.dsv4_compress_ratios[il];
            if (ratio <= 1 || ratio != hp.indexer_kpool || hp.indexer_top_k == 0 || hp.indexer_top_k % ratio != 0 ||
                hp.indexer_n_head == 0 || hp.indexer_head_size == 0 || hp.indexer_head_size < hp.n_rot(il) ||
                !layer.index_q_proj || !layer.index_k_proj || !layer.index_q_norm || !layer.index_k_norm) {
                throw std::runtime_error(format("loop adapter requires QSA geometry and indexer weights at layer %d", il));
            }
            const int64_t q = hp.n_head(il)*hp.n_embd_head_k(il);
            proj("self_attn.q_proj", h, 2*q);
            proj("self_attn.k_proj", h, hp.n_embd_k_gqa(il));
            proj("self_attn.v_proj", h, hp.n_embd_v_gqa(il));
            proj("self_attn.o_proj", q, h);
        }
        proj("mlp.gate", h, hp.n_expert);
        proj("mlp.shared_expert.gate_proj", h, hp.n_ff_shexp);
        proj("mlp.shared_expert.up_proj", h, hp.n_ff_shexp);
        proj("mlp.shared_expert.down_proj", hp.n_ff_shexp, h);
    }
    const int64_t bridge = tensor("loop.dflash_bridges.layer_25.proj_a")->ne[1];
    for (int tap : {25, 35, 45}) {
        il = tap;
        const std::string b = format("loop.dflash_bridges.layer_%d.", il);
        take_host(b + "norm.weight", h);
        take_host(b + "proj_a", h, bridge);
        take_host(b + "proj_b", bridge, h);
    }

    weights.allocate();
    std::vector<float> data;
    for (int i = 0; i < gguf_get_n_tensors(meta.get()); ++i) {
        const std::string name = gguf_get_tensor_name(meta.get(), i);
        const size_t base = gguf_get_data_offset(meta.get()), offset = gguf_get_tensor_offset(meta.get(), i);
        const size_t bytes = ggml_nbytes(tensor(name));
        file.seek(base + offset, SEEK_SET);
        data.resize(bytes/sizeof(float));
        file.read_raw(data.data(), bytes);
        if (!std::all_of(data.begin(), data.end(), [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error("non-finite loop tensor " + name);
        }
        auto it = host.find(name);
        if (it != host.end()) {
            it->second.values = std::move(data);
            continue;
        }
        auto * t = weights.by_name.at(name);
        if (name.find(".mixer.norm.weight") != std::string::npos || name.find("workspace_entry.norm_") != std::string::npos) {
            // The v3 loader subtracts one before GroupedOnePlusRMSNorm adds it back.
            for (float & v : data) {
                v = 1.0f + (v - 1.0f);
            }
        }
        loop_reorder_gdn(data, t, hp, name);
        ggml_backend_tensor_set(t, data.data(), 0, bytes);
    }
}

llama_loop_context::llama_loop_context(std::shared_ptr<const llama_loop_state> state, int passes)
    : adapter(std::move(state)), passes(passes) {
    const auto & host = adapter->host;
    const int cap = std::min(adapter->slots - 1, adapter->max_trained_passes - 2);
    std::vector<std::pair<ggml_tensor *, std::vector<float>>> pending;
    for (int p = 1; p < passes; ++p) {
        auto fold = [&](const std::string & name, const std::string & base, const std::string & pass,
                        const std::string & rem, bool tanh_gate = false) {
            const auto & rows = host.at(pass);
            const size_t width = rows.values.size()/adapter->slots;
            auto * dst = coeff.add(std::to_string(p) + "." + name, width, 1, rows.buft, (passes - 1)*host.size());
            std::vector<float> result = base.empty() ? std::vector<float>(width, 1.0f) : host.at(base).values;
            const float * left  = rows.values.data() + std::min(p - 1, cap)*width;
            const float * right = host.at(rem).values.data() + std::min(passes - 1 - p, cap)*width;
            for (size_t i = 0; i < width; ++i) {
                result[i] = (result[i] + left[i]) + right[i];
                if (tanh_gate) {
                    result[i] = std::tanh(result[i]);
                }
            }
            pending.emplace_back(dst, std::move(result));
        };
        for (const std::string leaf : {"g_state", "g_mix"}) {
            const std::string g = "loop.workspace_entry." + leaf;
            fold(g, g + "_base", g + "_pass", g + "_rem", leaf == "g_state");
        }
        for (int il = adapter->start; il < adapter->end; ++il) {
            extra_layers.push_back(il);
            const std::string m = format("blk.%d.loop.mixer.", il);
            fold(m + "gamma", m + "gamma", m + "gamma_pass", m + "gamma_rem");
            fold(m + "dkappa", m + "delta_kappa", m + "dkappa_pass", m + "dkappa_rem");
        }
        for (const auto & item : host) {
            const std::string suffix = ".pass_delta";
            const auto & name = item.first;
            if (name.size() > suffix.size() && name.compare(name.size()-suffix.size(), suffix.size(), suffix) == 0) {
                const auto proj = name.substr(0, name.size()-suffix.size());
                fold(proj + ".diag", "", name, proj + ".rem_delta");
            }
        }
    }
    coeff.allocate();
    for (const auto & item : pending) {
        ggml_backend_tensor_set(item.first, item.second.data(), 0, ggml_nbytes(item.first));
    }
}

llama_adapter_loop * llama_adapter_loop_init(llama_model * model, const char * path) {
    if (!model || !path) {
        return nullptr;
    }
    try {
        return new llama_adapter_loop{std::make_shared<llama_loop_state>(*model, path)};
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: %s\n", __func__, e.what());
        return nullptr;
    }
}

void llama_adapter_loop_free(llama_adapter_loop * adapter) {
    delete adapter;
}
