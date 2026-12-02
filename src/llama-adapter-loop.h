#pragma once

#include "ggml-cpp.h"
#include "llama.h"
#include "llama-model-loader.h"

#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_loop_tensors {
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, llama_model_loader::ggml_backend_buft_comparator> contexts;
    std::vector<ggml_backend_buffer_ptr> buffers;
    std::unordered_map<std::string, ggml_tensor *> by_name;

    ggml_tensor * add(const std::string & name, int64_t width, int64_t rows, ggml_backend_buffer_type_t type, size_t capacity);
    void allocate();
};

struct llama_loop_state {
    struct host_tensor {
        ggml_backend_buffer_type_t buft; // destination of the folded coefficient
        std::vector<float> values;
    };

    const llama_model & model;
    llama_loop_tensors weights;
    std::unordered_map<std::string, host_tensor> host; // fold sources and DFlash bridges
    int start, end, count, max_passes, max_trained_passes, slots, coda;
    float alpha;

    llama_loop_state(const llama_model & model, const char * path);
};

struct llama_adapter_loop {
    std::shared_ptr<const llama_loop_state> state;
};

struct llama_loop_context {
    std::shared_ptr<const llama_loop_state> adapter;
    const int passes;
    std::vector<uint32_t> extra_layers;
    llama_loop_tensors coeff;

    llama_loop_context(std::shared_ptr<const llama_loop_state> state, int passes);
};
