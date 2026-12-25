// The model loader places a weight in one of the CPU's extra buffer types when supports_op accepts a multiplication with a
// contiguous input. The graph may then multiply the same weight with a permuted input, as MLA does with its per-head
// projections, and no other backend can read that buffer. So whatever is accepted here has to run with both inputs.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdio>
#include <initializer_list>

static ggml_context_ptr make_ctx() {
    ggml_init_params params = { 16*ggml_tensor_overhead(), nullptr, true };
    return ggml_context_ptr(ggml_init(params));
}

static bool supported(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft, ggml_type type, bool permuted) {
    const int64_t n_embd = 256;
    const int64_t n_out  = 512;
    const int64_t n_head = 64;
    const int64_t n_tok  = 32;

    ggml_context_ptr ctx = make_ctx();
    ggml_tensor * w = ggml_new_tensor_3d(ctx.get(), type, n_embd, n_out, n_head);
    ggml_tensor * x = permuted
        ? ggml_permute(ctx.get(), ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_embd, n_head, n_tok), 0, 2, 1, 3)
        : ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_embd, n_tok, n_head);
    ggml_tensor * op = ggml_mul_mat(ctx.get(), w, x);

    ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(buft, 0));
    w->buffer = buf.get();
    const bool res = ggml_backend_dev_supports_op(dev, op);
    w->buffer = nullptr;
    return res;
}

int main() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t)
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    if (!get_extra_bufts) {
        printf("no extra buffer types, skipping\n");
        return 0;
    }

    int n_fail = 0;
    for (ggml_backend_buffer_type_t * buft = get_extra_bufts(dev); buft && *buft; ++buft) {
        for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
            const bool contiguous = supported(dev, *buft, type, false);
            const bool permuted   = supported(dev, *buft, type, true);
            const bool ok = !contiguous || permuted;
            printf("%s %s: contiguous %d, permuted %d: %s\n", ggml_backend_buft_name(*buft), ggml_type_name(type), contiguous, permuted, ok ? "OK" : "FAIL");
            n_fail += !ok;
        }
    }
    return n_fail == 0 ? 0 : 1;
}
