// Ling 3 VL: the rope channels as the model graph feeds them to ggml_rope_multi, against the rule of the original code:
// the first h + w pairs take the height and the width position in turn, the last t pairs the temporal one

#include "../src/models/bailingmoe3-mrope.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    const std::array<int, GGML_MROPE_SECTIONS> sections = { 8, 12, 12, 0 };

    const int   n_rot  = 64;
    const int   n_pair = n_rot/2;
    const int   n_head = 3;
    const int   nx     = 9;
    const int   ny     = 6;
    const int   n_text = 4; // before and behind the image
    const int   n_tok  = nx*ny + 2*n_text;
    const float base   = 6e6f;

    ggml_context * ctx = ggml_init({ (size_t) 64*1024*1024, nullptr, false });

    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*n_tok);
    int32_t * p = (int32_t *) pos->data;
    std::fill(p, p + 4*n_tok, 0);
    for (int i = 0; i < n_tok; ++i) {
        const int img = i - n_text;
        const bool is_img = img >= 0 && img < nx*ny;
        // the image is at position 2, so some of its heights and widths are negative
        const int t = i < n_text ? i - 2 : is_img ? 2 : 3 + img - nx*ny;
        p[i]           = t;
        p[i +   n_tok] = is_img ? t + img/nx - (ny - 1)/2 : t;
        p[i + 2*n_tok] = is_img ? t + img%nx - (nx - 1)/2 : t;
    }

    ggml_tensor * factors = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_pair);
    for (int i = 0; i < n_pair; ++i) {
        ((float *) factors->data)[i] = bailingmoe3_mrope_factor(i, sections, base, n_pair);
    }

    std::mt19937 rng(42);
    std::normal_distribution<float> dist;

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * x[2];
    ggml_tensor * y[2];
    for (int k = 0; k < 2; ++k) {
        x[k] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_rot, n_head, n_tok);
        std::generate_n((float *) x[k]->data, ggml_nelements(x[k]), [&]() { return dist(rng); });
        int sec[GGML_MROPE_SECTIONS];
        std::copy(sections.begin(), sections.end(), sec);
        y[k] = ggml_rope_multi(ctx, bailingmoe3_mrope_slots(ctx, x[k], sections), pos, factors, n_rot, sec, GGML_ROPE_TYPE_MROPE,
                0, base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_build_forward_expand(gf, y[k]);
    }
    ggml_graph_compute_with_ctx(ctx, gf, 1);

    const auto rotate = [&](const float * v, int i, std::array<double, 64> & out) {
        for (int j = 0; j < n_pair; ++j) {
            const int axis = j >= sections[1] + sections[2] ? 0 : j % 2 == 0 ? 1 : 2;
            const double a = p[i + axis*n_tok]*std::pow((double) base, -(double) j/n_pair);
            out[j]          = v[j]*std::cos(a) - v[j + n_pair]*std::sin(a);
            out[j + n_pair] = v[j]*std::sin(a) + v[j + n_pair]*std::cos(a);
        }
    };

    // the order of the channels is free, the products of queries and keys are not
    double max_err = 0.0;
    for (int a = 0; a < n_tok; ++a) {
        for (int b = 0; b <= a; ++b) {
            for (int h = 0; h < n_head; ++h) {
                const size_t oa = (size_t) (a*n_head + h)*n_rot;
                const size_t ob = (size_t) (b*n_head + h)*n_rot;
                std::array<double, 64> q;
                std::array<double, 64> k;
                rotate((const float *) x[0]->data + oa, a, q);
                rotate((const float *) x[1]->data + ob, b, k);
                double expected = 0.0;
                double actual   = 0.0;
                for (int j = 0; j < n_rot; ++j) {
                    expected += q[j]*k[j];
                    actual   += (double) ((const float *) y[0]->data)[oa + j]*((const float *) y[1]->data)[ob + j];
                }
                max_err = std::isfinite(actual) ? std::max(max_err, std::fabs(expected - actual)) : INFINITY;
            }
        }
    }
    ggml_free(ctx);

    const bool ok = max_err < 1e-3;
    printf("%s: largest difference of a product %g\n", ok ? "OK" : "FAIL", max_err);
    return ok ? 0 : 1;
}
