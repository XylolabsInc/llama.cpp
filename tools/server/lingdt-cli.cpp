#include "server-lingdt.h"
#include "arg.h"
#include "log.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>

using json = nlohmann::ordered_json;

int main(int argc, char ** argv) {
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_EMBEDDING)) {
        return 1;
    }
    common_init();
    llama_backend_init();
    params.embedding = true;
    params.pooling_type = LLAMA_POOLING_TYPE_NONE;
    params.n_parallel = 1;
    params.warmup = false;

    try {
        auto init = common_init_from_params(params);
        auto * model = init->model();
        auto * ctx = init->context();
        if (!model || !ctx) {
            throw std::runtime_error("could not load LingDT model");
        }
        const lingdt_head head(model);
        const auto * vocab = llama_model_get_vocab(model);
        const uint32_t max_prompt = std::min({llama_n_ctx(ctx), llama_n_batch(ctx), llama_n_ubatch(ctx)});

        std::string line;
        bool ok = true;
        while (std::getline(std::cin, line)) {
            if (line.empty()) {
                continue;
            }
            try {
                auto request = lingdt_parse(vocab, json::parse(line));
                const auto size = request.tokens.size();
                if (size > max_prompt) {
                    throw std::invalid_argument("LingDT prompt exceeds context or batch size");
                }
                llama_memory_clear(llama_get_memory(ctx), true);
                common_batch batch(ctx);
                for (size_t i = 0; i < size; ++i) {
                    batch.add(request.tokens[i], i, 0, true);
                }
                const int status = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (status != 0) {
                    throw std::runtime_error("LingDT backbone could not decode the prompt");
                }
                std::vector<const float *> states;
                for (const int32_t pos : request.positions) {
                    states.push_back(llama_get_embeddings_ith(ctx, pos));
                }
                std::cout << head.predict(request, states).dump() << '\n' << std::flush;
            } catch (const std::exception & e) {
                // the message can quote invalid UTF-8 from the input line
                std::cout << json{{"error", e.what()}}.dump(-1, ' ', false, json::error_handler_t::replace) << '\n' << std::flush;
                ok = false;
            }
        }
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
