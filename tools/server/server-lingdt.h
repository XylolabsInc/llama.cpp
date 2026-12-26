#pragma once

#include "common.h"
#include <nlohmann/json.hpp>

#include <array>
#include <string>
#include <vector>

struct lingdt_request {
    enum class kind { single, multi, extract };

    kind task;
    llama_tokens tokens;
    std::vector<int32_t> positions;
    size_t content_tokens = 0;
    bool trace = false;
    std::string content;
    std::vector<std::string> fields;
    std::vector<std::array<int32_t, 2>> offsets;
    std::vector<bool> whitespace;
};

lingdt_request lingdt_parse(const llama_vocab * vocab, const nlohmann::ordered_json & body);

class lingdt_head {
public:
    explicit lingdt_head(const llama_model * model);
    static bool supports(const llama_model * model);

    nlohmann::ordered_json predict(const lingdt_request & request,
                                  const std::vector<const float *> & hidden) const;

private:
    struct projection {
        size_t input = 0;
        std::vector<float> weight;
        std::vector<float> bias;

        std::vector<float> operator()(const float * data) const;
    };

    projection query;
    projection key;
    projection span_query;
    projection span_content;
    projection span_out;
    projection rsp_trunk;
    projection rsp_out;

    nlohmann::ordered_json choice(const lingdt_request & request, const std::vector<const float *> & hidden) const;
    nlohmann::ordered_json extract(const lingdt_request & request, const std::vector<const float *> & hidden) const;
};
