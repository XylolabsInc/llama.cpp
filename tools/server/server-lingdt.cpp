#include "server-lingdt.h"
#include "../../src/llama-ext.h"
#include "ggml-backend.h"
#include "vendor/hash/hash.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

using json = nlohmann::ordered_json;

namespace {
constexpr int32_t single_end = 157153;
constexpr int32_t multi_end = 157154;
constexpr int32_t option_begin = 157156;
constexpr int32_t option_end = 157157;
constexpr int32_t context = 157158;
constexpr int32_t question_begin = 157159;
constexpr int32_t question_end = 157160;
constexpr int32_t history_begin = 157161;
constexpr int32_t history_end = 157162;
constexpr int32_t content_begin = 157163;
constexpr int32_t content_end = 157164;
constexpr int32_t field_begin = 157165;
constexpr int32_t field_end = 157166;
constexpr size_t hidden_size = 1536;
constexpr size_t pointer_size = 256;
constexpr size_t mixture_size = 4;
constexpr size_t max_fields = 32;

bool text_token(llama_token id) {
    switch (id) {
        case 156896: case 156897: case 156898: case 156899:
        case 156905: case 156907: case 156908: case 157151:
            return false;
        default:
            return id < single_end || id > field_end;
    }
}

std::string meta(const llama_model * model, const char * key, size_t size = 128) {
    std::vector<char> storage(size);
    const int32_t len = llama_model_meta_val_str(model, key, storage.data(), size);
    return len >= 0 && static_cast<size_t>(len) < size ? std::string(storage.data(), len) : std::string();
}

std::string strip(const std::string & text) {
    const auto start = text.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) {
        return {};
    }
    return text.substr(start, text.find_last_not_of(" \t\r\n") - start + 1);
}

void append_text(llama_tokens & row, const llama_vocab * vocab, const std::string & text) {
    auto tokens = common_tokenize(vocab, text, false, false);
    if (!std::all_of(tokens.begin(), tokens.end(), text_token)) {
        throw std::invalid_argument("LingDT text contains a reserved marker");
    }
    row.insert(row.end(), tokens.begin(), tokens.end());
}

void append_block(llama_tokens & row, const llama_vocab * vocab, const std::string & text,
                  llama_token begin, llama_token end) {
    row.push_back(begin);
    append_text(row, vocab, text);
    row.push_back(end);
}

bool unicode_space(uint32_t codepoint) {
    return (codepoint >= 9 && codepoint <= 13) || (codepoint >= 28 && codepoint <= 32) ||
           codepoint == 0x85 || codepoint == 0xa0 || codepoint == 0x1680 ||
           (codepoint >= 0x2000 && codepoint <= 0x200a) || codepoint == 0x2028 ||
           codepoint == 0x2029 || codepoint == 0x202f || codepoint == 0x205f || codepoint == 0x3000;
}

// a CJK unified ideograph (U+4E00 to U+9FFF) in valid UTF-8
bool has_chinese(const std::string & text) {
    for (size_t i = 0; i + 2 < text.size(); ++i) {
        const auto byte = [&](size_t j) { return static_cast<uint32_t>(static_cast<unsigned char>(text[i + j])); };
        if ((byte(0) & 0xf0) == 0xe0) {
            const uint32_t codepoint = (byte(0) & 0x0f) << 12 | (byte(1) & 0x3f) << 6 | (byte(2) & 0x3f);
            if (codepoint >= 0x4e00 && codepoint <= 0x9fff) {
                return true;
            }
        }
    }
    return false;
}

std::vector<std::array<int32_t, 2>> text_offsets(const llama_vocab * vocab, const llama_tokens & row,
                                               size_t begin, size_t end, const std::string & text,
                                               std::vector<bool> & whitespace) {
    std::vector<size_t> boundaries;
    for (size_t i = 0; i < text.size(); ++i) {
        if ((static_cast<unsigned char>(text[i]) & 0xc0) != 0x80) {
            boundaries.push_back(i);
        }
    }
    boundaries.push_back(text.size());
    for (size_t i = 0; i + 1 < boundaries.size(); ++i) {
        const size_t first = boundaries[i];
        const size_t size = boundaries[i + 1] - first;
        uint32_t codepoint = static_cast<unsigned char>(text[first]) & (size == 1 ? 0x7f : (0x7f >> size));
        for (size_t j = 1; j < size; ++j) {
            codepoint = (codepoint << 6) | (static_cast<unsigned char>(text[first + j]) & 0x3f);
        }
        whitespace.push_back(unicode_space(codepoint));
    }
    std::vector<std::array<int32_t, 2>> offsets;
    size_t byte = 0;
    for (size_t i = begin; i < end; ++i) {
        const std::string piece = common_token_to_piece(vocab, row[i], false);
        if (piece.empty() || text.compare(byte, piece.size(), piece) != 0) {
            throw std::invalid_argument("LingDT tokenizer could not align content; submit packed tokens for token offsets");
        }
        const int32_t lo = std::upper_bound(boundaries.begin(), boundaries.end(), byte) - boundaries.begin() - 1;
        byte += piece.size();
        const int32_t hi = std::lower_bound(boundaries.begin(), boundaries.end(), byte) - boundaries.begin();
        offsets.push_back({lo, hi});
    }
    if (byte != text.size()) {
        throw std::invalid_argument("LingDT tokenizer did not cover the content");
    }
    return offsets;
}

void parse_markers(lingdt_request & request) {
    const auto & tokens = request.tokens;
    size_t pos = 0;
    const auto skip_text = [&] {
        while (pos < tokens.size() && text_token(tokens[pos])) {
            ++pos;
        }
    };
    const auto next_is = [&](llama_token id) {
        return pos < tokens.size() && tokens[pos] == id;
    };
    const auto require = [&](llama_token id) {
        if (!next_is(id)) {
            throw std::invalid_argument("invalid LingDT marker sequence");
        }
        ++pos;
    };
    const auto block = [&](llama_token open, llama_token close) {
        require(open);
        const size_t start = pos;
        skip_text();
        if (pos == start) {
            throw std::invalid_argument("empty LingDT text block");
        }
        require(close);
        return start;
    };

    if (request.task == lingdt_request::kind::extract) {
        require(context);
        if (next_is(question_begin)) {
            block(question_begin, question_end);
        }
        if (next_is(history_begin)) {
            block(history_begin, history_end);
        }
        const size_t start = block(content_begin, content_end);
        for (size_t i = start; i + 1 < pos; ++i) {
            request.positions.push_back(i);
        }
        request.content_tokens = request.positions.size();
        while (next_is(field_begin)) {
            block(field_begin, field_end);
            request.positions.push_back(pos - 1);
        }
        const size_t n_fields = request.positions.size() - request.content_tokens;
        if (n_fields < 1 || n_fields > max_fields ||
            (request.trace && request.content_tokens * n_fields > 65536)) {
            throw std::invalid_argument("invalid LingDT extraction field count or trace size");
        }
    } else {
        skip_text();
        while (next_is(option_begin)) {
            block(option_begin, option_end);
            request.positions.push_back(pos - 1);
        }
        const bool multi = request.task == lingdt_request::kind::multi;
        if (request.positions.empty() || request.positions.size() > (multi ? 128 : 255)) {
            throw std::invalid_argument("invalid LingDT option count");
        }
        require(multi ? multi_end : single_end);
        request.positions.push_back(pos - 1);
    }
    if (pos != tokens.size()) {
        throw std::invalid_argument("trailing tokens after the LingDT task");
    }
}

float gelu(float x) {
    return 0.5f * x * (1.0f + std::erf(x * 0.7071067811865475f));
}

float softplus(float x) {
    return std::max(x, 0.0f) + std::log1p(std::exp(-std::abs(x)));
}

float sigmoid(float x) {
    return std::exp(-softplus(-x));
}

float log_sum_exp(const float * values, size_t count) {
    const float maximum = *std::max_element(values, values + count);
    float total = 0;
    for (size_t i = 0; i < count; ++i) {
        total += std::exp(values[i] - maximum);
    }
    return maximum + std::log(total);
}

float mean(const float * data, size_t size) {
    return std::accumulate(data, data + size, 0.0f) / static_cast<float>(size);
}

float variance(const float * data, size_t size, float average) {
    float squares = 0.0f;
    for (size_t i = 0; i < size; ++i) {
        const float delta = data[i] - average;
        squares += delta * delta;
    }
    return squares / static_cast<float>(size);
}

void layer_norm_append(std::vector<float> & output, const float * data, size_t size) {
    const float average = mean(data, size);
    const float inv_sd = 1.0f / std::sqrt(variance(data, size, average) + 1e-5f);
    for (size_t i = 0; i < size; ++i) {
        output.push_back((data[i] - average) * inv_sd);
    }
}

std::vector<uint8_t> from_hex(const std::string & text) {
    const auto nibble = [](char c) -> int {
        if (c >= '0' && c <= '9') {
            return c - '0';
        }
        if (c >= 'a' && c <= 'f') {
            return c - 'a' + 10;
        }
        throw std::runtime_error("invalid LingDT RSP hex");
    };
    std::vector<uint8_t> data(text.size() / 2);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = (nibble(text[2*i]) << 4) | nibble(text[2*i+1]);
    }
    return data;
}

std::vector<float> f32le(const std::vector<uint8_t> & data, size_t offset, size_t count) {
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) {
        const uint8_t * p = data.data() + offset + 4*i;
        const uint32_t bits = uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
        static_assert(sizeof(float) == sizeof(bits), "LingDT requires IEEE-754 float32");
        std::memcpy(&values[i], &bits, sizeof(bits));
    }
    return values;
}
}  // namespace

lingdt_request lingdt_parse(const llama_vocab * vocab, const json & body) {
    lingdt_request result;
    const std::string task = body.at("task").get<std::string>();
    if (task == "single") {
        result.task = lingdt_request::kind::single;
    } else if (task == "multi") {
        result.task = lingdt_request::kind::multi;
    } else if (task == "extract") {
        result.task = lingdt_request::kind::extract;
    } else {
        throw std::invalid_argument("LingDT task must be single, multi or extract");
    }
    result.trace = body.value("trace", false);
    auto & tokens = result.tokens;
    if (body.contains("tokens")) {
        const auto & packed = body.at("tokens");
        if (!packed.is_array()) {
            throw std::invalid_argument("LingDT tokens must be an array");
        }
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        for (const auto & token : packed) {
            if (!token.is_number_integer() || token.get<int64_t>() < 0 || token.get<uint64_t>() >= static_cast<uint64_t>(n_vocab)) {
                throw std::invalid_argument("invalid LingDT token ID");
            }
            tokens.push_back(token.get<llama_token>());
        }
    } else if (result.task == lingdt_request::kind::extract) {
        result.content = body.at("content").get<std::string>();
        // like the model's own row builder: the language of the field queries follows the content
        const auto lang = body.value("lang", std::string(has_chinese(result.content) ? "zh" : "en"));
        if (lang != "en" && lang != "zh") {
            throw std::invalid_argument("LingDT field language must be en or zh");
        }
        tokens.push_back(context);
        const std::string question = body.value("question", std::string());
        const std::string history = body.value("history", std::string());
        if (!question.empty()) {
            append_block(tokens, vocab, question, question_begin, question_end);
        }
        if (!history.empty()) {
            append_block(tokens, vocab, history, history_begin, history_end);
        }
        const size_t start = tokens.size() + 1;
        append_block(tokens, vocab, result.content, content_begin, content_end);
        result.offsets = text_offsets(vocab, tokens, start, tokens.size() - 1, result.content, result.whitespace);
        const auto & fields = body.at("fields");
        if (!fields.is_array() || fields.empty() || fields.size() > max_fields) {
            throw std::invalid_argument("LingDT fields must be a nonempty array of at most 32 entries");
        }
        std::unordered_set<std::string> unique;
        for (const auto & field : fields) {
            auto name = strip(field.at("name").get<std::string>());
            const auto desc = strip(field.value("description", std::string()));
            if (name.empty() || !unique.insert(name).second) {
                throw std::invalid_argument("LingDT field names must be distinct and nonempty");
            }
            const auto query = lang == "zh" ? "抽取槽位“" + name + "”。" + desc : "Extract the slot \"" + name + "\". " + desc;
            append_block(tokens, vocab, strip(query), field_begin, field_end);
            result.fields.push_back(std::move(name));
        }
    } else {
        const auto & options = body.at("options");
        const bool multi = result.task == lingdt_request::kind::multi;
        if (!options.is_array() || options.empty() || options.size() > (multi ? 128 : 255)) {
            throw std::invalid_argument("invalid LingDT option list");
        }
        append_text(tokens, vocab, body.value("state", std::string()) + body.value("instruction", std::string()));
        for (const auto & option : options) {
            const auto value = option.get<std::string>();
            if (strip(value).empty()) {
                throw std::invalid_argument("LingDT options must have text");
            }
            append_block(tokens, vocab, value, option_begin, option_end);
        }
        tokens.push_back(multi ? multi_end : single_end);
    }
    parse_markers(result);
    return result;
}

bool lingdt_head::supports(const llama_model * model) {
    return meta(model, "general.architecture") == "bailingmoe3" &&
           meta(model, "bailingmoe3.decision.type") == "antdigital-lingdt";
}

lingdt_head::lingdt_head(const llama_model * model) {
    if (!supports(model) || meta(model, "bailingmoe3.lingdt.version") != "1" ||
        meta(model, "bailingmoe3.lingdt.multi_decoder") != "pure_rsp_v1_map") {
        throw std::runtime_error("requires a LingDT-Decision-Fast-1.1 version-1 GGUF");
    }
    if (llama_vocab_n_tokens(llama_model_get_vocab(model)) <= field_end) {
        throw std::runtime_error("the vocabulary has no LingDT markers");
    }
    const auto read = [model](const std::string & name, size_t input, size_t rows) {
        const ggml_tensor * tensor = llama_model_lingdt_tensor(model, name.c_str());
        if (!tensor || tensor->type != GGML_TYPE_F32 ||
            ggml_nelements(tensor) != static_cast<int64_t>(input * rows)) {
            throw std::runtime_error("missing or invalid LingDT weight " + name);
        }
        std::vector<float> values(input * rows);
        ggml_backend_tensor_get(tensor, values.data(), 0, values.size() * sizeof(float));
        return values;
    };
    const auto load = [&](const std::string & name, size_t input, size_t rows) {
        return projection{input, read("decision." + name + ".weight", input, rows),
                                 read("decision." + name + ".bias", rows, 1)};
    };
    query = load("query", hidden_size, pointer_size);
    key = load("key", hidden_size, pointer_size);
    span_query = load("span_query", hidden_size, pointer_size);
    span_content = load("span_content", hidden_size, pointer_size);
    span_out = load("span_out", pointer_size, 3);

    // This release stores its RSP parameters in an identified PyTorch archive.
    // Check the complete archive before reading the four little-endian storages.
    // Neither the pickle nor code from the archive is loaded.
    constexpr size_t archive_size = 234669;
    constexpr const char * digest = "aeadd85a9d6825e115bcab492eaf75ce0758a2f66fd615f7a463bb28a4e1ca2b";
    const auto hex = meta(model, "bailingmoe3.lingdt.rsp_checkpoint_hex", 2 * archive_size + 1);
    if (hex.size() != 2 * archive_size || meta(model, "bailingmoe3.lingdt.rsp_sha256") != digest) {
        throw std::runtime_error("unsupported LingDT RSP checkpoint");
    }
    const auto bytes = from_hex(hex);
    if (hash_sha256_hex(bytes.data(), bytes.size()) != digest) {
        throw std::runtime_error("invalid LingDT RSP checkpoint checksum");
    }
    const size_t features = hidden_size + pointer_size + 5;
    rsp_trunk = {features, f32le(bytes, 1472, 32 * features), f32le(bytes, 231616, 32)};
    rsp_out = {32, f32le(bytes, 231872, 12 * 32), f32le(bytes, 233536, 12)};
}

std::vector<float> lingdt_head::projection::operator()(const float * data) const {
    auto output = bias;
    for (size_t i = 0; i < output.size(); ++i) {
        const float * row = weight.data() + i * input;
        const float value = std::inner_product(data, data + input, row, output[i]);
        if (!std::isfinite(value)) {
            throw std::runtime_error("nonfinite LingDT projection");
        }
        output[i] = value;
    }
    return output;
}

json lingdt_head::predict(const lingdt_request & request, const std::vector<const float *> & hidden) const {
    if (hidden.size() != request.positions.size() ||
        std::any_of(hidden.begin(), hidden.end(), [](const float * row) { return row == nullptr; })) {
        throw std::runtime_error("missing LingDT hidden states");
    }
    return request.task == lingdt_request::kind::extract ? extract(request, hidden) : choice(request, hidden);
}

json lingdt_head::choice(const lingdt_request & request, const std::vector<const float *> & hidden) const {
    const size_t count = hidden.size() - 1;
    const auto q = query(hidden.back());
    std::vector<float> scores(count);
    std::vector<float> pooled(pointer_size, 0.0f);
    for (size_t i = 0; i < count; ++i) {
        const auto k = key(hidden[i]);
        scores[i] = std::inner_product(q.begin(), q.end(), k.begin(), 0.0f) / 16.0f;
        for (size_t j = 0; j < pointer_size; ++j) {
            pooled[j] += k[j];
        }
    }
    std::vector<size_t> order(count);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return scores[a] > scores[b]; });

    std::vector<float> probabilities(count, 0.0f);
    if (request.task == lingdt_request::kind::single) {
        const float normalizer = log_sum_exp(scores.data(), count);
        for (size_t i = 0; i < count; ++i) {
            probabilities[i] = std::exp(scores[i] - normalizer);
        }
        return {{"selected", json::array({order.front()})}, {"scores", scores}, {"probabilities", probabilities}};
    }

    for (float & value : pooled) {
        value /= static_cast<float>(count);
    }
    const float average = mean(scores.data(), count);
    const float gap = count > 1 ? scores[order[0]] - scores[order[1]] : 0.0f;
    std::vector<float> features;
    layer_norm_append(features, hidden.back(), hidden_size);
    layer_norm_append(features, pooled.data(), pointer_size);
    features.insert(features.end(), {std::log(static_cast<float>(count)), average,
                    std::sqrt(variance(scores.data(), count, average) + 1e-12f), scores[order[0]], gap});
    auto trunk = rsp_trunk(features.data());
    std::transform(trunk.begin(), trunk.end(), trunk.begin(), gelu);
    const auto mix = rsp_out(trunk.data());
    const float norm = log_sum_exp(mix.data() + 2 * mixture_size, mixture_size);

    std::array<std::vector<float>, mixture_size> logits;
    std::array<float, mixture_size> log_component{};
    for (size_t r = 0; r < mixture_size; ++r) {
        const float slope = softplus(mix[r]) + 1e-4f;
        const float log_weight = mix[2 * mixture_size + r] - norm;
        log_component[r] = log_weight;
        logits[r].resize(count);
        for (size_t i = 0; i < count; ++i) {
            const float logit = slope * scores[i] + mix[mixture_size + r];
            logits[r][i] = logit;
            log_component[r] -= softplus(logit);
            probabilities[i] += std::exp(log_weight) * sigmoid(logit);
        }
    }
    size_t best_size = 0;
    float best_log_prob = log_sum_exp(log_component.data(), mixture_size);
    // Each component has the same ranking, so one prefix per size suffices.
    for (size_t m = 0; m < count; ++m) {
        for (size_t r = 0; r < mixture_size; ++r) {
            log_component[r] += logits[r][order[m]];
        }
        const float cur = log_sum_exp(log_component.data(), mixture_size);
        if (cur > best_log_prob) {
            best_size = m + 1;
            best_log_prob = cur;
        }
    }
    order.resize(best_size);
    std::sort(order.begin(), order.end());
    for (float & p : probabilities) {
        p = std::min(1.0f, p);
    }
    return {{"selected", order}, {"scores", scores}, {"probabilities", probabilities},
            {"set_log_probability", best_log_prob}};
}

json lingdt_head::extract(const lingdt_request & request, const std::vector<const float *> & hidden) const {
    const size_t count = request.content_tokens;
    std::vector<std::vector<float>> content;
    for (size_t i = 0; i < count; ++i) {
        content.push_back(span_content(hidden[i]));
    }

    std::vector<std::array<size_t, 3>> spans;
    json trace = json::array();
    for (size_t field = 0; field < hidden.size() - count; ++field) {
        const auto q = span_query(hidden[count + field]);
        std::vector<float> product(pointer_size);
        size_t start = count;
        json field_trace = json::array();
        for (size_t i = 0; i < count; ++i) {
            for (size_t j = 0; j < pointer_size; ++j) {
                product[j] = gelu(q[j] * content[i][j]);
            }
            const auto logits = span_out(product.data());
            if (request.trace) {
                field_trace.push_back(logits);
            }
            const size_t tag = std::max_element(logits.begin(), logits.end()) - logits.begin();
            if (tag != 1 && start != count) {
                spans.push_back({start, i, field});
                start = count;
            }
            if (tag != 2 && start == count) {
                start = i;
            }
        }
        if (start != count) {
            spans.push_back({start, count, field});
        }
        if (request.trace) {
            trace.push_back(field_trace);
        }
    }
    json result = {{"token_spans", spans}};
    if (!request.offsets.empty()) {
        json character_spans = json::array();
        for (const auto & span : spans) {
            int32_t lo = request.offsets[span[0]][0];
            int32_t hi = request.offsets[span[1] - 1][1];
            while (lo < hi && request.whitespace[lo]) {
                ++lo;
            }
            while (lo < hi && request.whitespace[hi - 1]) {
                --hi;
            }
            if (lo < hi) {
                character_spans.push_back({{"start", lo}, {"end", hi}, {"field", request.fields[span[2]]}});
            }
        }
        result["spans"] = std::move(character_spans);
    }
    if (request.trace) {
        result["bio_logits"] = std::move(trace);
    }
    return result;
}
