// Timing client for the equivalent fixed-token CPU workload on llama.cpp.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

using Clock = std::chrono::steady_clock;

static double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

template <typename T>
static void array(const std::vector<T> &values) {
    std::cout << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << values[i];
    }
    std::cout << "]";
}

int main(int argc, char ** argv) {
    if (argc != 5 || std::string_view(argv[3]) != "cpu") return 2;
    std::string_view workload(argv[4]);
    if (workload != "prefill" && workload != "decode" && workload != "logits") return 2;
    const auto start = Clock::now();
    llama_backend_init();
    llama_model_params model_options = llama_model_default_params();
    model_options.n_gpu_layers = 0;
    model_options.load_mode = LLAMA_LOAD_MODE_MMAP;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], model_options), llama_model_free);
    if (!model) return 1;
    const double model_ms = ms(start);
    llama_context_params options = llama_context_default_params();
    options.n_ctx = 2048;
    options.n_batch = 256;
    options.n_ubatch = 256;
    options.n_seq_max = 1;
    options.n_threads = std::atoi(argv[2]);
    options.n_threads_batch = options.n_threads;
    options.type_k = GGML_TYPE_F32;
    options.type_v = GGML_TYPE_F32;
    options.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    std::unique_ptr<llama_context, decltype(&llama_free)> context(
        llama_init_from_model(model.get(), options), llama_free);
    if (!context) return 1;
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(context.get()), llama_batch_ext_free);
    if (!batch) return 1;
    const double ready_ms = ms(start);
    const auto vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const size_t prompt_count = workload == "prefill" ? 512 : (workload == "logits" ? 32 : 1);
    const size_t next_count = workload == "prefill" ? 1 : 129;
    std::vector<llama_token> prompt(prompt_count), output, forced;
    if (const char * file = std::getenv("CANOPY_BENCH_FORCE_IDS")) {
        if (workload != "decode") return 2;
        std::ifstream ids(file);
        for (llama_token token; ids >> token; ) {
            if (token < 0 || token >= vocab) return 2;
            forced.push_back(token);
        }
        if (!ids.eof() || forced.size() != 128) return 2;
    }
    std::vector<double> callbacks;
    output.reserve(next_count);
    callbacks.reserve(next_count);
    for (uint64_t i = 0; i < prompt_count; ++i) prompt[i] = i * UINT64_C(2654435761) % vocab;
    if (workload == "logits") {
        if (const char * ids = std::getenv("CANOPY_BENCH_LOGIT_IDS")) {
            std::string tokens(ids);
            std::replace(tokens.begin(), tokens.end(), ',', ' ');
            std::istringstream input(tokens);
            prompt.clear();
            for (llama_token token; input >> token; ) {
                if (token < 0 || token >= vocab) return 2;
                prompt.push_back(token);
            }
            if (!input.eof() || prompt.empty() || prompt.size() > 256) return 2;
        }
    }
    llama_pos position = 0;
    auto run = [&](const llama_token * tokens, int count) {
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < count; ++i) {
            int index = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            if (index < 0 || !llama_batch_ext_set_pos(batch.get(), index, &position) ||
                !llama_batch_ext_set_output_logits(batch.get(), index, i + 1 == count)) {
                std::cerr << "failed to prepare llama batch\n";
                std::exit(1);
            }
            ++position;
        }
        if (llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            std::cerr << "llama_process decode failed\n";
            std::exit(1);
        }
    };
    auto greedy = [&]() {
        const float * logits = llama_get_logits_ith(context.get(), -1);
        return static_cast<llama_token>(std::max_element(logits, logits + vocab) - logits);
    };

    const auto request = Clock::now();
    if (workload == "logits") {
        run(prompt.data(), static_cast<int>(prompt.size()));
        const float * logits = llama_get_logits_ith(context.get(), -1);
        std::vector<float> row(logits, logits + vocab);
        if (!std::all_of(row.begin(), row.end(), [](float x) { return std::isfinite(x); })) return 1;
        std::cout << std::setprecision(9)
                  << "{\"backend\":\"llama.cpp CPU\",\"result\":{\"prompt_tokens\":" << prompt.size()
                  << ",\"prompt_ids\":";
        array(prompt);
        std::cout << ",\"logits\":";
        array(row);
        std::cout << "}}\n";
        return 0;
    }
    if (prompt_count == 512) {
        // Match the CPU backend's full chunk, 32-token grid boundary, and tail.
        run(prompt.data(), 256);
        run(prompt.data() + 256, 224);
        run(prompt.data() + 480, 32);
    } else {
        run(prompt.data(), 1);
    }
    output.push_back(greedy());
    const double prefill_ms = ms(request);
    callbacks.push_back(prefill_ms);
    const auto decode = Clock::now();
    for (size_t i = 1; i < next_count; ++i) {
        auto token = forced.empty() ? output.back() : forced[i - 1];
        run(&token, 1);
        output.push_back(greedy());
        callbacks.push_back(ms(request));
    }
    const double decode_ms = ms(decode);
    std::cout << std::setprecision(9)
              << "{\"backend\":\"llama.cpp CPU\",\"model_parsed_ms\":" << model_ms
              << ",\"backend_ready_ms\":" << ready_ms << ",\"result\":{"
              << "\"prefill_ms\":" << prefill_ms << ",\"decode_ms\":" << decode_ms
              << ",\"prompt_tokens\":" << prompt_count << ",\"decode_advances\":" << output.size() - 1
              << ",\"output_ids\":";
    array(output);
    std::cout << ",\"forced_inputs\":";
    array(forced);
    std::cout << ",\"callback_ms\":";
    array(callbacks);
    std::cout << "}}\n";
    return 0;
}
