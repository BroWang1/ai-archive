#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "nlohmann/json.hpp"
#include "native_video.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;
namespace fs = std::filesystem;

static void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

struct options {
    fs::path model;
    std::string format = "Q6_K";
    int threads = 8;
    int context = 8192;
    int batch = 512;
    int layers = 0;
    int dimension = 0;
    bool trace = false;
};

static options arguments(int argc, char ** argv) {
    options result;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--trace") {
            result.trace = true;
            continue;
        }
        require(i + 1 < argc, "Missing argument value");
        const std::string value = argv[++i];
        if (key == "--model") result.model = value;
        else if (key == "--format") result.format = value;
        else if (key == "--dim") result.dimension = std::stoi(value);
        else if (key == "--threads") result.threads = std::stoi(value);
        else if (key == "--context") result.context = std::stoi(value);
        else if (key == "--batch") result.batch = std::stoi(value);
        else if (key == "--gpu-layers") result.layers = std::stoi(value);
        else throw std::runtime_error("Unknown option: " + key);
    }
    require(!result.model.empty(), "Supply --model with the local model directory");
    require(result.format == "Q4_K_M" || result.format == "Q6_K" || result.format == "Q8_0",
            "Supported formats are Q4_K_M, Q6_K and Q8_0");
    require(result.context > 0 && result.threads > 0 && result.batch > 0 && result.layers >= 0,
            "Invalid context, thread, batch or GPU layer count");
    result.batch = std::min(result.batch, result.context);
    return result;
}

static float bf16(float value) {
    return ggml_bf16_to_fp32(ggml_fp32_to_bf16(value));
}

static std::vector<float> normalize(const float * input, int size) {
    std::vector<float> result(size);
    double sum = 0;
    for (int i = 0; i < size; ++i) {
        result[i] = bf16(input[i]);
        sum += double(result[i]) * result[i];
    }
    const auto norm = bf16(float(std::sqrt(sum)));
    require(std::isfinite(norm) && norm > 0, "Invalid embedding norm");
    for (auto & value : result) value = bf16(value / norm);
    return result;
}

class token_table {
    std::ifstream file;
    size_t offset;
    std::vector<ggml_bf16_t> row;
public:
    token_table(const fs::path & path, int width) : file(path, std::ios::binary), row(width) {
        std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(
            gguf_init_from_file(path.c_str(), {true, nullptr}), gguf_free);
        require(bool(file) && bool(meta), "Cannot open language token embeddings");
        const auto tensor = gguf_find_tensor(meta.get(), "token_embd.weight");
        require(tensor >= 0 && gguf_get_tensor_type(meta.get(), tensor) == GGML_TYPE_BF16,
                "Expected a BF16 token embedding table");
        offset = gguf_get_data_offset(meta.get()) + gguf_get_tensor_offset(meta.get(), tensor);
    }

    void read(llama_token id, float * result) {
        const auto bytes = row.size() * sizeof(row[0]);
        file.seekg(offset + size_t(id) * bytes);
        require(bool(file.read(reinterpret_cast<char *>(row.data()), bytes)), "Cannot read token embedding");
        ggml_bf16_to_fp32_row(row.data(), result, row.size());
    }
};

static llama_token special(const llama_vocab * vocab, const std::string & text) {
    llama_token token;
    require(llama_tokenize(vocab, text.data(), text.size(), &token, 1, false, true) == 1,
            "Missing WeMM special token");
    return token;
}

static void decode(llama_context * ctx, std::vector<float> & rows, unsigned hidden, unsigned batch,
                   const std::array<std::vector<llama_pos>, 3> & position) {
    llama_memory_clear(llama_get_memory(ctx), true);
    const auto total = position[0].size();
    llama_seq_id sequence = 0;
    for (size_t offset = 0; offset < total; offset += batch) {
        const int count = std::min<size_t>(batch, total - offset);
        std::vector<llama_pos> lanes(size_t(count) * 4, 0);
        for (size_t lane = 0; lane < position.size(); ++lane) {
            std::copy_n(position[lane].data() + offset, count, lanes.data() + lane * count);
        }
        std::vector<int32_t> counts(count, 1);
        std::vector<llama_seq_id *> sequences(count, &sequence);
        std::vector<int8_t> out(count, 0);
        out.back() = offset + count == total;
        llama_batch chunk{count, nullptr, rows.data() + offset * hidden,
                          lanes.data(), counts.data(), sequences.data(), out.data()};
        require(llama_decode(ctx, chunk) == 0, "Native language prefill failed");
    }
}

static json embed(const json & request, const options & args, mtmd_context * vision, llama_context * ctx,
                  const llama_vocab * vocab, token_table & table, int hidden) {
    const auto & content = request.at("content");
    require(content.is_array() && !content.empty(), "Expected a nonempty content array");
    std::string prompt = "<|im_start|>user";
    if (content.front().at("type") == "text") prompt += '\n';
    mtmd::bitmaps media;
    for (const auto & item : content) {
        const std::string type = item.at("type");
        if (type == "text") {
            const std::string text = item.at("text");
            require(text.find(mtmd_default_marker()) == std::string::npos, "Text contains a reserved media marker");
            prompt += text;
        } else if (type == "image") {
            const std::string path = item.at("image");
            const auto bitmap = mtmd_helper_bitmap_init_from_file(
                vision, path.c_str(), false, mtmd_helper_init_opt_default());
            mtmd::bitmap image(bitmap.bitmap);
            if (bitmap.video_ctx) mtmd_helper_video_free(bitmap.video_ctx);
            require(bool(image.ptr) && !bitmap.video_ctx && !mtmd_bitmap_is_audio(image.ptr.get()),
                    "Expected an image file");
            image.set_id("image");
            media.entries.emplace_back(std::move(image));
            prompt += mtmd_default_marker();
        } else if (type == "video") {
            wemm::append_video(item.at("video"), args.context, prompt, media);
        } else {
            throw std::runtime_error("Supported content types are text, image and video");
        }
    }
    prompt += "<|im_end|><embedding>";

    const mtmd_input_text input{prompt.data(), prompt.size(), false, true};
    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    const auto pointers = media.c_ptr();
    require(mtmd_tokenize(vision, chunks.ptr.get(), &input, pointers.data(), pointers.size()) == 0,
            "Native prompt tokenization failed");
    const auto total = mtmd_helper_get_n_tokens(chunks.ptr.get());
    require(total && total <= llama_n_ctx(ctx), "Input exceeds model context");
    std::vector<llama_token> ids;
    std::array<std::vector<llama_pos>, 3> positions;
    std::vector<float> rows(total * hidden);
    const auto image_pad = special(vocab, "<|image_pad|>");
    const auto video_pad = special(vocab, "<|video_pad|>");
    llama_pos logical = 0;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks.ptr.get()); ++i) {
        const auto * chunk = mtmd_input_chunks_get(chunks.ptr.get(), i);
        const auto count = mtmd_input_chunk_get_n_tokens(chunk);
        const size_t offset = ids.size();
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t length;
            const auto * text = mtmd_input_chunk_get_tokens_text(chunk, &length);
            for (size_t j = 0; j < length; ++j) {
                ids.push_back(text[j]);
                table.read(text[j], rows.data() + (offset + j) * hidden);
                for (auto & lane : positions) lane.push_back(logical + j);
            }
        } else {
            const auto * image = mtmd_input_chunk_get_tokens_image(chunk);
            require(image != nullptr, "Unexpected native media chunk");
            const std::string id = mtmd_image_tokens_get_id(image);
            ids.insert(ids.end(), count, id == "video" ? video_pad : image_pad);
            for (size_t j = 0; j < count; ++j) {
                const auto pos = mtmd_image_tokens_get_decoder_pos(image, logical, j);
                positions[0].push_back(pos.t);
                positions[1].push_back(pos.y);
                positions[2].push_back(pos.x);
            }
            require(mtmd_encode_chunk(vision, chunk) == 0, "Native visual encoding failed");
            const auto * visual = mtmd_get_output_embd(vision);
            require(visual != nullptr, "Missing native visual embeddings");
            std::transform(visual, visual + count * hidden, rows.data() + offset * hidden, bf16);
        }
        logical += mtmd_input_chunk_get_n_pos(chunk);
    }
    require(ids.size() == total && ids.back() == llama_vocab_eos(vocab), "Expected final <embedding> token");
    decode(ctx, rows, hidden, args.batch, positions);
    const auto * last = llama_get_embeddings_ith(ctx, -1);
    require(last != nullptr, "Missing LAST embedding");
    auto embedding = normalize(last, hidden);
    if (args.dimension > 0 && args.dimension != hidden) {
        embedding = normalize(embedding.data(), args.dimension);
    }
    json result{{"dimension", embedding.size()}, {"tokens", total}, {"embedding", std::move(embedding)}};
    if (args.trace) {
        result["token_ids"] = ids;
        result["position_ids"] = positions;
    }
    return result;
}

int main(int argc, char ** argv) {
    try {
        if (argc == 1 || (argc == 2 && std::string(argv[1]) == "--help")) {
            std::cout << "Usage: wemm-native-embed --model DIRECTORY [--format Q4_K_M|Q6_K|Q8_0]"
                         " [--dim N] [--threads N] [--context N] [--batch N] [--gpu-layers N]\n"
                         "Read a JSON object (or array) with ordered text, image, or video content from stdin.\n";
            return argc == 1 ? 2 : 0;
        }
        const auto args = arguments(argc, argv);
        const auto request = json::parse(std::cin);
        std::ifstream config_file(args.model / "config.json");
        const auto config = json::parse(config_file);
        const auto allowed = config.at("matryoshka_dimensions").get<std::vector<int>>();
        require(args.dimension == 0 || std::find(allowed.begin(), allowed.end(), args.dimension) != allowed.end(),
                "Unsupported MRL dimension; see matryoshka_dimensions in config.json");

        ggml_backend_load_all();
        const struct backend_lifetime {
            backend_lifetime() { llama_backend_init(); }
            ~backend_lifetime() { llama_backend_free(); }
        } backend;
        auto model_params = llama_model_default_params();
        model_params.n_gpu_layers = args.layers;
        const auto path = args.model / ("language-" + args.format + ".gguf");
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(path.c_str(), model_params), llama_model_free);
        require(bool(model) && llama_model_rope_type(model.get()) == LLAMA_ROPE_TYPE_IMROPE,
                "Expected a WeMM Qwen3.5 MRoPE language GGUF");
        const int hidden = llama_model_n_embd_out(model.get());
        require(args.dimension <= hidden, "MRL dimension exceeds the embedding width");
        const auto * vocab = llama_model_get_vocab(model.get());
        require(special(vocab, "<embedding>") == llama_vocab_eos(vocab), "Invalid WeMM EOS metadata");

        auto context_params = llama_context_default_params();
        context_params.n_ctx = args.context;
        context_params.n_batch = context_params.n_ubatch = args.batch;
        context_params.n_threads = context_params.n_threads_batch = args.threads;
        context_params.embeddings = true;
        context_params.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
        context_params.pooling_type = LLAMA_POOLING_TYPE_NONE;
        context_params.type_k = context_params.type_v = GGML_TYPE_F16;
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), context_params), llama_free);
        require(bool(ctx), "Failed to allocate the language context");

        auto vision_params = mtmd_context_params_default();
        vision_params.use_gpu = args.layers > 0;
        vision_params.n_threads = args.threads;
        vision_params.image_min_tokens = 64;
        vision_params.image_max_tokens = 16384;
        vision_params.warmup = false;
        std::unique_ptr<mtmd_context, decltype(&mtmd_free)> vision(
            mtmd_init_from_file((args.model / "mmproj-F16.gguf").c_str(), model.get(), vision_params), mtmd_free);
        require(bool(vision) && mtmd_support_vision(vision.get()), "Failed to load the visual projector");
        token_table table(path, hidden);

        if (request.is_array()) {
            json results = json::array();
            for (const auto & item : request) {
                results.push_back(embed(item, args, vision.get(), ctx.get(), vocab, table, hidden));
            }
            std::cout << results.dump() << '\n';
        } else {
            std::cout << embed(request, args, vision.get(), ctx.get(), vocab, table, hidden).dump() << '\n';
        }
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
