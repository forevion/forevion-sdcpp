#ifndef __SD_MODEL_TTS_INDIC_PARLER_HPP__
#define __SD_MODEL_TTS_INDIC_PARLER_HPP__

// Indic Parler-TTS (ai4bharat/indic-parler-tts): a Flan-T5 encoder reads the voice description,
// a MusicGen-style decoder (spoken-text prompt prepended to its input) predicts 9 DAC codebooks
// with a one-step delay per codebook, and the bundled 44.1 kHz DAC decoder renders the audio.

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "core/ggml_extend.h"
#include "core/ggml_runner.h"
#include "model.h"
#include "model/common/ggml_block.hpp"
#include "model/te/t5.hpp"
#include "model/vae/ltx_audio_vae.hpp"

namespace IndicParler {
    constexpr int SAMPLE_RATE   = 44100;
    constexpr int HOP           = 512;
    constexpr int CODEBOOKS     = 9;
    constexpr int CODEBOOK_SIZE = 1024;
    constexpr int EOS           = 1024;  // also the padding id
    constexpr int BOS           = 1025;
    constexpr int VOCAB         = 1088;  // logits per codebook
    constexpr int MAX_LENGTH    = 2610;  // generation_config.max_length (decoder steps, BOS included)

    constexpr const char* T5_PREFIX      = "text_encoder";
    constexpr const char* PROMPT_PREFIX  = "embed_prompts";
    constexpr const char* DECODER_PREFIX = "decoder";
    constexpr const char* DAC_PREFIX     = "audio_encoder";

    struct Config {
        int64_t dim         = 1024;
        int layers          = 24;
        int heads           = 16;
        int64_t ffn_dim     = 4096;
        int64_t prompt_rows = 90714;
        int64_t positions   = 4096;
    };

    inline ggml_tensor* time_major(ggml_context* ctx, ggml_tensor* x) {
        return ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3));
    }

    struct Attention : public GGMLBlock {
        int64_t dim;
        int heads;
        Attention(int64_t dim, int heads)
            : dim(dim), heads(heads) {
            for (const char* name : {"q_proj", "k_proj", "v_proj", "out_proj"})
                blocks[name] = std::make_shared<Linear>(dim, dim, false);
        }
        Linear& proj(const char* name) { return *std::dynamic_pointer_cast<Linear>(blocks[name]); }

        // x: [dim, Lq]; k, v: [dim, Lk]; mask: [Lk, Lq] or null.
        ggml_tensor* attend(GGMLRunnerContext* rc, ggml_tensor* x, ggml_tensor* k, ggml_tensor* v, ggml_tensor* mask) {
            auto q = proj("q_proj").forward(rc, x);
            return proj("out_proj").forward(rc, ggml_ext_attention_ext(rc, q, k, v, heads, mask));
        }
    };

    struct DecoderLayer : public GGMLBlock {
        DecoderLayer(const Config& c) {
            blocks["self_attn"]               = std::make_shared<Attention>(c.dim, c.heads);
            blocks["encoder_attn"]            = std::make_shared<Attention>(c.dim, c.heads);
            blocks["self_attn_layer_norm"]    = std::make_shared<LayerNorm>(c.dim);
            blocks["encoder_attn_layer_norm"] = std::make_shared<LayerNorm>(c.dim);
            blocks["final_layer_norm"]        = std::make_shared<LayerNorm>(c.dim);
            blocks["fc1"]                     = std::make_shared<Linear>(c.dim, c.ffn_dim, false);
            blocks["fc2"]                     = std::make_shared<Linear>(c.ffn_dim, c.dim, false);
        }
        template <typename T>
        T& get(const char* name) { return *std::dynamic_pointer_cast<T>(blocks[name]); }

        // h: [dim, L]. The self-attention keys/values of earlier steps live in the runner cache.
        ggml_tensor* forward(GGMLRunnerContext* rc, ggml_tensor* h, ggml_tensor* encoder, ggml_tensor* mask, const std::string& name) {
            auto ctx  = rc->ggml_ctx;
            auto& sa  = get<Attention>("self_attn");
            auto& ca  = get<Attention>("encoder_attn");
            auto x    = get<LayerNorm>("self_attn_layer_norm").forward(rc, h);
            auto k    = sa.proj("k_proj").forward(rc, x);
            auto v    = sa.proj("v_proj").forward(rc, x);
            auto past = rc->get_cache_tensor(name + ".key");
            if (past) {
                k = ggml_concat(ctx, past, k, 1);
                v = ggml_concat(ctx, rc->get_cache_tensor(name + ".value"), v, 1);
            }
            rc->cache_tensor(name + ".key", k);
            rc->cache_tensor(name + ".value", v);
            h = ggml_add(ctx, h, sa.attend(rc, x, k, v, mask));

            x       = get<LayerNorm>("encoder_attn_layer_norm").forward(rc, h);
            auto ck = rc->get_cache_tensor(name + ".cross_key");
            auto cv = rc->get_cache_tensor(name + ".cross_value");
            if (!ck) {
                ck = ca.proj("k_proj").forward(rc, encoder);
                cv = ca.proj("v_proj").forward(rc, encoder);
                rc->cache_tensor(name + ".cross_key", ck);
                rc->cache_tensor(name + ".cross_value", cv);
            }
            h = ggml_add(ctx, h, ca.attend(rc, x, ck, cv, nullptr));

            x = get<LayerNorm>("final_layer_norm").forward(rc, h);
            x = get<Linear>("fc2").forward(rc, ggml_gelu_erf(ctx, get<Linear>("fc1").forward(rc, x)));
            return ggml_add(ctx, h, x);
        }
    };

    struct PositionTable : public GGMLBlock {
        int64_t dim, rows;
        PositionTable(int64_t dim, int64_t rows)
            : dim(dim), rows(rows) {}
        void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string = "") override {
            params["weights"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, rows);
        }
        ggml_tensor* table() { return params["weights"]; }
    };

    struct Decoder : public GGMLBlock {
        Config config;
        explicit Decoder(const Config& c)
            : config(c) {
            for (int k = 0; k < CODEBOOKS; ++k)
                blocks["model.decoder.embed_tokens." + std::to_string(k)] = std::make_shared<Embedding>(VOCAB + 1, c.dim);
            blocks["model.decoder.embed_positions"] = std::make_shared<PositionTable>(c.dim, c.positions);
            for (int i = 0; i < c.layers; ++i)
                blocks["model.decoder.layers." + std::to_string(i)] = std::make_shared<DecoderLayer>(c);
            blocks["model.decoder.layer_norm"] = std::make_shared<LayerNorm>(c.dim);
            blocks["lm_heads"]                 = std::make_shared<Linear>(c.dim, int64_t(VOCAB) * CODEBOOKS, false);
        }

        // codes: [L, 9] decoder input ids; prompt: [dim, P] or null; positions: [P + L].
        // Returns the logits of the last position, [1088, 9].
        ggml_tensor* forward(GGMLRunnerContext* rc, ggml_tensor* codes, ggml_tensor* prompt, ggml_tensor* encoder, ggml_tensor* positions, ggml_tensor* mask) {
            auto ctx        = rc->ggml_ctx;
            const int64_t L = codes->ne[0];
            ggml_tensor* h  = nullptr;
            for (int k = 0; k < CODEBOOKS; ++k) {
                auto ids = ggml_view_1d(ctx, codes, L, size_t(k) * codes->nb[1]);
                auto e   = std::dynamic_pointer_cast<Embedding>(blocks["model.decoder.embed_tokens." + std::to_string(k)])->forward(rc, ids);
                h        = h ? ggml_add(ctx, h, e) : e;
            }
            if (prompt)
                h = ggml_concat(ctx, prompt, h, 1);
            auto table = std::dynamic_pointer_cast<PositionTable>(blocks["model.decoder.embed_positions"])->table();
            h          = ggml_add(ctx, h, ggml_get_rows(ctx, table, positions));
            for (int i = 0; i < config.layers; ++i) {
                const auto name = "model.decoder.layers." + std::to_string(i);
                h               = std::dynamic_pointer_cast<DecoderLayer>(blocks[name])->forward(rc, h, encoder, mask, "parler." + name);
            }
            h = ggml_view_2d(ctx, h, h->ne[0], 1, h->nb[1], size_t(h->ne[1] - 1) * h->nb[1]);
            h = std::dynamic_pointer_cast<LayerNorm>(blocks["model.decoder.layer_norm"])->forward(rc, ggml_cont(ctx, h));
            auto logits = std::dynamic_pointer_cast<Linear>(blocks["lm_heads"])->forward(rc, h);
            return ggml_reshape_2d(ctx, logits, VOCAB, CODEBOOKS);
        }
    };

    // DAC Snake: x + sin(alpha x)^2 / (alpha + 1e-9), per channel. x: [T, C].
    struct Snake : public GGMLBlock {
        int64_t channels;
        explicit Snake(int64_t channels)
            : channels(channels) {}
        void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string = "") override {
            params["alpha"] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, channels, 1);
        }
        ggml_tensor* forward(GGMLRunnerContext* rc, ggml_tensor* x) {
            auto ctx   = rc->ggml_ctx;
            auto alpha = params["alpha"];
            auto s     = ggml_sin(ctx, ggml_mul(ctx, x, alpha));
            return ggml_add(ctx, x, ggml_div(ctx, ggml_sqr(ctx, s), ggml_scale_bias(ctx, alpha, 1.f, 1e-9f)));
        }
    };

    struct ResidualUnit : public GGMLBlock {
        explicit ResidualUnit(int64_t dim, int dilation) {
            blocks["snake1"] = std::make_shared<Snake>(dim);
            blocks["conv1"]  = std::make_shared<Conv1d>(dim, dim, 7, 1, 3 * dilation, dilation, 1, true, true);
            blocks["snake2"] = std::make_shared<Snake>(dim);
            blocks["conv2"]  = std::make_shared<Conv1d>(dim, dim, 1, 1, 0, 1, 1, true, true);
        }
        ggml_tensor* forward(GGMLRunnerContext* rc, ggml_tensor* x) {
            auto y = std::dynamic_pointer_cast<Snake>(blocks["snake1"])->forward(rc, x);
            y      = std::dynamic_pointer_cast<Conv1d>(blocks["conv1"])->forward(rc, y);
            y      = std::dynamic_pointer_cast<Snake>(blocks["snake2"])->forward(rc, y);
            y      = std::dynamic_pointer_cast<Conv1d>(blocks["conv2"])->forward(rc, y);
            return ggml_add(rc->ggml_ctx, x, y);
        }
    };

    struct DecoderBlock : public GGMLBlock {
        DecoderBlock(int64_t dim, int stride) {
            blocks["snake1"]  = std::make_shared<Snake>(dim);
            blocks["conv_t1"] = std::make_shared<LTXV::ConvTranspose1D>(dim, dim / 2, 2 * stride, stride, (stride + 1) / 2);
            const int dilations[3] = {1, 3, 9};
            for (int i = 0; i < 3; ++i)
                blocks["res_unit" + std::to_string(i + 1)] = std::make_shared<ResidualUnit>(dim / 2, dilations[i]);
        }
        ggml_tensor* forward(GGMLRunnerContext* rc, ggml_tensor* x) {
            x = std::dynamic_pointer_cast<Snake>(blocks["snake1"])->forward(rc, x);
            x = std::dynamic_pointer_cast<LTXV::ConvTranspose1D>(blocks["conv_t1"])->forward(rc, x);
            for (int i = 1; i <= 3; ++i)
                x = std::dynamic_pointer_cast<ResidualUnit>(blocks["res_unit" + std::to_string(i)])->forward(rc, x);
            return x;
        }
    };

    // The decoding half of the bundled DacModel: codebook lookup + projection, then the generator.
    struct DAC : public GGMLBlock {
        static constexpr int strides[4] = {8, 8, 4, 2};
        DAC() {
            for (int q = 0; q < CODEBOOKS; ++q) {
                const auto name = "quantizer.quantizers." + std::to_string(q);
                blocks[name + ".codebook"] = std::make_shared<Embedding>(CODEBOOK_SIZE, 8);
                blocks[name + ".out_proj"] = std::make_shared<Conv1d>(8, 1024, 1, 1, 0, 1, 1, true, true);
            }
            blocks["decoder.conv1"] = std::make_shared<Conv1d>(1024, 1536, 7, 1, 3, 1, 1, true, true);
            int64_t dim             = 1536;
            for (int i = 0; i < 4; ++i, dim /= 2)
                blocks["decoder.block." + std::to_string(i)] = std::make_shared<DecoderBlock>(dim, strides[i]);
            blocks["decoder.snake1"] = std::make_shared<Snake>(dim);
            blocks["decoder.conv2"]  = std::make_shared<Conv1d>(dim, 1, 7, 1, 3, 1, 1, true, true);
        }

        // codes: [T, 9] codebook ids. Returns the summed latent [T, 1024].
        ggml_tensor* latent(GGMLRunnerContext* rc, ggml_tensor* codes) {
            auto ctx          = rc->ggml_ctx;
            const int64_t T   = codes->ne[0];
            ggml_tensor* z    = nullptr;
            for (int q = 0; q < CODEBOOKS; ++q) {
                const auto name = "quantizer.quantizers." + std::to_string(q);
                auto ids        = ggml_view_1d(ctx, codes, T, size_t(q) * codes->nb[1]);
                auto e          = std::dynamic_pointer_cast<Embedding>(blocks[name + ".codebook"])->forward(rc, ids);  // [8, T]
                auto p          = std::dynamic_pointer_cast<Conv1d>(blocks[name + ".out_proj"])->forward(rc, time_major(ctx, e));
                z               = z ? ggml_add(ctx, z, p) : p;
            }
            return z;
        }

        // z: [T, 1024]. Returns the waveform [T * 512].
        ggml_tensor* decode(GGMLRunnerContext* rc, ggml_tensor* z) {
            auto x = std::dynamic_pointer_cast<Conv1d>(blocks["decoder.conv1"])->forward(rc, z);
            for (int i = 0; i < 4; ++i)
                x = std::dynamic_pointer_cast<DecoderBlock>(blocks["decoder.block." + std::to_string(i)])->forward(rc, x);
            x = std::dynamic_pointer_cast<Snake>(blocks["decoder.snake1"])->forward(rc, x);
            x = std::dynamic_pointer_cast<Conv1d>(blocks["decoder.conv2"])->forward(rc, x);
            return ggml_tanh(rc->ggml_ctx, x);
        }
    };

    inline std::vector<int> t5_relative_buckets(int n) {
        std::vector<int> buckets;
        buckets.reserve(size_t(n) * size_t(n));
        for (int i = 0; i < n; ++i) {
            std::vector<int> relative(static_cast<size_t>(n));
            for (int j = 0; j < n; ++j)
                relative[size_t(j)] = j - i;
            auto row = T5Runner::_relative_position_bucket(relative, true);
            buckets.insert(buckets.end(), row.begin(), row.end());
        }
        return buckets;
    }

    // One-token decoder graphs are about a thousand small nodes; on a 16-core Ryzen 9 9950X,
    // 200 steps took 22.7 s with 16 threads, 15.9 s with 8 and 12.8 s with 4.
    inline int step_threads(int n_threads) {
        return std::max(1, std::min(n_threads, 4));
    }

    struct SampleOptions {
        bool greedy       = false;
        float temperature = 1.f;
        int top_k         = 50;
        uint64_t seed     = 0;
        int max_steps     = MAX_LENGTH;
        std::function<bool(int)> on_step;  // return false to cancel
    };

    class IndicParlerRunner : public GGMLRunner {
        std::vector<int> buckets_;

    public:
        Config config;
        T5 t5;
        Embedding prompts;
        Decoder decoder;
        DAC dac;

        IndicParlerRunner(ggml_backend_t backend, const String2TensorStorage& tensor_storage_map, std::shared_ptr<RunnerWeightManager> weight_manager)
            : GGMLRunner(backend, weight_manager),
              t5(T5Config::detect_from_weights(tensor_storage_map, T5_PREFIX)),
              prompts(config.prompt_rows, config.dim),
              decoder(config) {
            t5.init(params_ctx, tensor_storage_map, T5_PREFIX);
            prompts.init(params_ctx, tensor_storage_map, PROMPT_PREFIX);
            decoder.init(params_ctx, tensor_storage_map, DECODER_PREFIX);
            dac.init(params_ctx, tensor_storage_map, DAC_PREFIX);
        }

        std::string get_desc() override { return "indic_parler"; }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {
            t5.get_param_tensors(tensors, T5_PREFIX);
            prompts.get_param_tensors(tensors, PROMPT_PREFIX);
            decoder.get_param_tensors(tensors, DECODER_PREFIX);
            dac.get_param_tensors(tensors, DAC_PREFIX);
        }

        // ids: description tokens (EOS included). Returns [1024, n].
        sd::Tensor<float> encode(int n_threads, const std::vector<int32_t>& ids) {
            auto input = sd::Tensor<int32_t>::from_vector(ids);
            buckets_   = t5_relative_buckets(int(ids.size()));
            auto get_graph = [&]() {
                auto gf      = new_graph_custom(16384);
                auto rc      = get_context();
                auto buckets = ggml_new_tensor_2d(compute_ctx, GGML_TYPE_I32, int64_t(ids.size()), int64_t(ids.size()));
                set_backend_tensor_data(buckets, buckets_.data());
                ggml_build_forward_expand(gf, t5.forward(&rc, make_input(input), nullptr, nullptr, buckets));
                return gf;
            };
            return restore_trailing_singleton_dims(GGMLRunner::compute(get_graph, n_threads, false), 2);
        }

        sd::Tensor<float> prompt_embed(int n_threads, const std::vector<int32_t>& ids) {
            auto input     = sd::Tensor<int32_t>::from_vector(ids);
            auto get_graph = [&]() {
                auto gf = new_graph_custom(1024);
                auto rc = get_context();
                ggml_build_forward_expand(gf, prompts.forward(&rc, make_input(input)));
                return gf;
            };
            return restore_trailing_singleton_dims(GGMLRunner::compute(get_graph, n_threads, false), 2);
        }

        void reset_cache() {
            free_cache_ctx_and_buffer();
            past_ = 0;
        }

        // One decoder step. codes: [L, 9] new input ids; prompt (first step only): [1024, P].
        // Returns the logits of the last position, [1088, 9].
        sd::Tensor<float> step(int n_threads, const sd::Tensor<int32_t>& codes, const sd::Tensor<float>& encoder, const sd::Tensor<float>* prompt) {
            const int64_t L = codes.shape()[0] + (prompt ? prompt->shape()[1] : 0);
            sd::Tensor<int32_t> positions({L});
            for (int64_t i = 0; i < L; ++i)
                positions.data()[i] = int32_t(std::min<int64_t>(past_ + i, config.positions - 1));
            sd::Tensor<float> mask;
            if (L > 1) {
                mask = sd::Tensor<float>({past_ + L, L});
                for (int64_t q = 0; q < L; ++q)
                    for (int64_t k = 0; k < past_ + L; ++k)
                        mask.data()[q * (past_ + L) + k] = k <= past_ + q ? 0.f : -INFINITY;
            }
            auto get_graph = [&]() {
                auto gf = new_graph_custom(32768);
                auto rc = get_context();
                ggml_build_forward_expand(gf, decoder.forward(&rc, make_input(codes), prompt ? make_input(*prompt) : nullptr, make_input(encoder),
                                                              make_input(positions), mask.empty() ? nullptr : make_input(mask)));
                return gf;
            };
            auto out = restore_trailing_singleton_dims(GGMLRunner::compute(get_graph, n_threads, false), 2);
            if (!out.empty())
                past_ += L;
            return out;
        }

        // codes: [T, 9]. Returns the summed quantizer latent [T, 1024].
        sd::Tensor<float> latent(int n_threads, const sd::Tensor<int32_t>& codes) {
            auto get_graph = [&]() {
                auto gf = new_graph_custom(4096);
                auto rc = get_context();
                ggml_build_forward_expand(gf, dac.latent(&rc, make_input(codes)));
                return gf;
            };
            return restore_trailing_singleton_dims(GGMLRunner::compute(get_graph, n_threads, false), 2);
        }

        // codes: [T, 9]. Decodes in windows with context frames on both sides; returns T * 512 samples.
        std::vector<float> decode_audio(int n_threads, const sd::Tensor<int32_t>& codes, int64_t window = 128, int64_t context = 24) {
            const int64_t T = codes.shape()[0];
            std::vector<float> out;
            out.reserve(size_t(T * HOP));
            for (int64_t start = 0; start < T; start += window) {
                const int64_t a = std::max<int64_t>(0, start - context), b = std::min<int64_t>(T, start + window + context);
                sd::Tensor<int32_t> piece({b - a, CODEBOOKS});
                for (int q = 0; q < CODEBOOKS; ++q)
                    std::copy(codes.data() + q * T + a, codes.data() + q * T + b, piece.data() + q * (b - a));
                auto get_graph = [&]() {
                    auto gf = new_graph_custom(8192);
                    auto rc = get_context();
                    ggml_build_forward_expand(gf, dac.decode(&rc, dac.latent(&rc, make_input(piece))));
                    return gf;
                };
                auto wave = take_or_empty(GGMLRunner::compute(get_graph, n_threads, false));
                if (wave.empty())
                    return {};
                const int64_t keep = std::min(window, T - start);
                const float* w     = wave.data() + (start - a) * HOP;
                out.insert(out.end(), w, w + keep * HOP);
            }
            return out;
        }

    private:
        int64_t past_ = 0;
    };

    // Picks the next code for every codebook from logits [1088, 9] following ParlerTTSLogitsProcessor
    // (codebook k may end only after codebooks < k have) and top-k / temperature sampling.
    struct Sampler {
        SampleOptions options;
        std::mt19937 rng;
        int first_unfinished = 0;
        explicit Sampler(const SampleOptions& o)
            : options(o), rng(uint32_t(o.seed)) {}

        std::vector<int> pick(const sd::Tensor<float>& logits, const std::vector<std::vector<int>>& history) {
            if (first_unfinished < CODEBOOKS - 1) {
                const auto& row = history[size_t(first_unfinished)];
                if (std::find(row.begin(), row.end(), EOS) != row.end())
                    ++first_unfinished;
            }
            std::vector<int> next(CODEBOOKS);
            std::vector<float> scores(VOCAB);
            for (int k = 0; k < CODEBOOKS; ++k) {
                std::copy(logits.data() + k * VOCAB, logits.data() + (k + 1) * VOCAB, scores.begin());
                if (k > first_unfinished)
                    scores[EOS] = -INFINITY;
                if (options.greedy) {
                    next[size_t(k)] = int(std::max_element(scores.begin(), scores.end()) - scores.begin());
                    continue;
                }
                const float t = options.temperature > 0.f ? options.temperature : 1.f;
                std::vector<int> order(VOCAB);
                for (int i = 0; i < VOCAB; ++i)
                    order[size_t(i)] = i;
                const int kk = std::clamp(options.top_k > 0 ? options.top_k : VOCAB, 1, VOCAB);
                std::partial_sort(order.begin(), order.begin() + kk, order.end(), [&](int a, int b) { return scores[size_t(a)] > scores[size_t(b)]; });
                const float top = scores[size_t(order[0])] / t;
                std::vector<double> p(static_cast<size_t>(kk));
                double sum = 0.0;
                for (int i = 0; i < kk; ++i) {
                    const float s = scores[size_t(order[size_t(i)])];
                    p[size_t(i)]  = std::isfinite(s) ? std::exp(double(s / t - top)) : 0.0;
                    sum += p[size_t(i)];
                }
                double u = double(rng()) / 4294967296.0 * sum;
                int pick = order[size_t(kk - 1)];
                for (int i = 0; i < kk; ++i) {
                    u -= p[size_t(i)];
                    if (u < 0.0) {
                        pick = order[size_t(i)];
                        break;
                    }
                }
                next[size_t(k)] = pick;
            }
            return next;
        }
    };

    // Autoregressive generation. Returns the audio codes [T, 9] with the delay pattern reverted
    // and frames holding special ids dropped (as ParlerTTSForConditionalGeneration.generate).
    inline sd::Tensor<int32_t> generate_codes(IndicParlerRunner& runner, int n_threads, const sd::Tensor<float>& encoder, const sd::Tensor<float>& prompt, const SampleOptions& options) {
        runner.reset_cache();
        Sampler sampler(options);
        std::vector<std::vector<int>> history(CODEBOOKS, std::vector<int>{BOS});
        std::vector<bool> finished(CODEBOOKS, false);
        const int max_length = std::clamp(options.max_steps, 2, MAX_LENGTH);
        // Delay pattern: codebook k holds BOS at positions <= k and padding from max_length - 9 + 1 + k.
        auto masked = [&](int k, size_t pos, int value) {
            return int(pos) <= k ? BOS : int(pos) >= max_length - CODEBOOKS + 1 + k ? EOS : value;
        };
        sd::Tensor<int32_t> input({1, CODEBOOKS});
        for (int k = 0; k < CODEBOOKS; ++k)
            input.data()[k] = BOS;
        bool first = true;
        while (int(history[0].size()) < max_length) {
            auto logits = runner.step(n_threads, input, encoder, first ? &prompt : nullptr);
            if (logits.empty())
                throw std::runtime_error("Parler-TTS decoder step failed");
            first     = false;
            auto next = sampler.pick(logits, history);
            for (int k = 0; k < CODEBOOKS; ++k) {
                const int token = finished[size_t(k)] ? EOS : next[size_t(k)];
                history[size_t(k)].push_back(token);
                if (token == EOS)
                    finished[size_t(k)] = true;
            }
            if (options.on_step && !options.on_step(int(history[0].size()) - 1))
                throw std::runtime_error("speech generation cancelled");
            if (std::all_of(finished.begin(), finished.end(), [](bool f) { return f; }))
                break;
            const size_t pos = history[0].size() - 1;
            for (int k = 0; k < CODEBOOKS; ++k)
                input.data()[k] = masked(k, pos, history[size_t(k)][pos]);
        }

        const int64_t length = int64_t(history[0].size());
        const int64_t frames = length - CODEBOOKS;
        std::vector<int64_t> keep;
        for (int64_t t = 0; t < frames; ++t) {
            bool valid = true;
            for (int k = 0; k < CODEBOOKS && valid; ++k)
                valid = history[size_t(k)][size_t(t + k + 1)] < CODEBOOK_SIZE;
            if (valid)
                keep.push_back(t);
        }
        sd::Tensor<int32_t> codes({int64_t(keep.size()), CODEBOOKS});
        for (int k = 0; k < CODEBOOKS; ++k)
            for (size_t i = 0; i < keep.size(); ++i)
                codes.data()[size_t(k) * keep.size() + i] = history[size_t(k)][size_t(keep[i] + k + 1)];
        return codes;
    }
}  // namespace IndicParler

#endif  // __SD_MODEL_TTS_INDIC_PARLER_HPP__
