#ifndef __SD_MODEL_TTS_INDICF5_HPP__
#define __SD_MODEL_TTS_INDICF5_HPP__

// IndicF5 (ai4bharat/IndicF5): an F5-TTS Base flow-matching DiT over 24 kHz Vocos log-mels,
// with the Vocos vocoder bundled in the same checkpoint.

#include <algorithm>
#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/ggml_extend.h"
#include "core/ggml_runner.h"
#include "model.h"
#include "model/common/ggml_block.hpp"

namespace IndicF5 {
    constexpr int SAMPLE_RATE = 24000;
    constexpr int N_FFT       = 1024;
    constexpr int HOP         = 256;
    constexpr int N_MELS      = 100;
    constexpr int N_FREQS     = N_FFT / 2 + 1;
    constexpr double PI       = 3.14159265358979323846;  // M_PI is not defined by MSVC

    constexpr const char* DIT_PREFIX   = "ema_model._orig_mod.transformer";
    constexpr const char* VOCOS_PREFIX = "vocoder._orig_mod";

    struct Config {
        int64_t dim         = 1024;
        int depth           = 22;
        int heads           = 16;
        int64_t ff_dim      = 2048;
        int64_t text_dim    = 512;
        int conv_layers     = 4;
        int64_t text_rows   = 2546;  // vocab size + filler token 0
        int64_t vocos_dim   = 512;
        int64_t vocos_inner = 1536;
        int vocos_layers    = 8;
    };

    inline ggml_tensor* time_major(ggml_context* ctx, ggml_tensor* x) {
        return ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3));
    }

    inline ggml_tensor* mish(ggml_context* ctx, ggml_tensor* x) {
        return ggml_mul(ctx, x, ggml_tanh(ctx, ggml_softplus(ctx, x)));
    }

    // Modulation chunk `index` of an AdaLN projection laid out [dim * chunks, 1].
    inline ggml_tensor* chunk(ggml_context* ctx, ggml_tensor* emb, int64_t dim, int index) {
        return ggml_view_1d(ctx, emb, dim, size_t(index) * size_t(dim) * ggml_element_size(emb));
    }

    inline ggml_tensor* modulate(ggml_context* ctx, ggml_tensor* x, ggml_tensor* shift, ggml_tensor* scale) {
        return ggml_add(ctx, ggml_add(ctx, x, ggml_mul(ctx, x, scale)), shift);
    }

    struct GRN : public GGMLBlock {
        int64_t dim;
        explicit GRN(int64_t dim)
            : dim(dim) {}
        void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string = "") override {
            params["gamma"] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, 1, 1);
            params["beta"]  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, 1, 1);
        }
        // x: [C, N, B]; the L2 norm runs over the sequence axis.
        ggml_tensor* forward(GGMLRunnerContext* rc, ggml_tensor* x) {
            auto ctx = rc->ggml_ctx;
            auto gx  = ggml_sum_rows(ctx, time_major(ctx, ggml_sqr(ctx, x)));  // [1, C, B]
            gx       = ggml_reshape_3d(ctx, ggml_sqrt(ctx, gx), x->ne[0], 1, x->ne[2]);
            auto nx  = ggml_div(ctx, gx, ggml_scale_bias(ctx, ggml_mean(ctx, gx), 1.f, 1e-6f));
            auto y   = ggml_mul(ctx, ggml_mul(ctx, x, nx), params["gamma"]);
            return ggml_add(ctx, ggml_add(ctx, y, params["beta"]), x);
        }
    };

    struct ConvNeXtV2Block : public GGMLBlock {
        explicit ConvNeXtV2Block(int64_t dim, int64_t inner) {
            blocks["dwconv"]  = std::make_shared<Conv1d>(dim, dim, 7, 1, 3, 1, dim, true, true);
            blocks["norm"]    = std::make_shared<LayerNorm>(dim, 1e-6f);
            blocks["pwconv1"] = std::make_shared<Linear>(dim, inner);
            blocks["grn"]     = std::make_shared<GRN>(inner);
            blocks["pwconv2"] = std::make_shared<Linear>(inner, dim);
        }
        ggml_tensor* forward(GGMLRunnerContext* rc, ggml_tensor* x) {
            auto ctx = rc->ggml_ctx;
            auto h   = std::dynamic_pointer_cast<Conv1d>(blocks["dwconv"])->forward(rc, time_major(ctx, x));
            h        = std::dynamic_pointer_cast<LayerNorm>(blocks["norm"])->forward(rc, time_major(ctx, h));
            h        = std::dynamic_pointer_cast<Linear>(blocks["pwconv1"])->forward(rc, h);
            h        = ggml_gelu_erf(ctx, h);
            h        = std::dynamic_pointer_cast<GRN>(blocks["grn"])->forward(rc, h);
            h        = std::dynamic_pointer_cast<Linear>(blocks["pwconv2"])->forward(rc, h);
            return ggml_add(ctx, x, h);
        }
    };

    struct TextEmbedding : public GGMLBlock {
        int conv_layers;
        explicit TextEmbedding(const Config& c)
            : conv_layers(c.conv_layers) {
            blocks["text_embed"] = std::make_shared<Embedding>(c.text_rows, c.text_dim);
            for (int i = 0; i < c.conv_layers; ++i)
                blocks["text_blocks." + std::to_string(i)] = std::make_shared<ConvNeXtV2Block>(c.text_dim, c.text_dim * 2);
        }
        // ids: [N * B] i32, pos: [text_dim, N] sinusoid table. Returns [text_dim, N, B].
        ggml_tensor* forward(GGMLRunnerContext* rc, ggml_tensor* ids, ggml_tensor* pos, int64_t n, int64_t batch) {
            auto ctx = rc->ggml_ctx;
            auto x   = std::dynamic_pointer_cast<Embedding>(blocks["text_embed"])->forward(rc, ids);
            x        = ggml_add(ctx, ggml_reshape_3d(ctx, x, x->ne[0], n, batch), pos);
            for (int i = 0; i < conv_layers; ++i)
                x = std::dynamic_pointer_cast<ConvNeXtV2Block>(blocks["text_blocks." + std::to_string(i)])->forward(rc, x);
            return x;
        }
    };

    struct InputEmbedding : public GGMLBlock {
        explicit InputEmbedding(const Config& c) {
            blocks["proj"]                 = std::make_shared<Linear>(N_MELS * 2 + c.text_dim, c.dim);
            blocks["conv_pos_embed.conv1d.0"] = std::make_shared<Conv1d>(c.dim, c.dim, 31, 1, 15, 1, 16, true, true);
            blocks["conv_pos_embed.conv1d.2"] = std::make_shared<Conv1d>(c.dim, c.dim, 31, 1, 15, 1, 16, true, true);
        }
        ggml_tensor* forward(GGMLRunnerContext* rc, ggml_tensor* x, ggml_tensor* cond, ggml_tensor* text) {
            auto ctx = rc->ggml_ctx;
            x        = ggml_concat(ctx, ggml_concat(ctx, x, cond, 0), text, 0);
            x        = std::dynamic_pointer_cast<Linear>(blocks["proj"])->forward(rc, x);
            auto h   = std::dynamic_pointer_cast<Conv1d>(blocks["conv_pos_embed.conv1d.0"])->forward(rc, time_major(ctx, x));
            h        = std::dynamic_pointer_cast<Conv1d>(blocks["conv_pos_embed.conv1d.2"])->forward(rc, mish(ctx, h));
            return ggml_add(ctx, time_major(ctx, mish(ctx, h)), x);
        }
    };

    struct DiTBlock : public GGMLBlock {
        int64_t dim;
        int heads;
        explicit DiTBlock(const Config& c)
            : dim(c.dim), heads(c.heads) {
            blocks["attn_norm.linear"] = std::make_shared<Linear>(c.dim, c.dim * 6);
            blocks["attn.to_q"]        = std::make_shared<Linear>(c.dim, c.dim);
            blocks["attn.to_k"]        = std::make_shared<Linear>(c.dim, c.dim);
            blocks["attn.to_v"]        = std::make_shared<Linear>(c.dim, c.dim);
            blocks["attn.to_out.0"]    = std::make_shared<Linear>(c.dim, c.dim);
            blocks["ff.ff.0.0"]        = std::make_shared<Linear>(c.dim, c.ff_dim);
            blocks["ff.ff.2"]          = std::make_shared<Linear>(c.ff_dim, c.dim);
        }
        Linear& lin(const char* name) { return *std::dynamic_pointer_cast<Linear>(blocks[name]); }

        // x: [dim, N, B], t: silu(time embedding) [dim, 1], pos: [N] i32.
        ggml_tensor* forward(GGMLRunnerContext* rc, ggml_tensor* x, ggml_tensor* t, ggml_tensor* pos) {
            auto ctx       = rc->ggml_ctx;
            const auto n   = x->ne[1];
            const auto b   = x->ne[2];
            const auto hd  = dim / heads;
            auto emb       = lin("attn_norm.linear").forward(rc, t);
            auto norm      = modulate(ctx, ggml_norm(ctx, x, 1e-6f), chunk(ctx, emb, dim, 0), chunk(ctx, emb, dim, 1));
            // The IndicF5 F5-TTS fork applies the head-sized rotary table before splitting heads,
            // so only the first head_dim channels (head 0) are rotated.
            auto rope      = [&](ggml_tensor* v) {
                v = ggml_reshape_4d(ctx, v, dim, 1, n, b);
                v = ggml_rope_ext(ctx, v, pos, nullptr, int(hd), GGML_ROPE_TYPE_NORMAL, 0, 10000.f, 1.f, 0.f, 1.f, 0.f, 0.f);
                return ggml_reshape_3d(ctx, v, dim, n, b);
            };
            auto q    = rope(lin("attn.to_q").forward(rc, norm));
            auto k    = rope(lin("attn.to_k").forward(rc, norm));
            auto v    = lin("attn.to_v").forward(rc, norm);
            auto attn = ggml_ext_attention_ext(rc, q, k, v, heads, nullptr, false, rc->flash_attn_enabled);
            attn      = lin("attn.to_out.0").forward(rc, attn);
            x         = ggml_add(ctx, x, ggml_mul(ctx, attn, chunk(ctx, emb, dim, 2)));
            norm      = modulate(ctx, ggml_norm(ctx, x, 1e-6f), chunk(ctx, emb, dim, 3), chunk(ctx, emb, dim, 4));
            auto ff   = ggml_gelu(ctx, lin("ff.ff.0.0").forward(rc, norm));
            ff        = lin("ff.ff.2").forward(rc, ff);
            return ggml_add(ctx, x, ggml_mul(ctx, ff, chunk(ctx, emb, dim, 5)));
        }
    };

    struct DiT : public GGMLBlock {
        Config config;
        explicit DiT(const Config& c)
            : config(c) {
            blocks["time_embed.time_mlp.0"] = std::make_shared<Linear>(256, c.dim);
            blocks["time_embed.time_mlp.2"] = std::make_shared<Linear>(c.dim, c.dim);
            blocks["text_embed"]            = std::make_shared<TextEmbedding>(c);
            blocks["input_embed"]           = std::make_shared<InputEmbedding>(c);
            for (int i = 0; i < c.depth; ++i)
                blocks["transformer_blocks." + std::to_string(i)] = std::make_shared<DiTBlock>(c);
            blocks["norm_out.linear"] = std::make_shared<Linear>(c.dim, c.dim * 2);
            blocks["proj_out"]        = std::make_shared<Linear>(c.dim, N_MELS);
        }
        Linear& lin(const std::string& name) { return *std::dynamic_pointer_cast<Linear>(blocks[name]); }
        TextEmbedding& text() { return *std::dynamic_pointer_cast<TextEmbedding>(blocks["text_embed"]); }

        ggml_tensor* time_embedding(GGMLRunnerContext* rc, ggml_tensor* t_freq) {
            auto t = lin("time_embed.time_mlp.0").forward(rc, t_freq);
            return lin("time_embed.time_mlp.2").forward(rc, ggml_silu(rc->ggml_ctx, t));
        }

        ggml_tensor* forward(GGMLRunnerContext* rc, ggml_tensor* x, ggml_tensor* cond, ggml_tensor* text, ggml_tensor* t_freq, ggml_tensor* pos) {
            auto ctx = rc->ggml_ctx;
            auto t   = ggml_silu(ctx, time_embedding(rc, t_freq));
            x        = std::dynamic_pointer_cast<InputEmbedding>(blocks["input_embed"])->forward(rc, x, cond, text);
            for (int i = 0; i < config.depth; ++i)
                x = std::dynamic_pointer_cast<DiTBlock>(blocks["transformer_blocks." + std::to_string(i)])->forward(rc, x, t, pos);
            auto emb = lin("norm_out.linear").forward(rc, t);
            x        = modulate(ctx, ggml_norm(ctx, x, 1e-6f), chunk(ctx, emb, config.dim, 1), chunk(ctx, emb, config.dim, 0));
            return lin("proj_out").forward(rc, x);
        }
    };

    struct VocosBlock : public GGMLBlock {
        int64_t dim;
        VocosBlock(int64_t dim, int64_t inner)
            : dim(dim) {
            blocks["dwconv"]  = std::make_shared<Conv1d>(dim, dim, 7, 1, 3, 1, dim, true, true);
            blocks["norm"]    = std::make_shared<LayerNorm>(dim, 1e-6f);
            blocks["pwconv1"] = std::make_shared<Linear>(dim, inner);
            blocks["pwconv2"] = std::make_shared<Linear>(inner, dim);
        }
        void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string = "") override {
            params["gamma"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, dim);
        }
        ggml_tensor* forward(GGMLRunnerContext* rc, ggml_tensor* x) {
            auto ctx = rc->ggml_ctx;
            auto h   = std::dynamic_pointer_cast<Conv1d>(blocks["dwconv"])->forward(rc, time_major(ctx, x));
            h        = std::dynamic_pointer_cast<LayerNorm>(blocks["norm"])->forward(rc, time_major(ctx, h));
            h        = ggml_gelu_erf(ctx, std::dynamic_pointer_cast<Linear>(blocks["pwconv1"])->forward(rc, h));
            h        = std::dynamic_pointer_cast<Linear>(blocks["pwconv2"])->forward(rc, h);
            return ggml_add(ctx, x, ggml_mul(ctx, h, params["gamma"]));
        }
    };

    struct Vocos : public GGMLBlock {
        Config config;
        explicit Vocos(const Config& c)
            : config(c) {
            blocks["backbone.embed"] = std::make_shared<Conv1d>(N_MELS, c.vocos_dim, 7, 1, 3, 1, 1, true, true);
            blocks["backbone.norm"]  = std::make_shared<LayerNorm>(c.vocos_dim, 1e-6f);
            for (int i = 0; i < c.vocos_layers; ++i)
                blocks["backbone.convnext." + std::to_string(i)] = std::make_shared<VocosBlock>(c.vocos_dim, c.vocos_inner);
            blocks["backbone.final_layer_norm"] = std::make_shared<LayerNorm>(c.vocos_dim, 1e-6f);
            blocks["head.out"]                  = std::make_shared<Linear>(c.vocos_dim, N_FFT + 2);
        }
        // mel: [100, T]. Returns backbone features [dim, T] and the head output [n_fft + 2, T].
        ggml_tensor* forward(GGMLRunnerContext* rc, ggml_tensor* mel, ggml_tensor** features = nullptr) {
            auto ctx = rc->ggml_ctx;
            auto x   = std::dynamic_pointer_cast<Conv1d>(blocks["backbone.embed"])->forward(rc, time_major(ctx, mel));
            x        = std::dynamic_pointer_cast<LayerNorm>(blocks["backbone.norm"])->forward(rc, time_major(ctx, x));
            for (int i = 0; i < config.vocos_layers; ++i)
                x = std::dynamic_pointer_cast<VocosBlock>(blocks["backbone.convnext." + std::to_string(i)])->forward(rc, x);
            x = std::dynamic_pointer_cast<LayerNorm>(blocks["backbone.final_layer_norm"])->forward(rc, x);
            if (features)
                *features = x;
            return std::dynamic_pointer_cast<Linear>(blocks["head.out"])->forward(rc, x);
        }
    };

    // ---- CPU signal processing (torchaudio / torch.istft semantics) ----

    inline void fft(std::vector<std::complex<double>>& a, bool inverse) {
        const size_t n = a.size();
        for (size_t i = 1, j = 0; i < n; ++i) {
            size_t bit = n >> 1;
            for (; j & bit; bit >>= 1)
                j ^= bit;
            j ^= bit;
            if (i < j)
                std::swap(a[i], a[j]);
        }
        for (size_t len = 2; len <= n; len <<= 1) {
            const double angle = 2.0 * PI / double(len) * (inverse ? 1.0 : -1.0);
            const std::complex<double> wl(std::cos(angle), std::sin(angle));
            for (size_t i = 0; i < n; i += len) {
                std::complex<double> w(1.0);
                for (size_t j = 0; j < len / 2; ++j) {
                    auto u = a[i + j], v = a[i + j + len / 2] * w;
                    a[i + j] = u + v, a[i + j + len / 2] = u - v;
                    w *= wl;
                }
            }
        }
    }

    inline std::vector<double> hann_window() {
        std::vector<double> w(N_FFT);
        for (int i = 0; i < N_FFT; ++i)
            w[size_t(i)] = 0.5 - 0.5 * std::cos(2.0 * PI * double(i) / double(N_FFT));
        return w;
    }

    // torchaudio.functional.melscale_fbanks(513, 0, 12000, 100, 24000, norm=None, mel_scale="htk"), [freq][mel].
    inline const std::vector<float>& mel_filterbank() {
        static const std::vector<float> fb = [] {
            auto hz_to_mel = [](double f) { return 2595.0 * std::log10(1.0 + f / 700.0); };
            auto mel_to_hz = [](double m) { return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0); };
            const double m_max = hz_to_mel(SAMPLE_RATE / 2.0);
            std::vector<double> f_pts(N_MELS + 2);
            for (int i = 0; i < N_MELS + 2; ++i)
                f_pts[size_t(i)] = mel_to_hz(m_max * double(i) / double(N_MELS + 1));
            std::vector<float> out(size_t(N_FREQS) * N_MELS);
            for (int f = 0; f < N_FREQS; ++f) {
                const double freq = double(SAMPLE_RATE / 2) * double(f) / double(N_FREQS - 1);
                for (int m = 0; m < N_MELS; ++m) {
                    const double down = (freq - f_pts[size_t(m)]) / (f_pts[size_t(m + 1)] - f_pts[size_t(m)]);
                    const double up   = (f_pts[size_t(m + 2)] - freq) / (f_pts[size_t(m + 2)] - f_pts[size_t(m + 1)]);
                    out[size_t(f) * N_MELS + size_t(m)] = float(std::max(0.0, std::min(down, up)));
                }
            }
            return out;
        }();
        return fb;
    }

    // Vocos log-mel of a 24 kHz mono waveform: [100, frames] with frames = samples / 256 + 1.
    inline sd::Tensor<float> log_mel(const std::vector<float>& wav) {
        const int64_t len    = int64_t(wav.size());
        const int64_t frames = len / HOP + 1;
        const int64_t pad    = N_FFT / 2;
        if (len <= pad)
            throw std::runtime_error("reference audio is too short");
        auto reflect = [&](int64_t i) {
            if (i < 0)
                i = -i;
            if (i >= len)
                i = 2 * (len - 1) - i;
            return double(wav[size_t(i)]);
        };
        const auto window = hann_window();
        const auto& fb    = mel_filterbank();
        sd::Tensor<float> mel({N_MELS, frames});
        std::vector<std::complex<double>> buf(N_FFT);
        std::vector<double> mag(N_FREQS);
        for (int64_t t = 0; t < frames; ++t) {
            for (int64_t i = 0; i < N_FFT; ++i)
                buf[size_t(i)] = reflect(t * HOP + i - pad) * window[size_t(i)];
            fft(buf, false);
            for (int f = 0; f < N_FREQS; ++f)
                mag[size_t(f)] = std::abs(buf[size_t(f)]);
            for (int m = 0; m < N_MELS; ++m) {
                double s = 0.0;
                for (int f = 0; f < N_FREQS; ++f)
                    s += mag[size_t(f)] * fb[size_t(f) * N_MELS + size_t(m)];
                mel.data()[t * N_MELS + m] = float(std::log(std::max(s, 1e-5)));
            }
        }
        return mel;
    }

    // ISTFTHead with padding="center": head [n_fft + 2, T] -> (T - 1) * 256 samples.
    inline std::vector<float> istft_head(const sd::Tensor<float>& head) {
        const int64_t frames = head.shape()[1];
        const int64_t out_n  = N_FFT + HOP * (frames - 1);
        const auto window    = hann_window();
        std::vector<double> y(size_t(out_n), 0.0), env(size_t(out_n), 0.0);
        std::vector<std::complex<double>> buf(N_FFT);
        for (int64_t t = 0; t < frames; ++t) {
            const float* col = head.data() + t * (N_FFT + 2);
            for (int f = 0; f < N_FREQS; ++f) {
                const double mag = std::min(std::exp(double(col[f])), 100.0);
                const double ph  = double(col[N_FREQS + f]);
                buf[size_t(f)]   = std::complex<double>(mag * std::cos(ph), (f == 0 || f == N_FREQS - 1) ? 0.0 : mag * std::sin(ph));
            }
            for (int f = 1; f < N_FREQS - 1; ++f)
                buf[size_t(N_FFT - f)] = std::conj(buf[size_t(f)]);
            fft(buf, true);
            for (int i = 0; i < N_FFT; ++i) {
                const double w = window[size_t(i)];
                y[size_t(t * HOP + i)] += buf[size_t(i)].real() / N_FFT * w;
                env[size_t(t * HOP + i)] += w * w;
            }
        }
        std::vector<float> out(size_t(HOP * (frames - 1)));
        for (size_t i = 0; i < out.size(); ++i) {
            const size_t j = i + N_FFT / 2;
            out[i]         = env[j] > 1e-11 ? float(y[j] / env[j]) : 0.f;
        }
        return out;
    }

    // ---- character tokenizer (f5_tts convert_char_to_pinyin + list_str_to_idx for non-Chinese text) ----

    class Vocab {
        std::unordered_map<std::u32string, int32_t> index_;

    public:
        static std::u32string decode_utf8(const std::string& s) {
            std::u32string out;
            for (size_t i = 0; i < s.size();) {
                const unsigned char c = (unsigned char)s[i];
                int n                 = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
                char32_t cp           = n == 1 ? c : n == 2 ? (c & 0x1F) : n == 3 ? (c & 0x0F) : (c & 0x07);
                for (int k = 1; k < n && i + size_t(k) < s.size(); ++k)
                    cp = (cp << 6) | ((unsigned char)s[i + size_t(k)] & 0x3F);
                out.push_back(cp);
                i += size_t(n);
            }
            return out;
        }

        bool load(const std::string& path) {
            std::ifstream file(std::filesystem::u8path(path), std::ios::binary);
            if (!file)
                return false;
            std::string line;
            int32_t id = 0;
            index_.clear();
            while (std::getline(file, line)) {
                if (!line.empty() && line.back() == '\r')
                    line.pop_back();
                index_.emplace(decode_utf8(line), id++);
            }
            return !index_.empty();
        }

        size_t size() const { return index_.size(); }

        std::vector<int32_t> encode(const std::string& text) const {
            auto chars = decode_utf8(text);
            for (auto& c : chars) {
                if (c == U';')
                    c = U',';
                else if (c == U'“' || c == U'”')
                    c = U'"';
                else if (c == U'‘' || c == U'’')
                    c = U'\'';
            }
            auto ascii_word = [](char32_t c) { return (c >= U'a' && c <= U'z') || (c >= U'A' && c <= U'Z') || (c >= U'0' && c <= U'9'); };
            std::vector<char32_t> list;
            for (size_t i = 0; i < chars.size();) {
                size_t j = i;
                while (j < chars.size() && ascii_word(chars[j]))
                    ++j;
                if (j - i > 1) {
                    // jieba yields multi-letter ASCII words as one segment; f5_tts spaces them off.
                    if (!list.empty() && list.back() != U' ' && list.back() != U':' && list.back() != U'\'' && list.back() != U'"')
                        list.push_back(U' ');
                    list.insert(list.end(), chars.begin() + i, chars.begin() + j);
                    i = j;
                } else {
                    list.push_back(chars[i++]);
                }
            }
            std::vector<int32_t> ids;
            for (char32_t c : list) {
                auto it = index_.find(std::u32string(1, c));
                ids.push_back(it == index_.end() ? 0 : it->second);
            }
            return ids;
        }
    };

    // Sinusoid table added to text embeddings: [text_dim, n], positions clamped at 4095.
    inline sd::Tensor<float> text_positions(int64_t dim, int64_t n) {
        sd::Tensor<float> out({dim, n});
        const int64_t half = dim / 2;
        for (int64_t t = 0; t < n; ++t) {
            const double p = double(std::min<int64_t>(t, 4095));
            for (int64_t i = 0; i < half; ++i) {
                const float f                   = float(p) * float(1.0 / std::pow(10000.0, double(2 * i) / double(dim)));
                out.data()[t * dim + i]         = std::cos(f);
                out.data()[t * dim + half + i]  = std::sin(f);
            }
        }
        return out;
    }

    inline sd::Tensor<float> time_frequencies(float t) {
        sd::Tensor<float> out({256, 1});
        const double step = std::log(10000.0) / 127.0;
        for (int i = 0; i < 128; ++i) {
            const float arg     = 1000.f * t * float(std::exp(-step * double(i)));
            out.data()[i]       = std::sin(arg);
            out.data()[128 + i] = std::cos(arg);
        }
        return out;
    }

    class IndicF5Runner : public GGMLRunner {
    public:
        Config config;
        DiT dit;
        Vocos vocos;

        IndicF5Runner(ggml_backend_t backend, const String2TensorStorage& tensor_storage_map, std::shared_ptr<RunnerWeightManager> weight_manager)
            : GGMLRunner(backend, weight_manager), dit(config), vocos(config) {
            dit.init(params_ctx, tensor_storage_map, DIT_PREFIX);
            vocos.init(params_ctx, tensor_storage_map, VOCOS_PREFIX);
        }

        std::string get_desc() override { return "indicf5"; }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {
            dit.get_param_tensors(tensors, DIT_PREFIX);
            vocos.get_param_tensors(tensors, VOCOS_PREFIX);
        }

        // ids: [N] token ids already shifted by +1 and padded with 0. Returns [512, N, B]:
        // batch 0 is the text condition, batch 1 (when drop) the dropped (all-filler) text.
        sd::Tensor<float> text_embed(int n_threads, const std::vector<int32_t>& ids, bool with_drop) {
            const int64_t n = int64_t(ids.size()), b = with_drop ? 2 : 1;
            sd::Tensor<int32_t> input({n * b});
            std::copy(ids.begin(), ids.end(), input.data());
            if (with_drop)
                std::fill(input.data() + n, input.data() + 2 * n, 0);
            auto pos = text_positions(config.text_dim, n);
            auto get_graph = [&]() {
                auto gf = new_graph_custom(65536);
                auto rc = get_context();
                ggml_build_forward_expand(gf, dit.text().forward(&rc, make_input(input), make_input(pos), n, b));
                return gf;
            };
            return restore_trailing_singleton_dims(GGMLRunner::compute(get_graph, n_threads, false), 3);
        }

        sd::Tensor<float> time_embed(int n_threads, float t) {
            auto freq      = time_frequencies(t);
            auto get_graph = [&]() {
                auto gf = new_graph_custom(4096);
                auto rc = get_context();
                ggml_build_forward_expand(gf, dit.time_embedding(&rc, make_input(freq)));
                return gf;
            };
            return take_or_empty(GGMLRunner::compute(get_graph, n_threads, false));
        }

        // x, cond: [100, N, B]; text: [512, N, B]. Returns the velocity [100, N, B].
        sd::Tensor<float> predict(int n_threads, const sd::Tensor<float>& x, const sd::Tensor<float>& cond, const sd::Tensor<float>& text, float t) {
            const int64_t n = x.shape()[1];
            auto freq       = time_frequencies(t);
            sd::Tensor<int32_t> pos({n});
            for (int64_t i = 0; i < n; ++i)
                pos.data()[i] = int32_t(i);
            auto get_graph = [&]() {
                auto gf = new_graph_custom(65536);
                auto rc = get_context();
                ggml_build_forward_expand(gf, dit.forward(&rc, make_input(x), make_input(cond), make_input(text), make_input(freq), make_input(pos)));
                return gf;
            };
            return restore_trailing_singleton_dims(GGMLRunner::compute(get_graph, n_threads, false), 3);
        }

        // mel: [100, T]. Returns the ISTFT head output [n_fft + 2, T] (or backbone features).
        sd::Tensor<float> vocos_head(int n_threads, const sd::Tensor<float>& mel, bool features_only = false) {
            auto get_graph = [&]() {
                auto gf             = new_graph_custom(65536);
                auto rc             = get_context();
                ggml_tensor* feats  = nullptr;
                ggml_tensor* output = vocos.forward(&rc, make_input(mel), &feats);
                ggml_build_forward_expand(gf, features_only ? feats : output);
                return gf;
            };
            return take_or_empty(GGMLRunner::compute(get_graph, n_threads, false));
        }
    };

    struct SampleOptions {
        int steps   = 32;
        float cfg   = 2.f;
        float sway  = -1.f;
        uint64_t seed = 0;
        const sd::Tensor<float>* noise = nullptr;  // [100, N] override for reference comparisons
        std::function<bool(int, int)> on_step;    // return false to cancel
    };

    inline std::vector<float> timesteps(int steps, float sway) {
        std::vector<float> t(size_t(steps) + 1);
        for (int i = 0; i <= steps; ++i) {
            const float v  = float(i) / float(steps);
            t[size_t(i)]   = v + sway * (std::cos(float(PI) / 2.f * v) - 1.f + v);
        }
        return t;
    }
}  // namespace IndicF5

#endif  // __SD_MODEL_TTS_INDICF5_HPP__
