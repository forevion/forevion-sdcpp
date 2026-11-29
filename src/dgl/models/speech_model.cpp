#include "dgl/models/speech_model.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>

#include "core/rng_mt19937.hpp"
#include "core/util.h"
#include "dgl/models/component_sources.h"
#include "dgl/run_events.h"
#include "model/tts/indic_parler.hpp"
#include "model/tts/indicf5.hpp"
#include "runtime/audio_processing.h"
#include "tokenizers/hf_tokenizer.h"
#include "tokenizers/t5_unigram_tokenizer.h"

namespace sd::dgl::models {
    namespace {
        size_t utf8_length(const std::string& text) { return text.size(); }

        bool ends_with(const std::string& text, const std::string& suffix) {
            return text.size() >= suffix.size() && text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
        }

        // Byte length of the last UTF-8 character.
        size_t last_char_bytes(const std::string& text) {
            size_t i = text.size();
            while (i > 0 && (static_cast<unsigned char>(text[i - 1]) & 0xC0) == 0x80)
                --i;
            return i == 0 ? 0 : text.size() - (i - 1);
        }

        std::string strip(const std::string& text) {
            const auto first = text.find_first_not_of(" \t\r\n");
            if (first == std::string::npos)
                return {};
            return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
        }

        // f5_tts chunk_text: split after ;:,.!? plus whitespace (or after full-width punctuation)
        // and pack sentences into chunks of at most max_bytes UTF-8 bytes.
        std::vector<std::string> chunk_text(const std::string& text, size_t max_bytes) {
            std::vector<std::string> sentences;
            std::string current;
            static const std::vector<std::string> wide = {"\xEF\xBC\x9B", "\xEF\xBC\x9A", "\xEF\xBC\x8C", "\xE3\x80\x82", "\xEF\xBC\x81", "\xEF\xBC\x9F"};
            for (size_t i = 0; i < text.size();) {
                bool split_wide = false;
                for (const auto& w : wide)
                    if (text.compare(i, w.size(), w) == 0) {
                        current += w;
                        i += w.size();
                        split_wide = true;
                        break;
                    }
                if (split_wide) {
                    sentences.push_back(current), current.clear();
                    continue;
                }
                const char c = text[i++];
                current += c;
                if (std::string(";:,.!?").find(c) != std::string::npos && i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) {
                    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i])))
                        ++i;
                    sentences.push_back(current), current.clear();
                }
            }
            sentences.push_back(current);

            std::vector<std::string> chunks;
            std::string chunk;
            for (const auto& sentence : sentences) {
                const std::string piece = !sentence.empty() && last_char_bytes(sentence) == 1 ? sentence + " " : sentence;
                if (utf8_length(chunk) + utf8_length(sentence) <= max_bytes) {
                    chunk += piece;
                } else {
                    if (!chunk.empty())
                        chunks.push_back(strip(chunk));
                    chunk = piece;
                }
            }
            if (!chunk.empty())
                chunks.push_back(strip(chunk));
            chunks.erase(std::remove_if(chunks.begin(), chunks.end(), [](const std::string& c) { return c.empty(); }), chunks.end());
            return chunks;
        }

        double rms(const float* x, size_t n) {
            double s = 0.0;
            for (size_t i = 0; i < n; ++i)
                s += double(x[i]) * double(x[i]);
            return n ? std::sqrt(s / double(n)) : 0.0;
        }

        double dbfs(const float* x, size_t n) {
            const double r = rms(x, n);
            return r > 0.0 ? 20.0 * std::log10(r) : -1e9;
        }

        // pydub-style edge trim: leading silence in 10 ms chunks, trailing silence per millisecond (-42 dBFS).
        std::vector<float> trim_edges(const std::vector<float>& wav, int rate) {
            const size_t ms = size_t(rate / 1000), chunk = ms * 10;
            size_t start = 0;
            while (start + chunk <= wav.size() && dbfs(wav.data() + start, chunk) < -42.0)
                start += chunk;
            size_t end = wav.size();
            while (end >= start + ms && dbfs(wav.data() + end - ms, ms) <= -42.0)
                end -= ms;
            return std::vector<float>(wav.begin() + std::ptrdiff_t(start), wav.begin() + std::ptrdiff_t(std::max(start, end)));
        }

        // Approximates pydub split_on_silence(min_silence_len=1000, silence_thresh=-50, keep_silence=500):
        // silent stretches of 1 s or more shrink to 500 ms at the edges and 1 s between speech.
        std::vector<float> drop_long_silences(const std::vector<float>& wav, int rate) {
            const size_t frame = size_t(rate / 100);
            const size_t count = wav.size() / frame;
            std::vector<bool> silent(count);
            for (size_t i = 0; i < count; ++i)
                silent[i] = dbfs(wav.data() + i * frame, frame) < -50.0;
            std::vector<float> out;
            size_t i = 0;
            while (i < count) {
                size_t j = i;
                while (j < count && silent[j] == silent[i])
                    ++j;
                const size_t a = i * frame, b = j == count ? wav.size() : j * frame;
                if (silent[i] && j - i >= 100) {
                    const size_t keep = frame * 50;
                    if (i > 0)
                        out.insert(out.end(), wav.begin() + std::ptrdiff_t(a), wav.begin() + std::ptrdiff_t(a + keep));
                    if (j < count)
                        out.insert(out.end(), wav.begin() + std::ptrdiff_t(b - keep), wav.begin() + std::ptrdiff_t(b));
                } else {
                    out.insert(out.end(), wav.begin() + std::ptrdiff_t(a), wav.begin() + std::ptrdiff_t(b));
                }
                i = j;
            }
            return out;
        }

        std::vector<float> to_mono_24k(const sd::Audio& audio) {
            if (audio.data == nullptr || audio.sample_count == 0 || audio.channels == 0 || audio.sample_rate == 0)
                throw std::runtime_error("reference audio is empty");
            auto mono = sd::audio::downmix_to_mono(audio.data, audio.sample_count, audio.channels);
            mono      = sd::audio::resample_audio(mono.data(), mono.size(), audio.sample_rate, SpeechModel::sample_rate);
            if (mono.empty())
                throw std::runtime_error("cannot resample the reference audio to 24 kHz");
            return mono;
        }
    }

    SpeechModel::SpeechModel(std::shared_ptr<ModelManager> manager, std::shared_ptr<SDBackendPool> backends)
        : Model(std::move(manager)),
          runtime_(*this, std::move(backends), ModelComponent::SpeechModel, SDBackendModule::DIFFUSION, [this] { return build_runners(); }) {}

    bool SpeechModel::init(ModelLoadParams params) {
        const auto path = params.path;
        if (!runtime_.init(std::move(params), load_component_catalog<ModelComponent::SpeechModel>))
            return false;
        const auto dir = std::filesystem::u8path(path).parent_path();
        if (is_parler()) {
            if (std::filesystem::exists(dir / "tokenizer.json"))
                load_vocab((dir / "tokenizer.json").u8string());
            return true;
        }
        // The vocabulary ships beside the checkpoint (checkpoints/vocab.txt in the IndicF5 repository).
        for (const auto& candidate : {dir / "vocab.txt", dir / "checkpoints" / "vocab.txt"})
            if (std::filesystem::exists(candidate)) {
                load_vocab(candidate.u8string());
                break;
            }
        return true;
    }

    bool SpeechModel::is_parler() const { return runtime_.version == VERSION_INDIC_PARLER; }

    int SpeechModel::output_rate() const { return is_parler() ? IndicParler::SAMPLE_RATE : sample_rate; }

    void SpeechModel::load_vocab(const std::string& path) {
        if (is_parler()) {
            auto tokenizer = std::make_shared<HFTokenizer>(path);
            if (parler_)
                tokenizer->validate_vocab_size(parler_->config.prompt_rows);
            prompt_tokenizer_ = std::move(tokenizer);
            return;
        }
        auto vocab = std::make_shared<IndicF5::Vocab>();
        if (!vocab->load(path))
            throw std::runtime_error("cannot read the IndicF5 vocabulary '" + path + "'");
        if (runner_ && int64_t(vocab->size()) + 1 != runner_->config.text_rows)
            throw std::runtime_error("vocabulary '" + path + "' has " + std::to_string(vocab->size()) + " entries, the checkpoint expects " +
                                     std::to_string(runner_->config.text_rows - 1));
        vocab_ = std::move(vocab);
    }

    bool SpeechModel::build_runners() {
        if (is_parler()) {
            parler_ = std::make_shared<IndicParler::IndicParlerRunner>(runtime_.backend_for(), model_weights->loader().get_tensor_storage_map(), model_weights);
            runtime_.configure_runner(*parler_);
            return runtime_.register_runner_params(runtime_.component, parler_);
        }
        runner_ = std::make_shared<IndicF5::IndicF5Runner>(runtime_.backend_for(), model_weights->loader().get_tensor_storage_map(), model_weights);
        runtime_.configure_runner(*runner_);
        return runtime_.register_runner_params(runtime_.component, runner_);
    }

    IndicF5::IndicF5Runner& SpeechModel::runner() {
        if (!runner_)
            throw std::runtime_error(is_parler() ? "this step needs an IndicF5 model; Indic Parler-TTS is loaded" : "speech model is not loaded");
        return *runner_;
    }

    IndicParler::IndicParlerRunner& SpeechModel::parler() {
        if (!parler_)
            throw std::runtime_error(runner_ ? "this step needs an Indic Parler-TTS model; IndicF5 is loaded" : "speech model is not loaded");
        return *parler_;
    }

    std::vector<int32_t> SpeechModel::tokenize(const std::string& text) const {
        if (is_parler()) {
            if (!prompt_tokenizer_)
                throw std::runtime_error("the speech model has no tokenizer: put tokenizer.json beside the checkpoint or pass vocab = \"...\"");
            std::vector<int> ids;
            std::string error;
            if (!prompt_tokenizer_->encode(text, ids, nullptr, &error))
                throw std::runtime_error("cannot tokenize the text: " + error);
            prompt_tokenizer_->pad_tokens(ids, nullptr, nullptr, 0, ids.size() + 2, true);
            return std::vector<int32_t>(ids.begin(), ids.end());
        }
        if (!vocab_)
            throw std::runtime_error("the speech model has no vocabulary: put vocab.txt beside the checkpoint or pass vocab = \"...\"");
        return vocab_->encode(text);
    }

    Tensor<float> SpeechModel::mel(const sd::Audio& audio) const {
        return IndicF5::log_mel(to_mono_24k(audio));
    }

    static std::vector<int32_t> frame_ids(const std::vector<int32_t>& tokens, int64_t frames) {
        std::vector<int32_t> ids(size_t(frames), 0);
        for (size_t i = 0; i < tokens.size() && int64_t(i) < frames; ++i)
            ids[i] = tokens[i] + 1;
        return ids;
    }

    Tensor<float> SpeechModel::text_embed(const std::string& text, int64_t frames, bool drop) {
        auto ids = frame_ids(tokenize(text), frames);
        if (drop)
            std::fill(ids.begin(), ids.end(), 0);
        return runner().text_embed(n_threads, ids, false);
    }

    static Tensor<float> batch_pair(const Tensor<float>& a, const Tensor<float>* b) {
        const int64_t c = a.shape()[0], n = a.shape()[1];
        Tensor<float> out({c, n, 2});
        std::copy(a.data(), a.data() + c * n, out.data());
        if (b)
            std::copy(b->data(), b->data() + c * n, out.data() + c * n);
        else
            std::fill(out.data() + c * n, out.data() + 2 * c * n, 0.f);
        return out;
    }

    Tensor<float> SpeechModel::predict(const Tensor<float>& x, const Tensor<float>& cond, const std::string& text, float t) {
        if (x.dim() < 2 || x.shape()[0] != IndicF5::N_MELS || cond.shape() != x.shape())
            throw std::runtime_error("speech predict expects x and cond as [100, frames] mels");
        const int64_t n = x.shape()[1];
        auto text_pair  = runner().text_embed(n_threads, frame_ids(tokenize(text), n), true);
        return runner_->predict(n_threads, batch_pair(x, &x), batch_pair(cond, nullptr), text_pair, t);
    }

    Tensor<float> SpeechModel::generate(const std::string& text, const Tensor<float>& ref_mel, int64_t ref_samples, int64_t frames, const SpeechOptions& options) {
        const int64_t cond_frames = ref_mel.shape()[1];
        frames                    = std::min<int64_t>(std::max(frames, cond_frames + 1), 4096);
        const int64_t ref_frames  = std::min<int64_t>(ref_samples / IndicF5::HOP, cond_frames);
        if (options.steps < 1 || options.steps > 256)
            throw std::runtime_error("speech steps must be in [1, 256]");

        Tensor<float> cond({IndicF5::N_MELS, frames});
        std::fill(cond.data(), cond.data() + cond.numel(), 0.f);
        std::copy(ref_mel.data(), ref_mel.data() + ref_mel.numel(), cond.data());

        Tensor<float> x({IndicF5::N_MELS, frames});
        if (options.noise) {
            if (options.noise->shape() != x.shape())
                throw std::runtime_error("speech noise must be [100, " + std::to_string(frames) + "]");
            std::copy(options.noise->data(), options.noise->data() + x.numel(), x.data());
        } else {
            MT19937RNG rng(uint64_t(options.seed));
            auto noise = rng.randn(uint32_t(x.numel()));
            std::copy(noise.begin(), noise.end(), x.data());
        }

        auto text_pair  = runner().text_embed(n_threads, frame_ids(tokenize(text), frames), true);
        auto cond_pair  = batch_pair(cond, nullptr);
        const auto ts   = IndicF5::timesteps(options.steps, options.sway);
        const int64_t m = IndicF5::N_MELS * frames;
        for (int i = 0; i < options.steps; ++i) {
            check_run_cancelled();
            auto v        = runner_->predict(n_threads, batch_pair(x, &x), cond_pair, text_pair, ts[size_t(i)]);
            const float h = ts[size_t(i) + 1] - ts[size_t(i)];
            const float* p = v.data();
            const float* u = v.data() + m;
            for (int64_t k = 0; k < m; ++k)
                x.data()[k] += h * (p[k] + (p[k] - u[k]) * options.cfg);
            report_run_frames("speech", i + 1, options.steps);
        }
        for (int64_t k = 0; k < IndicF5::N_MELS * cond_frames; ++k)
            x.data()[k] = ref_mel.data()[k];

        Tensor<float> generated({IndicF5::N_MELS, frames - ref_frames});
        std::copy(x.data() + IndicF5::N_MELS * ref_frames, x.data() + m, generated.data());
        return generated;
    }

    Tensor<float> SpeechModel::vocode_features(const Tensor<float>& mel) {
        return runner().vocos_head(n_threads, mel, true);
    }

    std::vector<float> SpeechModel::vocode(const Tensor<float>& mel) {
        if (mel.dim() < 2 || mel.shape()[0] != IndicF5::N_MELS || mel.shape()[1] < 2)
            throw std::runtime_error("vocoder input must be a [100, frames] mel with at least two frames");
        report_run_progress("vocoder");
        return IndicF5::istft_head(runner().vocos_head(n_threads, mel));
    }

    std::vector<int32_t> SpeechModel::description_tokens(const std::string& description) const {
        if (!description_tokenizer_)
            const_cast<SpeechModel*>(this)->description_tokenizer_ = std::make_shared<T5UniGramTokenizer>();
        std::vector<int> ids;
        if (!description_tokenizer_->encode(description, ids))
            throw std::runtime_error("cannot tokenize the voice description");
        if (ids.empty() || ids.back() != 1)
            ids.push_back(1);
        return std::vector<int32_t>(ids.begin(), ids.end());
    }

    Tensor<float> SpeechModel::describe(const std::string& description) {
        if (strip(description).empty())
            throw std::runtime_error("the voice description is empty");
        return parler().encode(n_threads, description_tokens(description));
    }

    Tensor<float> SpeechModel::prompt_embed(const std::string& text) {
        return parler().prompt_embed(n_threads, tokenize(text));
    }

    static sd::Tensor<int32_t> code_rows(const Tensor<float>& codes) {
        if (codes.dim() < 2 || codes.shape()[1] != IndicParler::CODEBOOKS)
            throw std::runtime_error("audio codes must be a [frames, 9] tensor");
        sd::Tensor<int32_t> out({codes.shape()[0], IndicParler::CODEBOOKS});
        for (int64_t i = 0; i < out.numel(); ++i) {
            const float v = codes.data()[i];
            if (!(v >= 0.f && v <= float(IndicParler::BOS)))
                throw std::runtime_error("audio code out of range: " + std::to_string(v));
            out.data()[i] = int32_t(v);
        }
        return out;
    }

    Tensor<float> SpeechModel::parler_logits(const std::string& description, const std::string& text, const Tensor<float>* follow) {
        auto& model        = parler();
        const auto encoder = describe(description);
        const auto prompt  = prompt_embed(text);
        sd::Tensor<int32_t> bos({1, IndicParler::CODEBOOKS});
        std::fill(bos.data(), bos.data() + bos.numel(), IndicParler::BOS);
        model.reset_cache();
        auto logits = model.step(IndicParler::step_threads(n_threads), bos, encoder, &prompt);
        if (follow) {
            const auto rows = code_rows(*follow);
            const int64_t n = rows.shape()[0];
            for (int64_t i = 0; i < n && !logits.empty(); ++i) {
                sd::Tensor<int32_t> one({1, IndicParler::CODEBOOKS});
                for (int k = 0; k < IndicParler::CODEBOOKS; ++k)
                    one.data()[k] = rows.data()[k * n + i];
                logits = model.step(IndicParler::step_threads(n_threads), one, encoder, nullptr);
            }
        }
        model.reset_cache();
        if (logits.empty())
            throw std::runtime_error("Parler-TTS decoder step failed");
        return logits;
    }

    Tensor<float> SpeechModel::parler_codes(const std::string& description, const std::string& text, const SpeechOptions& options) {
        auto& model        = parler();
        const auto encoder = describe(description);
        const auto prompt  = prompt_embed(text);
        IndicParler::SampleOptions sample;
        sample.greedy      = options.greedy;
        sample.temperature = options.temperature;
        sample.top_k       = options.top_k;
        sample.seed        = uint64_t(options.seed);
        sample.max_steps   = options.max_steps;
        sample.on_step     = [&](int step) {
            check_run_cancelled();
            if (step % 25 == 0)
                report_run_frames("speech", step, sample.max_steps);
            return true;
        };
        const auto codes = IndicParler::generate_codes(model, IndicParler::step_threads(n_threads), encoder, prompt, sample);
        model.reset_cache();
        Tensor<float> out({codes.shape()[0], IndicParler::CODEBOOKS});
        for (int64_t i = 0; i < out.numel(); ++i)
            out.data()[i] = float(codes.data()[i]);
        return out;
    }

    Tensor<float> SpeechModel::dac_latent(const Tensor<float>& codes) {
        return parler().latent(n_threads, code_rows(codes));
    }

    std::vector<float> SpeechModel::dac_decode(const Tensor<float>& codes) {
        const auto rows = code_rows(codes);
        if (rows.shape()[0] == 0)
            return {};
        report_run_progress("vocoder");
        return parler().decode_audio(n_threads, rows);
    }

    static std::vector<float> normalize_loudness(std::vector<float> out, int rate) {
        out             = drop_long_silences(out, rate);
        const double db = dbfs(out.data(), out.size());
        if (db > -200.0) {
            const float gain = float(std::pow(10.0, (-20.0 - db) / 20.0));
            for (auto& s : out)
                s = std::clamp(s * gain, -1.f, 1.f);
        }
        return out;
    }

    // Sentences are packed into chunks of at most 400 UTF-8 bytes (about 130 Tamil letters) so each
    // generation stays well inside the decoder's 30 s window.
    std::vector<float> SpeechModel::parler_speak(const std::string& text, const std::string& description, const SpeechOptions& options) {
        if (strip(description).empty())
            throw std::runtime_error("Indic Parler-TTS needs a voice description, for example \"A female speaker speaks clearly at a moderate pace. The recording is very clear.\"");
        const auto chunks = chunk_text(text, 400);
        std::vector<float> out;
        const size_t gap = size_t(IndicParler::SAMPLE_RATE / 5);
        for (size_t c = 0; c < chunks.size(); ++c) {
            auto options_c = options;
            options_c.seed = options.seed + int64_t(c);
            auto wave      = dac_decode(parler_codes(description, chunks[c], options_c));
            if (!out.empty() && !wave.empty())
                out.insert(out.end(), gap, 0.f);
            out.insert(out.end(), wave.begin(), wave.end());
        }
        if (out.empty())
            throw std::runtime_error("Indic Parler-TTS produced no audio frames");
        return options.postprocess ? normalize_loudness(std::move(out), IndicParler::SAMPLE_RATE) : out;
    }

    std::vector<float> SpeechModel::speak(const std::string& text, const sd::Audio* reference_audio, const std::string& reference_text,
                                          const std::string& description, const SpeechOptions& options) {
        if (strip(text).empty())
            throw std::runtime_error("text to speak is empty");
        if (is_parler())
            return parler_speak(text, description, options);
        if (!reference_audio)
            throw std::runtime_error("IndicF5 needs a reference clip (ref_audio) of the voice to speak in");
        const auto& reference = *reference_audio;
        if (strip(reference_text).empty())
            throw std::runtime_error("the reference transcript is required (the words spoken in the reference audio)");
        if (!(options.speed > 0.f))
            throw std::runtime_error("speech speed must be positive");

        auto ref = to_mono_24k(reference);
        if (ref.size() > size_t(15 * sample_rate))
            ref.resize(size_t(15 * sample_rate));
        ref = trim_edges(ref, sample_rate);
        ref.insert(ref.end(), size_t(sample_rate / 20), 0.f);
        if (ref.size() <= size_t(IndicF5::N_FFT))
            throw std::runtime_error("reference audio is too short after trimming silence");

        const double ref_rms = rms(ref.data(), ref.size());
        if (ref_rms < 0.1 && ref_rms > 0.0)
            for (auto& s : ref)
                s = float(s * 0.1 / ref_rms);

        std::string ref_text = reference_text;
        if (!ends_with(ref_text, ". ") && !ends_with(ref_text, "\xE3\x80\x82"))
            ref_text += ends_with(ref_text, ".") ? " " : ". ";
        const double ref_seconds = double(ref.size()) / sample_rate;
        const auto max_bytes     = size_t(std::max(1.0, double(utf8_length(ref_text)) / ref_seconds * (25.0 - ref_seconds)));
        const auto chunks        = chunk_text(text, max_bytes);
        if (last_char_bytes(ref_text) == 1)
            ref_text += " ";

        const auto ref_mel       = IndicF5::log_mel(ref);
        const int64_t ref_frames = int64_t(ref.size()) / IndicF5::HOP;
        std::vector<float> out;
        for (size_t c = 0; c < chunks.size(); ++c) {
            const auto& chunk = chunks[c];
            const auto frames = ref_frames + int64_t(double(ref_frames) / double(utf8_length(ref_text)) * double(utf8_length(chunk)) / options.speed);
            auto mel          = generate(ref_text + chunk, ref_mel, int64_t(ref.size()), frames, options);
            auto wave         = vocode(mel);
            if (ref_rms < 0.1 && ref_rms > 0.0)
                for (auto& s : wave)
                    s = float(s * ref_rms / 0.1);
            const size_t fade = std::min({size_t(0.15 * sample_rate), out.size(), wave.size()});
            if (fade == 0) {
                out.insert(out.end(), wave.begin(), wave.end());
                continue;
            }
            const size_t base = out.size() - fade;
            for (size_t i = 0; i < fade; ++i) {
                const float w = fade > 1 ? float(i) / float(fade - 1) : 1.f;
                out[base + i] = out[base + i] * (1.f - w) + wave[i] * w;
            }
            out.insert(out.end(), wave.begin() + std::ptrdiff_t(fade), wave.end());
        }
        if (options.postprocess && !out.empty())
            out = normalize_loudness(std::move(out), sample_rate);
        return out;
    }
}  // namespace sd::dgl::models
