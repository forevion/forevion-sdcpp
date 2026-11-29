#ifndef __SD_DGL_MODELS_SPEECH_MODEL_H__
#define __SD_DGL_MODELS_SPEECH_MODEL_H__

#include <string>
#include <vector>

#include "core/media.h"
#include "core/tensor.hpp"
#include "dgl/models/fwd.h"
#include "dgl/models/model_runtime.h"

namespace IndicF5 {
    class IndicF5Runner;
    class Vocab;
}

namespace IndicParler {
    class IndicParlerRunner;
}

class HFTokenizer;
class T5UniGramTokenizer;

namespace sd::dgl::models {
    struct SpeechOptions {
        int steps            = 32;
        float cfg            = 2.f;
        float sway           = -1.f;
        float speed          = 1.f;
        int64_t seed         = 0;
        bool postprocess     = true;  // drop silences over 1 s and normalize loudness to -20 dBFS
        const Tensor<float>* noise = nullptr;
        // Indic Parler-TTS sampling
        float temperature = 1.f;
        int top_k         = 50;
        bool greedy       = false;
        int max_steps     = 2610;
    };

    // Text to speech. IndicF5 (an F5-TTS DiT that infills mel frames after a reference clip, then Vocos)
    // clones a reference voice; Indic Parler-TTS speaks in a voice described in words.
    class SpeechModel final : public Model {
        ModelRuntime runtime_;
        std::shared_ptr<IndicF5::IndicF5Runner> runner_;
        std::shared_ptr<IndicF5::Vocab> vocab_;
        std::shared_ptr<IndicParler::IndicParlerRunner> parler_;
        std::shared_ptr<HFTokenizer> prompt_tokenizer_;
        std::shared_ptr<T5UniGramTokenizer> description_tokenizer_;

        bool refresh_weights() override { return runtime_.refresh_weights(); }
        bool attach_loras() override { return runtime_.attach_loras(); }
        bool build_variant(const Model& source, ModelLoader loader) override {
            return runtime_.build_variant(static_cast<const SpeechModel&>(source).runtime_, std::move(loader));
        }
        bool build_runners();
        IndicF5::IndicF5Runner& runner();
        IndicParler::IndicParlerRunner& parler();
        std::vector<float> parler_speak(const std::string& text, const std::string& description, const SpeechOptions& options);

    public:
        static constexpr int sample_rate = 24000;  // IndicF5

        SpeechModel(std::shared_ptr<ModelManager> manager, std::shared_ptr<SDBackendPool> backends);
        SDVersion version() const { return runtime_.version; }
        bool is_parler() const;
        int output_rate() const;
        bool init(ModelLoadParams params);
        // IndicF5: vocab.txt. Indic Parler-TTS: the spoken-text tokenizer.json.
        void load_vocab(const std::string& path);

        std::vector<int32_t> tokenize(const std::string& text) const;
        Tensor<float> mel(const sd::Audio& audio) const;
        Tensor<float> text_embed(const std::string& text, int64_t frames, bool drop);
        Tensor<float> predict(const Tensor<float>& x, const Tensor<float>& cond, const std::string& text, float t);
        // text: reference transcript followed by the new text; ref_mel covers ref_samples of audio.
        Tensor<float> generate(const std::string& text, const Tensor<float>& ref_mel, int64_t ref_samples, int64_t frames, const SpeechOptions& options);
        Tensor<float> vocode_features(const Tensor<float>& mel);
        std::vector<float> vocode(const Tensor<float>& mel);

        // Indic Parler-TTS stages
        std::vector<int32_t> description_tokens(const std::string& description) const;
        Tensor<float> describe(const std::string& description);
        Tensor<float> prompt_embed(const std::string& text);
        // Logits [1088, 9] after the BOS step, then after each [n, 9] row of `follow` codes.
        Tensor<float> parler_logits(const std::string& description, const std::string& text, const Tensor<float>* follow);
        // Audio codes [frames, 9] with the delay pattern reverted.
        Tensor<float> parler_codes(const std::string& description, const std::string& text, const SpeechOptions& options);
        Tensor<float> dac_latent(const Tensor<float>& codes);
        std::vector<float> dac_decode(const Tensor<float>& codes);

        // IndicF5 needs reference + reference_text; Indic Parler-TTS needs description.
        std::vector<float> speak(const std::string& text, const sd::Audio* reference, const std::string& reference_text,
                                 const std::string& description, const SpeechOptions& options);
    };
}

#endif  // __SD_DGL_MODELS_SPEECH_MODEL_H__
