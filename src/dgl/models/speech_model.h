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

namespace sd::dgl::models {
    struct SpeechOptions {
        int steps            = 32;
        float cfg            = 2.f;
        float sway           = -1.f;
        float speed          = 1.f;
        int64_t seed         = 0;
        bool postprocess     = true;  // drop silences over 1 s and normalize loudness to -20 dBFS
        const Tensor<float>* noise = nullptr;
    };

    // IndicF5 text to speech: an F5-TTS DiT that infills mel frames after a reference clip, then Vocos.
    class SpeechModel final : public Model {
        ModelRuntime runtime_;
        std::shared_ptr<IndicF5::IndicF5Runner> runner_;
        std::shared_ptr<IndicF5::Vocab> vocab_;

        bool refresh_weights() override { return runtime_.refresh_weights(); }
        bool attach_loras() override { return runtime_.attach_loras(); }
        bool build_variant(const Model& source, ModelLoader loader) override {
            return runtime_.build_variant(static_cast<const SpeechModel&>(source).runtime_, std::move(loader));
        }
        bool build_runners();
        IndicF5::IndicF5Runner& runner();

    public:
        static constexpr int sample_rate = 24000;

        SpeechModel(std::shared_ptr<ModelManager> manager, std::shared_ptr<SDBackendPool> backends);
        SDVersion version() const { return runtime_.version; }
        bool init(ModelLoadParams params);
        void load_vocab(const std::string& path);

        std::vector<int32_t> tokenize(const std::string& text) const;
        Tensor<float> mel(const sd::Audio& audio) const;
        Tensor<float> text_embed(const std::string& text, int64_t frames, bool drop);
        Tensor<float> predict(const Tensor<float>& x, const Tensor<float>& cond, const std::string& text, float t);
        // text: reference transcript followed by the new text; ref_mel covers ref_samples of audio.
        Tensor<float> generate(const std::string& text, const Tensor<float>& ref_mel, int64_t ref_samples, int64_t frames, const SpeechOptions& options);
        Tensor<float> vocode_features(const Tensor<float>& mel);
        std::vector<float> vocode(const Tensor<float>& mel);
        std::vector<float> speak(const std::string& text, const sd::Audio& reference, const std::string& reference_text, const SpeechOptions& options);
    };
}

#endif  // __SD_DGL_MODELS_SPEECH_MODEL_H__
