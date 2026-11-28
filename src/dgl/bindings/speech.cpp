#include "dgl/bindings/speech.h"

#include "dgl/bindings/arguments.h"
#include "dgl/bindings/audio.h"
#include "dgl/bindings/values.h"
#include "dgl/models/speech_model.h"

namespace sd::dgl {
    namespace {
        struct ReadySpeechModel {
            models::SpeechModel& model;
            models::Model::ExecutionScope scope;
            explicit ReadySpeechModel(Values& args)
                : model(*object<models::SpeechModel>(args, "model")), scope(model) {
                if (const auto vocab = get_string(args, "vocab"); !vocab.empty())
                    model.load_vocab(vocab);
                scope.require_ready();
            }
        };

        sd::Audio reference_audio(const Value& value, ops::AudioReadResult& storage) {
            storage = read_audio_dict(value);
            return ops::audio_view(*storage.samples, storage.sample_rate);
        }

        Value audio_value(std::vector<float> samples) {
            if (samples.empty())
                throw std::runtime_error("speech synthesis produced no audio");
            sd::Audio view{uint32_t(models::SpeechModel::sample_rate), 1, uint64_t(samples.size()), samples.data()};
            return audio_result(ops::copy_audio(view));
        }

        models::SpeechOptions speech_options(Values& args) {
            models::SpeechOptions options;
            options.steps = int(get_int(args, "steps"));
            options.cfg   = float(get_number(args, "cfg"));
            options.sway  = float(get_number(args, "sway"));
            options.seed  = get_int(args, "seed");
            if (args.count("noise"))
                options.noise = &float_tensor(args, "noise");
            return options;
        }
    }

    Value speech_mel(Values& args, RunState&) {
        ReadySpeechModel ready(args);
        ops::AudioReadResult storage;
        return tensor_value(ready.model.mel(reference_audio(args.at("audio"), storage)));
    }

    Value speech_text_embed(Values& args, RunState&) {
        ReadySpeechModel ready(args);
        return tensor_value(ready.model.text_embed(get_string(args, "text"), get_int(args, "frames"), get_bool(args, "drop")));
    }

    Value speech_predict(Values& args, RunState&) {
        ReadySpeechModel ready(args);
        return tensor_value(ready.model.predict(float_tensor(args, "x"), float_tensor(args, "cond"), get_string(args, "text"), float(get_number(args, "t"))));
    }

    Value speech_generate(Values& args, RunState&) {
        ReadySpeechModel ready(args);
        return tensor_value(ready.model.generate(get_string(args, "text"), float_tensor(args, "ref_mel"), get_int(args, "ref_samples"),
                                                 get_int(args, "frames"), speech_options(args)));
    }

    Value speech_vocos_features(Values& args, RunState&) {
        ReadySpeechModel ready(args);
        return tensor_value(ready.model.vocode_features(float_tensor(args, "mel")));
    }

    Value speech_vocode(Values& args, RunState&) {
        ReadySpeechModel ready(args);
        return audio_value(ready.model.vocode(float_tensor(args, "mel")));
    }

    Value speech_speak(Values& args, RunState&) {
        ReadySpeechModel ready(args);
        auto options        = speech_options(args);
        options.speed       = float(get_number(args, "speed"));
        options.postprocess = get_bool(args, "postprocess");
        ops::AudioReadResult storage;
        const auto reference = reference_audio(args.at("ref_audio"), storage);
        return audio_value(ready.model.speak(get_string(args, "text"), reference, get_string(args, "ref_text"), options));
    }
}  // namespace sd::dgl
