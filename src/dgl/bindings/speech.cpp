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

        Value audio_value(std::vector<float> samples, int rate) {
            if (samples.empty())
                throw std::runtime_error("speech synthesis produced no audio");
            sd::Audio view{uint32_t(rate), 1, uint64_t(samples.size()), samples.data()};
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

        models::SpeechOptions parler_options(Values& args) {
            models::SpeechOptions options;
            options.seed        = get_int(args, "seed");
            options.temperature = float(get_number(args, "temperature"));
            options.top_k       = int(get_int(args, "top_k"));
            options.greedy      = get_bool(args, "greedy");
            options.max_steps   = int(get_int(args, "max_steps"));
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
        return audio_value(ready.model.vocode(float_tensor(args, "mel")), ready.model.output_rate());
    }

    Value speech_speak(Values& args, RunState&) {
        ReadySpeechModel ready(args);
        auto options         = ready.model.is_parler() ? parler_options(args) : speech_options(args);
        options.speed        = float(get_number(args, "speed"));
        options.postprocess  = get_bool(args, "postprocess");
        ops::AudioReadResult storage;
        sd::Audio reference;
        const bool has_reference = args.count("ref_audio") && !ready.model.is_parler();
        if (has_reference)
            reference = reference_audio(args.at("ref_audio"), storage);
        return audio_value(ready.model.speak(get_string(args, "text"), has_reference ? &reference : nullptr, get_string(args, "ref_text"),
                                             get_string(args, "description"), options),
                           ready.model.output_rate());
    }

    Value speech_describe(Values& args, RunState&) {
        ReadySpeechModel ready(args);
        return tensor_value(ready.model.describe(get_string(args, "description")));
    }

    Value speech_prompt_embed(Values& args, RunState&) {
        ReadySpeechModel ready(args);
        return tensor_value(ready.model.prompt_embed(get_string(args, "text")));
    }

    Value speech_parler_logits(Values& args, RunState&) {
        ReadySpeechModel ready(args);
        const Tensor<float>* follow = args.count("codes") ? &float_tensor(args, "codes") : nullptr;
        return tensor_value(ready.model.parler_logits(get_string(args, "description"), get_string(args, "text"), follow));
    }

    Value speech_codes(Values& args, RunState&) {
        ReadySpeechModel ready(args);
        return tensor_value(ready.model.parler_codes(get_string(args, "description"), get_string(args, "text"), parler_options(args)));
    }

    Value speech_dac_latent(Values& args, RunState&) {
        ReadySpeechModel ready(args);
        return tensor_value(ready.model.dac_latent(float_tensor(args, "codes")));
    }

    Value speech_dac_decode(Values& args, RunState&) {
        ReadySpeechModel ready(args);
        return audio_value(ready.model.dac_decode(float_tensor(args, "codes")), ready.model.output_rate());
    }
}  // namespace sd::dgl
