#include "speech.h"

#include <sstream>

#include "json.hpp"

static std::string literal(const std::string& value) {
    return nlohmann::json(value).dump();
}

std::string speech_dgl_source(const SpeechRequest& request) {
    std::ostringstream source;
    source << "# version: 0.0.0\n"
           << "fn main() {\n"
           << "    model = tts::load(" << literal(request.model_path) << ")\n";
    if (request.ref_audio_path.empty()) {
        source << "    speech = tts::speak(model, " << literal(request.text) << ", description = " << literal(request.description)
               << ", temperature = " << request.temperature << ", seed = " << request.seed
               << ", postprocess = " << (request.postprocess ? "true" : "false") << ", vocab = " << literal(request.vocab_path) << ")\n";
    } else {
        source << "    reference = audio::load(" << literal(request.ref_audio_path) << ")\n"
               << "    speech = tts::speak(model, " << literal(request.text) << ", ref_audio = reference, ref_text = " << literal(request.ref_text)
               << ", steps = " << request.steps << ", cfg = " << request.cfg << ", speed = " << request.speed
               << ", seed = " << request.seed << ", postprocess = " << (request.postprocess ? "true" : "false")
               << ", vocab = " << literal(request.vocab_path) << ")\n";
    }
    if (!request.output_path.empty())
        source << "    audio::save(" << literal(request.output_path) << ", speech, format = \"pcm16\")\n";
    source << "    return speech\n"
           << "}\n";
    return source.str();
}
