#include "model_definition.h"

// IndicF5 and Indic Parler-TTS are text-to-speech checkpoints; they load as speech model components, not diffusion pipelines.
const std::vector<ModelDefinition>& indicf5_definitions() {
    static const std::vector<ModelDefinition> definitions = [] {
        ModelDefinition f5;
        f5.version = VERSION_INDICF5;
        f5.name    = "IndicF5";
        f5.id      = "indicf5";
        ModelDefinition parler;
        parler.version = VERSION_INDIC_PARLER;
        parler.name    = "Indic Parler-TTS";
        parler.id      = "indic_parler_tts";
        return std::vector<ModelDefinition>{std::move(f5), std::move(parler)};
    }();
    return definitions;
}
