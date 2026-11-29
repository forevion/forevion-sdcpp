#include "model_definition.h"

// IndicF5 is a text-to-speech checkpoint; it loads as a speech model component, not a diffusion pipeline.
const std::vector<ModelDefinition>& indicf5_definitions() {
    static const std::vector<ModelDefinition> definitions = [] {
        ModelDefinition definition;
        definition.version = VERSION_INDICF5;
        definition.name    = "IndicF5";
        definition.id      = "indicf5";
        return std::vector<ModelDefinition>{std::move(definition)};
    }();
    return definitions;
}
