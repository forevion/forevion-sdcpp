#ifndef __SD_DGL_BINDINGS_SPEECH_H__
#define __SD_DGL_BINDINGS_SPEECH_H__

#include "dgl/value.h"

namespace sd::dgl {
    struct RunState;

    Value speech_mel(Values& args, RunState&);
    Value speech_text_embed(Values& args, RunState&);
    Value speech_predict(Values& args, RunState&);
    Value speech_generate(Values& args, RunState&);
    Value speech_vocos_features(Values& args, RunState&);
    Value speech_vocode(Values& args, RunState&);
    Value speech_speak(Values& args, RunState&);
    Value speech_describe(Values& args, RunState&);
    Value speech_prompt_embed(Values& args, RunState&);
    Value speech_parler_logits(Values& args, RunState&);
    Value speech_codes(Values& args, RunState&);
    Value speech_dac_latent(Values& args, RunState&);
    Value speech_dac_decode(Values& args, RunState&);
}  // namespace sd::dgl

#endif  // __SD_DGL_BINDINGS_SPEECH_H__
