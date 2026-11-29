#ifndef __EXAMPLES_COMMON_SPEECH_H__
#define __EXAMPLES_COMMON_SPEECH_H__

#include <cstdint>
#include <string>

// Inputs of an IndicF5 text-to-speech run, rendered as a DGL program over the tts:: built-ins.
struct SpeechRequest {
    std::string model_path;
    std::string vocab_path;  // empty: vocab.txt beside the model or in its checkpoints/ folder
    std::string text;
    std::string ref_audio_path;
    std::string ref_text;
    std::string output_path;  // 24 kHz PCM16 WAV; empty: only return the audio from main()
    int steps        = 32;
    float cfg        = 2.f;
    float speed      = 1.f;
    int64_t seed     = 0;
    bool postprocess = true;
};

std::string speech_dgl_source(const SpeechRequest& request);

#endif  // __EXAMPLES_COMMON_SPEECH_H__
