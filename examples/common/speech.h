#ifndef __EXAMPLES_COMMON_SPEECH_H__
#define __EXAMPLES_COMMON_SPEECH_H__

#include <cstdint>
#include <string>

// Inputs of a text-to-speech run, rendered as a DGL program over the tts:: built-ins.
// IndicF5 clones the voice of ref_audio_path (with its transcript); Indic Parler-TTS speaks in
// the voice of `description` and uses no reference clip.
struct SpeechRequest {
    std::string model_path;
    std::string vocab_path;  // empty: vocab.txt / tokenizer.json beside the model
    std::string text;
    std::string ref_audio_path;
    std::string ref_text;
    std::string description;
    std::string output_path;  // PCM16 WAV (24 kHz IndicF5, 44.1 kHz Parler); empty: only return the audio
    float temperature = 1.f;
    int steps        = 32;
    float cfg        = 2.f;
    float speed      = 1.f;
    int64_t seed     = 0;
    bool postprocess = true;
};

std::string speech_dgl_source(const SpeechRequest& request);

#endif  // __EXAMPLES_COMMON_SPEECH_H__
