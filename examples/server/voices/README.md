# Built-in reference voices

Reference clips for the Studio's **Text → speech** task (IndicF5). `voices.json` lists each
clip with its exact transcript; the build copies this folder next to `sd-server`.

| Voice | Clip | Source | License |
| --- | --- | --- | --- |
| Tamil female | `ta-female-1.wav` (7.1 s) | [Google FLEURS](https://huggingface.co/datasets/google/fleurs), `ta_in` dev, `262589605644659320.wav` | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| Tamil male | `ta-male-1.wav` (6.7 s) | [Google FLEURS](https://huggingface.co/datasets/google/fleurs), `ta_in` dev, `3970193737736406096.wav` | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |

The clips were converted from 32-bit float to 16-bit PCM WAV (16 kHz mono) and peak-normalized
to 0.9; the audio is otherwise unchanged. FLEURS: Conneau et al., "FLEURS: Few-shot Learning
Evaluation of Universal Representations of Speech", 2022.

To add your own voice, put a WAV clip and a `.txt` file with the same name holding its exact
transcript in `models/speech_models/voices/`. Use only voices you have permission to clone.
