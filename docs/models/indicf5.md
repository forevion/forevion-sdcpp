# IndicF5

IndicF5 ([ai4bharat/IndicF5](https://huggingface.co/ai4bharat/IndicF5), MIT) is a text-to-speech
model for 11 Indian languages: Assamese, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi,
Odia, Punjabi, Tamil and Telugu. It speaks new text in the voice of a short reference clip,
given the clip's transcript. Output is 24 kHz mono speech.

The checkpoint is F5-TTS Base: a 22-block flow-matching DiT (dim 1024, 16 heads) over 100-bin
log-mels, with a ConvNeXt-V2 character encoder. The new text is infilled after the reference
clip's mel frames with 32 Euler steps (sway sampling, classifier-free guidance 2). The Vocos
vocoder (ConvNeXt + iSTFT) is bundled in the same file. The implementation follows the
`f5_tts` copy in the [IndicF5 repository](https://github.com/AI4Bharat/IndicF5), which differs
from current F5-TTS releases: text padding is not masked, and the rotary embedding covers only
the first attention head.

**Terms of use:** clone only voices you have explicit permission to use.

## Model files

The Hugging Face repository is gated: sign in, accept the terms on the model page, then
download the files yourself.

| Component | Weights | CLI option / DGL loader | Requirement |
| --- | --- | --- | --- |
| DiT and Vocos vocoder | `model.safetensors` (1.4 GB fp32) | `--model` / `tts::load` | Required |
| Character vocabulary | `checkpoints/vocab.txt` | found beside the model or in its `checkpoints` folder; `--speech-vocab` / `vocab =` to override | Required |
| Example reference clips | `prompts/*.wav` | `--ref-audio` / `audio::load` | Optional |

### Reference voices

The voice comes only from the reference clip; the text prompt does not change it. sd-server
ships two Tamil voices from [Google FLEURS](https://huggingface.co/datasets/google/fleurs)
(CC-BY-4.0) in `voices/` next to the executable, a female and a male read-speech clip with
their transcripts ([details](../../examples/server/voices/README.md)). Add your own as a WAV
plus a `.txt` transcript of the same name in `models/speech_models/voices/`.

For the Web UI, put both files in `models/speech_models/indicf5/` (the **IndicF5** entry
on the **Models** page lists them and links to the model page).

## Usage

### Web UI

Start the server as described in the [Web UI guide](../../examples/server/README.md). When an
IndicF5 checkpoint is in `models/speech_models/`, **Create** offers **Text → speech** with any
model selected. Pick a **Voice** (the built-in Tamil voices, your folder voices, or **My own
clip…** to upload a clip in any format the browser decodes and type its exact transcript),
type the text to speak and click **Generate**. The result plays in Create and
in the **Gallery**; **Reuse** restores the text, clip and transcript.

### DGL

| Task | Script |
| --- | --- |
| Tamil speech from a reference clip | [indicf5-tamil-speech.dgl](../dgl/indicf5/indicf5-tamil-speech.dgl) |

```powershell
.\bin\Release\sd-cli.exe -M dgl --script ..\docs\dgl\indicf5\indicf5-tamil-speech.dgl
```

```bash
./bin/sd-cli -M dgl --script ../docs/dgl/indicf5/indicf5-tamil-speech.dgl
```

`tts::speak` runs the whole pipeline. `tts::mel`, `tts::text_embed`, `tts::predict`,
`tts::generate` and `tts::vocode` expose the stages; see the
[built-in catalog](../dgl-builtins.md).

### Legacy CLI

`-M speech` renders the same program from command-line options and writes a PCM16 WAV.

```powershell
.\bin\Release\sd-cli.exe -M speech `
    --model ..\models\speech_models\indicf5\model.safetensors `
    --ref-audio ..\models\speech_models\indicf5\prompts\PAN_F_HAPPY_00001.wav `
    --ref-text "ਭਹੰਪੀ ਵਿੱਚ ਸਮਾਰਕਾਂ ਦੇ ਭਵਨ ਨਿਰਮਾਣ ਕਲਾ ਦੇ ਵੇਰਵੇ ਗੁੰਝਲਦਾਰ ਅਤੇ ਹੈਰਾਨ ਕਰਨ ਵਾਲੇ ਹਨ, ਜੋ ਮੈਨੂੰ ਖੁਸ਼ ਕਰਦੇ  ਹਨ।" `
    --prompt "வணக்கம்! இன்று வானிலை மிகவும் அழகாக இருக்கிறது." `
    --steps 32 --cfg-scale 2 --speech-speed 1.0 `
    --output tamil.wav --seed 42
```

```bash
./bin/sd-cli -M speech \
    --model ../models/speech_models/indicf5/model.safetensors \
    --ref-audio ../models/speech_models/indicf5/prompts/PAN_F_HAPPY_00001.wav \
    --ref-text "ਭਹੰਪੀ ਵਿੱਚ ਸਮਾਰਕਾਂ ਦੇ ਭਵਨ ਨਿਰਮਾਣ ਕਲਾ ਦੇ ਵੇਰਵੇ ਗੁੰਝਲਦਾਰ ਅਤੇ ਹੈਰਾਨ ਕਰਨ ਵਾਲੇ ਹਨ, ਜੋ ਮੈਨੂੰ ਖੁਸ਼ ਕਰਦੇ  ਹਨ।" \
    --prompt "வணக்கம்! இன்று வானிலை மிகவும் அழகாக இருக்கிறது." \
    --steps 32 --cfg-scale 2 --speech-speed 1.0 \
    --output tamil.wav --seed 42
```

### API

`POST /sdcpp/v1/speech` queues a job; see the [server API](../../examples/server/api.md#post-sdcppv1speech).

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--steps` / `steps` | 32 | Euler steps; 16 is about twice as fast with some loss in clarity |
| `--cfg-scale` / `cfg` | 2 | Guidance strength |
| `--speech-speed` / `speed` | 1.0 | Speaking rate; the output length is estimated from the reference clip's rate |
| `--seed` / `seed` | 0 | Noise seed |
| `--speech-raw` / `postprocess = false` | off | Keep silences over 1 s and skip the -20 dBFS loudness normalization |

## Notes and limitations

- With the built-in Tamil voices, 32 steps took 39 s (female) and 47 s (male) for 6–7 s of
  speech.
- The reference clip is mixed to mono, resampled to 24 kHz, cut at 15 s and trimmed of edge
  silence. The transcript must match it word for word; mismatches show up as skipped or
  repeated words.
- Characters missing from the vocabulary are read as a space. Long text is split at
  punctuation into chunks that fit the reference clip's length, and the chunks are joined
  with a 0.15 s cross-fade.
- On a Ryzen 9 9950X (16 cores, CPU only), 32 steps for about 6 s of speech take about 48 s
  (16 steps: 20 s for a short sentence). The model uses about 1.4 GB of weights.
- Each stage matches the PyTorch reference to 1e-5 relative (mel, text embedding, Vocos), with
  one DiT step at 3e-4. After 32 guided steps the mel differs by 2.7%, from float accumulation;
  the audio is otherwise the same.
