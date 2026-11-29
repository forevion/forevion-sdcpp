# Indic Parler-TTS

Indic Parler-TTS ([ai4bharat/indic-parler-tts](https://huggingface.co/ai4bharat/indic-parler-tts),
Apache-2.0) speaks text in a voice described in words, for example "An elderly man speaks
slowly in a deep voice" or "A young girl speaks cheerfully". It officially covers 20 Indian
languages and English: Assamese, Bengali, Bodo, Dogri, English, Gujarati, Hindi, Kannada,
Konkani, Maithili, Malayalam, Manipuri, Marathi, Nepali, Odia, Sanskrit, Santali, Sindhi, Tamil,
Telugu and Urdu. Output is 44.1 kHz mono speech. No reference clip is needed; for cloning a
recorded voice, use [IndicF5](indicf5.md).

The checkpoint (0.94B parameters, fp32) bundles three parts:

- a Flan-T5-large encoder (24 layers) that reads the voice description, tokenized with the
  built-in T5 SentencePiece vocabulary;
- a 24-layer decoder (dim 1024, 16 heads, cross-attention to the description) that predicts
  9 DAC codebooks. The text to speak is tokenized with the model's own `tokenizer.json`
  (90,714-token BPE with byte fallback), embedded and prepended to the decoder input. Each
  codebook is delayed by one step against the previous one, and codebook `k` may end only
  after codebooks before it have. Sampling is top-k 50 at temperature 1, as in the model's
  `generation_config.json`, for at most 2,610 steps (about 30 s);
- the 44.1 kHz DAC decoder (Snake activations, transposed convolutions, 512 samples per code
  frame).

## Model files

The Hugging Face repository is gated: sign in, accept the terms on the model page, then
download the files yourself.

| Component | Weights | CLI option / DGL loader | Requirement |
| --- | --- | --- | --- |
| Description encoder, decoder and DAC | `model.safetensors` (3.75 GB fp32) | `--model` / `tts::load` | Required |
| Text tokenizer | `tokenizer.json` | found beside the model; `--speech-vocab` / `vocab =` to override | Required |

For the Web UI, put both files in `models/speech_models/indic-parler-tts/` (the
**Indic Parler-TTS** entry on the **Models** page lists them and links to the model page).

### Describing the voice

Write the description in English, whatever the language of the text. Mention who speaks
(gender, age), the pitch, the pace, how expressive the speech is, and the recording quality:
"very clear", "close-sounding" or "very high quality" give clean audio, while "noisy" or
"distant" add background noise. The model was also trained on named speakers; for Tamil the
model card recommends "Jaya" (also "Kavitha"), for example "Jaya speaks at a moderate pace
with a clear voice."

## Usage

### Web UI

Start the server as described in the [Web UI guide](../../examples/server/README.md). With the
files in `models/speech_models/indic-parler-tts/`, **Create** offers **Text → speech**. When
more than one speech model is installed, pick **Indic Parler-TTS** under **Speech model**; the
**Voice description** box then replaces the voice picker and reference clip. Type the text to
speak and click **Generate**. The result plays in Create and in the **Gallery**; **Reuse**
restores the text and description.

### DGL

| Task | Script |
| --- | --- |
| Tamil sentence in an old man's and a child's voice | [indic-parler-tts-tamil-voices.dgl](../dgl/indic_parler_tts/indic-parler-tts-tamil-voices.dgl) |

```powershell
.\bin\Release\sd-cli.exe -M dgl --script ..\docs\dgl\indic_parler_tts\indic-parler-tts-tamil-voices.dgl
```

```bash
./bin/sd-cli -M dgl --script ../docs/dgl/indic_parler_tts/indic-parler-tts-tamil-voices.dgl
```

`tts::speak` with `description =` runs the whole pipeline. `tts::describe`,
`tts::prompt_embed`, `tts::parler_logits`, `tts::codes`, `tts::dac_latent` and
`tts::dac_decode` expose the stages; see the [built-in catalog](../dgl-builtins.md).

### Legacy CLI

`-M speech` with `--voice-description` (and no `--ref-audio`) renders the same program and
writes a PCM16 WAV.

```powershell
.\bin\Release\sd-cli.exe -M speech `
    --model ..\models\speech_models\indic-parler-tts\model.safetensors `
    --voice-description "An elderly man speaks slowly in a deep voice. The recording is very clear and close-sounding." `
    --prompt "வணக்கம்! இன்று வானிலை மிகவும் அழகாக இருக்கிறது." `
    --output tamil.wav --seed 7
```

```bash
./bin/sd-cli -M speech \
    --model ../models/speech_models/indic-parler-tts/model.safetensors \
    --voice-description "An elderly man speaks slowly in a deep voice. The recording is very clear and close-sounding." \
    --prompt "வணக்கம்! இன்று வானிலை மிகவும் அழகாக இருக்கிறது." \
    --output tamil.wav --seed 7
```

### API

`POST /sdcpp/v1/speech` with `description` queues a job; see the
[server API](../../examples/server/api.md#post-sdcppv1speech).

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--voice-description` / `description` | required | The voice in words |
| `--speech-temperature` / `temperature` | 1.0 | Sampling temperature; lower is steadier, higher more varied |
| `top_k` (DGL) | 50 | Codes sampled from the 50 most likely per codebook; 0 uses all |
| `--seed` / `seed` | 0 | Sampling seed; the same seed and inputs give the same audio |
| `--speech-raw` / `postprocess = false` | off | Keep silences over 1 s and skip the -20 dBFS loudness normalization |
| `greedy`, `max_steps` (DGL) | false, 2610 | Greedy decoding and the step limit, for reference checks |

## Notes and limitations

- Long text is split after sentence punctuation into chunks of at most 400 UTF-8 bytes (about
  130 Tamil letters), each generated with seed + chunk index and joined with 0.2 s of silence.
  The voice can drift a little between chunks.
- On a Ryzen 9 9950X (16 cores, CPU only), the decoder makes 86 steps per second of audio.
  A short sentence (3 s) took about 20 s and a two-sentence Tamil passage (9.4 s of speech)
  65 s, model loading included. The autoregressive steps use at most 4 threads: their graphs
  are many small nodes, and 200 steps took 22.7 s with 16 threads but 12.8 s with 4.
- The model uses about 3.5 GB of fp32 weights.
- Each stage matches the PyTorch reference (parler-tts with transformers 4.46): description
  encoder 2.6e-4 relative L2, text embeddings exact, first and second decoder-step logits
  1.3e-5 and 2.0e-5, 40 greedy steps code-for-code identical, and the DAC waveform 4e-7.
  Sampled audio differs from PyTorch for the same seed because the random generators differ.
