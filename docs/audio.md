# Audio TTS: training a voice model from scratch

This page covers the from-scratch text-to-speech trainer behind the GUI *Audio* tab,
`AudioTTSEngine` and the `auralite audio-train` / `audio-generate` / `audio-eval`
commands, added in 2.28.3. No pretrained weights are needed: you supply a folder of WAV
clips with transcripts, the engine builds a character vocabulary from your data, trains a
small non-autoregressive transformer on mel spectrograms, and writes a checkpoint that
speaks with Griffin-Lim phase reconstruction — only PyTorch and the Python standard
library are required.

## 1. Architecture

The model is non-autoregressive: it produces all frames of a mel spectrogram in one
forward pass, then Griffin-Lim reconstructs the waveform without an extra neural vocoder.

**Character vocabulary** (`CharVocab`). The vocabulary is built from the transcripts at
the start of training — no tokenizer file, no pretrained vocabulary. Up to 512 character
types plus four specials (PAD, BOS, EOS, UNK). Unknown characters at inference time map
to UNK and are spoken as whatever the nearest characters in the training set suggest.
Text is normalised to lower-case before encoding.

**Encoder.** A stack of transformer layers with multi-head self-attention and sinusoidal
positional encoding reads the character sequence and produces one context vector per
character. The encoder also contains a **length predictor** — a small linear head that
estimates how many mel frames the utterance will take — trained with an L1 loss against
the actual frame count.

**Decoder.** A sequence of learned frame-query vectors, whose count comes from the length
predictor at inference time, attends to the encoder output with cross-attention. Each
decoder position produces one mel-spectrogram frame. There is no autoregressive
feedback loop, so the decoder runs in a single forward pass.

**Vocoder.** Griffin-Lim iterative phase estimation reconstructs a waveform from the
predicted mel spectrogram. The number of iterations (`griffin_iters`, default 48) trades
quality for speed; 32–64 is a reasonable range. Because Griffin-Lim has no learned
parameters, the vocoder requires no training data and no extra training step.

**Mel front-end** (`auralite.audio_dsp`). Clips are decoded to mono floating-point with
the standard-library `wave` module (WAV files only); the STFT and the mel filterbank use
plain PyTorch — no `torchaudio`. Clips longer than `max_seconds` are truncated; shorter
clips are zero-padded to the batch's longest clip. Log-mel values are shifted and scaled
to roughly [−1, 2] before the model sees them (shift 5.0, scale 3.0).

## 2. Training data

The engine expects a folder (searched recursively) of **WAV files** paired with
transcripts. Three ways to supply transcripts, all supported together:

* **`metadata.csv` or `metadata.txt`** in any sub-folder. Each line is
  `clip_name|transcript` (the extension of `clip_name` may be omitted). Three-column
  LJSpeech format (`name|raw|normalised`) is also accepted; the last column wins.
* **A `.txt` file next to each clip**, with the same stem: `line0001.wav` and
  `line0001.txt`.

Clips without a transcript are silently skipped. The engine logs how many pairs were
found before building the vocabulary.

Sub-folders are supported, so you can organise recordings by speaker or session; the
engine treats them as one flat list.

## 3. Presets

| Preset | sample rate | n_fft | hop | n_mels | d_model | n_layers | n_heads | batch | epochs |
|--------|-------------|-------|-----|--------|---------|----------|---------|-------|--------|
| **tiny** | 16 000 Hz | 512 | 128 | 64 | 96 | 2 | 4 | 8 | 40 |
| **small** | 22 050 Hz | 1 024 | 256 | 80 | 128 | 3 | 4 | 8 | 50 |

*Tiny* trains on a CPU in a few minutes on a few hundred clips. *Small* is the default
when no preset is chosen. Any parameter may be overridden with `--params` or the
individual flags.

## 4. Parameters

All parameters and their defaults:

| parameter | default | notes |
|-----------|---------|-------|
| `sample_rate` | 22 050 | one of 8000, 16000, 22050, 24000, 44100 |
| `n_fft` | 1 024 | STFT window; must be ≥ `hop`; range 64–4096 |
| `hop` | 256 | STFT hop; range 16–2048 |
| `n_mels` | 80 | mel filterbank bins; range 16–256 |
| `fmin` | 0.0 | lowest mel frequency |
| `fmax` | 0.0 | highest mel frequency (0 = `sample_rate / 2`) |
| `max_seconds` | 12.0 | clips longer than this are truncated |
| `d_model` | 128 | transformer width; must be divisible by `n_heads` |
| `n_layers` | 3 | encoder/decoder layer count; range 1–12 |
| `n_heads` | 4 | attention heads; range 1–16 |
| `dropout` | 0.1 | applied in encoder and decoder; range [0, 1) |
| `epochs` | 50 | range 1–1 000 000 |
| `batch_size` | 8 | clips per batch; range 1–1024 |
| `lr` | 5e-4 | AdamW learning rate; range (0, 1) |
| `weight_decay` | 0.0 | AdamW weight decay; ≥ 0 |
| `grad_clip` | 1.0 | gradient norm clip; 0 = off |
| `use_ema` | true | exponential moving average of weights |
| `ema_decay` | 0.999 | EMA decay rate |
| `val_split` | 0.0 | fraction held out for validation; range [0, 0.5] |
| `early_stopping_patience` | 0 | epochs without improvement before stopping; 0 = off |
| `restore_best_weights` | true | restore the EMA checkpoint of the best val epoch |
| `griffin_iters` | 48 | Griffin-Lim phase iterations; range 1–500 |
| `seed` | 0 | random seed for data splitting and weight init |
| `progress_every_seconds` | 0.5 | minimum seconds between progress callbacks |

A misspelt key in a `--params` JSON file exits with code 2 and the nearest matching
name, the same way `auralite train` and `auralite image-train` behave.

## 5. Training stages

The progress bar passes through three stages:

1. **Decoding clips** — every WAV file is read and converted to a mel spectrogram; this
   is the only I/O-heavy phase. If Ctrl+C is pressed here, nothing is saved and the
   process exits with code 130.
2. **Building vocab** — the character vocabulary is assembled from the transcripts.
3. **Training** — one progress update per batch (or per `progress_every_seconds`,
   whichever is slower). Each epoch reports the training loss; when `val_split > 0` a
   validation loss appears alongside it. With `use_ema=True` the saved checkpoint uses
   the EMA weights.

Ctrl+C during training stops after the current batch and saves whatever has been trained.

## 6. EMA

When `use_ema=True` (the default) the engine keeps a shadow copy of the weights updated
as an exponential moving average with `ema_decay`. The EMA weights are what `generate`
and `evaluate` use, and what gets saved to the checkpoint. Because the EMA copy lags the
optimiser, it is usually smoother and generalises better on small datasets.

## 7. Command line

```
auralite audio-train  --audio recordings/ [--preset tiny|small] \
                      [--params p.json] [--model audio_model.pt] \
                      [--epochs N] [--batch-size N] [--sample-rate N] \
                      [--seed N] [--val-split 0.05] [--resume CKPT] \
                      [--sample hello.wav] [--sample-text "Hello world."]

auralite audio-generate --model audio_model.pt --text "Say this." \
                        [--out speech.wav] [--speed 1.0] [--iterations N]

auralite audio-eval   --model audio_model.pt --audio recordings/ \
                      [--max-clips 64] [--json]
```

`--val-split` defaults to 0.05 on the CLI (5 % held out). The GUI defaults to 0
(no validation) so training is faster during quick experiments.

`--params` accepts a path to a JSON file or a JSON object as a string; it may contain
any key from the table in § 4.

`--resume` loads an existing checkpoint, keeps its architecture, and continues training.
The resumed model's vocabulary is preserved; the preset and `--params` can adjust
learning rate, epochs and other training settings but not the network shape.

`--sample` and `--sample-text`: after training finishes, speak `--sample-text` (default
`"Hello world."`) into `--sample` as a quick sanity check.

`audio-eval` measures mel L1 loss and length error (mean absolute frame-count error) on
up to `--max-clips` clips from the folder. With `--json` the result is one JSON line.

## 8. Checkpoints

Checkpoints are written as `.pt` (PyTorch `torch.save`) or `.safetensors` depending on
the file extension. The checkpoint format tag is `auralite-audio-tts-v1`; the
`.safetensors` metadata key is `auralite-audio`.

Both formats store the model weights, the character vocabulary, and the training
configuration (sample rate, n_fft, hop, n_mels, griffin_iters). Loading a checkpoint
restores all of these, so `generate` and `evaluate` need no extra flags.

The `.safetensors` format needs the optional `safetensors` package (`pip install
safetensors`, or the `[safetensors]` / `[full]` extra). Without it, choosing a
`.safetensors` name in the GUI shows an error that says so; `.pt` works without extras.

A checkpoint saved by `audio-train` loads cleanly in the GUI and vice versa.

## 9. GUI

**Classic interface — *Audio* tab.** *Choose the clips folder…* counts the WAV clips
with transcripts. *Preset* fills the form; individual fields override it. *Start
training* shows the decoding and training stages on the progress bar and the loss history
on a live chart. *Stop* keeps the weights trained so far. After training: *Speak* runs
the trained voice on the text in the box (speed and Griffin-Lim iterations adjustable),
*▶ Play* plays the result, *Save clip…* writes it as a WAV file; *Save model…* and *Open
model…* handle `.pt` and `.safetensors` checkpoints; *📏 Measure quality* reports the
mel L1 and length errors on the training folder.

**Studio — *Audio* tab.** The same controls in the Studio's panel layout. All heavy work
runs off the UI thread; closing the Studio while training, speaking or measuring asks
first when the model has unsaved changes.

## 10. Reproducing

A quick smoke run on the test parameters (a few seconds on a CPU):

```python
import wave, math, os
import numpy as np
from auralite.audio_engine import AudioTTSEngine

RATE = 8000
os.makedirs("clips", exist_ok=True)
texts = ["hello", "world", "good morning", "speech synthesis"]
for i, t in enumerate(texts):
    s = (np.sin(2 * math.pi * 220 * np.arange(int(RATE * 0.5)) / RATE) * 12000).astype("<i2")
    with wave.open(f"clips/c{i}.wav", "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(RATE); f.writeframes(s.tobytes())
with open("clips/metadata.csv", "w") as f:
    f.write("\n".join(f"c{i}|{t}" for i, t in enumerate(texts)) + "\n")

engine = AudioTTSEngine()
engine.train("clips", dict(sample_rate=RATE, n_fft=256, hop=64, n_mels=32,
             d_model=32, n_layers=1, n_heads=2, epochs=2, batch_size=4,
             max_seconds=1.0, griffin_iters=4))
engine.save_model("tiny_voice.pt")
engine.generate("hello world", "out.wav")
```

Or from the command line:

```
auralite audio-train  --audio clips/ --preset tiny --epochs 2 --model tiny_voice.pt
auralite audio-generate --model tiny_voice.pt --text "hello world" --out out.wav
auralite audio-eval   --model tiny_voice.pt --audio clips/
```
