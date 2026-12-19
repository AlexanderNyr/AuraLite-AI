# Audio TTS: training a voice model from scratch

This page covers the from-scratch text-to-speech trainer behind the GUI *Audio* tab,
`AudioTTSEngine` and the `auralite audio-train` / `audio-generate` / `audio-eval`
commands, added in 2.28 and extended in 2.29 (text conversion, long texts, a clip cache,
room augmentation, audio quality). No pretrained weights are needed: you supply a folder of WAV
clips with transcripts, the engine builds a character vocabulary from your data, trains a
small non-autoregressive transformer on mel spectrograms, and writes a checkpoint that
speaks with Griffin-Lim phase reconstruction — only PyTorch and the Python standard
library are required.

## 1. Architecture

The model is non-autoregressive: it produces all frames of a mel spectrogram in one
forward pass, then Griffin-Lim reconstructs the waveform without an extra neural vocoder.

**Character vocabulary** (`CharVocab`). The vocabulary is built from the transcripts at
the start of training — no tokenizer file, no pretrained vocabulary. Up to 512 character
types plus four specials (PAD, BOS, EOS, UNK); `max_phones` caps the type count (0 keeps
every character that occurs). Unknown characters at inference time map to UNK and are
spoken as whatever the nearest characters in the training set suggest — `CharVocab.unknown`
reports which characters of a text a model does not know, before a run rather than after.
Text is normalised with `normalize_text(text, phone_style)`:

| `phone_style` | what it does | "Café NiÑo" becomes |
|---------------|--------------|---------------------|
| `lower` (default) | lower case, as in 2.28 | `café niño` |
| `strip_accent` | Unicode NFD, combining marks dropped | `Cafe NiNo` |
| `fold` | NFKC compatibility form (full-width → ASCII) | `Café NiÑo` |
| `lower_strip_accent` | lower case, then accents dropped | `cafe nino` |
| `lower_fold` | lower case, then NFKC | `café niño` (and `ＡＢＣ` → `abc`) |

`lower` alone is right for a language whose letters map to sounds one to one; a voice for
Spanish, French, Portuguese or Vietnamese usually wants `lower_strip_accent` so that the
same word written with and without its accent is one training example, and a voice for a
text full of full-width characters wants `*_fold`. The style is stored in the checkpoint
and applied to every text the model speaks.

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

**A learned vocoder (2.30).** `vocoder: "neural"` replaces Griffin-Lim with a small
convolutional net (`auralite/audio_vocoder.py`, a HiFi-GAN with transposed convolutions
and adversarial training left out): the mel is raised to the waveform rate by one
interpolation and convolution per stage, parallel branches of dilated residual
convolutions see the features at different dilation ranges, and a `tanh` gives the
samples. It is fitted on the **same clips** as the voice model, with the
multi-resolution STFT loss (`audio_dsp.multi_resolution_stft_loss` - spectral
convergence and log-magnitude L1 at three window sizes), needs no pretrained weights and
no extra packages, and travels inside the checkpoint. This is where the "metallic" ring
of Griffin-Lim goes away: a learned vocoder knows what speech at this sample rate sounds
like instead of guessing the phase. `griffin_momentum` > 0 is the cheap middle ground
(Fast Griffin-Lim: every iteration extrapolates past its estimate).

**Prosody (2.30).** The voice model learns *how* the text is said, not only what: two
small heads on the mean-pooled encoder output predict the utterance's **pitch** (the mean
voiced F0 as `log2` of its ratio to 100 Hz, from a from-scratch autocorrelation pitch
track in `audio_dsp.frame_f0`) and its **energy** (the log RMS), and the decoder is
conditioned on the two scalars through learned embeddings - the FastSpeech2 variance
adaptor reduced to the two numbers an utterance-level control needs. `f0_weight` and
`energy_weight` weigh the two L1 terms of the loss (`prosody: false` trains the 2.28
model exactly). At speaking time `pitch` and `energy` are multipliers on the predicted
scalars: 1.2 raises the voice, 0.8 softens its loudness. And a text is spoken clause by
clause: `pauses` puts a short silence where a comma, a semicolon, a colon or a dash stood
(`audio_engine.pause_segments`, the gaps of `CLAUSE_PAUSES` scaled by `pauses`; 0.0 is
the one-breath 2.29 behaviour) - the pauses a small model tends to run through.

**Mel front-end** (`auralite.audio_dsp`). Clips are decoded to mono floating-point with
the standard-library `wave` module (WAV files only); the STFT and the mel filterbank use
plain PyTorch — no `torchaudio`. Clips longer than `max_seconds` are truncated; shorter
clips are zero-padded to the batch's longest clip. Log-mel values are shifted and scaled
to roughly [−1, 2] before the model sees them (shift 5.0, scale 3.0).

## 2. Training data

The engine expects a folder (searched recursively) of **audio clips** paired with
transcripts. A PCM **WAV** is read with the standard library; **FLAC**, **Ogg** and
**MP3** clips join in through the optional `soundfile` package (`pip install
"auralite-ai[audio]"`, 2.30) - `audio_dsp.read_audio` is the one door, and a folder may
mix the formats freely. Three ways to supply transcripts, all supported together:

* **`metadata.csv` or `metadata.txt`** in any sub-folder. Each line is
  `clip_name|transcript` (the extension of `clip_name` may be omitted). Three-column
  LJSpeech format (`name|raw|normalised`) is also accepted; the last column wins.
* **A `.txt` file next to each clip**, with the same stem: `line0001.wav` and
  `line0001.txt`.

Clips without a transcript are silently skipped. The engine logs how many pairs were
found before building the vocabulary.

Before a clip becomes a spectrogram it is **cleaned** (2.30, `audio_dsp.clean_clip`):
`trim_silence_db` cuts the leading and trailing silence below that dBFS level (with a
20 ms margin kept), and `loudness_dbfs` levels every clip to that RMS without ever
clipping (a clip whose peak would pass 0.99 is scaled to the peak instead). Both default
to 0.0 = the clip stays as it is. The cleaning happens before the clip cache, and its
settings are part of the cache's identity.

Three **batch augmentations** (2.30) shape the training batches, each behind its own
probability (all 0 = the runs of 2.29), on the real frames of a clip only:

* `gain_prob` / `gain_db` - a random gain in ±`gain_db` dB (a constant shift of the
  log-mel);
* `pitch_aug_prob` / `pitch_aug_bins` - a shift along the mel bands (a resampling pitch
  shift moves the whole spectrum), with the clip's prosody target corrected by the
  frequency ratio the shift is worth;
* `specaug_prob` / `specaug_masks` / `specaug_time` / `specaug_freq` - SpecAugment
  (Park et al., 2019): random frame and band masks filled with the clip's own mean.

The synthetic room of `augment_prob` + `rt60_seconds` (§ 5) stays a separate, fourth
augmentation.

**Speakers (2.30).** The sub-folders of the training folder name the voices:
`clips/alice/001.wav` is speaker `"alice"`, a clip in the root is `"default"`
(`audio_engine.scan_audio_folder_ex`). The run's speaker list travels in the checkpoint,
the speaker's embedding joins the characters at the encoder's input, and
`generate(..., speaker="alice")` (or `audio-generate --speaker alice`) chooses the voice.
A `speakers` setting keeps only the voices it names (one voice of many); a checkpoint of
2.29 has no speaker list and speaks alone, refusing names.

**LoRA (2.30).** A few clips can adapt a frozen voice - a speaker's style, a domain, a
fix - without retraining it (`AudioTTSEngine.enable_lora`, LoRA, Hu et al., 2021):
low-rank adapters over the attention output projections (`attn`), the feed-forward
linears (`ffn`) and, optionally, the heads (`head`); the base model is frozen and the
adapter is a fraction of its size. The adapter travels alone (`save_adapter` /
`load_adapter`) or inside the checkpoint, and `merge_lora` folds it into the voice - a
merged checkpoint loads as an ordinary model.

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
| `phone_style` | `lower` | text conversion, see § 1: `lower`, `strip_accent`, `fold`, `lower_strip_accent`, `lower_fold` |
| `max_phones` | 0 | most frequent characters kept in the vocabulary; 0 = all |
| `mel_weight` | 1.0 | weight of the mel L1 in the loss; range (0, 1000] |
| `len_weight` | 0.1 | weight of the length error in the loss; range [0, 100] |
| `cache_max_clips` | 0 | decoded clips kept in `$AURALITE_HOME/audio_cache`; 0 = no cache |
| `augment_prob` | 0.0 | share of batches with a synthetic room; range [0, 1] |
| `rt60_seconds` | 0.0 | length of that room in seconds; 0 = off |
| `max_parse_seconds` | 45.0 | longest piece of speech before `generate` splits a text |
| `vocoder` | `griffin` | what turns the spectrogram into sound (2.30): `griffin` or `neural` (a learned vocoder trained on the same clips) |
| `vocoder_epochs` | 10 | epochs of the vocoder stage; range [1, …) |
| `vocoder_lr` | 1e-3 | AdamW learning rate of the vocoder; range (0, 1) |
| `vocoder_channels` | 96 | width of the vocoder net; range [8, …) |
| `vocoder_batch_size` | 4 | clips per vocoder step (each one contributes its loss); range [1, …) |
| `griffin_momentum` | 0.0 | Fast Griffin-Lim momentum; range [0, 1) (0 = plain) |
| `prosody` | true | the pitch & energy heads and the decoder's conditioning on them (2.30) |
| `f0_weight` | 0.1 | weight of the pitch error in the loss; range [0, 100] |
| `energy_weight` | 0.05 | weight of the energy error in the loss; range [0, 100] |
| `trim_silence_db` | 0.0 | silence below this dBFS is trimmed from both ends; range [-100, 0] (0 = off) |
| `loudness_dbfs` | 0.0 | every clip levelled to this RMS; range [-60, 0] (0 = off) |
| `gain_prob` | 0.0 | share of the batches at a random gain; range [0, 1] |
| `gain_db` | 6.0 | that gain's range, ±dB; range [0, 24] |
| `pitch_aug_prob` | 0.0 | share of the batches shifted along the mel bands; range [0, 1] |
| `pitch_aug_bins` | 4 | the shift's reach, in mel bands; range [0, …) |
| `specaug_prob` | 0.0 | share of the batches with SpecAugment masks; range [0, 1] |
| `specaug_masks` | 2 | masks per clip; range [0, …) |
| `specaug_time` | 8 | longest time mask, in frames; range [0, …) |
| `specaug_freq` | 4 | longest band mask, in mel bands; range [0, …) |
| `speakers` | — | the run's voices, from the folder's sub-folders (set by the trainer; a list keeps only those names) |
| `seed` | 0 | random seed for data splitting and weight init |
| `progress_every_seconds` | 0.5 | minimum seconds between progress callbacks |

A misspelt key in a `--params` JSON file exits with code 2 and the nearest matching
name, the same way `auralite train` and `auralite image-train` behave.

## 5. Training stages

The progress bar passes through three stages:

1. **Decoding clips** — every WAV file is read and converted to a mel spectrogram; this
   is the only I/O-heavy phase. With `cache_max_clips > 0` the result is kept in
   `$AURALITE_HOME/audio_cache/<settings hash>/clips.pt` and a later run with the same
   settings reads it back instead of decoding again; a clip whose modification time, size
   or transcript changed is decoded again. If Ctrl+C is pressed here, nothing is saved and the
   process exits with code 130.
2. **Building vocab** — the character vocabulary is assembled from the transcripts.
3. **Training** — one progress update per batch (or per `progress_every_seconds`,
   whichever is slower). Each epoch reports the training loss; when `val_split > 0` a
   validation loss appears alongside it. With `use_ema=True` the saved checkpoint uses
   the EMA weights.

Ctrl+C during training stops after the current batch and saves whatever has been trained.

### The loss, the room and long texts (2.29)

The loss is `mel_weight` × mel L1 + `len_weight` × |log length error| (2.28 hard-coded
1.0 and 0.1). Raising `mel_weight` spends the run on the frames; raising `len_weight`
spends it on the length predictor, which decides how long the utterance comes out.

`augment_prob` together with `rt60_seconds` puts a share of the batches into a synthetic
room: every clip's spectrogram is smeared into the next frames with an exponential tail
whose length is `rt60_seconds`, then normalised per band so only the fine structure
changes. A voice trained on dry studio clips and played through a speaker is in a room the
model never saw; with 0.3–0.5 of the batches and `rt60_seconds` 0.2–0.6 it hears one.
Both default to 0, which is exactly 2.28's behaviour.

A text longer than the clips the model was trained on used to become one utterance with a
predicted length far outside the training range. `generate` now cuts a text longer than
`max_parse_seconds` into pieces with `split_text` — at a sentence mark when there is one,
then at a clause mark, then at a space — speaks each piece and joins them with
`gap_seconds` of silence (0.12 by default). The pieces are joined where the text had its
punctuation, so the result reads as one recording.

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
                      [--phone-style lower|strip_accent|fold|...] \
                      [--cache [N]] [--augment 0.3 --rt60 0.4] \
                      [--vocoder griffin|neural] [--no-prosody] \
                      [--sample hello.wav] [--sample-text "Hello world."]

auralite audio-generate --model audio_model.pt \
                        (--text "Say this." | --text-file notes.txt \
                         | --texts lines.txt --out-folder speech/) \
                        [--out speech.wav] [--speed 1.0] [--iterations N] \
                        [--pitch 1.2] [--energy 0.9] [--pauses 1.0] \
                        [--max-seconds 45] [--gap 0.12]

auralite audio-eval   --model audio_model.pt --audio recordings/ \
                      [--max-clips 64] [--audio-quality] [--iterations N] [--json]

auralite audio-info   --model audio_model.pt [--json]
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

`--phone-style` is the text conversion of § 1; `--cache` (an optional clip count, default
100 000) turns the clip cache on — on the second run of the same folder and settings the
decoding stage is a file read. `--augment` and `--rt60` turn the synthetic room on.

`--vocoder neural` trains the learned vocoder after the voice model (2.30); its epochs,
learning rate and width are `vocoder_epochs`, `vocoder_lr` and `vocoder_channels` in
`--params`. A stopped run keeps the voice and skips the vocoder stage. `--no-prosody`
turns the pitch & energy heads off (`f0_weight` / `energy_weight` in `--params` weigh
their loss).

`audio-generate`'s `--pitch` and `--energy` scale the learned prosody of the checkpoint
(1.0 = as trained; a voice without prosody heads ignores them), and `--pauses` scales the
silences at commas and dashes (1.0 = natural, 0 = one breath). The clip cleaning and the
batch augmentations of § 2 are `--params` settings (`trim_silence_db`, `loudness_dbfs`,
`gain_prob`, `pitch_aug_prob`, `specaug_prob` and their companions).

`audio-generate` speaks `--text`, a whole UTF-8 document with `--text-file` (split into
pieces at `--max-seconds`), or one line per file with `--texts`, each line written as
`0001.wav`, `0002.wav`, … into `--out-folder` (default `speech/`). `--gap` is the silence
between the pieces of one text. `--stream` (2.30, a single text) writes the WAV piece by
piece as the voice speaks - the file grows on disk while the rest is still generating,
and the printed lines say how much has been spoken.

`audio-eval` measures mel L1 loss and length error (mean absolute frame-count error) on
up to `--max-clips` clips from the folder. With `--audio-quality` every clip is also
spoken and compared with its recording: **LSD** (log-spectral distance in dB, lower is
better), **SNR** (dB, higher is better), the **length ratio** of the spoken clip to the
recording, and (2.30) the pitch: **F0 error** in semitones (the RMS of the pitch track's
deviation over the frames where both are voiced), **V/UV** (the share of frames where the
two disagree on what is voiced) and, with enough voiced pairs, the **contour correlation**
(`audio_dsp.f0_metrics`). Mel L1 says how the spectrograms compare; these say what is
heard, and two models can rank differently. With `--json` the result is one JSON line.

`audio-info` prints what a checkpoint is: parameters, vocabulary size and conversion,
sample rate, mel bands, network shape, the speech rate the training data implies
(characters per second of audio, `chars_per_second`), whether it speaks through
Griffin-Lim or its learned vocoder (2.30), the epochs and the per-epoch loss
history a 2.29 checkpoint keeps. `--json` for one line. A voice whose `chars_per_second` is
far from a text's will speak it at the wrong speed — that number is the one to look at
first.

Every `audio-train` run goes into the **run library** (`auralite runs`, 2.30) like any
other training run — its curve, its settings, its result; `--no-record` (or
`AURALITE_NO_RUNS=1`) and `--run-name NAME` behave as they do for `auralite train`.

The voices and the adapters of § 2 have their CLI too (2.30):

```
auralite audio-train  --audio clips/ --model voice.pt --speakers alice      # one voice of many
auralite audio-train  --audio clips/ --model voice.pt --resume voice.pt \
                      --lora 8 --save-adapter adapter.pt [--merge-lora]     # adapt a frozen voice
auralite audio-generate --model voice.pt --speaker alice --text "Hello" --out hi.wav
auralite audio-generate --model voice.pt --adapter adapter.pt --text "Hello" --out hi.wav
```

`--adapter` continues an adapter (with `--resume`) where `--lora` starts one; the two
together are refused.

## 8. Checkpoints

Checkpoints are written as `.pt` (PyTorch `torch.save`) or `.safetensors` depending on
the file extension. The checkpoint format tag is `auralite-audio-tts-v1`; the
`.safetensors` metadata key is `auralite-audio`. 2.29 writes `checkpoint_version: 2`,
which adds the text conversion (`vocab.style`), the loss weights, the per-epoch history
and the training summary (`characters per second`, clips, cache hits). 2.30 writes
`checkpoint_version: 3`, which adds the learned vocoder's weights and its spec when the
run trained one (`vocoder: "neural"`). A 2.28 checkpoint (v1) still loads: it has
characters but no style, and it speaks exactly what it spoke before, because its
characters were already normalised; a v2 checkpoint loads and speaks through
Griffin-Lim exactly as before. The prosody heads travel by their weights alone - a
checkpoint that has them keeps its `pitch` / `energy` control, one that does not is
built without them and speaks as it always did.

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
mel L1 and length errors on the training folder, and the LSD/SNR of the spoken clips when
the tab measures the audio too. The *Text and loss* section of the form holds the 2.29
settings: *Text conversion*, *Mel loss weight*, *Length loss weight*, *Remember decoded
clips*, *Room share*, *RT60* and *Longest piece when speaking*, and the 2.30 prosody and
data ones: *Pitch and energy (prosody)*, *Pitch loss weight*, *Energy loss weight*,
*Silence trim*, *Loudness level*, *Gain augmentation share*, *Gain range*, *Pitch
augmentation share*, *Pitch shift*, *SpecAugment share*, *SpecAugment masks*,
*SpecAugment frame width* and *SpecAugment band width*. The
*Audio (sound and spectrogram)* section holds the 2.30 vocoder settings: *Vocoder*
(`griffin` / `neural`), *Fast Griffin-Lim momentum*, *Vocoder epochs*, *Vocoder learning
rate*, *Vocoder width* and *Vocoder batch size*.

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

## 11. The voice in the rest of AuraLite (2.30)

A trained voice does not stop at the Audio tab:

* **The OpenAI-compatible server.** `AURALITE_AUDIO_MODEL=tiny_voice.pt auralite serve`
  speaks through `POST /v1/audio/speech` exactly as OpenAI's Audio API does: the request
  `{model, input, voice, speed, response_format}` answers with the WAV bytes (`"wav"`,
  the default) or raw little-endian 16-bit samples (`"pcm"`) at the model's rate.
  For a one-voice checkpoint `voice` is accepted and ignored; for a multi-speaker
  checkpoint it selects a named speaker and an unknown explicit name gets HTTP 400.
  `speed` runs 0.25–4.0, and the usual auth, rate limits and queue apply. `AURALITE_CPU_INT8=1` quantizes the
  voice at load.
* **`.pt2` export.** `auralite export --model tiny_voice.pt --format pt2` writes the mel
  model as a `torch.export` program (`tokens → mel`, dynamic batch and length) with its
  config, characters and `max_frames` in the file's metadata, and — for a voice with a
  learned vocoder — `name.vocoder.pt2` beside it (`mel → wav`). Load with
  `auralite.audio_engine.load_audio_pt2` or plain `torch.export.load(...).module()`.
* **The agent's `speak` tool.** `auralite.agent.set_voice_engine(engine)` registers a
  voice and the tool-calling agent can speak its answers into WAV files.
* **Dynamic INT8.** `engine.quantize_int8()` (or `AURALITE_CPU_INT8=1` in the server)
  quantizes the mel model for faster inference — the same backend the text engine uses.
  Inference-only: save the checkpoint before quantizing.
* **The voices of one checkpoint.** A multi-speaker checkpoint speaks with
  `generate(..., speaker=...)` — the server's `/v1/audio/speech` takes the name in its
  `voice` field, and the agent's `speak` tool too.
* **Comparing voices (2.30).** `auralite audio-compare --models a.pt b.pt --audio folder/`
  speaks one folder with every checkpoint and prints one row per model: the mel L1 and
  the length error, the LSD/SNR of what is heard, the pitch (F0 error in semitones,
  V/UV, contour correlation) and the clip count (`--json` for a machine-readable line) —
  the way to pick a checkpoint with the ears' numbers.

## 12. Recognizing speech (ASR, 2.30)

The other half of the audio engine listens: `auralite/asr_engine.py` trains a
**speech recognizer from scratch** on the same folder format (`asr-train`), with the
same mel front-end and no pretrained weights — a transformer encoder over the
spectrogram trained with **CTC loss** (Graves et al., 2006), decoded greedily. The
characters come from the transcripts (the shared `CharVocab`, `phone_style` and all),
class 0 is the CTC blank, and no alignment is needed: CTC learns which frame carries
which character.

```
auralite asr-train  --audio clips/ [--preset tiny|small] [--params p.json] --model asr.pt
auralite asr-transcribe --model asr.pt --audio clip.wav [--json]
auralite asr-eval   --model asr.pt --audio clips/ [--max-clips 64] [--json]
```

`asr-eval` reports **WER** (word error rate: the Levenshtein distance of the transcript
and the reference over the reference's words) and **CER** (the same over characters),
plus the share of clips transcribed exactly. `AudioASREngine.evaluate` and the
`word_error_rate` / `char_error_rate` functions are the library form.

**The listener measures the voice.** `audio-eval --asr asr.pt` lets the recognizer
listen to every clip the voice speaks and reports `audio_wer` — the intelligibility of
the voice through a listener's ears, not its spectrogram: two voices can tie on mel L1
and differ on what a listener gets. The settings of a run (`asr-train --params`) are
the front-end's (`sample_rate`, `n_fft`, `hop`, `n_mels`, `fmin`, `fmax`,
`max_seconds`, the cleaning) and the model's (`d_model`, `n_layers`, `n_heads`,
`dropout`) plus the training ones (`epochs`, `batch_size`, `lr`, `weight_decay`,
`grad_clip`, `val_split`, `early_stopping_patience`, `restore_best_weights`, `seed`,
`phone_style`); the presets `tiny` and `small` fill the form. Runs go into the run
library (`method: asr`) like voice runs do.
