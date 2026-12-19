# 🎙️ v2.30.0 — the voice gets a real vocoder, a prosody, its data in order, its voices

The first of the planned audio improvements (more to land under 2.30.x): the waveform behind
the voice model's spectrogram no longer has to come from Griffin-Lim, the model learns *how*
texts are said, a text is spoken with its punctuation pauses, the training data comes
in more formats, cleaned and augmented - and one checkpoint holds every voice of the
folder, adaptable to new styles with LoRA.

- **A learned vocoder (`vocoder: "neural"`).** `auralite/audio_vocoder.py`: a small
  convolutional net (a HiFi-GAN with the transposed convolutions and the adversarial training
  left out) that turns a log-mel into `frames * hop` samples - linear interpolation and one
  convolution per upsampling stage (the factors multiply to `hop` exactly), parallel branches
  of dilated residual convolutions at different dilation ranges, a final `tanh`. It is fitted
  on the **same clips** as the voice model, as the last stage of the run, with no pretrained
  weights and no extra packages, and it travels inside the checkpoint (`checkpoint_version: 3`,
  `.pt` and `.safetensors` alike; v1 and v2 files load and speak exactly as before). This is
  where the "metallic" ring of Griffin-Lim goes away - a learned vocoder knows what speech at
  this sample rate sounds like instead of guessing the phase.
- **The loss that trains it.** `audio_dsp.multi_resolution_stft_loss`: spectral convergence
  plus log-magnitude L1 at three window sizes - one resolution can look almost identical while
  another hears the difference. One differentiable scalar for any waveform-to-waveform model.
- **Fast Griffin-Lim (`griffin_momentum`).** The cheap middle ground: every iteration
  extrapolates past its estimate by `momentum` times the change since the previous one
  (Perraudin & Balazs, 2017). 0.0 is the plain algorithm of 2.28-2.29, unchanged.
- **Prosody: pitch & energy heads (`prosody`, on by default).** The FastSpeech2 variance
  adaptor, reduced to the two numbers an utterance-level control needs: two heads on the
  mean-pooled encoder output predict the clip's pitch (the mean voiced F0 as `log2` of its
  ratio to 100 Hz, from a from-scratch autocorrelation pitch track - `audio_dsp.frame_f0`,
  parabolic peak refinement, voiced/unvoiced rules and all) and its energy (the log RMS),
  and the decoder is conditioned on the two scalars through learned embeddings. The two L1
  terms join the loss at `f0_weight` / `energy_weight`; `--no-prosody` (or `prosody:
  false`) trains the 2.28 model exactly. At speaking time `--pitch` / `--energy` are
  multipliers on the predicted scalars (1.0 = as trained) - raise the voice, soften its
  loudness, per `audio-generate`, per text in `--texts`, per call in `generate()`.
  A checkpoint's prosody travels by its weights alone: one without them loads into a
  model without them and speaks as it always did.
- **Pauses at punctuation (`pauses`).** A text is spoken clause by clause
  (`audio_engine.pause_segments`): where a comma, a semicolon, a colon or a dash stood, a
  short silence goes in (the gaps of `CLAUSE_PAUSES`, `pauses` times the natural size) -
  the pauses a small model tends to run through. Sentence marks are left to the voice
  model, which makes those pauses itself. `--pauses 0` speaks every piece in one breath,
  as in 2.29.
- **FLAC, Ogg and MP3 clips (`[audio]` extra).** A training folder may mix WAV with FLAC,
  Ogg and MP3 (2.30): `audio_dsp.read_audio` is the one door - WAV through the standard
  library as ever, the rest through the optional `soundfile` package (`pip install
  "auralite-ai[audio]"`), mono-mixed and resampled on the way in. A missing package names
  the extra in its error. The vocoder trains on exactly the same cleaned clip.
- **Cleaned clips (`trim_silence_db`, `loudness_dbfs`).** Before a clip becomes a
  spectrogram it is trimmed (the silence below the dBFS level cut, a 20 ms margin kept)
  and levelled (every clip to one RMS, never clipping) - `audio_dsp.clean_clip`, applied
  before the clip cache, whose identity includes the settings.
- **Three batch augmentations.** `gain_prob` / `gain_db` (a random gain, a constant shift
  of the log-mel), `pitch_aug_prob` / `pitch_aug_bins` (a shift along the mel bands - a
  resampling pitch shift moves the whole spectrum - with the prosody target corrected by
  the frequency ratio) and `specaug_prob` / `specaug_masks` / `specaug_time` /
  `specaug_freq` (SpecAugment, Park et al., 2019: frame and band masks at the clip's
  mean). Each at its own probability, on the real frames only; all 0 = the runs of 2.29.
  The synthetic room stays a separate augmentation.
- **Settings, CLI and reports.** `vocoder` (`griffin` | `neural`), `vocoder_epochs`,
  `vocoder_lr`, `vocoder_channels`, `vocoder_batch_size`, `griffin_momentum`, `prosody`,
  `f0_weight`, `energy_weight` in `--params`; `auralite audio-train --vocoder neural
  --no-prosody`; `audio-generate --pitch/--energy/--pauses`; `audio-info` says which
  vocoder a checkpoint speaks with (and how many parameters it adds) and whether it has
  prosody; the training summary carries the vocoder's loss history. A run stopped by
  Ctrl+C keeps the voice and skips the vocoder stage; a continued run keeps training the
  vocoder it loaded and never loses its prosody (the capability is architecture). Both
  interfaces get all of it on their Audio tab (the forms build from `audiogen.FIELDS`),
  in English and Russian (28 new catalogue strings).

- **The OpenAI-compatible server speaks (`/v1/audio/speech`).**
  `AURALITE_AUDIO_MODEL=<voice.pt> auralite serve` answers OpenAI's Audio API: the
  request `{model, input, voice, speed, response_format}` comes back as WAV bytes (or
  raw s16le PCM) at the model's rate, with the server's auth, rate limits, queue and
  `auralite_audio_seconds_generated_total` metric around it. For one voice `voice` is
  accepted and ignored; a multi-speaker checkpoint selects a named voice and rejects
  an unknown explicit name. `speed` runs 0.25-4.0, and `AURALITE_CPU_INT8=1`
  quantizes the voice at load.
- **Every voice run in the run library (`auralite runs`).** `audio-train` records its
  curve, settings and result like `auralite train` does (`method: tts`): the loss of
  every epoch in `metrics.jsonl`, the stopped runs' checkpoint as the point they
  continue from, `--no-record` / `AURALITE_NO_RUNS=1` / `--run-name` behave as for
  text runs.
- **`.pt2` export of a voice.** `auralite export --model voice.pt --format pt2` writes
  the mel model as a `torch.export` program (dynamic batch and length, config and
  characters in the file's metadata, `max_frames` documented) and, when the run learned
  its vocoder, `voice.vocoder.pt2` (`mel -> wav`) beside it. `is_audio_checkpoint()`
  routes a voice checkpoint to the audio exporter, and `load_audio_pt2()` reads the
  programs back.
- **The agent speaks (`speak`).** `auralite.agent.set_voice_engine(engine)` registers a
  voice and the tool-calling agent writes WAV answers; without a voice the tool says so.
- **Dynamic INT8 for the voice.** `AudioTTSEngine.quantize_int8()` runs the text
  engine's dynamic INT8 backend over the mel model (inference-only; save before
  quantizing). The stock PyTorch MHA fastpath reads linear weights as attributes and a
  quantized layer has none - quantizing turns the fastpath off, with a comment.

- **One checkpoint, every voice (`speakers`).** The sub-folders of the training folder
  name the speakers (`clips/alice/001.wav` is speaker `"alice"`), the speaker's embedding
  joins the characters at the encoder's input, and `generate(..., speaker="alice")` /
  `audio-generate --speaker alice` / the server's `voice` field choose the voice. A
  `speakers` setting keeps only the voices it names (one voice of many); the list
  travels in the checkpoint, and the files of 2.29 speak alone and refuse names.
- **LoRA for voices (`--lora`).** A few clips adapt a frozen voice - a speaker's style,
  a domain, a fix: low-rank adapters over the attention output projections and the
  feed-forward linears (`targets` also takes `head`), the base frozen, the adapter a
  fraction of its size. `--save-adapter` saves it alone (`load_adapter` puts it back on
  its base - the characters must match), `--merge-lora` folds it into the voice (the
  merged checkpoint loads as an ordinary model), `audio-generate --adapter` speaks
  through it, and a LoRA checkpoint carries its adapters with their config.

- **The ear's numbers (`f0_metrics`, `audio-compare`).** The pitch beside the timbre:
  `audio-eval --audio-quality` reports the **F0 error** in semitones (the RMS of the
  from-scratch pitch track's deviation over the frames where both are voiced), the
  **V/UV error** (the share of frames where the two disagree on what is voiced) and the
  **contour correlation** - `audio_dsp.f0_metrics`, on sine waves and chirps where the
  answer is known. And `auralite audio-compare --models a.pt b.pt --audio folder/` speaks
  one folder with every checkpoint and prints one row per model (mel L1, length, LSD,
  SNR, F0, V/UV, clips; `--json` too) - the way to pick a checkpoint with numbers.
- **Streaming synthesis (`generate_streaming`, `--stream`).** The speech arrives piece by
  piece: every step of the iterator returns the next clause's audio (or a join's silence)
  as soon as it is ready, so a player can start while the rest is still generating -
  `audio-generate --stream` writes the WAV piece by piece as the voice speaks. The pieces
  join to what `generate` returns, minus its final levelling.

- **The other half listens: a recognizer from scratch (`asr-train`).**
  `auralite/asr_engine.py` trains **ASR** on the same folder format and mel front-end -
  a transformer encoder over the spectrogram with **CTC loss** (Graves et al., 2006),
  greedy decode, no alignment and no pretrained weights. `asr-transcribe` writes down
  one clip, `asr-eval` measures **WER** and **CER** (the Levenshtein distance of the
  transcript over words and characters) with the exact-match share; `word_error_rate` /
  `char_error_rate` are the library form. The checkpoints are `.pt` / `.safetensors`
  like every other model, and the runs go into the library (`method: asr`).
- **The listener measures the voice (`audio-eval --asr`).** A recognizer listens to
  every clip the voice speaks and reports `audio_wer` - the intelligibility through a
  listener's ears, not the spectrogram: two voices can tie on mel L1 and differ on what
  a listener gets. That closes the loop of the audio system: text -> voice -> text.

Tests: `tests/test_audio_vocoder.py` (21 checks - the loss, Fast Griffin-Lim, the net's
exact output length for every supported hop, the training loop's stop and skip paths, both
checkpoint kinds, the refused corrupt checkpoint, the settings' validation and the CLI),
`tests/test_audio_prosody.py` (18 checks - the pause table and its scale, the pitch
track against a sine wave and noise, the heads' conditioning, the two settings roundtrips
through a checkpoint and a continued run, the loss weights, the shared form and the CLI)
and `tests/test_audio_data.py` (14 checks - the formats through `read_audio`, the silence
trim and the loudness levelling measured on sine waves, the three augmentations on the
mel they change, the cache identity, a mixed-format folder, the settings' validation and
the CLI), plus `tests/test_server_audio.py` (9 - the endpoint's WAV and PCM, its refusals,
its 404/500, its key and its metrics), `tests/test_audio_runs.py` (4 - the library entry,
its curve, the finetune kind and the two silences), `tests/test_audio_export.py` (6 -
the programs at other shapes, the vocoder beside it, the static export, the routing and
the CLI) and `tests/test_audio_integrations.py` (5 - the speak tool and INT8), plus
`tests/test_audio_adapt.py` (11 - the speakers' folder layout, the voices through a
checkpoint and a filter, an adapter's size and its frozen base, the adapter alone and
merged, the checkpoints without names, and the CLI's voices and adapters) and
`tests/test_audio_metrics.py` (9 - the pitch numbers on sines and chirps, the voiced
decision, the quality line, the two-voice comparison, the stream's pieces and the CLI)
and `tests/test_asr.py` (11 - the WER/CER arithmetic, the CTC model and its falling
loss, the checkpoints both ways, the CLI and the listener inside `audio-eval`).
`docs/audio.md` documents each setting; the `optional-deps` job runs the new
files.

# 🔧 v2.29.2 — The Windows legs come back

2.29.1 fixed the two jobs that were red on 2.29.0's tree, and the next run turned up three
more things that only a Windows runner shows. None of them was an engine bug: the engine is
still byte-for-byte 2.29.0's, and every change below is in `tests/` or in `ci.yml`.

- **`studio (windows-latest)` — `5 failed, 545 passed`**: the Qt tests compared paths as
  strings, and Qt spells a Windows path with forward slashes (`C:/Users/RUNNER~1/...`) where
  `pathlib` gives backslashes, so `QUrl.toLocalFile() == str(path)` — and `os.path` equality
  in the common tests — failed on Windows and passed everywhere else. They now compare
  `os.path.normcase(os.path.normpath(...))` on both sides (`test_studio_common.py`'s new
  `same_path`, `test_studio_audio_tab.py`). Three `test_studio_hardware.py` tests called
  `monkeypatch.setattr(hardware.os, "sysconf", ...)`, which raises `AttributeError:
  <module 'os' (frozen)> has no attribute 'sysconf'` on Windows — `os.sysconf` is POSIX-only,
  so the fake has to be a fake `os` module (`types.SimpleNamespace(sysconf=...)`) rather than
  the real one; the Linux branch gets a test of its own that skips where there is no
  `sysconf`, and the failed-`GlobalMemoryStatusEx` fallback now asserts `>= 0` instead of
  `> 0`, because 0 is what "the call failed" honestly reads as.
- **`tests (windows-latest, 3.11)` — cancelled at exactly 30 minutes**: the leg was at
  29–30 minutes in the previous run too, so this was a limit, not a hang: setup alone costs
  ~5 minutes when torch is built from source on that runner. `timeout-minutes` is **60** for
  the `tests` job (a hang still fails the leg, and each file in the "one file per process"
  step keeps its own 300 s limit, so a stuck file is still named in 5 minutes).
- **`tests`, "one file per process"**: `tests/test_cluster_v214.py` starts real worker
  processes that hand a socket to `gloo`; on the Windows runner the first two handshakes took
  longer than the file's 300 s, and the step reported the whole file as timed out with
  `ClusterError: only 0 of 1 workers joined within 90 s`. That file is now excluded from the
  per-file step (like the Studio files) and runs in the "Tests" step above, which has the
  job's full budget. The two tests that wait on another process also carry
  `@pytest.mark.timeout(300)` — but only where `pytest-timeout` is installed, so a minimal
  environment still collects the file.
- **`lint`**: now has room to spare — `pyright` reports **220** errors against a baseline of
  251, and the step is green. The baseline is deliberately left at 251 here: lowering it is
  one line, but the number has to come from a real `pyright` run, and this patch is written on
  a machine too small to finish one. `python scripts/pyright_ratchet.py pyright.json
  --update` in 2.30.0's commit takes it down.

# 🔧 v2.29.1 — The Studio's tests caught up

Two of CI's jobs were red on the commit 2.29.0 was tagged from, so that release never built
its image and the GitHub Release was made from a red tree: the lint job's `pyright` ratchet
and the "one file per process" step, which ran a bash loop under PowerShell on Windows. This
patch release fixes both — and with it, the Studio's Qt code gets the test coverage the rest
of the engine already had, which is what most of this release is. The engine itself is
byte-for-byte the one 2.29.0 shipped.

- **The Studio's tests, at last measured**: `auralite/studio/qt` runs with a real window,
  every tab, the wizard, the dialogs and the shared widgets — 15 suites, **469 tests in 90
  seconds** offscreen, and the job that runs them on `ubuntu-latest` is **550 passed in
  2:29**. The coverage job reports `auralite/studio/qt` at **96 %** (7332 statements, 265
  missed) and `studio/hardware.py` at **99 %**, against 85 % and 65 % on the code before
  this work; the repository as a whole **90 %** (43967 statements, 3976 missed), up from 88 %
  when 2.29.0's README was written. Worst modules left: `tab_model.py` 91 %, `tab_log.py`
  93 %, `window.py` 92 %. `hardware.py` is the bigger story: only its Linux branch had ever
  run in CI. The Windows `ctypes` calls (the 2.21.2 "RAM: 0.0 GB" bug), the macOS `sysctl`
  answers and the CUDA checks now run on fake `/proc` files, fake DLLs and a fake `torch` —
  so what a Windows or a Mac user is shown is checked on Linux too.

- **`lint`**: `pyright` was at 256 against a ratchet of 251. The five new errors were all in
  this release's own files, where `AudioTTSEngine.model` and `.vocab` are `Optional` and the
  new code read them as if they were not. `train()` keeps the model it trains in a local
  `net`, `_need_model()` states the model-and-vocabulary precondition once, and the 2.29 and
  parity tests assert the values they were already assuming. `test_release.py` lost five
  older ones the same way. All four files are at zero; the baseline stays at 251.
- **`tests`, "one file per process"**: the step ran a bash `for` loop under **PowerShell** on
  `windows-latest` (`ParserError: Missing opening '(' after keyword 'for'`), and its 300 s
  per-file limit counted six files as failures that had only skipped their tests — they need
  `safetensors`/`transformers`/`PySide6`, which that job does not install and which
  `optional-deps`, `integrations` and `studio` do. The step names `shell: bash` and skips
  those six by name.
- **`studio` on `windows-latest`**: the step that runs the Studio's suites had the same
  `pwsh`-against-backslash-continuations problem as the per-file step above, one job over —
  `The term '-q' is not recognized as a name of a cmdlet`, pytest never started, and the job
  failed. It names `shell: bash` now too (checked by running the step's own `run:` under
  `bash -n`). `test_studio_hf_real.py` also left that job's list: with
  `AURALITE_REQUIRE_INTEGRATIONS=1` its `require("transformers")` refuses to skip and fails
  collection in a job that installs only `[test,studio]`; it runs in `optional-deps` and
  `integrations`, which install transformers. On `ubuntu-latest` the same list is
  **550 passed in 2:29**.
- With that, `AuraLite CI` is green on the commit this tag points at, and the tag follows the
  usual rule: a `v*` tag on a green `main` is what runs the release.

# 🎙️ v2.29.0 — the voice learns the text it is given: conversion, long texts, a cache and a room

The text-to-speech trainer of 2.28 spoke one language well: lower-case letters that map to
sounds one to one, in utterances as long as its training clips, from a folder decoded again
on every run, measured only by how its spectrograms compared. 2.29 makes it a voice for the
texts people actually paste in, and gives a run something to compare besides mel L1.

Everything here is backwards compatible: every new setting defaults to the 2.28 behaviour,
and a 2.28 checkpoint loads and speaks exactly as before (`tests/test_audio_2290.py` checks
that by stripping the 2.29 keys from a checkpoint and loading it).

- **`phone_style`: the characters a transcript becomes.** 2.28 lower-cased and stopped
  there, so `Привет` and `привет` were two characters, an accented `é` and a plain `e` were
  two sounds, and a capitalised word could be UNK. `normalize_text(text, style)` now takes
  one of `lower` (the old behaviour, still the default), `strip_accent` (Unicode NFD, the
  combining marks dropped: `Café` → `Cafe`), `fold` (NFKC: full-width `ＡＢＣ１２３` →
  `ABC123`) or the two combined forms (`lower_strip_accent`, `lower_fold`). A voice for
  Spanish, French, Portuguese or Vietnamese trains on `cafe` and `café` as one word; a
  Japanese one keeps its voiced kana, because the styles are a choice, not a fix. The style
  travels in the checkpoint and is applied to every text the model speaks, and
  `CharVocab.unknown(text)` lists the characters a model does not know *before* a run.
- **Long texts are spoken in pieces the model has seen.** The decoder predicts one length
  for the whole text and the training clips were cut at `max_seconds`, so a pasted paragraph
  grew into one utterance of a minute at a length far outside the training range.
  `split_text(text, max_seconds)` cuts at a sentence mark first, then a clause mark, then a
  space; `generate` speaks each piece and joins them with `gap_seconds` (0.12 s) of silence
  and one peak level for the whole text. `average characters per second of speech` is now
  reported too (`audio-info`, `describe()`), because it is the number that tells whether a
  text will be spoken at its right speed.
- **A clip cache turns the second run into a file read.** Decoding is the I/O-heavy stage
  and a fine-tune usually changes the optimization, not the data. With `cache_max_clips`
  (0 = off) the decoded clips are stored in `$AURALITE_HOME/audio_cache/<settings hash>/`
  and read back when the settings match; a clip whose modification time, size or transcript
  changed is decoded again, and the cache is a `weights_only` `.pt` of tensors. The summary
  says how many clips came from it (`cache_hits`).
- **The loss has weights.** `mel_weight` (1.0) and `len_weight` (0.1) replace the hard-coded
  constants, so a run can spend itself on the frames or on the length predictor, whichever
  is failing; the defaults reproduce 2.28's loss to the digit.
- **A synthetic room.** `augment_prob` and `rt60_seconds` put a share of the batches through
  a room that rings for `rt60_seconds`: each clip's spectrogram is smeared forward with an
  exponential tail and normalised per band, so its fine structure changes and its level does
  not. A voice trained on dry clips and played through a speaker is in a room the model never
  saw; both settings default to 0.
- **Quality that can be heard.** `audio-eval --audio-quality` speaks every clip and compares
  it with the recording: LSD in dB, SNR in dB and the length ratio
  (`audio_dsp.audio_quality`, which also reports `mel_l1` and the band energy ratios
  low/mid/high/top). Two models can rank differently on mel L1 and on what Griffin-Lim
  finally produces — the number in the report is now the second one.
- **`audio-info`.** What a checkpoint is, without loading it into an interface: parameters,
  vocabulary size and conversion, sample rate, mel bands, shape, speech rate, epochs and the
  per-epoch loss history 2.29 checkpoints keep (v1 files load and simply have none).
- **CLI and interfaces.** `audio-train --phone-style/--cache/--augment/--rt60`;
  `audio-generate --text-file` (a whole UTF-8 document) and `--texts/--out-folder` (one line
  per file, `0001.wav`…), `--max-seconds`, `--gap`; `audio-eval --audio-quality/--iterations`;
  `audio-info --json`. The Studio *Audio* tab has a *Text and loss* section with all of it,
  and its *Measure quality* line shows LSD and SNR beside the mel numbers. Every new label is
  in `auralite/locale/ru.json`.
- **One STFT window, one mel basis, one rounding.** `audio_dsp.stft_window` (cached),
  `log_mel_from_magnitude` and `mel_to_linear` are shared by training, evaluation and
  Griffin-Lim, and `sinusoid` moved to `auralite.engine.layers` so the audio model and the
  text models round positional encodings the same way.

Tests: `tests/test_audio_2290.py` (27 checks — the five conversions, the split of a long
text, the cache's identity and invalidation, the room, the loss weights, v1 and v2
checkpoints, the audio quality numbers, the CLI and the Studio form), plus 34 unchanged i18n
checks over the 19 new catalogue strings. `docs/audio.md` documents each setting.

**What the first CI run on this branch caught, and what changed because of it:**

- `sinusoid` was defined twice in `auralite/audio_engine.py` — imported at the top and still
  written out mid-module. `ruff check --select E9,F,B` (F811) failed in `lint`; the whole-block
  definition is gone and the module says where the function lives now. `sinusoid` came back
  into the module's `__all__`, so `from auralite.audio_engine import sinusoid` keeps working.
- The Audio tab moved next to Images in the Studio, and three window tests still expected
  thirteen tabs and the old indices (`studio`, `coverage` jobs): 5 failures on the first run.
  `test_studio_qt.py` (tab list, `goto("export")`, the Library index, the self-test line) and
  `test_studio_v2250.py` (the 2.26 tab slice) now name Audio. 99 Qt checks pass.
- Four tests assumed the optional `safetensors` package wherever they ran: the new
  `test_audio_2290.py` case, the 2.28 `test_audio_engine.py` round trip and
  `test_audio_cli.py` case, and `tests/test_gui_audio.py::test_save_and_load_model` — that
  last one saves a `.safetensors` file and asserted it existed, so on the `[test]` legs,
  which have no safetensors, it failed on an empty file. They now state the dependency with
  `tests._integration.require("safetensors")` (skip without the extra, failure in the job that
  installs it), the GUI case runs once per format (`.pt`, `.safetensors`), and the
  `optional-deps` job runs all four audio files, as `tests/test_release.py` requires of every
  file that calls `require()`.
- One test compared `path.rsplit("/", 1)[-1]` — fine on Linux and macOS, wrong on Windows,
  where `speak_to_folder` returns backslashes (`tests (windows-latest, 3.11)` failed on it).
  It uses `pathlib.Path(...).name` now.

**What the second run caught** — a different, older set:

- `pyright` went from 251 errors to 256, and the ratchet refuses growth. The five came from this
  release's own files: `AudioTTSEngine.model` and `.vocab` are `Optional` (an engine may know
  nothing yet), and `train()`, `generate_mel()`, `evaluate(audio=True)` and the 2.29 tests read
  them as if they were not. `train()` now keeps the model it trains in a local `net` and says
  what a resume without a model means; `_need_model()` states the model-and-vocabulary
  precondition once; the tests assert the values they were already assuming
  (`_trained()` in `test_audio_2290.py`, an `isinstance(..., torch.Tensor)` before a `.weight`
  or a `.grad` in `test_model5_parity.py`), which is what those tests wanted to check anyway.
  All four files are at zero now, and `tests/test_release.py` lost its five unrelated ones.
- `tests`, "one file per process" (`2.28.3`) ran a bash `for` loop under **PowerShell** on
  `windows-latest`: `ParserError: Missing opening '(' after keyword 'for'`, with the suite
  itself green. The step names `shell: bash`. The same step now skips the seven files that
  cannot pass on the plain `[test]` legs — six need `require()`d packages and
  `test_studio_qt.py` drives the whole Studio for minutes. Each of them already runs where
  its packages exist (`integrations` for the `hf` files, `optional-deps` for the rest,
  `studio` for the Qt one) and in the one-process step above; in this step five were over the
  300 s timeout and one skipped, and the step called that a failure.

# 🧹 v2.28.3 — the audit pass: two red tests, a stale parameter name, and English in the code

An outside read-through of 2.28.2 found two failing tests, a training parameter that was
accepted and silently ignored, documentation that had drifted from the code, and ~50 lines of
Russian comments and docstrings inside an otherwise English package. None of it changed a
number in a measured run; all of it made the repository say what it does.

- **`use_stochastic_round` is gone from `KNOWN_TRAIN_PARAMS`.** It was listed as a training
  parameter but `_train_impl` never read it, so `train(..., {"use_stochastic_round": False})`
  was accepted and ignored — exactly the silent typo the list exists to catch. The key that is
  read is `stochastic_round` (the name the Muon optimizer and the Studio use).
  `tests/test_training_v29.py::test_known_train_params_match_what_train_reads` is green again.
- **The Studio's Train form sends the model-building settings only when they are set.** Since
  2.28 `pretrain_params()` wrote ten more keys (`truncated_init`, `init_std`, `use_layer_scale`,
  `layer_scale_init`, `fuse_projections`, `stochastic_round`, `native_bf16`, `async_bookkeeper`,
  `bookkeeper_lag`, `depth_scaled_init`) on every run, twice the rule it follows since 2.24 for
  the settings of a shape of one's own: a default form sends the `params` of 2.23 and leaves the
  rest to `train()`'s own defaults. One field keeps being written: `depth_scaled_init`, whose
  default in the form (True) differs from `train()`'s (False), so dropping it would change what
  a default form trains. New rule in `_set_init`, `tests/test_studio_v2240.py` and
  `tests/test_model5_parity.py` state it (`test_the_default_settings_train_as_before` was the
  second red test).
- **`README.md`'s *Technical Specifications* describe what the code does:** Muon for the hidden
  matrices plus AdamW for embeddings/norms/head (AdamW alone with `optimizer="adamw"`), QK-norm,
  WSD by default (cosine still there), and the one default recipe of 2.12 — instead of the
  2.4-era "AdamW + cosine", which had been contradicting the section above it for 16 releases.
- **The same drift in the docs:** the Audio page and the Studio's *Audio tab* heading said
  "2.28.3" (a version that did not exist yet; the feature shipped in 2.28), and the README and
  `docs/quickstart.md` still described `CHANGELOG.md` as "what changed in v2.6.5".
- **The code speaks English.** The 51 Russian comments and docstrings (`engine/bookkeeper.py`,
  `kernels/stochastic_round.py`, `kernels/swiglu.py`, `engine/{layers,model,optimizers,trainer}.py`
  and one test message) are translated, and the mis-spellings in them went with them.
  What a model sees and what a user reads stays English; the Russian interface lives in
  `auralite/locale/ru.json`, where it belongs.
- **The two copies of model5's block are gone.** `layers.GroupedQueryAttention` and
  `layers.PositionWiseFeedForward` were a second, unreferenced implementation of the same
  block next to `Attention`/`FeedForward` + `TransformerBlock.fuse_projections()` (which build
  exactly those modules, with the same `_muon_splits`). 91 lines fewer; two tests that only
  constructed the copies now run the same parity checks through a fused `TransformerBlock`.
- **The blocking lint step can no longer turn red by itself.** `ruff>=0.5` was unpinned while
  `ruff check --select E9,F,B` blocks CI: 0.17.7 found `B905` in `audio_engine.py` and
  `engine/optimizers.py` (two `zip()` calls without `strict`), which turned the job red in code
  nobody had touched. The lint extra now pins `ruff==0.17.7` and `pyright==1.1.414` like the
  existing pyright ratchet, and both `zip()` calls say `strict=True`.
- **A hung test file names itself.** `pytest` gained `timeout = 900` (the `timeouts` extra is
  `pytest-timeout`), and the `tests` CI job has a second step that runs every file in its own
  process with a 300-second timeout and fails with `::error::files that failed or timed out: …`
  — a run that stops making progress used to leave a bare 30-minute timeout and no file name.

# 📦 v2.28.2 — What the first nights on an i5-2400 showed: the numbers on screen

The first real runs of the article's showcase - a model trained from scratch overnight and a
fine-tune of Qwen3.5-0.8B on a Core i5-2400 - trained as they should; a few numbers on screen
did not. README and [docs/benchmark.md](docs/benchmark.md#two-nights-on-a-core-i5-2400-228)
now have the runs themselves.

- **The speed at the end of a run** counted the whole last epoch when *Finish*, a time limit
  or `max_steps` ended it early (and a continued epoch as a whole one): the last line said
  "1,803 tokens/s" for a run of 812. The engine's epoch-end event now counts the batches the
  session ran (`tokens_per_sec`, `batches_per_sec`).
- **The Library's chart counts optimizer steps**, as the run's facts do. The engine counts
  batches, and a step that adds several up (accumulation, or the memory plan's split batch)
  drew a fine-tune of 45 steps out to 180 (`Run.curve`).
- **The charts' value axis stays at or above zero** for values that never go below it (a
  fine-tune's loss had "-0.122" under its curve), and **the last label of the step axis**
  ends at the chart's edge instead of losing its last digit ("2 02").
- **The Generate tabs format the model's window** as a number of the interface's language:
  "262 144" in Russian, "262,144" in English, not "262144" (both interfaces).

# 📦 v2.28.1 — Every tab of the Studio scrolls, and the window fits a small screen

- **Every tab scrolls.** Chat, Generate, Library and Log were not in scroll areas, and
  Generate needs 849 px: the window could not be shorter than 929 px, taller than a 768 or
  800 px screen. The bottom of every tab - the scrolled ones too - lay below the screen,
  where no scroll bar could bring it up; a maximized window got the screen's height until
  the next layout grew it again, so only restoring and maximizing it again helped. Now each
  tab is a scroll area of its own (`ScrollPage`): the window's minimum height is about
  150 px, and every tab scrolls to its end in a 1024 x 560 window - also after its sections
  open and its reports grow (`tests/test_studio_v2281.py`).
- **The window opens within the screen**: 1080 x 800 where there is room, smaller where
  there is not (800 px and the title bar did not fit a 768 or 800 px screen). A size saved
  by an earlier session that no longer fits is made to fit, as before.
- **On Windows the display language comes first.** Both interfaces read Windows' display
  language before `$LANG`, which Git Bash, MSYS2 and Cygwin set to `en_US.UTF-8`: started
  from there, they spoke English on a Russian Windows. `AURALITE_LANG` still overrides it,
  and other systems read `$LANG` as before.

# 📦 v2.28.0 — AuraLite in Russian: both interfaces, one catalogue

The Studio and the classic interface (tkinter) speak English and Russian. They follow the
computer's language — Windows' display language, `$LANG` elsewhere — and *View → Language*
changes it: *Automatic (the computer's language)*, English or Russian, saved and spoken
from the next start; the window offers to restart now (the classic one waits while it is
busy and asks to save the model first). `AURALITE_LANG=ru` (or `en`) sets it for a start.
One catalogue, `auralite/locale/ru.json` (2,343 strings, keyed by the English text), serves
both interfaces and the texts they share — the advisor, the data check, the explained
errors, the Library, the wizard, the progress lines — so the two say the same thing in the
same words. Commands, the log and the console stay English, and so does what goes to a
model (the agent's tool descriptions).

- **Everything shown** is translated: the tabs, the menus, every label, button, hint and
  tooltip, the messages and their titles, the statuses and the progress of a run (the
  engine's English lines are translated where they are shown), the Library's facts and
  tables, the wizard, the explained errors with what to try. Qt's own buttons (Yes, No,
  Cancel, the wizard's) come from Qt's Russian translation.
- **Russian as it is written:** its three plural forms (one for 1, 21, 101; one for 2-4,
  22-24; one for 5-20), thousands parted by a space ("1,200" reads as one and a fifth
  there), counts written so that they read right with any number, the units in Russian
  (megabytes, tokens per second, minutes). A string the catalogue lacks stays English; a
  broken translation shows the English instead of breaking a window.
- **New run names** are made in the interface's language (a fine-tune of Qwen3.5-0.8B on
  chats.jsonl is named in Russian in the Russian interface) and kept with the run.
- **Both windows open wide enough for their tabs** when the screen has room — Russian titles
  are longer. The Studio widens its window (a size saved by an earlier session as well, when
  it is narrower than the tabs) instead of hiding tabs behind the scroll arrows. The classic
  window does the same (at 800 px even its English titles were squeezed), and on a screen
  too narrow for the row its titles move closer together before ttk clips them. The
  Library's and the wizard's columns fit their headings in either language.
- **A language saved before 2.28 is not a choice**: until one is picked in *View →
  Language*, both interfaces follow the computer (there was only English to choose).
- **Packaging:** the wheel and the sdist carry `auralite/locale/*.json`, the Windows app's
  spec copies it (PyInstaller does not take package data by itself), and the app's
  self-test names the languages it has — `smoke_app.py` checks that line.
- **Smaller:** the Libraries write sizes in the interface's language; the wizard's table
  writes "1.1B", not "1,084M"; the Studio's agent tools are described in it too.

# 📦 v2.27.0 — The classic interface gets the Library, the setup wizard, recorded Train runs and explained errors

The third step of bringing the Studio's features to the classic interface (tkinter): with it
the classic interface has all of them — the Russian interface comes next, for both. The two
run the same code for what is new here (`auralite/studio/libraryview.py`, `wizardplan.py`,
`trainform.py`: no toolkit inside), so they list the same runs in the same words and read
each other's settings files. [docs/classic.md](docs/classic.md) has the table of what is
where.

- **The Library tab** (classic): every run of the two interfaces and of `auralite train`,
  newest first, with a search; the selected run's facts, its curve (the training loss, the
  validation dots) and notes with a name. *Continue* goes on exactly where a stopped,
  failed or interrupted run stood; *Open the result* loads it into the chat; *Evaluate*
  has a chat model answer up to 30 of the dialogs its run held out (how often it stops by
  itself, how often it is exact), with *Stop*; *Train more* fine-tunes the result on;
  *Repeat* fills the run's tab with its settings and data; *Compare* draws two runs or
  more and marks what differs; *Delete…* removes the model files only or the whole run.
  The *Models* page (downloads, run results, saved and opened models, adapters, exports:
  chat, fine-tune, export, show, remove from the list, delete) and the *Datasets* page
  (fine-tune or train on it, show, remove, delete) show the room they take. A running run's
  row follows it every 3 seconds; the Start tab's interrupted run has *Show in the library*.
- **The setup wizard** (classic): *Tools → Setup wizard…* (Ctrl+N) or the Start tab's *Set
  up a run step by step…* — the goal, this computer (with the speed test), the data with
  its report, the model that fits (the advisor's table, the recommended one starred; a
  Hugging Face name or folder; a model of one's own to continue), the plan. *Finish* fills
  the Train or Fine-tune tab and, when asked, starts the run.
- **The Train tab's runs are recorded** in the library as the Studio's are: the curve,
  the settings, the data and this computer, a checkpoint every 10 minutes in the run's
  folder (an epoch autosave goes there too), the model at the end — a crash or a power
  cut costs at most ten minutes, and the run continues from the Library or the Start tab.
  New models, the model in memory trained further, LoRA and QLoRA on it, and preference
  pairs (recorded without checkpoints: they are short and start anew). The status says
  "Saved in the library: it can continue from there". `AURALITE_NO_RUNS=1` keeps the tab's
  runs out of the library, as it does for `auralite train`.
- **The Train tab's settings files are the Studio's**: *Save settings…* writes the Studio's
  format with the keys of 2.26 and before beside it (the Studio and older versions read
  it), *Load settings…* reads the Studio's files, this tab's and those of 2.26 and before,
  and selects their data. A size of the Studio's (25m, 45m, …) gives its shape.
- **Errors explained, and a log file** (classic): what went wrong in plain words and what
  to try — out of memory, a missing package and the extra that brings it, a file not
  found, no connection, no permission, a full disk — with *Open the log folder*, *Copy the
  details* and the details one click away, for every error a tab shows (it showed the
  exception's text). The details go to `~/.auralite/logs/classic.log` (2 MB, three old
  ones kept) with every uncaught error of a button, a key or a worker thread; *Tools → Open
  the log folder*, and *About* names the folder.
- **The Studio** loads the classic Train tab's settings files, those of 2.26 and before
  included; *Train more* of a new model's run no longer sets the fine-tune's passes to
  that run's 100 (its settings stay out: only a fine-tune's are applied). Its Library and
  wizard take their rows, texts and plan from the shared modules.
- **`auralite train --params`** (and `plan`, `image-train`): a missing file, a file that is
  not JSON or does not hold an object is said in one line (exit 2) instead of a traceback,
  and the JSON itself works too: `--params '{"epochs": 3}'`.
- **Smaller:** a run that trained the model in memory further says so ("Method: more"
  before); "1 document", not "1 documents"; a tiny model reads "36K", not "0.0M"; the
  explanation of an unknown error points to *Tools → Open the log folder* (it said Help).
- Next: the Russian interface, in the Studio and in the classic interface.

# 📦 v2.26.0 — The Studio makes images, runs the agent and shows the insights; the classic interface gets Start and Fine-tune

Part 3, the last, of moving everything the classic interface (tkinter) does into AuraLite
Studio — the Studio now has all of it — and the second step the other way: the classic
interface gets the Studio's Start and Fine-tune tabs. Both run the same code for them
(`auralite/studio/runner.py`, `finetuneform.py`, `settingsfile.py`, `startinfo.py`,
`agentmode.py`, `insights.py`, `imagegen.py`: no toolkit inside), so they show the same
choices, say the same things and read each other's settings files.
[docs/classic.md](docs/classic.md) has the table of what is where.

- **The Images tab** (Studio): an image generator of one's own, trained from scratch on a
  folder of images — diffusion, flow matching or a GAN, the presets and every setting of
  the classic Image tab (the network, the diffusion or flow process, the GAN, the
  optimization with validation, early stopping and autosave, classes from sub-folders).
  The setup's stages on the bar, the loss per epoch on the chart (a GAN's generator and
  discriminator), *Stop* keeps the weights so far. Samples with each type's samplers,
  steps, η, a seed, EMA weights, a class with guidance or the GAN's truncation; the images
  saved (with a grid), the model saved and opened, the quality measured against the folder
  (patch SWD). Generating, saving and opening need no Pillow (Qt writes the PNG files);
  training and the quality say when Pillow is missing. Closing the Studio or opening
  another generator asks first when the trained one is not saved.
- **The chat's agent mode** (Studio): the model calls tools — Python, commands, files in
  a temporary folder, a web search, a calculator — and reads their results before it
  answers. A warning the first time in a session (it is not a security boundary), a check
  box per tool, the steps an answer may take (1–30) and the seconds a tool may run
  (1–600), the log of every call and its result. One temporary folder per chat (a file
  the agent wrote is there for the next message), deleted by *New chat* or turning agent
  mode off. In the Windows app the Python tools use a Python on the PATH, or are off.
- **The chat's insights** (Studio): the 20 most frequent tokens of the last reply, and one
  layer's attention over the last exchange — the heads' average or one head, over the last
  8–256 tokens — drawn by the Studio itself (no matplotlib). AuraLite's own models only;
  a GGUF or transformers model says why not.
- **The classic interface's Start tab**: this computer, what fits it (the same lines as
  the Studio's), the speed test, the three ways in, the recent models, and a card for an
  interrupted run that continues it from its checkpoint exactly where it stood — a new
  model's run on the Train tab, a fine-tune on the Fine-tune tab — or dismisses it.
- **The classic interface's Fine-tune tab**: the base from the catalog (fits / tight /
  too big, the recommended one starred), a Hugging Face name or folder, an AuraLite file
  or the model in memory; the data's report; QLoRA, LoRA or every weight with the
  advanced settings, preference pairs' objective, beta and passes; the advisor's estimate;
  *Start*, *Finish*, *Stop*; save, chat, export, merge, save and load adapters afterwards;
  settings files the Studio reads too. Its runs are recorded in the library (the source
  shows as *the classic interface*) with a checkpoint every 10 minutes.
- **The classic Chat tab** chooses the agent's tools, its steps and the seconds per tool,
  warns once a session, keeps one temporary folder per chat (*Clear* deletes it) and puts
  the message back when the agent cannot start (no tool on); the attention map takes a
  head (or the average) and how many tokens it covers. The agent's fields start from
  `AURALITE_AGENT_MAX_ITERATIONS` and `AURALITE_AGENT_TOOL_TIMEOUT` in both interfaces.
- **The agent runs only the tools it was given.** `AuraLiteAgent(enabled_tools=...)` used
  the list for the system prompt only: a model that wrote a call to a tool left out of it
  still had it run. Such a call now gets an error naming the enabled tools. In streaming
  mode each step reports the call its result answers (every call of the turn before).
- **Fixed in the classic interface:** the attention map failed for every model (the
  engine returns one map per head, the plot wanted one); the agent's history left out the
  model's last reply; the session restored the first tab instead of the one shown last;
  merging LoRA adapters into a 4-bit base now asks first, as the Studio does (merged, every
  weight is float32).
- **Both interfaces:** "Training complete · 12 s. Saved in the library" (the period was
  missing), and an interrupted run whose checkpoint's step is unknown reads as two
  sentences.
- **The Windows app brings Pillow** (13.0.0), so the Images tab trains there; the app's
  smoke test has an eighth step: an image generator trained on a folder of PNG files
  writes its samples.
- Next: 2.27 brings the library, the setup wizard, recorded Train runs, explained errors
  and log files to the classic interface; then the Russian interface.

# 📦 v2.25.0 — The Studio quantizes, evaluates and opens every kind of model; the classic interface gets the Studio's menu

Part 2 of moving everything the classic interface (tkinter) does into AuraLite Studio, and
the first step the other way: the classic interface stays, and what the Studio has goes
into it as well. [docs/classic.md](docs/classic.md) has the table of what is where and
when the other side gets it.

- **The Model tab** (Studio): what the model in memory is — shape, tokenizer, template,
  parameters, the last loss; for a GGUF file llama.cpp's settings and its metadata; for a
  transformers model its name and LoRA. GGUF files open with llama.cpp's settings
  (context, GPU layers, threads, batch, chat format, chat completion, mmap, mlock — from
  the `AURALITE_GGUF_*` variables), and *File → Open* and the recent models use them too.
  Hugging Face models (a name or a downloaded folder) are imported into AuraLite (4 bits:
  NF4) or run by transformers: 4-bit, 8-bit or full precision, LoRA adapters on load or
  later, saved and loaded, the Hub both ways, *Trust remote code* only after a question,
  and a LoRA / QLoRA fine-tune on the training data or a text file with its passes,
  learning rate, batch, length and accumulation (the classic tab fixed them). AuraLite's
  own LoRA adapters are merged, saved and loaded. Without `transformers`, `peft` or
  `llama-cpp-python` the tab says what to install (prebuilt for llama.cpp).
- **The Quantize tab**: dynamic and static INT8, QAT, GPTQ, AWQ, HQQ and FP16 / BF16 /
  FP8, the bits each offers and only the settings it reads; calibration text from the
  training data (dialogs give the words of their turns, at most a million characters) or
  a file; the benchmark, every method compared in one table (Stop ends it), the quantized
  weights saved, *Back to the original*. A failed quantization leaves the model as it was.
- **The Evaluate tab**: a chat model on held-out dialogs — stopped by itself, exact
  replies, stray template markers, the replies' loss, examples — saved as JSON; benchmarks
  of lm-evaluation-harness with common tasks a click away (needs `pip install lm_eval`).
- **The classic interface gets the Studio's menu bar**: *File* (open, save, recent models,
  quit), *View* (the dark theme, now remembered), *Tools* (the benchmark with the Studio's
  choices — seconds per size and a fine-tune of a catalog model, a folder or a checkpoint;
  the speed test; the AuraLite folder; AuraLite Studio), *Help* (the guide, updates,
  about); the memory in use and the last speed test in the footer; HQQ in the Quant tab;
  a dialogs file calibrates with the words of its turns. The model's description and the
  chat evaluation's rows come from the same code in both interfaces.
- **AWQ searches the balance it is given.** `QuantConfig.awq_alpha` was read by nothing:
  the search tried its grid only. It now joins the grid; the default 0.5 is in the grid
  already, so the default result is the same.
- CI: the integrations job runs the Studio's Model tab with transformers and PEFT for real
  (a tiny Llama loaded with adapters, the adapters saved and loaded back exactly, a
  fine-tune, an import into AuraLite).
- Next: 2.26 brings images, the chat's agent mode and its plots to the Studio, and the
  Fine-tune and Start tabs to the classic interface; 2.27 the library, the wizard, run
  recording and log files to the classic interface; then the Russian interface.

# 📦 v2.24.0 — The Studio does what the classic interface's Train, Generate and Export tabs do

Part 1 of moving everything the classic interface (tkinter) does into AuraLite Studio —
the Windows app has no classic interface. Quantization, evaluation and the Model tab
(GGUF models in chat, the transformers backend, the Hub) follow in 2.25, images and the
chat's agent mode in 2.26, then the Studio in Russian (an English / Russian switch). The
classic interface stays and keeps being updated.

- **Train: everything the classic interface set.** *A shape of my own…* — layers, width,
  heads, key/value heads (grouped-query attention), the feed-forward width, ALiBi
  positions, QK-norm, one table for input and output, RoPE scaling — with its parameters,
  memory and speed shown as for the sizes. A tokenizer file of one's own (AuraLite's,
  `tokenizer.json`, `vocab.json` + `merges.txt`, a model's); *Train the tokenizer only…*
  and *Save the model's tokenizer…*. *Prepare the dataset…*: the text tokenized into token
  shards once (Stop keeps what is done). *Suggest* passes for about 20 tokens of text per
  parameter, and a patience. The model in memory trained further instead of a new one.
  Dialogs: the chat template, the prompt's weight, whole dialogs per window. Advanced:
  accumulation, the learning-rate schedule, Muon's learning rate, dropout, gradient
  clipping, `torch.compile`, every GPU (DDP). **Several computers**: this one as the main
  computer (with its address shown) or *Help another computer* — Join / Leave. *Save
  settings…* / *Load settings…* keep the form and the data in a file.
- **The Generate tab**: the model writes on from a prompt with temperature, top-k, top-p,
  min-p and the repetition penalty; a suggested length; the text as it is written or at
  once; one prompt per line as a batch; *thinking* (a draft first); web snippets
  (DuckDuckGo) as context; the whole history instead of the trained window; save, append
  to a file, copy, stop.
- **Export: a PyTorch 2 program (`.pt2`, runs without AuraLite), ONNX and TorchScript**,
  or `.pt2` and ONNX together into a folder; any batch size and length, the ONNX opset,
  trace or script. A format whose package is missing says what to install (the app does
  not include `onnx`).
- **Fine-tune:** which layers LoRA trains (every projection, attention, feed-forward);
  the beta and passes of preference pairs; settings files.
- **The Log tab** colours errors, warnings, epochs and finished work, and saves what it
  shows to a file (the classic Console). **The Studio opens on the tab it was closed on.**
- **The advisor is calibrated on the i5-2400's benchmarks**: training reaches 50 % of the
  measured matrix-product speed (2.19: 45 %). New models of 6.6M and 19M parameters train
  within 7 % of the estimate on the i5-2400 and on the 2-thread build machine; Qwen3.5
  0.8B LoRA ran at 16.1 tokens/s on the i5-2400 (2.23.1, 2 x 4 windows, 6.86 GB used for
  6.70 estimated) where the advisor says 12.6. With 8 GB, Qwen3.5 0.8B with QLoRA now fits
  a night (about 7 h; 2.23: Qwen2.5 0.5B).
- **Fixed:** preparing a dataset with the character tokenizer
  (`prepare_dataset(tokenizer_kind="char")`, the classic interface's *Prepare Dataset*
  with *Char-level*) always failed: it called `CharTokenizer.fit`, which does not exist.
- The language groundwork: `auralite.studio.i18n.tr()`, the new tabs' words go through
  it; the switch and the Russian words come when every tab is in the Studio.

# 📦 v2.23.1 — Qwen3.5's memory plan counts its linear attention; the benchmark shows a fine-tune's plan

- **Fine-tuning a Qwen3.5 no longer plans more memory than there is.** On the i5-2400 of
  the field test (16 GB, 8.89 GB free), `auralite bench --finetune` fine-tuned Qwen3.5 0.8B
  with LoRA in batches of 4 windows of 256 tokens and took 9.48 GB — more than was free, and
  Windows paged. The trainer's memory plan had counted the model as a plain transformer,
  without its 18 linear-attention layers, and saw 6.1 GB. Since 2.23.1 the plan knows a
  hybrid model's layers, and the estimate counts each kind by its own measure: a Gated
  DeltaNet layer keeps about 72,000 values per token for backward at the 0.8B's dims (its
  convolution's q, k and v, the delta rule's chunks, the gate and its norm), more than
  twice an attention layer's 29,600. Against what autograd saves, at seven sizes up to the
  0.8B's: within 3 % at the real dims, 7 % at the smallest. Batches of 4 are now estimated
  at 10.2 GB on that PC; with the model loaded, the plan reads a step's 8 windows one at a
  time (about 5.6 GB) — a few percent slower than batches of 4 that fit, much faster than
  paging. Plain models are estimated exactly as before.
- **The advisor's Qwen3.5 memory figures follow** (one window of 512 tokens): 0.8B with
  LoRA 7.4 GB (2.23.0: 6.6), 2B with QLoRA 8.0 GB (7.3). On a fast PC with 16 GB, Qwen3.5
  4B now needs gradient checkpointing — about 4 hours for 1,000 dialogs instead of 2.7 —
  and is still the recommendation.
- **The benchmark's fine-tune row shows the plan**: *Windows x passes* (`1 x 8`, `4 x 2`;
  `, checkpointing` when the plan recomputes the layers) and the plan's estimate next to the
  memory used, as the rows of new models do; the JSON adds `memory_estimate`,
  `memory_load` (the import's own peak) and `gradient_checkpointing`.
- **Measured on the i5-2400** (Windows 10, 4 threads, AVX, 76 GFLOP/s; 2.23.0's app): the
  benchmark's new 32-window steps measure 21 % (0.9M), 19 % (7M: 923 tokens/s, where the
  Studio trains it at 1,061) and 56 % (19M) more than 2.22's one-batch steps; Qwen3.5 0.8B
  fine-tunes with LoRA at 14 tokens/s, faster than the advisor's 11 — two passes over 1,000
  dialogs take about 6 hours there. [training.md §23.3](docs/training.md#233-how-long-it-takes-on-a-cpu)
  and [benchmark.md](docs/benchmark.md) have the numbers.

# 📦 v2.23.0 — Qwen3.5 in AuraLite's own engine; the benchmark fine-tunes a model already downloaded

- **Qwen3.5** — 0.8B, 2B, 4B and 9B, released in March 2026 under Apache 2.0 — imports,
  fine-tunes with LoRA and QLoRA on the processor, chats, saves and exports like the
  models of 2.18.1: `auralite import hf:Qwen/Qwen3.5-0.8B`, `auralite train --resume
  hf:Qwen/Qwen3.5-0.8B --quantize nf4 --lora 16`, `auralite chat`, `auralite export
  --format hf|gguf`, and the Studio's Fine-tune tab. Qwen3.5 is a hybrid: three layers of
  four are **Gated DeltaNet linear attention** — a state of 128 × 128 numbers per head
  instead of every token's keys and values — and the fourth is attention with an output
  gate, a quarter of each head rotated (partial RoPE) and query/key norms. AuraLite
  computes the linear attention in plain PyTorch, on any processor: in chunks of 64
  tokens for training and prompts, token by token from its state while it writes.
  The published checkpoints are multimodal: the text part is imported, the vision encoder
  and the multi-token-prediction head are left out (and the import says so).
- **The same model as transformers' and llama.cpp's.** A tiny random Qwen3.5 made by
  transformers 5.22 computes the same logits in AuraLite (largest difference 0.0; a cached
  generation step within 1e-6); the Hugging Face export (`Qwen3_5ForCausalLM`) loads back
  in transformers with the same logits; the GGUF export (llama.cpp's `qwen35`) computes
  AuraLite's logits in llama.cpp 0.3.36 within 8e-5 (F32) over 100 tokens, also with the
  prompt in two calls, and gives the same token ids. The real 0.8B was not run on the
  build machine (2 GB of memory).
- **The chat template `qwen3_5`** writes a conversation as Qwen3.5's own template does
  with thinking off — the reply after an empty `<think></think>` block, the earlier
  replies without it (the same text, compared with jinja2) — for chat and for
  fine-tuning dialogs.
- **The Studio's catalog lists Qwen3.5 first**; the models before it (Qwen2.5, Qwen3,
  Llama 3, Mistral, SmolLM2) stay below, marked *(older)*. The advisor (`auralite doctor`,
  the wizard) recommends a Qwen3.5 when one fits the memory and finishes overnight, else
  the largest older model that does: Qwen3.5 0.8B with LoRA on 16 GB and an i5-2400,
  Qwen3.5 2B on 32 GB and 8 threads, Qwen2.5 0.5B on 8 GB (where Qwen3.5 0.8B takes about
  8 hours), SmolLM2 135M on 4 GB. The memory estimate and the parameter counts know the
  linear attention (the 0.8B's text part: 752,393,024 parameters, as the real model).
- **The benchmark fine-tunes a model already on the computer**: `auralite bench --finetune
  D:\models\Qwen3.5-0.8B` (the folder of a downloaded Hugging Face model) or `--finetune
  my-chat-model.pt` (an AuraLite checkpoint); a path that is neither stops the benchmark
  at once, not after the other sizes. The default model is Qwen3.5 0.8B (2.22: Qwen2.5
  0.5B). In the Studio, *Tools → Benchmark…* opens a dialog: the seconds per size and, if
  asked, the model to fine-tune — from the catalog or one on the disk (*Folder…*,
  *File…*) — with LoRA, QLoRA or Auto; Start waits for a path that is a model, and the
  next benchmark opens with the same choices.
- **The benchmark trains with 32 windows a step**, in batches of 8 — the Studio's batch.
  2.22 made a step of every 8 windows and paid the optimizer's step (Muon's) four times as
  often as the Studio: on the field test's i5-2400 the 7M model measured 774 tokens/s
  where the Studio trained it at 1,061; 32 windows a step measured 12 % faster here. The
  report says how it trained (`accumulation_steps` in its settings).
- **Fixed: LoRA on a base stored in bfloat16.** A model imported with `--dtype bfloat16`
  (half the memory of float32) stopped at the first LoRA or QLoRA step ("expected m1 and
  m2 to have the same dtype") — every family, not only Qwen3.5. The adapters now compute in
  float32 and add their result in the base's dtype; a float32 base computes as before.
- **The real Qwen3.5-0.8B**, downloaded from the Hub on the build machine (2 GB of memory):
  imported in 4 bits with bfloat16 tables in 37 s and 1.2 GB, 752,393,024 parameters as
  the catalog counts them, its chat template recognized; it answers "Paris" to "What is
  the capital of France? Answer in one word." and 56 to seven times eight asked in
  Russian. A fine-tune of the whole model needs more memory than that machine has; its
  layers trained at their real dims in a 4-layer slice.

**What changed for existing users**

| | 2.23.0 | 2.22.0 |
|---|---|---|
| Qwen3.5 (0.8B–9B) | import, LoRA / QLoRA, chat, export to HF and GGUF | refused (`Qwen3_5ForConditionalGeneration`) |
| the Studio's model list | Qwen3.5 first, the rest marked *(older)* | Qwen2.5, Qwen3, Llama, Mistral, SmolLM2 |
| `auralite bench --finetune` | default Qwen3.5 0.8B; also a folder or a checkpoint | Qwen2.5 0.5B; `hf:` names and folders |
| *Tools → Benchmark…* | a dialog: seconds, the model to fine-tune (catalog, folder, file), the method | a yes/no question, no fine-tune |
| the benchmark's training steps | 8 windows × 4 per step | 8 windows per step |
| LoRA / QLoRA on a bfloat16 base | trains | stopped at the first step |

Models, checkpoints and adapters of other families are unchanged: `--lora-targets all`
names the new projections too, but a model records only the targets it has. Benchmark
reports of 2.22 and 2.23 differ in their steps (see above): compare like with like.

**The engine** (`auralite/engine/linear_attention.py`, new): `GatedDeltaNet` (the layer:
its projections, the causal convolution and its cache, the gated delta rule, the gated
RMS norm), `chunk_gated_delta_rule()` and `recurrent_gated_delta_rule()` (the two forms
of the rule; they agree to 1e-6). `ModernTransformer(layer_types=..., linear_attention=
{...}, attn_output_gate=True, rotary_dim=N)` builds a hybrid model (`is_hybrid`);
`Attention(rotary_dim=, output_gate=)` rotates part of a head and gates its output.
Checkpoints keep the new fields. The KV cache of a hybrid model cannot be rolled back to a
shorter prefix (the linear state has no history): generation feeds the prompt again, and
batched decoding (`chat-eval`, the server's batches) takes one reply at a time.
`nf4.QUANTIZABLE_LINEARS` and `LORA_TARGETS` include `W_g`, `in_proj_qkv`, `in_proj_z`,
`out_proj`. `LoRALayer.forward` computes in the adapter's dtype and returns the input's.

**Hugging Face** (`auralite/engine/hf_models.py`): `Qwen3_5ForConditionalGeneration` (the
`model.language_model.` prefix; vision and MTP tensors skipped, `info["left_out"]`) and
`Qwen3_5ForCausalLM`; q_proj split into the query and the gate; Qwen3.5's zero-centred
norms stored as ordinary ones (+1) and written back (−1); the mixture-of-experts variants
are refused by name. The export writes `Qwen3_5ForCausalLM` (`model_type:
qwen3_5_text`, no MTP layers).

**GGUF** (`auralite/engine/gguf_writer.py`): `qwen35` — the recurrent layers' tensors
(`attn_qkv`, `attn_gate`, `ssm_a` = −exp(A_log), `ssm_alpha`, `ssm_beta`, `ssm_conv1d`,
`ssm_dt.bias`, `ssm_norm`, `ssm_out`), the value heads in llama.cpp's order, the query and
its gate interleaved per head, `ssm.*`, `rope.dimension_sections`,
`attention.recurrent_layers`, `full_attention_interval`; Qwen3.5's pre-tokenizer.

**The Studio** (`auralite/studio/`): `catalog.py` — four Qwen3.5 entries, `BaseModel.older`
and `display_name`, the hybrid dims; `advisor.py` — the newer generation first among the
models that finish in time; `sizing.py` (engine) — parameters and memory of hybrid
models; `qt/bench_dialog.py` (new) — the Benchmark dialog (`DIALOGS["bench"]` answers it
in tests); `qt/window.py` — *Tools → Benchmark…* through it; the Fine-tune tab and the
wizard show *(older)*.

**The benchmark** (`auralite/bench.py`): `finetune_source()` (hub, folder, checkpoint, or
BenchError), `_finetune()` loads a checkpoint as the Studio opens one, `FINETUNE_MODEL`
`hf:Qwen/Qwen3.5-0.8B`, `ACCUMULATION = 4`. **The command line**: `--finetune [MODEL]`'s
help names folders and checkpoints.

**Docs**: docs/training.md § 23 (new: Qwen3.5 — what differs, the checks, CPU times,
reproduce), docs/benchmark.md, docs/studio.md, docs/faq.md § 27 (new: Qwen 3.5, 3.6,
3.8), docs/windows-app.md, README.

**Tests**: `tests/test_qwen35_v2230.py` (new) — the two forms of the delta rule, a layer
writing from its state, a hybrid model training and generating from its caches, LoRA and
4 bits on the new projections, checkpoints, Qwen3.5 checkpoints in both layouts imported
and exported, the GGUF layout, the chat template against Qwen's, the catalog, the memory
estimate, the advisor, LoRA on a bfloat16 base, and (integrations job) the logits against
transformers.
`tests/test_hf_native_real.py`: a Qwen3.5 GGUF in llama.cpp. `tests/test_bench_v2220.py`:
`finetune_source`, a wrong path failing first, a checkpoint and a Qwen3.5 folder
fine-tuned, `--finetune PATH`, the Benchmark dialog and its choices. CI's integrations job
runs `tests/test_qwen35_v2230.py`.

# 📦 v2.22.0 — `auralite bench`: a computer's numbers for training and writing in one command; the memory plan keeps a margin

- **`auralite bench`** (and *Tools → Benchmark…* in the Studio) measures in a few minutes,
  offline, what a computer does for AuraLite: the processor and a one-second speed test,
  then three sizes of a new model — 0.9M, 7M and 19M parameters — each trained for a
  minute on a built-in text with the Studio's settings (BPE 512, a window of 256 tokens,
  Muon): training tokens per second, the tokens a night of training reads, the memory the
  run took against the estimate the memory plan works with, and how fast each writes.
  `--finetune` adds a LoRA fine-tune of a ready model (Qwen2.5 0.5B by default, downloaded
  once); `--data FILE` trains on your text and adds how long one pass over it takes. The
  result is a Markdown table for an article or a README and the same numbers as JSON, in
  `~/.auralite/bench/bench-<processor>-<date>.md` / `.json`.
- Every size runs in a process of its own: its memory is measured alone, and a size that
  runs out of memory is reported as "out of memory" while the others go on. The Studio's
  process does not keep the gigabyte a benchmark takes.
- **The memory plan keeps a margin.** `memory_plan="auto"` (the Studio's default) planned
  a run for 85 % of the free memory; on a computer with 2 GB the Studio's 7M run (batches
  of 16 windows) was killed for want of memory. The benchmark measures both numbers: a run
  takes about a quarter more than the estimate (0.62 GB against 0.49 GB for 7M parameters
  in a fresh process), and the free memory the system reports counts pages it would rather
  keep. The plan uses 70 % now: the same run takes batches of 8 × 4 steps and goes through.
  Computers with room to spare are not affected — the plan only splits a batch that does
  not fit.

**What changed for existing users**

| | 2.22.0 | 2.21.3 |
|---|---|---|
| `auralite bench` | new: three sizes of a new model, training and writing speed, memory; `--finetune`, `--data`, `--quick` | — |
| the Studio's Tools menu | *Benchmark…* (stops the benchmark while it runs) | — |
| `memory_plan="auto"` | plans for 70 % of the free memory | 85 % |
| the app's README.txt and its check | `.\auralite.exe bench`; the check runs `bench --quick` (7 steps) | 6 steps |

Nothing else changes: models, checkpoints, the other commands and the Studio's tabs work
as in 2.21.3. A run whose batch fit before still fits; one that was split may be split
into smaller batches of the same total (the same steps, a little slower).

**The benchmark** (`auralite/bench.py`, new): `run_bench()` (the report as a dict),
`to_markdown()`, `summary_lines()`, `save_report()`, `file_stem()`, `bench_text()` (the
built-in text: sentences from a fixed list of words and a fixed seed), `SIZES`. A stage in
a child process is `auralite bench --child SPEC` (`child_main()`); `isolate=False` runs
them in the calling process. Training speed counts the steps after the first one, within
an epoch (its end can validate); memory is sampled five times a second.

**The command line** (`auralite/cli.py`): `auralite bench [--quick] [--sizes LIST]
[--seconds S] [--data FILE] [--finetune [MODEL]] [--method lora|qlora] [--threads N]
[--out FOLDER] [--json]` — the table on stdout, progress on stderr; `python -m
auralite.bench` is the same.

**The Studio** (`auralite/studio/qt/window.py`): *Tools → Benchmark…* asks, runs the
benchmark in the background (its stages in the status bar and the log), then shows the
result and where the report is.

**The memory plan** (`auralite/engine/trainer.py`): `_MEMORY_MARGIN` 0.85 → 0.7.

**The app** (`packaging/app/build_app.py`, `smoke_app.py`): README.txt lists
`.\auralite.exe bench`; the check's seventh step runs `bench --quick --sizes tiny` and
looks for the table and the two report files.

**Docs**: docs/benchmark.md (new: what it measures, the report, reading the numbers, an
example), docs/faq.md § 26, docs/studio.md, docs/windows-app.md, README.

**Tests**: `tests/test_bench_v2220.py` (new) — real benchmarks (in child processes and
in-process), the report and its file names, a text of one's own, Stop, a stage that ends
without a result, a fine-tune of a local Hugging Face model, the command line, *Tools →
Benchmark* and its Stop, README.txt and the smoke step, the memory plan's margin.
`tests/test_bundle_v221.py`: the smoke test's steps.

# 📦 v2.21.3 — a run that stops early ends where it stood; the Chat tab continues the text of a model trained on plain text; `.\auralite.exe` in doctor's commands

From a field test of 2.21.2 on a PC from 2011 (Core i5-2400, 16 GB, Windows 10): a
new 7M-parameter model trained in the Studio on one story, 85,000 characters.

- **The chart drew a run that stopped early as flat lines to the end.** The run was
  allowed 90 minutes and 100 passes; validation stopped improving after 12½ minutes
  and early stopping ended the run at 14 % of its plan. 2.21.2 took the end of a run
  for 100 %: its last epoch's end jumped there, and the chart drew the last losses
  flat from 14 % to the right edge. A run that stops early (early stopping, *Finish*,
  *Stop*) reports the share it reached now; the Studio's bar shows 100 % when a run
  ended by itself — not after *Stop* — and the chart spreads its points over the
  whole width.
- **The Chat tab wrapped a model of plain text in ChatML.** A model that has only
  read a story has never seen `<|im_start|>user`: its replies began in the middle of
  a word and ran on to the token limit. A checkpoint says what its model learned to
  write now (`trained_on`: text or dialogs), and the Chat tab continues the text for
  a model of text (*Template*: *auto*, or *continue the text* for any model): what
  you type is the start of a text, the reply what the model writes on.
  `auralite chat` says so and points to `auralite generate`.
- **doctor's commands in the app said `auralite train …`**, which PowerShell finds
  on PATH — another AuraLite, when one is installed with pip — not the app. They
  begin with `.\auralite.exe` in the app, like 2.21.2's hints.
- **The run was called "Train a new 25m model"** beside "7M parameters" in the
  status bar. A new model's run and doctor's from-scratch line give its real size:
  "Train a new 7M model on noch.txt", "Recommended: a 7M model from scratch (preset
  25m)".
- **A note when the text is small for the model.** The story was some 30,000 tokens
  for 7M parameters, over 200 parameters per token: the model learned it by heart
  (training loss 2.8, validation 4.5). The Studio warned about little text below
  20,000 tokens only. The Train tab and `doctor --goal pretrain --data` say so past
  4 parameters per token now, with about how much text of the kind the size needs
  (some 9 MB for 7M parameters).

**What changed for existing users**

| | 2.21.3 | 2.21.2 |
|---|---|---|
| progress at the end of a run that stops early (early stopping, Finish) | the share it reached: of the epochs or of the time limit, whichever is further | 100 % at its last epoch's end |
| the Studio's bar and chart when a run ends by itself | 100 %; the chart spreads its points over the width | 100 %; the last losses flat to the right edge |
| … when *Stop* ends it | where it stood | where it stood |
| a checkpoint (`.pt`, `.safetensors`, LoRA adapters) | `trained_on`: `"text"` or `"dialogs"` | — |
| the Chat tab with a model trained on plain text | continues the text (*auto*; *continue the text* for any model) | ChatML |
| `auralite chat` with such a model | a note: it continues text, `auralite generate` | — |
| doctor's commands in the app | `.\auralite.exe train …` | `auralite train …` |
| a new model's run in the Library | "Train a new 7M model on noch.txt" | "Train a new 25m model on noch.txt" |
| a text small for the model's size | a note past 4 parameters per token, with the text it needs | a warning below 20,000 tokens |

Nothing else changes: models, the other commands and the classic GUI work as in
2.21.2. Older checkpoints load as before; one without `trained_on` tells it by the
run it kept (saved with its optimizer, as the Studio and `auralite train` save),
else it chats as before. A run's own numbers — its loss, steps and time — are the
same; only the last point of a run that stops early moved.

**Progress** (`auralite/engine/trainer.py`, `auralite/studio/progress.py`,
`auralite/studio/qt/widgets.py`, `tab_train.py`, `tab_finetune.py`)

- The epoch's end where a run ends shows 100 % only when its planned end came: its
  last epoch, max_steps, or the time limit spent. An early stop and a finish keep
  `run_percent`'s share.
- `ProgressTracker.complete()` moves the points so the last sits at 100;
  `ended_by_itself(summary, stopped)`; `RunPanel.end(text, complete=False)`.

**What a model learned to write** (`auralite/engine/_legacy.py`, `trainer.py`,
`adapters.py`, `preference.py`)

- `engine.trained_on`: set when a run builds a new model (from its data: dialogs,
  or text) and when a run continuing a model on dialogs ends; DPO and SimPO set
  dialogs. Kept in `.pt` and `.safetensors` checkpoints and in adapters; an older
  checkpoint's `run_state` tells it. A GGUF file, a Hugging Face import and
  unloading clear it; Stop before the first step restores it.
- `engine.continues_text()`: a model of AuraLite's own, trained on text only.

**Chat** (`auralite/studio/qt/tab_chat.py`, `auralite/cli.py`): the template list is
*auto*, *continue the text*, then the templates; continuing calls
`generate_streaming` on the last message (top-k 40, top-p 0.9, repetition penalty
1.1), the system prompt aside. A reply cut inside a letter's bytes at the token
limit no longer ends in U+FFFD.

**doctor** (`auralite/cli.py`, `auralite/studio/advisor.py`): the commands use
`bundle.console_command()` and quote paths with spaces; `size_text(params)`;
`small_text_note(fit, data)` with `PARAMS_PER_TOKEN = 4`.

**Docs**: docs/studio.md (chatting with a model trained from scratch), docs/faq.md
§ 25, docs/windows-app.md (`generate` for a model of text).

**Tests**: `tests/test_studio_v2213.py` (new) — real runs ended by early stopping,
Finish, their epochs and their time; the tracker and the panel; the run's name and
the size note in the Train tab; the Chat tab continuing a model of text; what a
model learned through `.pt`, `.safetensors`, adapters, an older checkpoint's run,
a new model, Stop and unloading; `auralite chat`'s note; doctor's commands in the
app and out of it.

# 📦 v2.21.2 — the Studio's chart and progress bar never go back; the RAM the Studio uses on Windows; `.\auralite.exe` in every hint

From the first runs of the Windows app on a PC from 2011:

- **The training chart turned back at every epoch's end**, and the progress bar
  with it, in a run with a time limit — and the Studio sets one (60 minutes by
  default). An epoch's steps took their place from the share of the time limit
  spent, its validation and its end from the share of the epochs done; when the
  two differ, the line went back to the validation point and on again. Every event
  of an epoch now has one measure: the share of the epochs (of max_steps when they
  end the run first) or of the time limit, whichever is further, since the first
  of them to run out ends the run.
- **"RAM: 0.0 GB"** in the Studio's status bar on Windows. GetProcessMemoryInfo was
  called without its types declared, so ctypes passed the process' pseudo-handle as
  a 32-bit number and the call failed on 64-bit Windows. psutil — which the app
  brings — answers first now, and the system call has its types.
- **`auralite.exe doctor` answered `invalid choice: 'doctor'`.** That was another
  `auralite.exe`: PowerShell runs nothing from the current folder by its name
  alone, and found an AuraLite 2.18.0 installed with pip on PATH. The hints of the
  app, its README.txt and the guide now say `.\auralite.exe`, which PowerShell and
  cmd both run; `.\auralite.exe doctor` says when `auralite` alone runs another
  AuraLite; `doctor --out FILE` writes the report in UTF-8 — PowerShell's `>`
  garbles letters outside ASCII, a user name in Cyrillic among them.
- The Train tab lists a model size by its real parameters and shape — "7M
  parameters - 8 layers, width 256" — instead of "25m: 7M parameters". The preset's
  name is its size with a large vocabulary; it is the tooltip now.

**What changed for existing users**

| | 2.21.2 | 2.21.1 |
|---|---|---|
| progress of a run with a time limit (chart's x, progress bar) | one measure for every event: the share of the epochs or of the time limit, whichever is further | steps: the time's share; validation and the epoch's end: the epochs' share — the line and the bar went back at every epoch's end |
| the Studio's progress | never goes back (the bar, the chart) | followed every event |
| "RAM" in the status bar on Windows | what the Studio's process uses (psutil, or GetProcessMemoryInfo with its types) | 0.0 GB |
| how the hints say the console program | `.\auralite.exe doctor --studio (in a console opened in <the app's folder>)` | the full path, in quotes when it has a space — which PowerShell does not run |
| README.txt in the app | `.\auralite.exe …`, PowerShell or cmd | `auralite.exe …`, "open a terminal here" |
| `auralite doctor` | `--out FILE`: the report in UTF-8 as well; in the app, says when `auralite` alone runs another AuraLite | — |
| a model size in the Train tab | `7M parameters - 8 layers, width 256` (tooltip: the preset) | `25m: 7M parameters` |

Nothing else changes: models, checkpoints, the other commands and the classic GUI
work as in 2.21.1. A run's own numbers — its loss, its steps, its time — are the
same; only where their points sit on the chart and how far the bar shows changed.

**Training progress** (`auralite/engine/trainer.py`, `auralite/studio/progress.py`)

- `run_percent(epoch_progress)` in `train()`: one function for the percent of
  every event of an epoch — the steps, validation (both events), the epoch's end
  and a stop. `max(planned, ctl.fraction(planned))`, where `planned` is the share
  of the epochs, or of max_steps when they end the run first, and
  `TrainControl.fraction` the share of a time budget (unchanged). Below 100
  (99.99) while the run goes on — a time limit's cooldown can outlast the limit;
  the end of the epoch where the run ends (its last, a spent budget, a finish)
  shows 100 %.
- `ProgressTracker.update`: the percent never falls below the last one of the run.

**Memory** (`auralite/studio/hardware.py`): `process_memory()` asks psutil first;
`_windows_working_set()` declares `GetCurrentProcess`'s return as a pointer-sized
handle and `GetProcessMemoryInfo`'s arguments.

**The console** (`auralite/bundle.py`, `auralite/studio/app.py`, `auralite/cli.py`,
`packaging/app/build_app.py`)

- `bundle.console_command(*args)`: the line to type — in the app `.\auralite.exe`
  (`./auralite` on Linux), else `auralite`. `bundle.console_hint(*args)` adds the
  folder to open the console in. The Studio's start-up hints (a failure, a crash)
  use it.
- `bundle.other_cli_on_path()`: inside the app, the first `auralite.exe` on PATH
  when it is not the app's own; `auralite doctor` names it.
- `auralite doctor --out FILE`.
- README.txt: `.\auralite.exe …`, how to open PowerShell or cmd in the folder, and
  `doctor --studio --out r.txt`.

**Train tab** (`auralite/studio/advisor.py`, `auralite/studio/qt/tab_train.py`):
`preset_label(fit)`; the preset is each item's tooltip.

**Docs**: docs/windows-app.md (the command line with `.\`, why, and `--out`;
`.\auralite.exe studio --self-test` instead of the Studio's program in quotes),
docs/faq.md § 24 (`invalid choice: 'doctor'`), README.

**Tests**: `tests/test_studio_fixes_v2212.py` (new) — a timed run's progress in
order (a real run), the tracker, the memory on Windows (fake DLLs), the console
lines and hints, the other `auralite` on PATH, `doctor --out`, README.txt, the
Train tab's sizes. `tests/test_bundle_v221.py`: the start-up hints name
`.\auralite.exe` and the folder.

# 📦 v2.21.1 — the Windows app reaches the release: its check runs to the end, and runs the app under a Russian Windows user name

2.21.0 built the Windows app, but CI's and the Release workflow's check of it ended in
its first second, so the Release workflow attached no zip to 2.21.0. The check
stopped at its own first line: `smoke_app.py` prints the folder it unzips the app
into — a name with Russian letters, on purpose — and Python on Windows writes a pipe
(CI's log) in the ANSI code page, which has no Cyrillic: `UnicodeEncodeError`.
Nothing of the app was checked. `smoke_app.py` and `build_app.py` now print UTF-8 to
any console or pipe, and the check runs the app the way many of its users meet it:
with a Windows user name in Cyrillic letters, and so `%USERPROFILE%\.auralite`, the
temporary folder and the documents it trains on in such a folder. A failed check also
leaves the end of its output as an annotation on the run's page.

**What changed for existing users**

| | 2.21.1 | 2.21.0 |
|---|---|---|
| `AuraLite-Studio-<version>-windows-x64.zip` in the release | attached once the check passes | not attached: the check failed on its own first line (the zip is only in CI's artifacts) |
| `smoke_app.py`, `build_app.py` writing to a pipe or a file on Windows | UTF-8 | the ANSI code page: a path with Russian letters ended them with `UnicodeEncodeError` |
| where the check keeps the app's data, temporary files and training files | under a folder with a Russian name, as in `C:\Users\<name>` | a folder named `home`; the runner's `TEMP` |
| a failed check on GitHub Actions | also an annotation with the end of its output (`smoke_app.py` per check, `build_app.py`'s error) | only in the log, which needs signing in |

Nothing else changes: the app's code, the Studio and the packages on PyPI are as in
2.21.0.

**`packaging/app/smoke_app.py`**

- `utf8_output()` first: stdout and stderr in UTF-8 (`errors="replace"`) whatever the
  console or pipe.
- `USER_FOLDER`: a Windows user name in Russian (the escaped letters of "User", the
  name many Russian Windows installs give the first account). `AURALITE_HOME` is its
  `.auralite`, `TEMP` / `TMP` / `TMPDIR` its `AppData\Local\Temp`, and the text,
  parameters, model and shards of the `train` and `workers` checks are in its
  `Documents`.
- On GitHub Actions (`GITHUB_ACTIONS=true`) every failed check prints
  `::error title=smoke: <check>::` with the last 60 lines (at most 6,000 characters)
  of its output, and a crash of the script prints its traceback the same way: the
  run's page and the check run's annotations show them without signing in.

**`packaging/app/build_app.py`**: `utf8_output()` as well, and on GitHub Actions a
`BuildError` is also an annotation.

**Docs**: docs/windows-app.md (what the check covers; the zip is about 250 MB, as
2.21.0's build in CI: 242 MB), docs/releasing.md (a failed build or check leaves an
annotation; a fix in the code comes with a patch release, since both jobs build from
the tag).

**Tests**: `tests/test_windows_app_v2211.py` (new): the check as CI's Windows runner
runs it (a pipe in cp1252) on a zip, to its end; UTF-8 output in both scripts; the
Russian user folder for the app's data, temporary files and training files; the
annotations (escaping, failed checks only, GitHub Actions only, a crash of the
script, a failed build).

# 📦 v2.21.0 — AuraLite Studio, part 3: a Windows app that needs no Python; `auralite train` without pydantic; CI's coverage job green again

Every release now has a Windows app: `AuraLite-Studio-2.21.0-windows-x64.zip` with
AuraLite Studio, the `auralite` command and everything they run on — Python,
PyTorch and Qt. Unzip it anywhere, double-click `AuraLite Studio.exe`: the Studio
of 2.19 and 2.20 opens, with nothing to install. `auralite.exe` next to it is the
command line, your models and runs stay in `%USERPROFILE%\.auralite` (an update is
a new folder), and *Help → Check for updates* names the new zip. CI builds the app
on every push and checks it the way a user meets it; the Release workflow builds it
from the tag, checks it the same way and attaches it with its SHA-256 and signed
provenance. Two fixes came out of building it: without pydantic — a plain
`pip install auralite-ai`, and the app — `auralite train` refused every run, and
CI's coverage job failed on 2.20.0 because the Studio's Qt code was never run
there. Details: [docs/windows-app.md](docs/windows-app.md).

**What changed for existing users**

| | 2.21.0 | 2.20.0 |
|---|---|---|
| AuraLite on Windows without Python | the release's `AuraLite-Studio-<version>-windows-x64.zip`: unzip, start `AuraLite Studio.exe` | none (`build_exe.bat` built the classic GUI of 2.8 from a clone) |
| `auralite train` without pydantic (`pip install auralite-ai`, `[studio]` — no `[serve]`) | trains | refused every run: *invalid training parameters: AuraLiteConfig.__init__() got an unexpected keyword argument 'seq_length'* |
| `auralite studio --self-test` | the Studio's self-test, as `python -m auralite.studio --self-test` | no such option |
| the self-test's report | printed, and written to `~/.auralite/logs/studio-self-test.txt` | printed only |
| the Studio's icon | drawn at 16 to 256 pixels | 64 pixels |
| CI's `coverage` job | runs the Studio's Qt suites too (PySide6, offscreen): 87.6 %, gate 85 % | without PySide6 the Qt code counted 0 %: 78.4 %, under the 80 % gate — red on 2.20.0 |
| CI's PyInstaller check | `windows-app` on every push: the release's build, checked by `smoke_app.py` | `pyinstaller-smoke`, by hand only, built the classic GUI of 2.8 |
| `build_exe.bat` | builds the release's Windows app (pinned packages) | the classic GUI of 2.8 with whatever was installed |

Nothing else changes: models, checkpoints, the commands, the Studio and the classic
GUI work as in 2.20.0. Installs from PyPI are the same packages as before.

**The Windows app** (`packaging/app/`, new; [docs/windows-app.md](docs/windows-app.md))

- One folder, two programs that share everything else: `AuraLite Studio.exe` (no
  console; started with none it runs the window in a child process it watches, as
  `auralite-studio` does since 2.19.1) and `auralite.exe` (the console command);
  `auralite-app.json` (version, platform, Python, PyTorch, Qt, date, commit),
  `README.txt`, `licenses\` (every bundled package's license files and
  `THIRD-PARTY-NOTICES.txt`; Qt under the LGPL-3.0 - PySide6's wheels carry no license
  file, so `licenses\Qt` has the LGPL-3.0 and GNU GPL texts from
  `packaging/app/licenses/`, and the notices say where Qt's source is), `_internal\`.
- Inside: Python 3.13, PyTorch 2.15.0 (CPU — a CUDA build is larger than the 2 GB a
  release may attach), PySide6-Essentials 6.9.3 — the last Qt for processors
  without SSE4.2, and the `studio` extra's minimum, so the app runs on any 64-bit
  processor —, NumPy, safetensors, tokenizers, zstandard, psutil. Left out: the
  classic interface, transformers / PEFT, Hugging Face datasets and Parquet, the
  server, ONNX, llama.cpp; each comes with AuraLite installed with Python, and the
  app says so when you reach one.
- `requirements.txt`: the build's exact pins (PyTorch from its CPU index,
  PyInstaller 6.22.3). `build_app.py` refuses to build when the environment differs
  from them or AuraLite is not installed from that very folder (versions and a
  digest of the code), draws the icon with the Studio's own drawing (an `.ico` of
  PNGs, 16–256 px), writes the programs' file properties, runs PyInstaller with
  `auralite_app.spec`, adds README.txt, auralite-app.json and the licenses, refuses
  a path longer than 160 characters inside the zip (Windows' 260 minus a deep
  Downloads folder: PyTorch's own license tree went past it), zips the folder and
  writes the SHA-256 (with `\n` on Windows too, for `sha256sum -c`).
- `auralite_app.spec`: `X utf8` for both programs — a frozen Python ignores
  `PYTHONUTF8` and `PYTHONIOENCODING`, and Windows' code page would fail on the
  first character outside it; `collect_submodules("auralite")` without the classic
  GUI; the metadata the doctor and the libraries read, without the license copies
  inside `*.dist-info` (PyInstaller collects PyTorch's itself); no UPX.
- The Visual C++ runtime: PyTorch 2.13+'s `torch_cpu.dll` links
  `vcruntime140_threads.dll`, which PyTorch's wheel does not ship and PyInstaller does
  not collect (it takes no DLL from Windows' folder that is not on its list). The spec
  puts the build machine's copy into the app, `rthook_vcruntime.py` loads it before
  PyTorch asks for it, and `build_app.py` refuses a build in which a DLL imports a part
  of the runtime the folder lacks. On Windows `smoke_app.py` checks that the
  self-test finds the app's own copies loaded.
- `entry_studio.py`, `entry_cli.py`: `multiprocessing.freeze_support()` first —
  worker processes of a frozen program start the program again.
- `smoke_app.py` checks a build the way a user meets it: unzipped into a folder with a
  space and Cyrillic letters, `auralite --version`, `auralite doctor --studio`, the
  Studio's program with `--self-test` (its report file), a real start of the Studio's
  program with no console that closes itself (`AURALITE_STUDIO_SMOKE_SECONDS`), a
  training run and `auralite data prepare --workers 2 --no-fast`. It found two
  problems before anyone else did: `torch.utils.checkpoint` imports
  `torch.testing._internal` (so the app keeps it), and `auralite train` without
  pydantic (below).

**AuraLite inside the app** (`auralite/bundle.py`, new)

- `packaged()` (PyInstaller's `sys.frozen`), `app_folder()`, `studio_command()` /
  `cli_command()` (the app's own programs; `python -m` elsewhere), `app_info()` /
  `describe()` (auralite-app.json), `missing_part()` (inside the app: what it leaves
  out and the pip command that has it), `update_hint()`, `zip_name()`,
  `platform_tag()`, `EXTRAS` (module → pip extra, moved from the Studio's errors).
- The Studio (`studio/app.py`): `installation()` names the app; the fixes it
  suggests inside the app are a fresh copy of the app and `auralite.exe`, never pip
  or `python -m`; the self-test also writes its report to
  `logs/studio-self-test.txt` (the Studio's program has no console).
- `studio/updates.py`: the app asks GitHub for the latest release and names its zip
  for this computer — a release whose zip is not there yet is not offered as an
  update; elsewhere PyPI as before.
- `studio/errors.py`, `studio/hardware.py`: a package the app leaves out, a library
  that does not load, a processor without SSE4.2 — explained for the app.
- `studio/msvc_runtime.py`: the app's own `msvcp140.dll` (PyInstaller's folder) is
  one of the copies the newest is chosen from.
- `studio/qt/window.py`: no *Classic interface* in the app's Tools menu; *About*
  names the build; the log says when the window is open; `AURALITE_STUDIO_SMOKE_SECONDS`
  closes it — the setup wizard of a first start too — after that many seconds; the
  icon is `theme.icon_pixmap(size)`, any size.
- CLI: `auralite studio --self-test`; `auralite doctor --studio` runs it with
  `auralite.exe` in the app (a pipe reads nothing from a program without a console)
  and prints which app this is; inside the app a part it leaves out ends with what
  to do instead of a traceback, `auralite serve` too.

**`auralite train` without pydantic** (`auralite/engine/config.py`)

`auralite train` checks its parameters with `AuraLiteConfig` (since 2.6.5). With
pydantic that model keeps unknown keys (`extra="allow"`); without it the fallback was
a dataclass that refused every key it did not declare — `seq_length`, `epochs`,
`batch_size`, every training parameter. So without pydantic, which only `[serve]`,
`[full]` and `[test]` bring, the command refused every run, `--params` or not; CI
never saw it, every job installs pydantic. The fallback (`_PlainConfig`) now keeps
other keys as pydantic does and refuses what pydantic refuses (a size of 0, a
dropout of 1.5, `n_kv_heads` that does not divide `n_heads`).

**CI** (`.github/workflows/ci.yml`)

- `coverage`: installs `.[test,studio]` with Qt's system libraries and draws
  offscreen, so the Studio's Qt modules count; gate 85 % (87.6 % with 2.21.0's code,
  measured as the job runs). The job failed on 2.20.0 — every test passed, but
  without PySide6 the 3,600 statements of the Studio's Qt modules counted as 0 %.
- `windows-app` (replaces `pyinstaller-smoke`): Python 3.13 on windows-latest, the
  pinned packages, `build_app.py --zip`, `smoke_app.py` on the zip; the zip is the
  run's artifact for a week. The `workflow_dispatch` input of the old job is gone.

**Release** (`.github/workflows/release.yml`): `windows-app` builds and checks the
app from the tag; `windows-app-publish` attaches the zip and its `.sha256` with signed
provenance (`gh release upload --clobber`). `release`, `image` and `pypi` do not wait
for them. The release's text names the zip.

**Tests**: `tests/test_bundle_v221.py` (new): the bundle's facts in and out of the app,
the Studio's start, errors, updates, processor note and C++ runtime in the app, the CLI
in the app, the plain config and `auralite train` without pydantic, the window in the
app (no classic interface, the icon, a smoke start that closes the wizard), the build
script (pins, environment check, icon, file properties, README, path lengths, zip and
checksum, licenses), the spec, the entry scripts, the smoke test against a fake app, and
the CI and Release jobs. `tests/test_packaging.py`: `build_exe.bat` builds through
`packaging/app/`.

**Docs**: [docs/windows-app.md](docs/windows-app.md) (new: download and start,
requirements, where your things are, `auralite.exe`, updating, what the app leaves out,
if it does not start, building it yourself); README, docs/studio.md,
docs/quickstart.md, FAQ § 23, ARCHITECTURE, docs/releasing.md.

# 📦 v2.20.0 — AuraLite Studio, part 2: a library of runs, models and datasets; any run continues where it stood

Every training run is kept now — of the Studio's Train and Fine-tune tabs and of
`auralite train` — with its curve, settings, results and files, in
`~/.auralite/runs`. The Studio's new **Library** tab shows them: continue a
stopped, failed or interrupted run exactly where it stood, compare runs (their
curves and what differs), evaluate a chat model on the dialogs its run held
out, train a result further, repeat a run, keep notes; and the models and
datasets on the disk with the room they take. While a run trains the Studio
saves its checkpoint every 10 minutes, so a crash or a power cut costs at most
the last 10 minutes, and the Start tab offers to continue it. In a terminal the
same library is `auralite runs` (`list`, `show`, `compare`, `continue`,
`delete`). The engine underneath: `continue_run` now continues dialog runs too
— LoRA and QLoRA included —, ending with the same weights as a run that never
stopped. Details: [docs/studio.md § The
Library](docs/studio.md#the-library-runs-models-datasets-220) and
[docs/training.md § 22](docs/training.md#22-the-run-library-and-continuing-any-run-220).

**What changed for existing users**

| | 2.20.0 | 2.19.1 |
|---|---|---|
| a run of the Studio | recorded in the Library with its curve, settings, results and files; its model saved in the run's folder (`model.pt`), so closing the Studio loses nothing | the model only in memory until *Save* |
| a stopped or interrupted run | continues where it stood (*Continue* in the Library, the Start tab after a crash, `auralite runs continue`), from a checkpoint saved every 10 minutes and at the stop | starts over (texts and shards could continue from the command line only) |
| a run of `auralite train` | also recorded (`auralite runs`); `--no-record` or `AURALITE_NO_RUNS=1` keeps it out, `--run-name` names it; its files stay where `--model` / `--autosave` put them | not recorded |
| `continue_run` of a dialog run (API, `--continue-run`) | continues exactly: every weight, LoRA, QLoRA, packed dialogs, 8-bit AdamW; other dialogs are refused | refused: *a dialog run starts anew* |
| training a LoRA checkpoint on, when only its adapters trained | the Adam moments carry over | lost, with *could not restore optimizer state* |
| loading, importing or training a new model in the Studio | the old model is let go first (`unload_model`): the memory of one model | both models in memory for a moment — a second QLoRA run in a row could be killed on a small computer |
| the Studio's tabs | Start, Train, Fine-tune, Chat, Export, **Library**, Log | no Library |
| "Save a copy every N epochs" (Train tab) | into the run's checkpoint | one shared file, `~/.auralite/autosave/studio_new_model.pt` |

Nothing else changes: models, checkpoints and the other commands work as in
2.19.1; a checkpoint of 2.19 loads and trains as before (a dialog run saved by
2.19 cannot be continued with `continue_run`, as before: it kept no identity of
its dialogs).

**The run library** (`auralite/runs.py`, new)

- A run is a folder `~/.auralite/runs/<id>/` (`20261105-143012-finetune`):
  `run.json` (kind, method, base model, data, the engine's parameters, the
  Studio's settings, the computer, sessions, the engine's summary, files, notes,
  an evaluation), `metrics.jsonl` (a line per progress report, at most one
  every 2 s, and every validation and epoch end) and, for the Studio's runs,
  `checkpoint.pt` (where the run stands) and `model.pt` (its result).
- `RunRecorder`: `callback(inner)` records a run's progress and calls the
  progress callback it wraps (4-argument callbacks at epoch ends, as the engine
  would); `checkpoint_params(params)` saves the checkpoint every 10 minutes into
  the run's folder; `finish(summary, engine)` keeps the model — a stopped run
  where it stands (it continues from there), a finished one as `model.pt`
  without the optimizer state (its checkpoint is then deleted); `fail(error)`;
  `resume(run)` records a continued run as a new session of the same run;
  `save_and_finish` keeps the model where the run keeps it (its folder, or the
  `--model` of `auralite train`). Recording never stops a run: its own errors
  are logged, and a model that cannot be saved is noted in the record.
- Statuses: running, finished, stopped, failed, and *interrupted* — a running
  run whose process is gone (its heartbeat is written every 30 s; no
  heartbeat for 6 hours counts too).
- `Run.curve()`: the mean loss of the batches between two reports (the engine
  reports the mean of the epoch so far), and for a continued run the steps as
  they went in the end. `Run.continue_state()` says whether and why not.
- `list_runs`, `find_run` (an id, the start of it, or `last`),
  `compare_runs`, `describe_run`, `update_run` (name, notes, evaluation),
  `delete_run` (or only its model files; never files outside its folder),
  `continue_point`, `load_run_data` (the data read again as it was read),
  `held_out_dialogs`, `interrupted_runs`.

**`auralite runs`** (`list` [`--all`, `--json`], `show RUN` [`--json`],
`compare RUN RUN…`, `continue RUN`, `delete RUN` [`--files`, `--yes`]);
`auralite train` prints the id of the run it recorded, and after a stop also
`auralite runs continue ID`.

**AuraLite Studio: the Library tab** (`auralite/studio/qt/tab_library.py`,
`auralite/studio/library.py`)

- **Runs**: a table (name, status, kind, best validation loss, time, start)
  with a search; the selected run's facts, curve, name and notes; *Continue*
  (in the run's own tab, where its progress shows), *Open the result* (into
  Chat), *Evaluate* (up to 30 held-out dialogs, replies of at most 48 tokens:
  replies that stop by themselves, exact replies, the reply loss), *Train more*
  (the Fine-tune tab with the result as the base), *Repeat* (the run's tab with
  its settings, base and data), *Show files*, *Delete* (its model files, or the
  run); *Compare* two runs or more: their curves on one chart and their settings
  and results side by side, what differs in bold.
- **Models**: downloads, run results, saved models, LoRA adapters and exports,
  with their size — *Chat with it*, *Fine-tune it*, *Export it*, *Show in
  folder*, *Remove from the list*, *Delete*. **Datasets**: the data you checked
  or trained on (with how many runs used it) and prepared datasets. The top line:
  the room of AuraLite's own files and what is free on the disk.
- The Train and Fine-tune tabs record every run (once its base is loaded and its
  data read), save its checkpoint every 10 minutes and keep its model; their
  result line says *Saved in the library*. The Start tab offers to continue an
  interrupted run (*Continue it*, *Show in the library*, *Dismiss*). *Tools →
  Library* (Ctrl+L). Saved models, adapters, exports and checked data are
  remembered in `~/.auralite/library.json`.

**Engine**

- `continue_run` of dialog runs: the checkpoint keeps the identity of the
  dialogs (their number and the SHA-256 of their text in the run's template),
  checked before the model changes; the run keeps its optimizer and schedule;
  a dialog run that ends is marked finished like any other; `lora_embeddings`
  is kept in the run's parameters (its default depends on whether the base is
  4-bit). A run stopped at step 4 or 5 and continued ends with the same
  weights, bit for bit, as the uninterrupted run — every weight, LoRA, QLoRA,
  packed dialogs, an imported 4-bit model with 8-bit AdamW, from the model
  saved after the stop and from a timed autosave (tests); a real run of the
  Studio (SmolLM2-135M-Instruct, QLoRA on 2,000 dialogs, stopped at step 11 of
  24 and continued from the Library) ended with the same 1,323 tensors as the
  run that never stopped.
- `AuraLiteEngine.unload_model()`: releases the model and its training state.

**Fixed**

- Training a LoRA checkpoint on when only its adapters had trained (an imported
  model that knew the chat template's tokens, or text): its single optimizer
  group was taken for 2.7's group of every parameter, and the Adam moments were
  dropped.
- The Studio held two models in memory while it loaded, imported or trained a
  new one.

**Tests**: `tests/test_runs_v220.py` (the engine's continuation, the recorder,
the statuses, the commands), the Library in `tests/test_studio_qt.py`, the models
and datasets in `tests/test_studio_core.py`.

# 📦 v2.19.1 — AuraLite Studio never fails to start in silence: errors in a message box and a log, the C++ runtime PyTorch needs on Windows, `auralite doctor --studio`

On Windows `auralite-studio` runs under pythonw, which has no console and no
stderr at all, and 2.19.0 lost whatever stopped it before its window appeared —
a missing PySide6, a library that would not load, a crash inside Qt: nothing
showed up and nothing was logged. Now every start-up error is written to
`logs/studio.log` with its traceback and shown in a message box that needs no
Qt; without a console the app runs as a watched child process, so even a crash
inside Qt or PyTorch is reported, with how the process ended and its last lines.
Fixed on the way: on Windows, PyTorch 2.9 and newer failed with `[WinError 1114]
… c10.dll` behind a PySide6 older than 6.9.3, whose C++ runtime is older than
PyTorch needs (the Studio now loads the newest copy on the computer first, and
the `studio` extra requires PySide6 6.9.3); on Windows 10 before version 2004
the processor check took every processor for one without SSE4.2. `auralite
doctor --studio` starts the Studio in a fresh process and prints what it found —
an install older than its code too, the kind that has no `auralite-studio`
command. Details: [docs/studio.md § If the Studio does not
start](docs/studio.md#if-the-studio-does-not-start).

**What changed for existing users**

| | 2.19.1 | 2.19.0 |
|---|---|---|
| an error while the Studio starts | in `logs/studio.log` with its traceback and in a message box (Windows' own, or tkinter's), with or without a console | printed to the console — lost under `auralite-studio` on Windows (pythonw has no stderr) |
| `auralite-studio` without a console | the app runs as a child process (`logs/studio-output.log`, faulthandler's stack in `logs/studio-faults.log`); a crash is shown with how it ended (access violation, abort, …), its last lines and what to do | one process; a crash inside Qt or PyTorch ends it without a word |
| `msvcp140.dll` on Windows | the newest copy on the computer (Windows', shiboken6's, PySide6's), loaded before Qt and PyTorch | the copy Qt loads first: PySide6 before 6.9.3 brings 14.29 / 14.39, and PyTorch 2.9+ then fails with `WinError 1114` |
| the `studio` extra | `PySide6-Essentials>=6.9.3` | `PySide6-Essentials>=6.6` |
| without PySide6 | names `<this Python> -m pip install "PySide6-Essentials>=6.9.3"` | names `pip install "auralite-ai[studio]"`, which installs nothing over an install from a folder made before 2.19 |
| SSE4.2 / POPCNT on Windows 10 before 2004 | read from CPUID (through NumPy) | *no* on every processor: with Qt 6.10+ the Studio refused to start |
| `auralite doctor` | `--studio`: the self-test in a fresh process, exit code 1 when the window does not start; names an install older than the code | — |
| errors explained | also libraries that would not load (`WinError` 126 / 127 / 193 / 1114, *DLL load failed*, missing Linux libraries), with what to install | — |

Nothing else changes: models, checkpoints, the other commands, the server and
the classic GUI work as in 2.19.0.

**Start-up** (`auralite/studio/app.py`)

- `main()`: without a console (pythonw: no `sys.stderr`) the app starts itself
  again as a child process (`--studio-child`, no console window,
  `PYTHONIOENCODING=utf-8`, `QT_FORCE_STDERR_LOGGING=1` — Qt without a console
  logs to the debugger) with its output in `logs/studio-output.log`. Exit codes
  0, 1, 2 and 130 mean the child has told the user itself; anything else is a
  crash: a message box with how the process ended (Windows' NTSTATUS names,
  signals elsewhere), its last lines and a hint (an incompatible processor, a
  missing platform plugin, a DLL).
- The start: the log first, then faulthandler (`logs/studio-faults.log`), the
  C++ runtime, the Qt check, the window. Every exception is logged with its
  traceback and shown by `failure_text()`: what it means, what to do, where the
  log is.
- `qt_problem()`: a PySide6 that is installed but does not load raises its
  `ImportError` (a library problem) instead of being taken for a missing one;
  `install_command()` names this very Python (`python.exe`, not `pythonw.exe`).
- `self_test()` (`python -m auralite.studio --self-test`): the system, the
  installed package, on Windows the `msvcp140.dll` copies and the one loaded
  first, Qt and its platform, the window's tabs, PyTorch, the processor, then
  `RESULT: OK` with the time, or why not.
- `installation()`: an install from a folder (`pip install -e .`) keeps the
  metadata of its day — one made before 2.19 has neither the `auralite-studio`
  command nor the `studio` extra. The self-test and `auralite doctor` name the
  command that installs it again.

**Windows' C++ runtime** (`auralite/studio/msvc_runtime.py`, new): the
`msvcp140.dll` copies with their file versions; `prepare_runtime()` loads the
newest before Qt and PyTorch. Windows reuses a loaded DLL of the same name for
the whole process, and PyTorch 2.9+ needs 14.40 or newer
(pytorch/pytorch#166628).

**The processor** (`hardware.py`): without `/proc/cpuinfo`, SSE4.2, POPCNT and
AVX come from CPUID through NumPy; `IsProcessorFeaturePresent` is asked only
from Windows 10 2004 (build 19041) on — before that it answers *no* to SSE4.2
and AVX on any processor.

**Errors** (`errors.py`): libraries that would not load — `WinError` 126, 127,
193, 1114, *DLL load failed*, *cannot open shared object file* — with the
Visual C++ Redistributable, the PySide6 or the Linux package to install.

**Logs** (`logs.py`): `output_path()`, `faults_path()`, `tail()`.

**CLI**: `auralite doctor --studio`: the self-test in a fresh process (a crash
there does not end the doctor), exit code 1 when the window does not start;
`"studio"` in `--json` has the check, the installed package and its problem.

**Packaging**: the `studio` extra requires `PySide6-Essentials>=6.9.3` (older
wheels bring `msvcp140` 14.29 / 14.39; 6.9.3 is also the last Qt for
processors without SSE4.2).

**CI**: the `studio` job, on Ubuntu and Windows, also starts the Studio through
its own start in fresh processes: `python -m auralite.studio --self-test`,
`auralite doctor --no-speed --studio`.

**Docs**: docs/studio.md (*If the Studio does not start*, an install from a
clone), FAQ § 20, quickstart, README, ARCHITECTURE.

# 📦 v2.19.0 — AuraLite Studio: a desktop app on Qt 6 with separate Fine-tune and Train tabs, a setup wizard and recommendations for your computer

AuraLite gets a desktop app built as a product: **AuraLite Studio**
(`auralite-studio`, `pip install "auralite-ai[studio]"`, Qt 6 through PySide6).
Fine-tuning a ready model and training a new one from scratch have **tabs of
their own**, next to Start, Chat, Export and Log. The Studio **looks at the
computer** — memory, processor (AVX / AVX2 / AVX-512), GPU, free disk, a
one-second speed test — and **recommends the base model, the method and the
settings** that fit it, with the memory and the time a run will take; a **setup
wizard** fills the tab in and can start the run. Data is **checked before
anything trains**, errors are **explained with what to try**, everything lands in
a **log file**. The classic interface (`auralite-gui`, tkinter) stays as it was.
`auralite doctor` gives the same recommendation in a terminal. Guide:
[docs/studio.md](docs/studio.md).

**What changed for existing users**

| | 2.19.0 | 2.18.1 |
|---|---|---|
| desktop apps | AuraLite Studio (`auralite-studio`, Qt 6, the `studio` extra) and the classic GUI (`auralite-gui`, unchanged) | the classic GUI |
| fine-tuning in a GUI | the Studio's Fine-tune tab: base (catalog, `hf:ORG/NAME`, folder, `.pt`, the model in memory), data, QLoRA / LoRA / every weight, DPO / SimPO, teacher dialogs, adapters | spread over the classic GUI's Train and Model tabs |
| `auralite doctor` | the computer, the models that fit, the `auralite train` command (`--write-params`) | — |
| `auralite studio` | opens AuraLite Studio | — |
| package description | "Train, fine-tune and run language models on your own PC…" | "Educational yet deployable LLM framework…" |

Nothing else changed: the engine, the checkpoints, the CLI's other commands and
the classic GUI work as in 2.18.1.

**AuraLite Studio** (`auralite/studio/qt/`)

- **Start**: this computer, what fits it ("Recommended to fine-tune: …, about
  1.4 GB of memory, ~52 tokens/s, ~1 h 36 min for 1,000 dialogs"), recent
  models, and three ways in: fine-tune a ready model, train a new one, open a
  model. The speed test runs once by itself (1 s) and is remembered.
- **Fine-tune**: the base from a catalog of 15 models — SmolLM2 135M to Qwen3
  8B, each marked *fits*, *tight* or *too big* for this computer, the
  recommended one starred, with its license, download size and languages —, any
  Llama / Mistral / Qwen2 / Qwen3 by name or folder, a `.pt` file or the model in
  memory; the data with a live report; QLoRA, LoRA or every weight with the rank
  and 8-bit AdamW; passes, window, time limit, chat template, preference
  objective (DPO / SimPO / SFT); an estimate of the memory and the time for the
  method chosen; advanced settings folded away; dialogs written by a teacher model
  (with a judge); merge, save and load the LoRA adapters. The base is downloaded
  and converted with progress, then the run starts.
- **Train**: a new model, its size chosen from the presets for the memory, the
  data (at most 4 parameters per token) and the time; tokenizer, window, a time
  limit (the run finishes well when it is up), early stopping.
- A **run panel** on both: start, *Finish* (a learning-rate cooldown, the model
  is kept), *Stop now*, the progress bar with the stage before training
  (download, conversion, tokenizer), speed and time left, and a live loss chart
  (training and validation).
- **Chat**: replies as they are written, system prompt, temperature, maximum
  tokens, template; a 4-bit model is flagged as slow with what to do; the chat
  saves as a `.jsonl` dialog.
- **Export**: GGUF (F16 / Q8_0 / BF16 / F32), a Hugging Face folder or an
  AuraLite checkpoint, with the Ollama recipe.
- **Log**: everything AuraLite reports, live; the file
  (`$AURALITE_HOME/logs/studio.log`, 2 MB × 4) also keeps every error's
  traceback.
- **Setup wizard**: goal → this computer → your data → the model (a table of
  every model with method, memory, fits, time and license) → the plan; it fills
  the tab and can start. It opens by itself the first time.
- Menu: open / save / recent models, dark theme, the wizard, the speed test, the
  classic interface, the AuraLite and log folders, the guide, *Check for
  updates* (PyPI, nothing installed by itself), *About*. Status bar: device,
  model (origin, size, 4-bit, LoRA, not saved), RAM. Quitting with a run going
  or an unsaved model asks first.
- One job at a time (training, an import, an export, a reply); every long job
  runs on a worker thread, the window never freezes.
- Without PySide6, `auralite-studio` says how to install it (a message box when
  started without a console); on a processor without SSE4.2 / POPCNT, which Qt
  6.10+ needs, it names the PySide6 to install instead of letting Qt abort.

**The toolkit-free core** (`auralite/studio/`, used by `auralite doctor` too)

- `hardware.py`: `detect_hardware()` (Linux, Windows and macOS without extra
  packages; `psutil` when installed), `measure_gflops()`, `process_memory()`;
  a GPU too old for the installed PyTorch is reported and training stays on the
  processor.
- `catalog.py`: the 15 base models with the dimensions of their `config.json`
  (parameter counts within 1 % of the published ones), licenses (Qwen2.5 3B:
  research license, no commercial use; Llama: gated), download sizes.
- `advisor.py`: `recommend_finetune()` / `recommend_pretrain()`. The memory is
  `sizing.estimate_training_memory` (QLoRA: NF4 blocks plus float32 embeddings);
  a run up to 15 % over the budget is *tight* (2.18.1's Qwen2.5-0.5B run,
  estimated 1.6 GB, peaked at 1.48 GB of 1.98). The budget leaves the system
  1.5 GB or a fifth on Windows, 450 MB or a tenth elsewhere. The speed is 45 % of
  the measured matrix product over 4 × parameters per token with LoRA (6 × with
  checkpointing or every weight, QLoRA 5 % slower) — calibrated on 2.18.1's runs.
  The choice: the largest model that fits and finishes overnight; models that
  need no license acceptance, allow commercial use and export to GGUF first;
  multilingual ones for data that is not in English (with a warning when none
  fits).
- `datacheck.py`: `inspect_data()` reads the data the way training will and
  reports the kind, records, estimated tokens, the script (Latin, Cyrillic, CJK),
  a long record, skipped records with the first one's location, and warnings (too
  few dialogs, pairs before SFT, text vs dialogs).
- `recipes.py`: `FineTuneSettings` / `TrainSettings` → `finetune_params()` /
  `pretrain_params()`, checked by `validate_params`, with plain-words
  `SettingsError`s.
- `errors.py`: `explain_error()` — out of memory (CPU and CUDA, also when
  wrapped), gated models, no connection, a full disk, permissions, missing
  optional packages (with the extra to install), data formats, unsupported
  models, settings.
- `progress.py`, `logs.py`, `settings.py` (`$AURALITE_HOME/studio.json`,
  forgiving reads, never a token), `updates.py`.

**CLI**: `auralite doctor [--data PATH] [--goal finetune|pretrain] [--hours H]
[--no-speed] [--write-params FILE] [--json]`; `auralite studio`.

**Packaging**: the `studio` extra (`PySide6-Essentials>=6.6`), the
`auralite-studio` gui script, classifiers for the desktop (End Users/Desktop,
Win32, Qt), a product description and keywords. `scripts/smoke_installed_wheel.py`
requires the Studio's modules in the wheel.

**CI**: a `studio` job on Ubuntu and Windows installs the `studio` extra and runs
the Qt suite offscreen, where a missing PySide6 fails instead of skipping.

**Docs**: docs/studio.md (new), README, quickstart, FAQ § 20–21, ARCHITECTURE.

**Measured** (2 vCPU, 2 GB, offscreen): the Studio downloaded
SmolLM2-135M-Instruct, fine-tuned it with QLoRA (20 steps on 2,000 arithmetic
dialogs, memory plan 2 × 4 windows) in 2 min 57 s with download and conversion,
answered in the trained format, exported a 145 MB Q8_0 GGUF in 1.4 s; peak RAM
1.42 GB. Qwen3-0.6B imports in 4 bits (0.85 GB, 35 s) and chats.

**Tests**: `tests/test_studio_core.py` (no Qt: hardware, catalog, advisor, data
check, recipes, errors, progress, settings, updates, logs, `auralite doctor`, the
start-up check) and `tests/test_studio_qt.py` (offscreen: the window, the tabs,
a QLoRA fine-tune of a tiny model with a chat reply, a GGUF export and a save,
training from scratch, the wizard, the dark theme, the log, closing).

# 📦 v2.18.1 — Hugging Face models in AuraLite's engine: import, QLoRA without bitsandbytes, 8-bit AdamW, export to Hugging Face and GGUF

Pretrained models now come into AuraLite's own engine. `auralite import
hf:ORG/NAME` reads **Llama, Mistral, Qwen2/2.5 and Qwen3** checkpoints into a
native model — downloaded with resume and checked against the Hub's sha256,
built without transformers, computing exactly what transformers computes
(SmolLM2-135M: bit-identical logits) — so a pretrained model fine-tunes,
chats, serves and quantizes like one trained with AuraLite. **QLoRA without
bitsandbytes** (`--quantize nf4`: 4-bit NormalFloat weights, double
quantization, LoRA adapters in float32) runs on any CPU PyTorch runs on,
AVX-only ones included, and on GPUs; **8-bit AdamW** (`--optimizer
adamw8bit`) keeps a quarter of AdamW's optimizer memory. The result exports
back as a **Hugging Face folder** (transformers 4.46 and 5.x load it, same
logits) or a **GGUF file** for llama.cpp, Ollama and LM Studio. Fixed on the
way: YaRN RoPE scaling blended the wrong way round, and the KV cache of a
long-context model reserved twice its whole window for every reply.
Details: [docs/training.md § 21](docs/training.md#21-hugging-face-models-in-auralites-engine-import-qlora-8-bit-adamw-export-2181).

**What changed for existing users**

| | 2.18.1 | 2.18.0 |
|---|---|---|
| `auralite import hf:ORG/NAME` / `train --resume hf:...` | Llama / Mistral / Qwen2 / Qwen3 as a native model | — (transformers backend only) |
| `train --quantize nf4`, `--optimizer adamw8bit` | QLoRA (4-bit base) and 8-bit AdamW states, no extra package | — (`bitsandbytes` through transformers only) |
| `export --format hf` / `--format gguf` | a transformers folder / a GGUF file | — |
| `rope_scaling` type `yarn`, new models | the paper's blend (= transformers) | the reverse blend (fast dimensions interpolated) |
| `rope_scaling` type `yarn`, checkpoints of 2.6–2.18.0 | unchanged (marked `yarn_blend: "legacy"` on load) | — |
| KV cache with a context window | grows from what the generation needs up to two windows | two whole windows reserved per layer (and per decode-batch row) at the first token |
| RoPE tables | 4,096 positions built up front, more on demand | the whole `max_seq_len` |
| LoRA on dialogs of an imported / 4-bit model | the token rows stay as they are (`lora_embeddings="new"`) | every row trained (`"all"`, still the default for native models) |
| chat templates | `llama3` added (also for fine-tuning) | chatml, gemma, phi for fine-tuning |

Checkpoints of native models are unchanged (the new fields are written only
when they differ from the defaults, so 2.18.0 still reads them).

**Import** (`auralite/engine/hf_models.py`, `safetensors_lite.py`)

- `hf_model_dir("hf:ORG/NAME[@REV]")`: `config.json`, the tokenizer files,
  `generation_config.json` and the safetensors weights (sharded or not) to
  `$AURALITE_HOME/hf/ORG__NAME/REV`; `.part` files continue with HTTP
  ranges; sizes and sha256 from the Hub's own answer (`X-Linked-Size`,
  `X-Linked-Etag` — the CDN's ETag is Xet's hash), checked after the
  download; a complete folder is used offline afterwards; `HF_TOKEN` (or
  `huggingface-cli login`) for gated models, not sent on to another host;
  `HF_ENDPOINT` for mirrors.
- `native_config`: Llama, Mistral (sliding window), Qwen2 (q/k/v biases),
  Qwen3 (explicit head size, shared q/k norms); RoPE default / `linear` /
  `llama3` / `yarn`; transformers 4 and 5 configs. Everything else is refused
  by name (activations, MLP / output biases, `dynamic` / `longrope` RoPE,
  interleaved RoPE, per-layer sliding windows, unknown or missing tensors,
  shapes that disagree with the config).
- `import_hf`: the model is built on the meta device, every tensor read,
  converted and placed one at a time (float32, bfloat16 or float16), or
  straight into NF4; the tokenizer (`HFBPETokenizer`), the chat template
  (from the model's Jinja template), BOS handling and the original config
  travel with the checkpoint (`hf_source`).
- `ModernTransformer(head_dim=, qkv_bias=, norm_eps=, qk_norm_shared=)`,
  RoPE `llama3`, `rebuild_rope_tables`; `HeadwiseRMSNorm(shared=)`;
  `arch_fields_2181`, `model_kwargs_from_checkpoint`; `auralite info` shows
  them.

**QLoRA** (`auralite/engine/nf4.py`)

- `NF4Linear`: QLoRA's 16 NF4 levels, blocks of 64, absmax scales stored as
  int8 around their mean (blocks of 256) — 4.13 bits per weight; a custom
  autograd function decodes the weight in the forward and the backward pass
  (one embedding lookup decodes a byte into two weights; on a CPU into one
  reusable buffer per thread, which kept glibc's heap from fragmenting: +59
  instead of +276 MB for a forward pass of Qwen2.5-0.5B); the weight gets no
  gradient, LoRA adapters sit on it; `merge_lora` dequantizes adapted layers;
  `quantize_model_nf4`, `dequantize_model_nf4`, `nf4_config`,
  `install_nf4_shells`.
- `train(quantize_base="nf4")` / `--quantize nf4` / the GUI's *4-bit base
  (QLoRA)*; a 4-bit base trains adapters only; `engine.quantize_nf4()`.
- 4-bit checkpoints (`quantization` entry) load on the meta device and get
  memory only for what they hold.

**8-bit AdamW** (`auralite/engine/optim8bit.py`): `AdamW8bit` — blockwise
dynamic 8-bit moments (blocks of 256, float32 below 4,096 values), AdamW's
update in float32, a positive second moment never codes to zero;
`optimizer="adamw8bit"` / `--optimizer adamw8bit` / the GUI's *8-bit AdamW*;
a continued run resumes it by itself; `estimate_training_memory` counts 2.04
bytes per weight for it (and takes `weight_bytes` for a 4-bit base and
`head_dim`).

**Export** (`hf_models.export_hf`, `auralite/engine/gguf_writer.py`)

- `export_hf`: config (the family the model came from, or the one its
  features call for), safetensors in shards of 4 GB, tokenizer files with
  the chat template (Jinja for chatml, llama3, gemma, phi), generation
  config; adapters merged and NF4 dequantized tensor by tensor, the model in
  memory untouched.
- `export_gguf`: GGUF v3, F32 / F16 / BF16 / Q8_0; llama.cpp's tensor names,
  q/k permutation for the `llama` architecture, `rope_freqs` for Llama 3.1,
  the byte-level BPE vocabulary with token types and merges, the
  pre-tokenizer name found by hashing the ids of llama.cpp's test text,
  BOS / EOS / EOT, the chat template; `read_gguf`.
- Refused with a reason: ALiBi, MoE, per-head QK-norm, legacy YaRN, AuraLite's
  own tokenizers; GGUF of SentencePiece-style tokenizers.

**Fixed**

- YaRN (`rope_scaling={"type": "yarn"}`) interpolated the fast,
  short-wavelength dimensions and kept the slow ones, the reverse of the
  paper and of transformers (cos/sin off by up to 2.3); since 2.6. New models
  get the paper's blend; older checkpoints keep theirs.
- The KV cache of a model with a context window reserved twice the window in
  every layer, and a decode batch twice the window in every row, at the first
  token: one 32-token reply of an 8,192-token model reserved ~0.75 GB, and
  `chat-eval` of SmolLM2-135M was killed at 1.48 GB; now 762 MB.
- `memory_plan="auto"` that found no batch to fit warned and ran the whole
  batch anyway (and the system killed it); it now tries one window per
  forward pass with gradient checkpointing. A LoRA run's estimate no longer
  counts a gradient for the frozen output layer.
- A DDP run of a 4-bit base broadcast its frozen weights at every step.
- A LoRA run's log could count frozen embedding rows as negative "other
  params".

**CLI**: `auralite import SOURCE --out FILE [--quantize nf4] [--dtype]
[--revision]`; `train --resume hf:...|FOLDER --quantize nf4 --optimizer
muon|adamw|adamw8bit`; `export --format hf|gguf [--quant f16|q8_0|bf16|f32]
[--dtype]`; `--template llama3`.

**GUI**: Model tab *⚙ Import into AuraLite engine*; Training tab *4-bit base
(QLoRA)* and *8-bit AdamW*; Export tab *🤗 Export HF folder* and *🦙 Export
GGUF*.

**Docs**: training.md § 21, engine.md § 2 and § 13, faq § 19, quickstart;
releasing.md: `PYPI_PUBLISH` must be a *repository* variable (a job-level
`if` cannot see environment variables — why 2.17.0 was not uploaded), and
what to do with a draft release left by a failed `release` job.

**Measured** (docs/training.md § 21; 2 vCPU, 2 GB)

| | 2.18.1 |
|---|---|
| SmolLM2-135M imported (float32) vs transformers 5.22 | largest logit difference 0.0, perplexity 32.2235 = 32.2235, same token ids; 1.5 s |
| tiny Llama / Llama 3.1 / Qwen2 / Mistral / Qwen3 vs transformers | within 4e-7 (4.46.3 and 5.22) |
| `auralite import hf:HuggingFaceTB/SmolLM2-135M --out smol.pt --quantize nf4` | download, sha256, 4-bit: 12.1 s, 0.17 GB of weights, process peak 633 MB |
| NF4 | 9.3 % weight error; perplexity 31.25 → 38.30 (135M model) |
| LoRA, float base / QLoRA + 8-bit AdamW, 61,440 tokens | 207 / 142 tokens/s, peak 1,418 / 1,054 MB, exact replies 0 → 69 % / 61 % |
| QLoRA imported straight into 4 bits (`--resume hf:... --quantize nf4`), batches of 2 × 4 | 196 tokens/s, peak 1,393 MB, validation loss 0.2395, exact replies 60 % |
| Qwen2.5-0.5B-Instruct, QLoRA + 8-bit AdamW on the 2 GB machine (1 window × 8, checkpointing), 20,480 tokens | 39 tokens/s, peak 1,477 MB, exact replies 10 % → 80 % (30 dialogs) |
| GGUF of SmolLM2-135M in llama.cpp | same tokens; F16 within 0.045 of transformers, top token equal 256 / 256; perplexity 31.03 (F16), 31.33 (Q8_0) |
| `chat-eval` of SmolLM2-135M (KV-cache fix) | 762 MB (killed at 1.48 GB before) |

**Tests**: `tests/test_hf_v2181.py` (no optional packages: Hugging Face
checkpoints written by the test and an independent reference forward pass
of the five families, downloads from a local stand-in for the Hub, the CLI)
and `tests/test_hf_native_real.py` (transformers and llama.cpp, in the
`integrations` CI job on transformers 4.46.3 and the latest).

# 📦 v2.18.0 — big data and big models: token shards, Hugging Face datasets, memory plans, exact resumption

Training data no longer has to fit in memory, and a big model no longer has
to be guessed into it. `auralite data prepare` tokenizes files, folders,
compressed and Parquet files and **Hugging Face datasets streamed from the
Hub** into token shards on disk — in parallel worker processes, with bounded
memory, and continuing after a stop to exactly the same shards — and
training reads its batches from them. Raw data over 256 MB is prepared by
`auralite train` itself, once. Model **presets** from 25M to 2.4B parameters,
a **memory estimate and plan** (`auralite plan`, `--memory-plan auto`), the
**loss in chunks** of tokens (no full logits tensor; also faster) and
gradient checkpointing for loaded models make big models fit; `max_tokens`,
periodic validation, timed autosaves and **`--continue-run`** — a stopped or
crashed run goes on to the same last bit — make long runs practical. Fixed:
continued training of a Muon model kept the learning rate of its checkpoint.
Details: [docs/training.md § 20](docs/training.md#20-big-data-and-big-models-218).

**What changed for existing users**

| | 2.18.0 | 2.17.0 |
|---|---|---|
| `train --data` with more than 256 MB of text, compressed / Parquet files, `hf:` | tokenized into shards on disk first (once, reused) | read into memory (16 MiB of RAM per MiB of text) |
| a folder with `auralite_dataset.json` | trains from the shards with their tokenizer, 1 epoch by default | — |
| `continue_training` of a Muon model | follows the new run's schedule | kept the learning rate saved in the checkpoint |
| loss with ≥ 2**24 logits per batch | in chunks of tokens (same loss, less memory, faster) | full logits |
| `load_model` of a `.pt` | tensors mapped from the file; a big file's optimizer state read only when training continues | everything read into memory |
| `.pt` checkpoints | also hold `run_state` (where a run stands) | — |
| GUI training | `memory_plan="auto"`: a batch that does not fit is split | ran out of memory |

Small runs are unchanged: their windows, order and loss path are bit for bit
those of 2.17.

**Token shards** (`auralite/engine/shards.py`, `auralite/_tokenize_worker.py`)

- `prepare_dataset(sources, out_dir, ...)` / `auralite data prepare`:
  sources are files, folders, globs (text, `.jsonl`, `.json`, `.parquet`;
  `.gz`, `.bz2`, `.xz`, `.zst`) and `hf:NAME[:CONFIG][@SPLIT]`; records give
  `--text-field`; dialog records, broken lines and non-UTF-8 files are
  skipped and counted. The tokenizer: a file, a checkpoint, `hf:MODEL`
  (`download_hf_tokenizer`, `HF_TOKEN` for gated models) or a new BPE fitted
  on ~8M characters sampled from all over the data.
- Worker processes (spawn) that import no torch (~55 MB each); with the
  `tokenizers` package a Hugging Face tokenizer runs in Rust once it encodes
  a sample to AuraLite's ids. Bounded memory: 293 MB for 60 MB of text,
  303 MB for 180 MB.
- `uint16` / `uint32` shards of 134M tokens, the manifest
  `auralite_dataset.json` (tokenizer fingerprint, shards, read position of
  every source, statistics), committed every 30 s: a stopped or crashed
  preparation continues to identical shards. Documents end with the
  end-of-text token or a blank line; the validation split is a hash of each
  unit's place (1 %, at most 10M tokens).
- `TokenShards` (`load_training_data(folder)`), `TextSources` (raw data that
  `train()` prepares into `$AURALITE_HOME/datasets/<hash>` or `shards_dir`,
  at most `prepare_max_tokens` / `max_tokens`), `find_prepared`,
  `auralite data info`.
- `ShardedDataset`: windows of memory-mapped shard files (at most 128 open),
  never across two files; `permute_indices`, the keyed permutation an epoch
  of more than 2**24 windows uses instead of a `randperm` list;
  `WindowBatches.skip_batches`.

**Training** (`auralite/engine/trainer.py`)

- `train()` takes `TokenShards` and `TextSources`; a prepared dataset trains
  with its tokenizer for one epoch, without early stopping unless asked;
  without a validation split it holds out the end of its tokens.
- `max_tokens`, `eval_every_steps` (the summary's `evaluations`),
  `autosave_every_minutes`.
- `continue_run`: checkpoints saved during a run hold `run_state` (position,
  counters, random state, data identity, parameters, the schedule's decay);
  continuing gives the uninterrupted run's weights to the last bit.
- `loss_chunk_tokens` (`losses.py`: `linear_cross_entropy`, `ChunkedLoss`;
  `ModernTransformer.forward(return_hidden=True)`).
- `memory_plan` ("warn" default, "auto", "off"): the estimate in the log, a
  warning, or micro-batches with gradient accumulation and checkpointing.
- `use_gradient_checkpointing` also for a continued model
  (`ModernTransformer.set_gradient_checkpointing`); the best epoch of a model
  over 256 MB waits in a temporary file; DDP all-reduces once per optimizer
  step with gradient accumulation (`no_sync`); the progress and ETA follow
  `max_steps` / `max_tokens`.

**Big models** (`auralite/engine/sizing.py`): `MODEL_PRESETS`,
`count_parameters` (exact), `estimate_training_memory`, `plan_training`,
`available_memory`; `auralite plan`; `train --preset`; the GUI's *Big*
presets.

**Loading** (`_legacy.py`, `safe_io.py`): `safe_torch_load(mmap=True)`; a
checkpoint of 256 MB or more (`AURALITE_LAZY_STATE_MB`) keeps its optimizer
state on disk until training continues (and checks the file did not change).

**Fixed**

- `_ChainedOptimizers.param_groups` (Muon + AdamW) was a list made once;
  restoring the optimizer replaced the groups, so the learning-rate schedule
  of a continued Muon run set the rate of groups no optimizer read, and the
  run trained at the rate saved in its checkpoint (2.6–2.17; Muon is the
  default since 2.12).

**CLI**: `auralite data prepare|info`, `auralite plan`, `train --preset
--max-tokens --eval-every --memory-plan --autosave --autosave-steps
--autosave-minutes --continue-run --stream --shards-dir --text-field
--hf-config --hf-split`; `--tokenizer hf:MODEL`.

**GUI**: *📦 Prepare Dataset*, the *Big* presets, compressed and Parquet files
in the file dialog, `memory_plan="auto"`.

**Install**: the `data` extra (`datasets`, `pyarrow`, `zstandard`,
`tokenizers`); the core needs none of them.

**Measured** (docs/training.md § 20; 2 vCPU, 2 GB)

| | 2.18.0 | 2.17.0 |
|---|---|---|
| prepare 60 MB of text, BPE 8,192 | 1 worker 7.1 MB/s, 2 workers 9.5 MB/s (180 MB: 14.2 MB/s), identical shards | — (in memory: 16 MiB of RAM per MiB) |
| memory while preparing 60 / 180 MB | 293 / 303 MB (workers ~55 MB each) | — |
| FineWeb-Edu from the Hub (SmolLM2 tokenizer, Rust) | 4,000 documents, 4.24M tokens in 11.4 s | — |
| 15.5M model, 1M FineWeb tokens, 16 windows × 256 a step, 2 GB | warned, then `--memory-plan auto`: 4 × 4 accumulation, val loss 10.8 → 6.37 (1.99 bits/byte) in 16 min | out of memory |
| that run continued from its step-240 autosave | identical final model, tensor for tensor | — |
| Muon model: 3 epochs, then `continue_training` 2 | LR 0.004 → 0.02 → 0.004 as planned, 2.078 bits/byte | LR stuck at 0.004, 2.166 bits/byte |
| loss, 2,048 tokens × 32,000 vocabulary (d 256), forward + backward | 687 ms, one chunk of logits | 728 ms, three to four full copies |
| load a 338 MB checkpoint (120 MB of weights) | +279 MB peak, +159 MB after, 1.2 s | +495 MB, +399 MB, 1.4 s |
| saved activations, 8 layers, 4 × 256 tokens, gradient checkpointing | 314 MB → 20 MB | the same (new models only) |

The memory estimate of whole training steps was within −8 % to +17 % of the
measured peak in five runs; the two runs it said would not fit were killed.

**Tests**: `tests/test_bigdata_v218.py` (50 cases; 54 mutations of the new
code, all caught); the optional formats run in the `optional-deps` CI job,
where a skip is a failure.

# 📦 v2.17.0 — JSON mode, JSON schemas and tool calls on the server

The server now answers OpenAI's `response_format` (`json_object`,
`json_schema`) and `tools` / `tool_choice`, and Ollama's `format` and
`tools`, where 2.16 refused them. A native model writes the answer under a
JSON grammar — **constrained decoding** — that also keeps room for the
shortest valid ending, so **every answer parses and follows the schema**,
whatever the model, the sampling and `max_tokens`: an untrained model wrote
200 of 200 valid answers per case, where 0 of 50 parsed without the grammar,
and the grammar cost no measurable speed. Tool calls come back as OpenAI's
`tool_calls` (streamed too) and Ollama's `message.tool_calls`. GGUF models
get the same schema as a llama.cpp grammar. The official `openai` client
works as is, `chat.completions.parse` with Pydantic models and
`pydantic_function_tool` included ([examples/openai_structured.py](examples/openai_structured.py)).
Details: [docs/engine.md § 12](docs/engine.md#12-json-mode-json-schemas-and-tools-217).

**What changed for existing clients**

| | 2.17.0 | 2.16.0 |
|---|---|---|
| `response_format` json_object / json_schema, `tools`, Ollama `format` / `tools` | served (native and GGUF models; HTTP 400 for Hugging Face models) | HTTP 400 `unsupported_parameter` |
| messages | `content` may be null or a list of text parts; `tool_calls`, `tool_call_id`, `name` | `content` a string |
| `finish_reason` of a text answer | `"stop"` when the model ended it, `"length"` at `max_tokens` | `"length"` unless `stop` was given |
| `logprobs` | from the raw logits (also under a grammar) | the same |

**Constrained decoding** (`auralite/engine/structured.py`)

- `compile_schema(schema)`, `json_object_grammar()`, `tool_grammar(tools,
  mode, name)` build a `JsonGrammar`: a byte-level pushdown automaton
  (`feed(state, byte)`) that also knows the length of the shortest valid
  ending of every state (`cost`, `ending`). Supported: `type` (and lists of
  types), `properties`, `required`, `additionalProperties`, `items`, `enum`,
  `const`, `anyOf` / `oneOf` whose alternatives start differently,
  `minLength` / `maxLength`, `minItems` / `maxItems`, `nullable`, local
  `$ref` with recursion; annotations are ignored; `pattern`, `minimum`,
  `allOf` and the other keywords a grammar cannot follow raise `SchemaError`.
  Keys in the schema's order, optional ones may be left out; the root is an
  object or an array. Compiled grammars are cached.
- `TokenTable`: the bytes of every token (special and unknown tokens left
  out) in a prefix tree, and an int16 cost vector per grammar state (LRU).
  `JsonConstraint` masks the logits of one generation and follows its tokens:
  a token is allowed only while the shortest ending still fits into the
  tokens left, so the answer always closes; the decode loop stops when the
  JSON is complete. Masks are built outside the model lock.
- Engine: `generate_chat(..., response_format=..., grammar=...)`, the same
  for `generate_chat_streaming`, `generate`, `generate_streaming`;
  `generate_json(messages, schema)`, `chat_with_tools(messages, tools,
  tool_choice)`, `structured_check(grammar, max_new_tokens)` (a vocabulary
  without the needed characters, or a `max_tokens` below the shortest answer,
  is refused before generating). `generate_chat(..., stats={})` reports
  `finish_reason` (and the native token count).
- GGUF: the schema becomes a llama.cpp grammar (`llama_cpp_grammar`; raw
  control characters kept out of strings); `GGUFModelProxy` takes `grammar`,
  `LlamaServerProxy` sends `json_schema` / `response_format`. A JSON cut at
  `max_tokens` comes back with `finish_reason` `"length"`.

**Tools**

- `normalize_tools`, `resolve_tool_choice` (`none`, `auto`, `required`, a
  function's name), `tools_system_prompt`, `plain_messages` (content parts,
  assistant `tool_calls`, `tool` results, `developer` messages),
  `parse_tool_call`, `openai_tool_calls`, `tool_call_schema` (for llama.cpp,
  `$defs` hoisted).
- `tool_choice="auto"`: the first character decides — `{` starts a call,
  anything else is an ordinary answer. One call per answer.

**Server** (`auralite/server/openai_server.py`)

- `/v1/chat/completions`: `response_format`, `tools`, `tool_choice`,
  `parallel_tool_calls`, legacy `functions` / `function_call` (answered with
  `function_call`); requests are checked before a stream starts (schema,
  model, vocabulary, `max_tokens`: HTTP 400 with `invalid_json_schema`,
  `invalid_value` or `unsupported_parameter`). JSON mode never falls back to
  plain text.
- Ollama: `format` (`"json"` or a schema) on `/api/chat` and
  `/api/generate`; `tools` on `/api/chat` → `message.tool_calls` with the
  arguments as an object.

**CLI**: `auralite chat --json` and `--json-schema FILE`.

**Measured** (docs/engine.md § 12; 2 vCPU)

| | parse | follow the schema |
|---|---|---|
| untrained model, 200 answers per case (record, nested, JSON mode, tool call), temperature 1 | **100 %** (without the grammar: 0 of 50) | **100 %** |
| person-record chat model (0.8 M), 3 seeds, 300 prompts, temperature 1 | 95.3 / 93.3 / 95.3 % → **100 %** | the same |
| the same after 3 epochs, temperature 1 | 14.7 / 18.3 / 7.7 % → **100 %** | 10.3 / 11.7 / 5.7 % → **100 %** |

Greedy answers that were valid anyway did not change (95.0 / 73.0 / 85.0 %
exact records with and without the grammar); speed 641–702 tokens/s without
and 663–731 with the grammar. Qwen2.5-0.5B-Instruct (GGUF) behind `auralite
serve`: the four requests of the example through the official client in
11 s, the Pydantic record right; with two tools and `tool_choice="auto"` the
right decision in 12 of 16 prompts, all 10 calls valid.

**Tests**: `tests/test_structured_v217.py` (25), `tests/test_server_structured_v217.py`
(27; the official `openai` client is now a test dependency), a real llama.cpp
test in `tests/test_gguf_real.py`; 45 mutations of the new code all caught.
Plain generation (no grammar) gives the same text as 2.16 on every path
tested: greedy and sampled, streamed, chat, batched choices and the server.

# 📦 v2.16.0 — chat 2: dialogs train to the end, the prompt's weight, LoRA on every layer, chat-eval, dialogs from a teacher, DPO and SimPO

Chat fine-tuning now trains for every epoch asked for — early stopping cut
2.15's dialog runs short — and learns the prompt with a small weight
(`prompt_loss_weight`, 0.1): on the benchmark the fine-tuned model answers
**86 %** of the held-out questions exactly (three seeds; 2.15: 76 % and 64 %
on two of them). An accumulated step averages over the tokens it learns, and
whole dialogs can be packed into the windows. **LoRA** puts adapters on the
attention as well as the feed-forward layers and learns at ten times the
learning rate (**73 %**; 2.15: 57 %); it merges into the weights and saves to
a file of its own. **`auralite chat-eval`** measures a chat model on held-out
dialogs. **`auralite distill`** has a teacher model (GGUF, a llama.cpp
server, Hugging Face or AuraLite) answer a file of prompts and writes its
replies as dialogs to fine-tune on; a judge keeps the right ones and makes
preference pairs, and an interrupted run resumes. **Preference pairs** train
a chat model with **DPO** or **SimPO**: the chat models' own wrong answers,
as pairs, raised their exact answers on held-out sums from 67.5 % to
**74.7 %** (three seeds; DPO-Positive by default — plain DPO lost answers).
Text and folders train bit for bit as in 2.15, and so do dialogs with 2.15's
settings. Details:
[docs/training.md § 16](docs/training.md#16-chat-fine-tuning-2-the-prompts-weight-lora-everywhere-chat-eval-216),
[§ 17](docs/training.md#17-dialogs-from-a-teacher-model-216),
[§ 18](docs/training.md#18-preference-training-dpo-and-simpo-216).

**Defaults that changed**

| setting | 2.16.0 | 2.15.0 |
|---|---|---|
| early stopping on dialogs | off unless `early_stopping_patience` is given (`"auto"`: the recipe's 3 on text, off on dialogs) | the recipe's 3 |
| the prompt's weight on dialogs (`prompt_loss_weight`) | 0.1; 0 for a LoRA run | 0: the replies only (`dialog_loss="assistant"`) |
| GUI *Early stop* | `auto` | 3 |
| LoRA adapters (`lora_rank`) | every linear layer of the blocks: attention and feed-forward (`lora_targets="all"`) | the feed-forward layers |
| LoRA learning rate | `lora_lr`, default 10 × `lr` | `lr` |
| validation of `dialog_loss="all"` | the loss of the replies, as every dialog run | every token |
| a dialog step over several batches (`accumulation_steps`) | the mean over every token the step learns | the mean of the batches' means |
| LoRA with the default optimizer (Muon) | AdamW, an info line | AdamW, a warning |
| README install line | the tagged release from GitHub (`pip install 'auralite-ai[serve] @ git+https://github.com/AlexanderNyr/AuraLite-AI@v2.16.0'`) | `pip install 'auralite-ai[serve]'` (the package is not on PyPI yet) |

**Dialogs** (`auralite/engine/dialogs.py`, `trainer.py`)

- Early stopping is off on dialogs unless asked for;
  `early_stopping_patience="auto"` picks the default (the GUI sends it). On
  the benchmark it ended seed 4 after 19 of 40 epochs; without it the replies
  alone gave 82 % exact replies on average (2.15: 76 % and 64 % on seeds 3 and
  4).
- `prompt_loss_weight` (0–1, CLI `--prompt-weight`, GUI *Prompt weight*): the
  prompt's tokens count with that weight, the replies with 1 (0 = 2.15's
  `dialog_loss="assistant"`, 1 = `"all"`; giving both and disagreeing is an
  error). A prompt token's target is its id plus `PROMPT_TARGET_OFFSET`
  (`dialog_targets`); validation always measures the replies. The default
  (`"auto"`) is 0.1: on every seed better than the replies alone (86.4 %
  against 82.2 % exact, reply loss 0.021 against 0.034); a LoRA run defaults
  to 0, where 0.1 was worse on every seed (70.2 % against 73.4 %). On seed 3
  the weights 0 / 0.01 / 0.1 / 0.5 / 1 gave 82.3 / 85.0 / 88.3 / 83.7 / 78.7 %
  exact replies.
- Accumulated steps: `_token_weighted_batches` scales each batch's loss so a
  step averages over all the tokens it learns — four batches of 8 give the
  gradient of one batch of 32 (to 1e-6). One batch per step and text are
  unchanged.
- `dialog_packing=True` (CLI `--pack-dialogs`, GUI *Pack whole dialogs*):
  whole dialogs best-fit into the windows (`pack_sequences`, `PackedDataset`),
  packed again every epoch with ties broken at random; a dialog longer than a
  window is split where a user turn starts (`split_at_turns`; a single turn
  longer than the window is cut and counted). Off by default: the 2.15 stream,
  cut at a fresh offset every epoch, gave better replies on the benchmark
  (82 % against 76–78 % exact).
- `encode_dialog_parts` gives the reply mask and the user-turn starts; the
  summary's `dialogs` adds `prompt_loss_weight`, `packing` and, packed,
  `windows`, `fill`, `forced_cuts`.

**LoRA 2** (`auralite/engine/model.py`, `layers.py`, `adapters.py`)

- `enable_lora(rank, targets="ffn"|"attn"|"all", alpha=None, rslora=False)`
  (the method's default stays `"ffn"`, as 2.15 files were trained); the
  attention's projections apply their adapters (`Attention._proj`), in the
  batched decode path of the server too. Training passes `lora_targets`
  (default `"all"`), `lora_alpha`, `lora_rslora`.
- `lora_lr` (default 10 × `lr`; CLI `--lora-lr`, GUI *LoRA LR*), AdamW.
- `lora_embeddings`: `"all"` (default, as 2.15) trains every row of the
  embedding and the output layer on dialogs; `"new"` only the rows of new
  tokens (their gradient hooks go with the run; no weight decay on the frozen
  rows). On the benchmark `"new"` gave 52 % exact replies against 71.7 % with
  every row (seed 3): the small model needs its output layer.
- `merge_lora()` / `ModernTransformer.merge_lora()` fold the adapters into the
  weights (the logits change by at most 2e-5); `auralite lora merge`, GUI
  *Merge LoRA*.
- `save_adapter(path)` / `load_adapter(path, check_base=True, merge=False)`:
  the adapters, the trained embedding rows, tokenizer and chat template in a
  file of their own, with a sha256 fingerprint of the base weights; `auralite
  lora save|apply`, `auralite train --save-adapter`, GUI *Save / Load LoRA
  adapter…*. On the benchmark the adapter put back on its base gave the same
  logits bit for bit; the file is 0.85 MB (every embedding row) or 0.32 MB
  (only the new rows) for 3.4 MB of weights.
- Checkpoints record `lora_config` (targets, alpha, rslora, base rows); 2.15
  checkpoints load with FFN adapters. Adapters are created on the device of
  the layer they adapt (2.15 created them on the CPU, even for a model on a
  GPU).

**chat-eval** (`auralite/engine/chat_eval.py`)

- `auralite chat-eval --model M --data D [--limit N] [--max-new-tokens 48]
  [--temperature 0] [--json]`, `engine.evaluate_chat(...)`, GUI Evaluation
  tab *Evaluate on dialogs…* (works without lm-eval): stop rate, exact
  replies, replies free of template markers, reply loss (nats per token) and
  bits per byte, new tokens per reply, samples. `benchmarks/chat_bench.py
  eval` runs the same code.

**Dialogs from a teacher** (`auralite/engine/distill.py`)

- `auralite distill --teacher MODEL --prompts FILE --out chats.jsonl
  [--samples N] [--system TEXT] [--max-tokens 256] [--temperature T]
  [--judge exact|contains|number|regex:P|teacher] [--pairs pairs.jsonl]
  [--license NAME] [--overwrite]`; `distill_dialogs`, `load_teacher`,
  `read_prompts`, `CallableTeacher` / `EngineTeacher`; GUI Training tab
  *Generate dialogs from a model* (a teacher file or the model in memory).
- Teachers: a GGUF file through llama-cpp-python with the file's own chat
  template, a llama.cpp server, a Hugging Face model with its own template, an
  AuraLite checkpoint. Replies cut at `--max-tokens` are dropped unless
  `--keep-truncated`.
- After every prompt the files are flushed and `<out>.meta.json` records the
  progress, the teacher, its license (GGUF `general.license`, a model card's
  `license:`, or `--license`; a warning when unknown), the settings, counts
  and speed. The same command resumes after Ctrl+C, Stop or a crash (a half
  written record is cut off); more prompts with the same ones first go on;
  other settings are refused unless `--overwrite`.
- Judges keep only accepted replies and, with `--pairs`, write preference
  pairs: an accepted reply (or the reference answer) against a rejected one.
  The teacher judge asks twice with the order swapped.
- `GGUFModelProxy` / `LlamaServerProxy.create_chat_completion` take a `seed`;
  the llama.cpp server proxy reports the chat endpoint's `finish_reason` and
  token counts (they read as "stop" and 0 before).

**Preference training** (`auralite/engine/preference.py`)

- A `.jsonl` of pairs (TRL `prompt`/`chosen`/`rejected`, implicit prompts,
  `messages`, `question`, OpenAI `input`/`preferred_output`/
  `non_preferred_output`) loads as a `PreferenceSet`
  (`load_training_data`, `data_kind` = `"preferences"`) and trains the chat
  model in memory: `method` `"dpo"` (default for pairs) or `"simpo"`, `"sft"`
  on the chosen replies; `preference_beta` (DPO 0.1, SimPO 2.0),
  `simpo_gamma` (half of beta), `dpo_positive` (DPO-Positive's λ, 50; 0 =
  plain DPO), `preference_sft_weight` (0); `lr` 3e-4 for DPO and 1e-4 for
  SimPO, `epochs` 3 for a preference run; LoRA with `lora_rank` or the
  model's adapters. CLI `auralite train --data pairs.jsonl --resume chat.pt --method
  dpo|simpo [--beta B]`; GUI *Preference pairs* row.
- DPO's reference log-probabilities are computed once before the first step,
  so only one model is in memory; dropout is off during the run. The held-out
  pairs are measured every epoch: loss, accuracy, margin, rewards, likelihood
  accuracy, KL from the starting model (summary `preference`, progress lines).
- `auralite chat-eval --data pairs.jsonl`, `evaluate_preferences(engine,
  pairs)`: how often the chosen reply is the likelier one.
- `benchmarks/chat_bench.py arith` (the arithmetic dialogs alone) and
  `questions` (short questions for a teacher).

**Measured** (docs/training.md § 16; 2,700 synthetic dialogs, the 0.8 M base
model, 40 epochs, 300 other dialogs answered greedily)

| run (seeds 3–5 unless noted) | exact replies | reply loss (nats/token) |
|---|---|---|
| 2.15 default: early stopping (seeds 3, 4) | 75.7 %, 64.0 % | 0.046, 0.063 |
| **2.16 default**: no early stopping, prompt weight 0.1 | **86.4 %** | **0.021** |
| no early stopping, the replies only | 82.2 % | 0.034 |
| packed dialogs, the replies only (seed 3) | 76.0–78.0 % | 0.067–0.074 |
| LoRA rank 8, 2.15 default (seed 3) | 57.0 % | 0.115 |
| **LoRA rank 8, 2.16 default** | **73.4 %** | **0.059** |
| LoRA, only the rows of new tokens (seed 3) | 52.0 % | 0.368 |

**Measured: teacher and preferences** (docs/training.md § 17–18)

- **Teacher** (Qwen2.5-0.5B-Instruct Q4_K_M through llama-cpp-python, 2
  vCPU): 1,000 short replies in about 11 minutes with 2 threads (16 with 1);
  a run of 1,200 questions stopped twice with Ctrl+C and once killed resumed
  to 1,200 dialogs, each question once. The 0.8 M model fine-tuned on 1,000
  of them **stopped by itself in 200 of 200** replies to the other questions.
- **Preference pairs** (the 2.16 chat models of seeds 3–5; 500 held-out sums
  and differences answered greedily; pairs: each model's own wrong greedy
  answers to 3,000 other ones, 606–878 to train on):

  | run | seed 3 | seed 4 | seed 5 | mean |
  |---|---|---|---|---|
  | the chat model (SFT) | 77.2 % | 62.6 % | 62.8 % | 67.5 % |
  | **+ DPO** (default: DPO-Positive, lr 3e-4, 3 epochs) | **82.2 %** | **71.6 %** | **70.4 %** | **74.7 %** |
  | + SimPO (default: lr 1e-4) | 76.0 % | 66.4 % | 70.0 % | 70.8 % |

  Every reply still stopped by itself (500 of 500). DPO's held-out accuracy:
  94–97 %, KL from the chat model 0.009–0.015 nats per token; on the 300 mixed
  dialogs of § 16 exact replies went from 86.5 % to 87.9 % (on average; the
  sums and differences among them gained 1–5 of 72 per seed, no other task
  lost an answer). Plain DPO lost answers at every learning rate that moved
  the model (seed 3: 76.2, 49.6 and 15.2 % at 1e-4, 3e-4 and 1e-3), which is
  why DPO-Positive is the default.

**Tests**: `tests/test_chat2_v216.py` (38 tests),
`tests/test_gui_chat2_v216.py` (5), `tests/test_preference_v216.py` (38),
`tests/test_distill_v216.py` (16), `tests/test_gui_prefs_v216.py` (7); 86
mutations of the new code (36 + 50) all caught.

# 📦 v2.15.0 — chat fine-tuning on dialogs, training on folders of documents

Chat: a `.jsonl` file of dialogs fine-tunes a model into a **chat model**. The
dialogs are written with the chat template exactly as `generate_chat`
prompts, the loss learns **only the assistant's replies** and the marker that
ends them, and the template's markers become **special tokens**, so the model
answers in the template and **stops by itself** at `<|im_end|>`. A continued
model grows rows for the new tokens, `--lora` fine-tunes it with adapters.
Data: `auralite train --text` takes **several files, folders and globs**;
each file is a document, documents are joined with a blank line, and
validation holds out **whole documents**. One text file trains bit for bit as
in 2.14.2. Details: [docs/training.md § 14–15](docs/training.md#14-several-files-and-folders-215).

**Defaults that changed**

| setting | 2.15.0 | 2.14.2 |
|---|---|---|
| `auralite train --text` | one or more files, folders, globs; `.jsonl`/`.json` files are read as records (text or dialogs) | one file, read as text |
| `lora_rank` with `continue_training` | LoRA adapters on the continued model (a fresh optimizer) | ignored: applied to new models only |
| continued training on text with characters its tokenizer lacks | a warning naming them | silent (they became the unknown token) |
| GUI training tab | *📂 Select File* (text, Markdown, `.jsonl`, `.json`) and *📁 Select Folder*; *Chat template (dialogs)* | *📂 Select .txt File* |
| GUI Chat tab after loading or training a native model | the model's chat template | the last choice (ChatML) |
| `auralite tokenizer train --text` | files, folders, globs, cut as `auralite train` cuts them | one file |

**Chat fine-tuning** (`auralite/engine/dialogs.py`)

- Records: OpenAI `{"messages": [...]}` (content parts too), ShareGPT
  `{"conversations": [{"from", "value"}], "system"}`, Alpaca
  `{"instruction", "input", "output"}`, `{"prompt", "completion"|"response"}`,
  `{"question", "answer"}`; tool messages are skipped, records without a reply
  skipped and counted.
- Templates: ChatML (default, or the continued model's), Gemma, Phi
  (`chat_template`, CLI `--template`, GUI *Chat template (dialogs)*); the
  checkpoint records it and `generate_chat`, `auralite chat` and the server
  use it. `simple`, `llama2` and `mistral` are refused: no end marker, or a
  history written differently from the training text.
- What is learned: `render_segments` / `encode_dialog` mark each reply and its
  end marker; targets elsewhere are `IGNORE_INDEX` (-100) and a window
  without a reply adds nothing. `dialog_loss="all"` learns every token.
- Validation: `val_split` of the dialogs, whole, picked with a fixed seed; the
  loss and `val_bpb` are those of their replies.
- A dialog run starts a fresh optimizer and schedule and runs on one
  computer. The summary has `dialogs` (train, val, template, loss,
  learned_tokens, added_tokens, skipped).

**Special tokens and new rows**

- `add_special_tokens(tokens)` on `CharTokenizer`, `BPETokenizer` and the
  plugged-in `HFBPETokenizer`: one id each, matched leftmost-longest before
  the rest of the text is encoded, saved under `special_tokens` (2.14.2 reads
  the file and treats the markers as text). `with_special_tokens(tok, tokens)`
  returns a copy. Without special tokens encoding is unchanged.
- `add_characters` / `with_characters`: characters of the dialogs a continued
  model's tokenizer has never seen get tokens (the run lists them).
- `ModernTransformer.resize_token_embeddings(n)`: new rows in the embedding and
  the output layer, initialised to the mean of the others (the outputs for
  the old tokens do not change); tying and `requires_grad` are kept.
- `lora_rank` now applies to a continued model; on dialogs the token
  embedding and the output layer train with the adapters.
- A stop before the first step puts the model back: new rows, LoRA adapters
  and the tokenizer are undone.

**Folders of documents** (`auralite/engine/corpus.py`)

- `load_training_data(paths)` → `TextCorpus` or `DialogSet`; folders add
  their `.txt`, `.text`, `.md`, `.markdown`, `.rst` and `.jsonl` files,
  recursively, in name order (hidden ones and files that are not UTF-8 are
  skipped); globs are expanded by AuraLite, so they work in every shell.
- `TextCorpus.layout(val_split)`: the training documents, then the held-out
  ones (drawn with a fixed seed until they hold `val_split` of the text),
  and `val_start_char`, a new `train()` parameter: where validation starts.
  A new BPE is fitted on the training documents only. When no set of
  documents fits, validation is the end of the text, as for one file.
- `engine.train(corpus)` equals `engine.train(text, {"val_start_char": start})`
  bit for bit, and one file equals its text (checked on the weights).

**Measured** (`benchmarks/chat_bench.py`, docs/training.md § 15)

- 3,000 synthetic dialogs (benchmarks/chat_bench.py), a 0.8 M-parameter
  model, 300 other dialogs answered greedily with at most 48 new tokens:
  every 2.15 run **stopped by itself in 300 of 300 replies** (a new model
  after 8.6 tokens on average; 70 % exact replies), a fine-tuned
  tinyshakespeare model too (76 % exact); 2.14.2 trained on the same dialogs
  as plain ChatML text stopped in none (62 % exact after cutting at
  `<|im_end|>`, which is 5 tokens there).
- Learning only the replies (the default) did not lower their loss on these
  short replies: over five runs of the new model 0.057 bits per byte against
  0.054 learning every token (`dialog_loss="all"`) and 0.052 for 2.14.2 on
  the text (two seeds), with 70–75 % exact replies against 66–74 % and
  62–72 %; a loss over the prompts is known to help when replies are short.
  Fine-tuning a text model gave far better replies (0.033) than a new model.
- Without the characters added to the fine-tuned model's tokenizer (it had
  never seen a digit) the arithmetic came out as `�` and 54 % of the replies
  were exact.

**Tests**: `tests/test_chat_sft_v215.py` (special tokens for the three
tokenizer classes, new rows, targets, record formats, templates against
`apply_chat_template`, files/folders/globs, corpus layout, one file = its
text and corpus = its layout bit for bit, training from scratch and from a
text model with and without LoRA, the undo on stop, CLI, the benchmark),
`tests/test_gui_data_v215.py` (folder and dialog selection, training a
folder, fine-tuning in the chosen template, the Chat tab following it).

# 📦 v2.14.2 — GAN and flow-matching image training, a quality score, one progress bar

Images: the image generator trains three model types — the diffusion model
of 2.10, **flow matching** (rectified flow, the objective of Stable Diffusion 3)
on the same U-Net, and a **GAN** after R3GAN (relativistic loss with R1 + R2,
a ResNet generator and discriminator without normalisation, an EMA
generator, optional adaptive differentiable augmentation) that samples an
image with one network call. A **quality score that needs no pretrained network** (the patch
sliced Wasserstein distance of ProGAN) measures any of them against a folder
of real images. Progress: decoding the images and the other stages of an
image run report done/total, speed and time left, and in the GUI the stages
run on **one progress bar** — the training tab's second bar of 2.14.1 is gone.
Details: [docs/image.md § 10–15](docs/image.md#2142-three-model-types-a-quality-score-detailed-progress).

**Defaults that changed**

| setting | 2.14.2 | 2.14.1 |
|---|---|---|
| progress of the stages before training (GUI training tab) | the one progress bar shows the stage (a busy animation when it has no count), the line under it its done/total, speed and time left | a second bar under the first |
| sampler in the GUI's Generate row | the samplers of the model in memory (flow: DPM-Solver++, Euler, Heun; GAN: none) | DPM-Solver++, DDIM, DDPM |
| Stop while an image run decodes its folder | stops at once; `train()` returns `[]`, the model in memory is unchanged, the summary says `stopped_during: "decode"` | the folder was decoded and a model built before the run stopped |
| Ctrl+C in `auralite image-train` | stops after the current batch and saves what was trained (during the decoding: nothing saved, exit code 130); twice: abort | aborted with a traceback, nothing saved |

Diffusion training computes what 2.14.1 computed (the batches, the noise and
the losses are the same for the same seed), and diffusion checkpoints keep
their 2.10 format, so 2.14.1 loads them.

**Model types** (`auralite/image_engine.py`)

- `model_type`: `"diffusion"` (default), `"flow"`, `"gan"`; GUI: *Model Type*
  radio buttons (the settings of the other types are greyed out); CLI:
  `auralite image-train --type flow|gan`; presets *Flow Tiny*, *Flow Small*,
  *GAN Tiny*, *GAN Small* (CLI: `--preset gan-tiny`, or `--type gan --preset
  tiny`).
- MNIST-16, same budget (1,570 steps), classifier-FID (lower is better):
  diffusion 187.5, **flow matching 74.4**, GAN 155.5 (mean of three seeds);
  sampling 1,000 images: 27.7 s, 27.3 s, **0.2 s**.

**Flow matching** (`auralite/image_flow.py`)

- Straight path `x_t = (1 - t) * x0 + t * noise`, velocity target, logit-normal
  training times (`flow_time_sampling`, or `uniform`).
- Samplers: DPM-Solver++(2M) (the path is a Gaussian diffusion with
  `alpha = 1 - t`, `sigma = t`), Euler (= DDIM), Heun. On an exact velocity
  field DPM-Solver++ reaches -0.2 % sample-std error in 20 calls where Euler
  has -9.9 %.
- Validation: the velocity loss at 8 fixed times with fixed noise;
  classifier-free guidance as for diffusion.

**GAN** (`auralite/image_gan.py`)

- RpGAN loss (or `hinge`, `nonsaturating`), R1 + R2 zero-centred penalties
  (`gan_gamma`, every `gan_reg_every` steps: lazy regularisation), gamma
  decaying with a cosine LR schedule. Defaults from 23 runs on MNIST-16
  (three seeds for the finalists): learning rate 1e-3 for both networks
  (R3GAN's 2e-4 scored 394, 2e-3 diverged), gamma 0.5, R1 + R2 every step.
- R3GAN networks: inverted-bottleneck residual blocks with grouped 3x3
  convolutions, bilinear resampling, fix-up initialisation, no normalisation;
  a learned 4x4 basis (3x3 for 24/48/96 px) in the generator.
- Adam (0, 0.99) at `gan_lr_g` / `gan_lr_d`; EMA generator; truncation trick
  (`generate(truncation=1.5)`, GUI *Truncation*, CLI `--truncation`).
- DiffAugment (colour, translation, cutout) on real and generated images,
  twice differentiable for R1/R2, with ADA's adaptive probability
  (`gan_augment="ada"`, target `gan_ada_target`) or always (`diffaug`). Off
  by default: at CPU budgets it did not pay off, even with 500 images
  (FID 138 without, 186 with ADA).
- Class-conditional with a projection discriminator; validation and early
  stopping on the patch SWD of EMA samples against the held-out images.
- Checkpoints hold generator, EMA and discriminator (to continue training)
  and ADA's probability; `save_model(path, include_discriminator=False)` for
  a generation-only file.

**Quality score** (`auralite/image_metrics.py`)

- `sliced_wasserstein_distance(real, fake)`: Laplacian pyramid down to 8 px,
  7x7 patches normalised with the real images' statistics, 4 x 128 random
  directions; seeded.
- `ImageGenEngine.evaluate(folder, n=256)` → SWD per level and the
  real-vs-real floor; `auralite image-eval --model M --images DIR [--json]`;
  GUI *📏 Measure Quality*.

**Progress**

- Image runs report the stages `decode`, `model`, `compile`, `train` (per
  batch, with images per second) and `val` with the text engine's stage
  fields; `load_image_folder(progress=...)`, `validation_loss(progress=...)`.
- GUI, both tabs: one bar — the stage before the first step, the run after
  it; the line under it carries the stage's numbers. CLI `image-train`: the
  stage lines of `auralite train`, G/D losses for a GAN.

**Fixes**

- A class-conditional U-Net built its "no class" label with the dtype of the
  timestep: a float timestep (flow matching) would have failed.

**Tests**: `tests/test_image_v2142.py` (45 tests: networks, losses and
penalties, augmentation and ADA, flow samplers against an exact velocity,
SWD, engine training/saving/continuing per type, stages and stop, presets,
CLI, the benchmark), `tests/test_gui_image_v2142.py` (10: model type
switching, GAN and flow runs through the tab, quality button, the bar);
`tests/test_gui_tokenizer_v2141.py` checks the single bar.

# 📦 v2.14.1 — your own BPE tokenizer, training only the tokenizer, progress for every stage

Tokenizers: a model can be trained with your own BPE tokenizer: a file of the
new `auralite tokenizer train`, a Hugging Face `tokenizer.json` (GPT-2,
RoBERTa, Llama, Mistral and Qwen style files, or one trained with the
`tokenizers` library), GPT-2 `vocab.json` + `merges.txt`, or the tokenizer of
a checkpoint. AuraLite reads them without the `tokenizers` package and
encodes and decodes exactly as it does. Training only the tokenizer is a
command, a GUI button and an engine method. Progress: training the
tokenizer, tokenizing the corpus, compiling, the epoch and the validation
report done/total, speed and time left, on a second bar in the GUI and on
progress lines in the CLI. Details:
[docs/training.md § 13](docs/training.md#13-your-own-tokenizer-training-only-the-tokenizer-progress-2141).

**Defaults that changed**

| setting | 2.14.1 | 2.14.0 |
|---|---|---|
| Stop or finish (the GUI's Stop, the CLI's Ctrl+C) before the first training step | ends the run at once; the engine keeps the model, tokenizer and optimizer it had; the summary says `stopped_during` | the setup ran to its end, then the run stopped (or finished after a cooldown of no steps) with an untrained model, which the CLI saved |
| the GUI's first Stop before the first step | stops at once | "finishing" (a learning-rate cooldown of a run that has not begun) |

Without a tokenizer file a run computes what 2.14.0 computed: the progress
reports do not change the merges of the BPE (tested bit for bit against
2.14.0) nor the ids of the corpus.

**Your own tokenizer** (`auralite/engine/hf_bpe.py`, `auralite/engine/tokenizer_io.py`)

- `auralite train --tokenizer FILE`, `"tokenizer_path"` in `train()`, GUI:
  *Own file* in *Tokenizer & Options* with *📂 Load tokenizer…*; from Python
  also `engine.train(text, params, tokenizer=tok)`. The model gets the
  tokenizer's vocabulary; `tokenizer` and `bpe_vocab_size` are not used.
- Read without the `tokenizers` package: AuraLite tokenizer files, Hugging
  Face `tokenizer.json` with a BPE model, GPT-2 `vocab.json` + `merges.txt`
  (either file, the other next to it), a folder holding one of those, and
  AuraLite checkpoints (`.pt`, `.safetensors`). `hf_bpe.py` reproduces added
  tokens (`lstrip`, `rstrip`, `single_word`, `normalized`), the normalizers,
  pre-tokenizers (ByteLevel, Metaspace, Split with every behaviour, Whitespace,
  Digits, Punctuation, ...), the BPE model (byte fallback, fused unknown
  token, subword prefix and suffix, `ignore_merges`) and the decoders BPE
  files use; Oniguruma's `\p{L}`-style classes become explicit ranges and
  `\s`/`\w` keep their Unicode meaning. Components BPE files do not use
  (WordPiece and Unigram models, SentencePiece's "Precompiled" normalizer, script
  classes) are refused by name, never approximated; a SentencePiece `.model`
  gets the one-line conversion to `tokenizer.json` in its error. `encode`
  adds no special tokens and `decode` keeps them (a generated `</s>` reaches
  the stop strings).
- Exact: the real GPT-2, Qwen2.5, TinyLlama (Llama-2 style), SmolLM2 and
  Phi-2 files encode and decode tinyshakespeare and random multilingual text
  like tokenizers 0.23, with no difference; nine tokenizer families trained by
  the library also match tokenizers 0.20. Encoding 311 k characters takes
  0.26–0.37 s against the library's 0.17 s for the byte-level files, 0.14 s
  against 0.16 s for TinyLlama's (a file without pre-tokenizer: the text is
  cut where no merge can join two characters, which gives the same tokens,
  and the pieces are cached).
- Generation is exact for these tokenizers: a byte-level one splits a
  character into several tokens, so streaming holds the bytes back until the
  character is complete; a Metaspace one drops the first space of a decoded
  sequence, so a continuation is decoded with the last prompt tokens.
  Bits per byte count the bytes of every token instead of the U+FFFD a lone
  byte decodes to. The checkpoint holds the tokenizer (for a Hugging Face file
  the whole `tokenizer.json`), so loading, generating, serving and exporting
  work as with AuraLite's own tokenizers.
- The validation text is cut where a trained BPE cuts it, so runs with and
  without a file compare. A warning names the most frequent characters of the
  text the tokenizer does not know (they become its unknown token), and a
  tokenizer whose file says it was fitted on the validation text of this very
  text. `continue_training` keeps the model's tokenizer (a warning says the
  file is not used). On a cluster the workers get the tokenizer from the main
  computer and never read the file.

**Training only the tokenizer**

- `auralite tokenizer train --text corpus.txt --vocab-size 4096 --out
  tok.json` (`--kind char`, `--pretokenizer ws`, `--val-split`), and
  `auralite tokenizer info FILE [--text F]`, `encode FILE TEXT`, `convert
  SOURCE --out FILE`. GUI: *🔤 Train tokenizer only* (asks where to save, uses
  the *BPE Vocab* and *Val Split* fields, selects the result for the next
  training) and *💾 Save model's tokenizer…*. Python:
  `train_tokenizer(text, vocab_size=...)` returns `(tokenizer, info)`;
  `save_tokenizer`, `load_tokenizer`, `read_tokenizer_file`;
  `engine.train_tokenizer(...)`, `engine.save_tokenizer(path)`,
  `AuraLiteEngine.load_tokenizer(path)`, all in `auralite.engine`.
- The tokenizer is the one `train()` builds: `val_split` (default 0.1, the
  training default) leaves the validation tail out, so a run on the same text
  with the file is the run without it, bit for bit. The file records the
  text's size and fingerprint, the characters it was fitted on, the merges,
  the time and the characters per token (measured on up to 1 M characters).
- Stop (Ctrl+C, the GUI's Stop) keeps the merges learned so far.

**Progress of every stage**

- The progress events of `train()` carry the stage: `stage` (`tokenizer`,
  `tokenize`, `model`, `data`, `compile`, `train`, `val`), `stage_label`,
  `stage_step`, `stage_done`, `stage_total`, `stage_unit`, `stage_percent`,
  `stage_rate`, `stage_eta_seconds`, `stage_elapsed`, and a ready message, at
  most every `progress_every_seconds` (`tokenizer_io.StageReporter`).
  Tokenizer training reports counting words, counting pairs and learning merges
  (merges/s, time left); tokenizing the corpus reports characters in chunks
  that give exactly the ids of `encode` (in RAM and memory-mapped); the epoch
  reports its batches and the validation its batches.
- GUI: a second bar under the main one follows the stage, with a line such
  as "Training the BPE tokenizer (vocab 4,096) · learning merges: 1,520 /
  4,032 (38%) · 760 merges/s · ~3 s left"; the main bar keeps the run's
  percentage.
- CLI: one line per stage, updated in place on a terminal, a line every 5 s
  in a log file. 4-argument callbacks are still called once per epoch.

**Version 2.14.1 everywhere**

- `pyproject.toml`, `auralite.__version__` (read by the engine, the server,
  the CLI and the cluster check), the README badge and the examples of
  docs/releasing.md. The GUI window title read "v2.6.5" since 2.6.5; it now
  shows the package version, and `scripts/check_version_consistency.py` checks
  the title and the badge as well.

**Tests**

- `tests/test_tokenizers_v2141.py` (44 tests): the ids four hand-written
  `tokenizer.json` files give in the library (byte level, Llama-2 style with
  byte fallback, Whitespace with a word suffix, Metaspace with added tokens),
  normalized and `single_word` added tokens and Unicode whitespace (pinned the
  same way), round trips and byte counts, unknown characters, the exact safe
  cuts and heap merge, the split behaviours, the regex translation, refused
  components,
  BPE progress and stop against the merges of a plain run, `iter_encode`,
  every file format and its errors, a checkpoint's tokenizer, a run with a
  file that equals the run without it, a file that cuts the validation text
  like a trained BPE, the warnings, `continue_training`, a model that trains,
  saves, reloads and streams with a byte-level tokenizer, the engine's
  streaming of whole characters (plain and chat), the stream decoder, the
  stage events of a run, a stop before the first step (the engine as before),
  the reporter's throttle and format, the parameter, the CLI commands and
  progress lines, the marker a cluster job carries for a tokenizer object (the
  workers cut the validation text from the parameters) and a two-process
  cluster run with the main computer's tokenizer. 21 mutations of the new
  code (the whitespace set, the Metaspace decoder, the safe cuts, the stream
  decoder, the stop and restore, the job marker, the stage bar, ...) each
  fail at least one of these tests.
  `tests/test_hf_tokenizer_json_real.py` (19 tests, needs `tokenizers`; the CI
  `integrations` job runs it): encode and decode against the library for nine
  tokenizer families and the split behaviours. `tests/test_gui_tokenizer_v2141.py`
  (10 tests): training only the tokenizer, loading and saving, the own file in
  `start_training`, a real run with a tokenizer trained before, the stage bar,
  Stop before the first step, the configuration round trip, the window title.
  The layout test covers the two new modules.
- 1,656 passed / 18 skipped on Python 3.13 and 3.11 in `.[test]`-only
  environments (2.14.0: 1,600 / 17; the new skip is the module that needs
  `tokenizers`). `tests/test_hf_tokenizer_json_real.py` passed with
  tokenizers 0.23.3 and 0.20.3. The CI `integrations` job runs it as well.

# 📦 v2.14.0 — training on several computers, concurrent generations share a forward pass, `n` and `logprobs` on the server, dropout "auto"

Training: two or more computers of a local network (Windows and Linux mixed)
can train one model together; every optimizer step is split between them.
Generation: the decode steps of generations running at the same time (server
requests, the `n` choices of one request, `generate_batch`, the GUI's tabs)
now run as one forward pass, each generation in its own row with its own
position. On 2 vCPU four concurrent streams decode 2.4–2.8 times as fast as
one (2.8–3.3 times as fast as four in 2.13), and a new request no longer
waits behind the others. The server returns
`n` choices and log-probabilities. Training: dropout is chosen from the
plan. Tables and setups: [docs/engine.md § 11](docs/engine.md#11-batched-decoding-214)
and [docs/training.md § 11–12](docs/training.md#12-training-on-several-computers-214).

**Defaults that changed**

| setting | 2.14 | 2.13 |
|---|---|---|
| concurrent decode steps | one forward pass for up to `AURALITE_MAX_BATCH` (default 4) generations | one forward pass each, in turn |
| `dropout` | `"auto"`: 0 when the plan reads the text at most 8 times, else 0.1 | 0.1 |
| `muon_ns_steps` (new parameter) | 3 | 5 (fixed) |
| `generate_batch` with prompts of several lengths | one batch | one batch per length, one after another |

`AURALITE_MAX_BATCH=1` gives back 2.13 decoding, `"dropout": 0.1` and
`"muon_ns_steps": 5` the 2.13 training. A lone generation computes exactly
what 2.13 computed. The GUI and `train()` default (100 epochs with early
stopping) keeps dropout 0.1, so the first 100 KB of tinyshakespeare differ
from 2.13 only by the Muon iterations (2.2075 → 2.1975).

**Training on several computers** (`auralite/engine/cluster.py`, docs/training.md § 12)

- The main computer runs `auralite train ... --cluster-workers N` (GUI: the
  training tab's *Cluster* row; Python: `"cluster_workers": N`), the others
  `auralite cluster-worker MAIN[:PORT]` (GUI: *Join as worker*;
  `cluster.run_worker`). Windows and Linux computers can be mixed; they need
  the same AuraLite and torch major.minor versions (checked on joining).
- The workers get the parameters, the text and the tokenizer from the main
  computer (JSON and raw tensors only, never pickles), so they need no files.
  A worker serves one run after another until it is stopped.
- Data parallel: `batch_size` stays the batch of a step and is split between
  the computers; the gradients are averaged with `DistributedDataParallel`
  over gloo before every step. The cluster therefore trains the model one
  computer trains: in the tests two computers ended with the same number of
  steps and a validation loss within 1 % of one computer's (2.1356 vs 2.1339
  on a 60 KB run).
- Validation is split and summed, so every computer sees the same loss and
  early stopping agrees everywhere. Time limits, Stop and Ctrl+C belong to the
  main computer, whose clock and buttons go to the others before every step:
  all computers end at the same step. Only the main computer reports progress
  and saves.
- gloo binds to the address that leads to the main computer, not to whatever
  the host name resolves to (127.0.1.1 on many Linux machines, which other
  computers cannot reach). `cluster_port` (default 29500), `cluster_host`,
  `cluster_timeout_s` (default 600) and `cluster_token` tune the run.
- A computer that cannot connect says why. A worker asks the main computer's
  port with a plain socket first, and only then lets torch's TCPStore client
  connect, which retries in silence and then logs every failed try with a C++
  stack trace, the same for every cause. The worker says once per reason
  what to check: nothing listens there yet (start the training), no answer
  (firewall, address), the name does not resolve, no route. The main
  computer names its addresses, its Python and the firewall when no worker
  has come within 20 s. Before gloo starts, every worker tries a second port
  of the main computer and the main computer a port of every worker. gloo
  connects each pair of computers from the larger address to the smaller, so
  a failed connection gloo will need stops the run at once and names the
  computer whose firewall to open (gloo itself waited at least
  `cluster_timeout_s`, 10 minutes by default, then failed with "Connect
  timeout"); one this run
  does not need is a note. Workers show why a run was cancelled and wait for
  the next one. docs/training.md § 12 lists the steps (start order, private
  network, firewall rule for the interpreter, `Test-NetConnection`).
- A Windows main computer opened no run on its default address (every
  interface, the default of the GUI and the CLI). torch's store server
  connects to its own address as a client; Windows refuses a connection to
  0.0.0.0 (WSAEADDRNOTAVAIL, 10049), and torch retried it for the whole
  cluster timeout, so the port was open, workers could connect, but the run
  never came and failed after 10 minutes with "cannot open port". The store
  now connects to itself over the loopback and gives up after 30 s if even
  that fails. A connected worker says so when the run has not opened within
  3 s. The CI tests gave the main computer 127.0.0.1 and never took this
  path; one of them now uses the default address, on windows-latest too.
- Measured on one machine with two processes of one core each (a perfect
  network): 150 steps of the *Small* model 1.43 times as fast as one process
  (0.129 vs 0.185 s per step), same validation loss (3.6408 vs 3.6354). Over a
  network each step moves the gradients (3.2 MB for the *Small* model, about
  30 ms on Gigabit Ethernet), so it pays off on wired networks with steps of
  0.1 s or more.
- Not in this release: GPUs (a cluster run trains on the CPU),
  `continue_training` on a cluster (refused with a clear error), generation on
  several computers. The torchrun `use_ddp` path is unchanged; for MoE models
  DDP now looks for parameters a step did not use.

**Batched decoding** (`auralite/engine/batching.py`, docs/engine.md § 11)

- `DecodeBatch` keeps the KV caches of up to `AURALITE_MAX_BATCH` generations
  in one tensor per layer. A generation runs its prompt as before, then its
  cache moves into a free row once; each step writes one key and value per
  layer in place, and the row is freed when the generation ends (a stream the
  client abandoned included). A batch without rows holds no memory.
- Every row has its own length, RoPE position and window (sliding or context
  window); keys a row must not see are masked, ALiBi takes its bias from each
  row's positions, int8/fp8/half cache storage and GQA work per row.
- The compute thread runs every queued step of the batch as one pass and
  waits up to 2 ms for rows of the previous pass that have not asked yet; a
  new prompt ends the wait. Sampling stays with each generation.
- One row computes the 2.13 logits bit for bit (tested for plain, GQA,
  sliding-window, ALiBi, int8 and fp16 cache, QK-norm and MoE models). With
  several rows the sums run over several rows and a masked key range, so
  logits can differ in the last bits; greedy outputs matched the lone ones in
  the tests and in the race probe (0 of 20 differed, engine and HTTP).
- Falls back to the 2.13 path when every row is taken, for models it cannot
  run (GGUF, Hugging Face, dynamically quantized or other foreign layers,
  subclasses with their own forward, forward hooks on the model, a block or an
  attention layer), and with the compute thread off.
- Measured (`benchmarks/batch_bench.py`, 2 vCPU, greedy, medians of 9
  rounds, three runs): one stream 834 / 879 / 899 tokens/s, four streams
  **2,270 / 2,433 / 2,125** in total (2.13 path: 758 / 825 / 779 and
  786 / 748 / 751); time to the first token with four streams
  **3.9 / 3.5 / 4.2 ms** (2.13 path: 123 / 272 / 176 ms, the model lock does
  not queue fairly); a lone request 2.2–2.4 ms either way. With sampling
  (temperature 0.8, top-k 50, top-p 0.9) four streams reach 2.2 times one.
  `/v1/completions` through the test client, two runs: 991 / 839 and
  2,210 / 2,042 tokens/s (2.13 path: 866 / 776 and 790 / 738).
- `generate_batch` decodes all prompts as one batch; equal-length prompts
  still share their prefill, and prompts of one length give the 2.13 result
  bit for bit, seeded sampling included.
- `on_token(token_id, logits)` on `generate`, `generate_streaming`,
  `generate_chat` and `generate_chat_streaming` (native models) sees every
  generated token with the logits it was drawn from.

**Server: `n` and log-probabilities** (`auralite/server/openai_server.py`)

- `n` (1–16) on `/v1/completions` and `/v1/chat/completions`, streaming
  included (every frame names its choice, every choice ends with its own
  `finish_reason`). The choices decode together; with a `seed` they run one
  after another, so the result is reproducible.
- `logprobs` (0–20) on `/v1/completions` (`tokens`, `token_logprobs`,
  `top_logprobs`, `text_offset`) and `logprobs` / `top_logprobs` (0–20) on
  `/v1/chat/completions` (`content` with `token`, `logprob`, `bytes`,
  `top_logprobs`), streaming included, for native models; GGUF and Hugging
  Face models answer 400. Values come from the raw logits (the model's own
  distribution, as vLLM reports by default), and tokens cut off by a stop
  sequence are not reported.
- `n` above 16, `logprobs` above 20 and `top_logprobs` without `logprobs`
  answer 400 `unsupported_parameter`, as before for everything unsupported.

**Training**

- `dropout="auto"` (the default): no dropout when the plan reads the training
  text at most 8 times, 0.1 otherwise. The plan is the epochs, capped by
  `max_steps`; with a time budget the first step-time plan decides (after 10
  steps). On tinyshakespeare after 150 s (6 passes) no dropout ended at
  **2.1005 / 2.0993** against 2.1491 / 2.1527 with 0.1 (seeds 0 / 1, 2.4 %
  better); after 10 passes 0.1 was ahead by 0.24 % (2.0984 vs 2.1035), and
  with early stopping on 100 KB by 2.3 %. The summary reports `dropout` and
  `dropout_planned_passes`; the GUI's dropout field takes "auto" or a number
  (its presets now say "auto"). The plan of round 20 put the limit at 5
  passes; on this machine the 150-second megabyte run reads 5.2, and the
  measurements above put the crossing between 6 and 10, so the limit is 8.
- `muon_ns_steps` (1-10, default **3**, was a fixed 5): Newton-Schulz
  iterations per Muon step. At equal time on tinyshakespeare (150 s, no
  dropout) 3 iterations ended at **2.0863 / 2.0877** against 2.1005 / 2.0993
  (8 % more steps, 0.6 % better); the default run on the first 100 KB at the
  same 414 steps went from 2.2075 to 2.1975 in 11 % less time, on 300 KB from
  1.9750 to 1.9706, and the default run on all of tinyshakespeare (seed 0;
  100 epochs with early stopping, dropout 0.1) from 2.0917 to 2.0801.
- Together the two defaults take the 150-second megabyte run from 2.1509 to
  2.0870 (mean of two seeds, 3.0 % better).

**Fixed**

- The Windows leg of the 2.13 CI run hung (the test job ran for hours instead
  of 3 minutes and never finished). 2.13 released the calling thread's OpenMP
  team after loading and training with `omp_pause_resource_all`. In GNU
  OpenMP (Linux) that frees only the caller's team; in Intel and LLVM OpenMP
  (the Windows and macOS wheels) it pauses every team of the process at once
  and drives the suspend code that has hung on Windows before
  (llvm/llvm-project#55929). The release is now done for GNU OpenMP only;
  elsewhere `release_openmp_pool()` returns False, as when no runtime is
  found. The CI test job got a 30-minute limit, and pytest dumps every
  thread's stack when a test runs for 10 minutes, so a hang shows where it is.
- The compute thread was started with whatever `threading.Thread` was at the
  time; the GUI tests replace it with an inline stand-in, so running a GUI test
  file on its own (before anything else had started the thread) hung for
  ever. It now uses the Thread class captured at import.
- `torch.compile` for generation (`auralite generate --compile`, the GUI
  checkbox, `enable_inference_compile()`) could make generation fail on a
  computer without a C++ compiler; the Windows leg of the first 2.14.0 CI run
  failed with "InvalidCxxCompiler: Compiler: cl is not found". Inductor
  compiles once per new prompt length, on the thread that runs the forward,
  and every prefill runs on the compute thread (2.13), but the warm-up ran on
  the calling thread. There an earlier `compile_for_inference()` had left
  Dynamo's `suppress_errors` on; torch 2.14 keeps that setting per thread, so
  the warm-up passed in eager mode and the first prompt raised. Now a compiled
  forward that raises is redone in eager mode (cache entries it wrote are
  rolled back), the compiled module is dropped and one warning says why; the
  warm-up is a real prefill (cache on, last logits only) on the compute
  thread, so a missing compiler shows up at enable time, which returns 0.0
  and stays eager; `compile_for_inference()` no longer touches
  `suppress_errors`, warms up on the compute thread, and a recompile that
  fails later puts the eager model back.
- The real llama.cpp suite still expected a GGUF model to refuse `n=2`
  (the integrations jobs of the same run). 2.14.0 serves `n` for every
  backend, a GGUF model generating the choices one after another, so that
  test asks for `n=17` and a new one checks two choices, plain and streamed,
  on the real model.
- A computer of a cluster run could abort right after a run that had gone
  well: "terminate called without an active exception", exit code -6, in two
  Linux legs (Python 3.11 and 3.12) of the next 2.14.0 CI run. torch 2.14
  keeps a tensor's Python object alive while C++ code holds the tensor as
  well, and whoever drops the last C++ reference releases the Python object,
  which takes the GIL. After a collective that is gloo's worker thread, a
  moment after it has woken the caller. A worker process exits right after
  its last collective; when the exit fell into that moment, Python ended the
  gloo thread that was waiting for the GIL with `pthread_exit`, inside C++
  code that must not be unwound. The collectives of `ClusterSession` now
  return only once gloo has let go of their tensor. Two processes that exit
  right after ten collectives: before, 36 of 160 processes aborted (Python
  3.11 and 3.12); after, none of 200 (Python 3.13 aborted in neither case).
  The step time is unchanged.

**Code layout**

- `_legacy.py` is down from 4,139 to about 1,900 lines. The training loop moved
  to `auralite/engine/trainer.py` (`TrainerMixin`), the generation code to
  `auralite/engine/generation.py` (`GenerationMixin`), parameter validation to
  `auralite/engine/params.py`. Every method keeps its source and every public
  name its import paths (`auralite.engine.X is auralite.engine._legacy.X`);
  code that patched `_legacy.CharDataset` to reach the training loop now
  patches `auralite.engine.trainer.CharDataset`.

**Other**

- `benchmarks/batch_bench.py`: one stream against four, batched and
  unbatched, interleaved in one process. `benchmarks/recipe_bench.py
  defaults` gained the variants `dropout01` and `muon_ns3`.
- Tests: `tests/test_batching_v214.py` (one row bit for bit for nine model
  variants, concurrent greedy outputs, rows with gaps and in any order,
  release, fallback, replaced model, no batch without the compute thread,
  `generate_batch`, which models batch, the compute thread's grouping, errors
  and Ctrl+C), `tests/test_server_choices_v214.py` (`n`, seeds, streaming,
  `logprobs` shapes and stop sequences, limits, `on_token`),
  `tests/test_training_v214.py` (the dropout rule, budgets, explicit values,
  `muon_ns_steps`), `tests/test_cluster_v214.py` (computers played by
  processes over 127.0.0.1: the single-computer result, time limits and Stop,
  three computers with early stopping, consecutive runs, refused workers,
  the rendezvous, the CLI flags) and two GUI tests for the *Cluster* row.
  1,600 passed / 17 skipped on Python 3.13 and 3.11 in `.[test]`-only
  environments (2.13: 1,501), and the integration suites (real Hugging Face
  and llama.cpp models) 56 passed; pyright 217 errors against 251
  for 2.13 in the same environment (the code that moved into the mixins is
  checked with less type information; nothing was fixed for it). The layout
  test now caps `_legacy.py` at 3,000 lines and covers the new modules, the
  no-print test covers them too. Six tests in `tests/test_inference_speed.py`
  cover the compile fallback: where and how the warm-up runs, a compile that
  fails only on the compute thread, a failing recompile with a fake and with
  real Dynamo, a compiled forward that wrote the cache before it failed, and
  `compile_for_inference()`. Four tests in `tests/test_cluster_v214.py` cover
  the abort at exit: a collective returns only after a late release (a timer
  plays gloo's thread), a failed collective raises at once, a tensor held
  elsewhere turns the waiting off after one wait, and two processes that exit
  right after their last collective exit cleanly (on the old code that test
  aborts like the CI run). `tests/test_cluster_net_v214.py` (16 tests) covers
  the connection checks: the reasons, a waiting worker that says why once per
  reason and starts no TCPStore client while nothing answers, a worker process
  without a main computer that prints no C++ traces (the old code printed
  them after 5 s), the main computer's hint, gloo's direction, a run stopped
  at once for a connection it needs in either direction and only a note for
  one it does not (two loopback addresses play the computers), the reason a
  worker hears, the main computer's store connecting to itself over the
  loopback (also against a store that refuses 0.0.0.0 as Windows does), and
  a connected worker waiting for the run; `tests/test_cluster_v214.py` runs
  a cluster on the default address. Changed tests: three server tests and the real
  llama.cpp test that expected `n=2`/`n=3` to be refused now use `n=17`; the
  `compile_for_inference()` test also checks that `suppress_errors` is left
  as it was; the GUI recipe test
  compares the dropout field as text ("auto"); the 2.13 tokenizer test
  patches `CharDataset` where the training loop now lives.

# 📦 v2.13.0 — honest validation, generation at full speed on every thread, early stopping that ends with a decay

Three things in this release. Validation: a new BPE tokenizer no longer sees
the text it is validated on, so the numbers stop flattering large
vocabularies. Speed: every generation forward pass runs on one compute
thread, so the server, the GUI and thread pools decode as fast as a script on
the main thread. Training: an early stop now ends with a short learning-rate
decay. Tables and setups: [docs/training.md § 6, 8 and 10](docs/training.md#10-honest-validation-213)
and [docs/engine.md § 10](docs/engine.md#10-threads-213).

**Defaults that changed**

| setting | 2.13 | 2.12 |
|---|---|---|
| a new BPE tokenizer is fitted on | the training part only | the whole text, validation part included |
| validation split (BPE) | the text after the cut at the last `val_split` of the characters (moved to the next line break), encoded on its own | the last `val_split` of the tokens |
| `early_stopping_cooldown` | **on**: 0.2 × the steps so far, at most 2 epochs | off |
| where generation runs | one compute thread for the whole process | the calling thread |

Validation bits per byte of BPE runs are therefore not comparable with 2.12:
with BPE 512 they moved by up to ±1 %, with larger vocabularies they rise by
up to 9 %. Char models, `continue_training` and runs without validation are
unchanged. `"early_stopping_cooldown": False` gives back a 2.12 early stop,
`AURALITE_COMPUTE_THREAD=0` 2.12 threading. The default vocabulary stays at
512 (see below for why 2,048 did not become the default).

**Honest validation** (`auralite/engine/dataset.py`, docs/training.md § 10)

- 2.12 fitted a new BPE tokenizer on the whole text, so it learned merges for
  words that occur only in the held-out 10 % and encoded that part in fewer,
  longer tokens than any new text (on the last 10 % of tinyshakespeare +10.6 %
  characters per token at 2,048 tokens, +13.9 % at 4,096; 68 % of its speaker
  lines belong to names that never occur before it). Bits per byte came out
  up to 9 % too low, the more the larger the vocabulary: 2.1295 instead of
  2.3244 for BPE 4,096 on 100 KB.
- `validation_split_point(text, val_split)` puts the cut at the last
  `val_split` of the characters, moved to the next line break. The tokenizer
  is fitted on the text before it; the text after it is the validation split,
  encoded on its own (RAM and memory-mapped corpora alike). Its characters
  still join the alphabet (`BPETokenizer.train(..., extra_chars=...)`), so
  nothing becomes unknown, but no merge comes from it. A held-out part shorter
  than one window falls back to the 2.12 split.
- The summary reports `tokenizer_fit_chars`, `train_tokens` and `val_tokens`.
- The 2.11 tokenizer study is redone (docs/training.md § 6). It had found
  BPE 2,048–4,096 4–6 % better than 512 on a megabyte. Honestly measured, the
  default runs on tinyshakespeare end at **2.0966** with 512 and 2.1047 with
  2,048 (mean of three seeds, 512 better in each; 2,048 takes 43 % less time),
  while on TinyStories 2,048 is 3 % better (1.2205 vs 1.2577) and on 6 MB of
  TinyStories 4,096 beats 2,048 by 1 %. A rule by text length cannot tell the
  two apart, so `bpe_vocab_size` stays at 512 and the docs say when to raise
  it.
- The 100 KB and 300 KB default runs, measured again: 2.2075 and 1.9750 (2.12
  reported 2.195 and 1.989).

**Early stopping ends with a decay** (`auralite/engine/train_control.py`)

- `early_stopping_cooldown` is on by default. When the validation loss has not
  improved for `early_stopping_patience` epochs, the learning rate decays over
  0.2 × the steps taken, now capped at two epochs, and the best epoch is
  still restored. On tinyshakespeare (BPE 512, three seeds) the result went
  from 2.1319 / 2.1203 / 2.1097 to **2.0917 / 2.1036 / 2.0903** (1.2 % on
  average) for 11–15 % more steps. The validation loss had stalled at the
  peak learning rate, not memorised. A three-epoch cap was 0.07 % worse on
  average for 17–20 % more steps; with it, TinyStories (BPE 2,048) went from
  1.2260 to 1.2205, and on 100 KB and 300 KB the restored epoch was the same
  or 0.05 % better.

**Generation runs on one compute thread** (`auralite/engine/compute_thread.py`, docs/engine.md § 10)

- PyTorch gives every Python thread that runs its parallel kernels an OpenMP
  team of its own. With more team threads than CPUs, GNU OpenMP puts idle
  threads to sleep after every kernel, so a model trained or loaded on the
  main thread decoded on any other thread at a third of the speed (2.12, 2
  vCPU: 242 vs 618 tokens/s); four concurrent requests were no faster.
- All generation forward passes (`generate`, streams, chat, batches,
  speculative decoding, the server) and `attention_maps` now run on one daemon
  thread, `auralite-compute`. Callers wait for the result: inference and grad
  mode go along, exceptions keep their type and traceback, calls from the
  compute thread run inline, Ctrl+C lets the step in flight finish (and drops
  a call that has not started), a forked child starts its own thread. The
  thread takes no engine lock, so the 2.12 concurrency rules are unchanged.
- `load_model`, `quantize_model` and `train()` release the calling thread's
  OpenMP team when they finish (`omp_pause_resource_all`; a no-op if torch's
  runtime is not found), and `train()` first releases the compute thread's.
  Training itself stays on the calling thread.
- Measured on 2 vCPU (`benchmarks/thread_bench.py`): a worker thread decodes at
  **824** tokens/s instead of 290, four concurrent threads at 764 instead of
  296 in total, `/v1/completions` at 696 instead of 298. After a checkpoint is
  loaded on the main thread (the GUI), a worker thread generates at 789
  instead of 305 tokens/s and trains at 8.4 instead of 5.7 steps/s.
  Interleaved in one process, the main thread loses 4 % (802 vs 839 tokens/s)
  and a worker, four threads and the server reach 0.94, 0.93 and 0.92 of the
  2.12 main thread. Every output is identical.
- `AURALITE_COMPUTE_THREAD=0` restores 2.12 behaviour.
- `benchmarks/thread_bench.py` measures every case with the compute thread on
  and off, each in a fresh process.

**Other**

- `benchmarks/recipe_bench.py defaults` gained the variants
  `recipe_no_cooldown`, `bpe2048` and `bpe4096` and `--time-budget`; it
  reproduces the 2.13 tables.
- `AuraLiteLM` (lm-eval) scores on the compute thread too.
- Tests: `tests/test_training_v213.py` (the tokenizer never learns from the
  validation text, the split on both corpus paths, the cooldown default and its
  cap), `tests/test_compute_thread_v213.py` (same outputs greedy and seeded,
  exceptions, grad modes, re-entrancy, Ctrl+C, fork, opt-out, training stays
  on its thread). 1,501 passed / 17 skipped on Python 3.13 and 3.11 in
  `.[test]`-only environments (2.12: 1,470); pyright errors unchanged (251).

# 📦 v2.12.0 — training that ends well: one recipe, early stopping by default, Stop with a cooldown, time limits; correct concurrent generation

Two things in this release. Training: the GUI, `train()` and the CLI now share
one measured default recipe, stop when the validation loss stops improving,
and end a run that is stopped by hand or by a time limit with a learning-rate
decay instead of at the peak. Generation: concurrent generations on one engine
(server requests, the GUI's tabs) no longer corrupt each other. Tables and
setups: [docs/training.md § 8–9](docs/training.md#8-one-default-recipe-212)
and [docs/faq.md § 8–9](docs/faq.md#9-is-the-openai-server-multi-worker).

**Defaults that changed**

| setting | 2.12 | 2.11 GUI | 2.11 `train()` | 2.11 CLI |
|---|---|---|---|---|
| optimizer | Muon lr 0.02 (+ AdamW lr 1e-3 for embeddings, norms, head) | same | AdamW 1e-3 | AdamW 1e-3 |
| QK-norm | on | on | off | off |
| tokenizer | BPE 512 | BPE 512 | **char** | BPE 512 |
| batch size | 32 | 32 | 32 | **16** |
| early stopping | **3 epochs**, best epoch restored | off | off | off |
| Stop / Ctrl+C | finishes with a decay of 0.2 × the steps so far; again: stops | stops | — | interrupts, nothing saved |

Everything else (WSD, dropout 0.1, lr 1e-3, val split 0.1, model size,
epochs) is unchanged. Explicit parameters win as before. A model continued
with `continue_training` keeps the optimizer it was trained with unless the
parameters name one, so 2.11 AdamW models keep their Adam moments. Pass
`"tokenizer": "char"`, `"optimizer": "adamw"`, `"use_qk_norm": False` or
`"early_stopping_patience": 0` to get a 2.11 `train()` run back.

**Fixed: concurrent generations shared one KV cache**

- The cache lived in the attention layers, so everything that generated with
  one engine at the same time wrote into it. With the server's default
  `AURALITE_MAX_CONCURRENT=4`, four threads sending four greedy prompts got
  **20 of 20** texts that differed from the same prompts sent one at a time,
  through `/v1/completions` and through the engine. The GUI's generation and
  chat tabs could collide the same way, and so could two streams advanced
  alternately in one thread.
- Each generation now owns its cache (`auralite/engine/decode_slots.py`). A
  decode step takes the engine's model lock, installs the cache, runs and takes
  it back out, so generations interleave token by token: **0 of 20** differ.
  The lock is never held across a `yield` (a streaming response may resume on
  another thread), so an abandoned stream blocks nobody. Batch generation,
  speculative decoding (and its draft model), the compile warm-up and the
  benchmarks hold the model for the whole call; a context-window change waits
  for the running step. A generation whose model is replaced mid-way (training
  or loading another model) raises instead of decoding with the wrong cache.
- GGUF: one generation at a time on the llama.cpp context (a stream holds it
  until it is exhausted, closed or collected).
- `tests/test_concurrency_v212.py` reproduces the 2.11 failure (it fails on
  2.11) and checks threads, streams, batches, `/v1/completions`, abandoned
  streams and the GGUF lock.
- Measured on the way: generation on a worker thread (the server, the GUI) is
  up to 3× slower than on the main thread when torch uses every core, because
  the OpenMP runtime stops spin-waiting once two threads have used it (2 vCPU:
  324 vs 969 tokens/s; one request at a time through the server: 287).
  `AURALITE_NUM_THREADS=1` gave 974 and 694 tokens/s. Documented in
  docs/faq.md § 8; the engine itself is unchanged here.

**One default recipe** (`auralite/engine/recipe.py`, docs/training.md § 8)

- `DEFAULT_RECIPE` is read by `train()`, the GUI's training tab and the CLI.
- **Muon + QK-norm** stays the GUI default and becomes the default of
  `train()` and the CLI. With early stopping on the first 100 KB of
  tinyshakespeare it reached **2.196** bits per byte against 2.308 for AdamW +
  QK-norm (three seeds; 48 s vs 35 s); on 300 KB 1.988 against 2.043 (two
  seeds). On a megabyte it was 0.3 % better per step (2.1093 vs 2.1148, three
  seeds) and ties at equal time, because a Muon step costs ~21 % more on a CPU.
- **Early stopping is on by default** (patience 3, best weights restored,
  needs the validation split). The GUI's 100-epoch default on 100 KB used to
  end at 3.68 bits per byte after 239 s and now ends at **2.195 after 46 s**;
  on 300 KB 2.918 after 13 min became **1.989 after 131 s**. Runs whose
  validation loss improves every epoch are unchanged (2.1042 at 1,400 steps on
  all of tinyshakespeare, with and without).
- `early_stopping_cooldown=True` decays the learning rate before an early
  stop. It gained 0.3 % on 100 KB and nothing on 300 KB, so it stays off.

**Ending a run well** (`auralite/engine/train_control.py`, docs/training.md § 9)

- WSD keeps the learning rate at its peak for 80 % of the plan. Stopping at
  step 1,400 of a 2,800-step plan cost **2.7 %** bits per byte against a run
  planned for 1,400 steps (2.1535 vs 2.0974).
- **Finish:** `train(..., finish_event=event)` decays from the current
  learning rate to the floor over `cooldown_ratio` (default 0.2) × the steps
  taken, then ends with `stop_reason="finished"`. Same run, finished at step
  1,400: **2.0931** (0.1: 2.1051). The GUI's first Stop and the CLI's first
  Ctrl+C finish; the second stops at once. The CLI now saves the model after
  either (2.11 lost it on Ctrl+C).
- **Time limits:** `time_budget_s` (GUI *Time limit* in minutes, CLI
  `--time-budget 10m`) measures the step time and moves the end of the plan
  until the decay begins. A 150 s budget ended after 149.5 s and matched a run
  sized by hand to the same 1,349 steps (2.1061 vs 2.1100). The budget counts
  from the start of `train()` and leaves room for the last validation.
- Both schedulers gained `begin_decay(n)` and `replan(max_steps)`; a forced
  decay never raises the learning rate and is not saved in `state_dict()`.
- The summary reports `cooldown_steps`; `stop_reason` can be `"finished"` or
  `"time_budget"`. With a time limit the progress percentage and ETA follow
  the budget.
- New parameters are validated and known to the typo check
  (`time_budget` → `time_budget_s`).

**GUI**

- Training defaults come from the recipe; *Early stop* defaults to 3; a *Time
  limit* field; Stop turns into *Stop now* while finishing; the status line
  says how a run ended. *Save/Load Config* now include early stopping and the
  time limit.

**Other fixes**

- GGUF and `llama-server` backends rejected `presence_penalty` /
  `frequency_penalty` with a `TypeError` (server requests with either failed);
  they are passed to llama.cpp now.

**Other**

- `benchmarks/recipe_bench.py` (`recipe`, `defaults`, `ending`, `budget`,
  `concurrency`) reproduces the tables; a test keeps it running.
- `bench_prefill` / `bench_generation_modes` moved to
  `auralite/engine/inference_bench.py` (unchanged API).
- Tests: 1,470 passed / 17 skipped on Python 3.13 and 3.11 in `.[test]`-only
  environments (2.11: 1,409); pyright errors 259 → 251.

# 📦 v2.11.0 — long context: coherent generation past the trained length, train short/extend long, bits per byte, Ollama `num_predict`

A native model is trained on `seq_length`-token windows and has never seen an
attention distance of `seq_length` or more. Until 2.10 generation attended to
the whole history anyway, so everything past the trained length turned into
noise. This release fixes that, measures what longer training windows and
RoPE scaling really buy, and adds a loss metric that compares tokenizers.
Tables and setups: [docs/engine.md § 9](docs/engine.md#9-context-length) and
[docs/training.md § 7](docs/training.md#7-train-short-extend-long-211).

**Generation past the trained length**

- **The context window.** Every generated token now attends to the newest
  `max_seq_len` tokens (the trained length). Held-out loss of a char model
  trained with `seq_length` 64, positions 256–511: **1.481 instead of 3.973**
  (a uniform guess over the 65 characters scores 4.174). In a 600-character
  generation the 2.10 text turned to garbage after ~70 characters; it now stays
  coherent to the end.
  - Inside the trained length nothing changes: the logits are bit-identical.
  - Training is unaffected; the window applies outside `model.train()` only.
  - A model trained with its own `sliding_window` keeps it.
  - ALiBi models get the window too: ALiBi degrades much less than RoPE (1.619
    at 256–511 with the whole history), but the window is still better (1.483).
- **One setting for every path:** generate, streaming, chat, thinking mode,
  batch, speculative decoding (the draft model uses its own window), the
  server and the GUI.
  - Python: `engine.set_context_window("auto" | "full" | N)`,
    `engine.full_context = True`, `engine.context_window`.
  - CLI: `auralite generate/chat/serve --full-context` or `--context-window N`;
    `auralite info` prints the generation window of a checkpoint.
  - Server: `AURALITE_CONTEXT_WINDOW=auto|full|N`.
  - GUI: *Full context (no window)* on the Generation tab (applies to Chat too),
    with a hint that names the window; the model info shows it.
  - `"full"` restores the 2.10 behaviour; a test checks it token for token
    against a from-scratch full-attention reference.
- **Bounded memory, flat time per token.** The KV cache holds about two
  windows instead of the whole history. The RoPE tables grow geometrically:
  2.10 rebuilt the whole table for every generated token past the trained
  length. On the benchmark model of docs/engine.md (trained length 256), 1,000
  generated tokens run at 646–665 tokens/s instead of 552–568 (+17 %) with
  1.25 MiB of KV cache instead of 4 MiB. Past the window a decode step costs
  1.35 ms at any context (2.10: 1.94 ms at 256–511, 2.22 ms at 1,024–1,279);
  inside it the step time is unchanged. `full_context` is faster than 2.10 as
  well (592–619 tokens/s) because of the RoPE tables.
- **Long prompts are prefilled in chunks** of `max(256, 2 × window)` tokens.
  Every chunk attends to the cached window plus itself, the same keys as one
  pass over the whole prompt (the tests compare both), but the work grows
  linearly and the cache never holds the whole prompt.
- Fixed: a prompt cut to the 8,191-token cap got exactly one generated token;
  it now gets all `max_new_tokens`.
- The *Auto* length button: unchanged with the window; with *Full context* it
  stops at the room the prompt leaves inside the trained length. The "RoPE
  extrapolates" comments in the length helpers are gone.

**Train short, extend long; RoPE scaling labels**

- `continue_training` with a longer `seq_length` now **extends the model**:
  `max_seq_len`, the RoPE tables and the generation window follow the new
  length and are saved. YaRN/NTK settings that derive their base length from
  `max_seq_len` are pinned, so the learned frequencies do not move. 2.10 trained
  on the longer windows but kept the old length.
  - `auralite train --resume short.pt --params long.json --model long.pt`.
  - When the tokens per optimizer step grow, `train()` logs the batch size that
    keeps them.
- Measured with the same model and text, 4 epochs each: **training on 64 tokens
  plus the window was the best or within 0.002 of the best at every position**
  and the fastest. Extending to 256 for the last epoch was no better; with the
  batch size divided by 4 (same tokens per step) it came within 0.002–0.023,
  without it 0.018–0.058 behind. YaRN ×4 for the extension was worse than no
  scaling everywhere. The docs say when a longer window may still pay off and
  how to measure it.
- **RoPE scaling is not a free extension.** The README promised "2k →
  16k–32k" from `rope_scaling`. Measured at inference: NTK ×8 hurt every
  position inside the trained length (1.709 instead of 1.546) and YaRN ×8 was
  near chance (3.10–4.00); both lose to the window everywhere. The README,
  the GUI (a hint next to the RoPE setting) and the docs now say so. The
  *Medium*, *Large* and *GQA-efficient* presets no longer turn on YaRN/NTK
  ("4x context"). `dynamic_ntk` is documented as an alias of the static `ntk`.

**Bits per byte**

- Validation is also reported in **bits per UTF-8 byte**, which compares char
  and BPE runs: `val_bpb` / `best_val_bpb` in the summary, `val_bpb` in the
  epoch-end progress, the GUI status line and model info, `auralite train`.
- `python -m auralite.eval` prints bits per byte too and computes every metric
  from one pass over the text (2.10 ran the model three times).
- **Tokenizer study** at equal training time, in bits per byte (docs/training.md
  § 6): on a megabyte of text BPE 2048–4096 beats the BPE 512 default by 4–6 %
  and char by 13–23 %. On 100 KB every BPE run memorised the text within a
  minute; with early stopping BPE 2048 was again the best, without it char.
  The default stays BPE 512, the setting without a bad case in these runs; the
  docs give the rule of thumb.

**Server: Ollama `num_predict`**

- `-1` ("no limit") and `-2` ("fill the context") meant an empty answer; they
  now mean the server cap. Values above the cap are clamped instead of being
  passed through; non-integers are an HTTP 400 in Ollama's `{"error": "..."}`
  shape instead of a 500; `null` means unset.
- The cap is shared with the OpenAI endpoints (422 above it) and configurable
  with `AURALITE_MAX_TOKENS` (default 8192).

**Other**

- `auralite/engine/context.py`: the context-window mixin of `AuraLiteEngine`.
- `benchmarks/context_bench.py` (`loss`, `speed`) reproduces the tables; a test
  keeps it running.
- Tests: 1,409 passed / 17 skipped on Python 3.13 and 3.11 in `.[test]`-only
  environments (2.10: 1,316); pyright errors 260 → 259.

# 📦 v2.10.0 — image generator: 2.6x faster training, correct schedules and EMA, DPM-Solver++, classes with guidance

This release is about the from-scratch image generator (`ImageGenEngine`, the
GUI *Image* tab, and new `auralite image-train` / `image-generate` commands).
Speed numbers come from `benchmarks/image_bench.py` (CPU). Quality numbers are
classifier-FID on MNIST at 16 px with the *Tiny* preset and 1,570 steps,
1,000 samples; the floor for real images is 8.0. Each row is one run, so
differences of a few tens of points are indicative. Details and tables are in
[docs/image.md](docs/image.md).

**Faster**

- **Attention used the slow kernel.** The U-Net's attention handed
  `scaled_dot_product_attention` q/k/v with a strided head dimension, which
  rules out the fused kernels. Every call ran the math fallback (53 % of a
  *Tiny* step). The projections now run on a token-major view with the same
  weights; outputs match to 1e-5. SDPA forward+backward is 2.5–3.2x faster.
- **channels-last on CPU** for the model, the EMA copy and the batches
  (`channels_last`, automatic).
- **Automatic attention heads** (`attn_heads=0`: one head per 32 channels).
  Head dimensions of 8–16 were the slowest case. The new default also scored
  better in its run (FID 245 vs 275).
- Result, at 2 threads:
  - a *Tiny* step (batch 32) is 2.6x faster, 403 → 154 ms;
  - a *Small* step (batch 8) is 1.45x faster, 644 → 447 ms;
  - *Small* at batch 32 peaks at 1,330 MB instead of 1,533 MB.
- **The image engine on its own ran one thread.** torch defaults to the
  physical cores, and only the GUI/CLI applied the text engine's policy.
  `AURALITE_NUM_THREADS` (default: every logical CPU) now applies here too:
  243 → 154 ms per *Tiny* step on a 2-vCPU VM.
- **Images are decoded once** into one uint8 tensor, in a thread pool. JPEGs
  use draft mode (DCT downscaling: 53 → 6.9 ms per 3000x2000 file at 32 px). Batching and flips are
  vectorised, and *continue training* reuses the decoded folder.
- `torch.compile` was measured: no gain on CPU for this model (330 vs 331 ms,
  73 s compile). It stays optional.

**Fixed**

- **The linear and sigmoid schedules never reached pure noise for T < 1000.**
  At the default T = 200, 36 % of the signal survived the last step while
  sampling started from pure noise, so samples were too bright and grey: mean
  pixel 0.249 against 0.131 for real MNIST, and 0.159 after the fix. The range
  is now scaled by 1000/T.
  - New checkpoints record `schedule_version: 2`; older files keep their
    betas.
  - FID was unchanged at this budget (308 → 305).
  - The cosine schedule (all presets except *Tiny*) was already right.
- **EMA averaged in the random initialisation.** A fixed decay from step 1
  kept `decay**steps` of the initial weights: 21 % after 1,570 steps at 0.999,
  the GUI default. Sampling uses EMA by default. In the same run the fixed
  decay scored FID 1502.6 and the warmup decay, `min(decay, (1+n)/(10+n))`,
  scored 275.2. The update is one multi-tensor `lerp`, and the update count
  is saved.
- **Continue training ignored new settings.** It reused the old config, so new
  epochs and learning rate did nothing. Now architecture, diffusion and class
  settings come from the model and everything else from the new params.
- **The LR schedule ignored gradient accumulation.** With accumulation 4,
  cosine ended at 87 % of the base LR instead of 10 %. A partial accumulation
  group at the end of an epoch is now applied.
- The `torch.compile` probe runs a real training step. Compiled runs drop the
  last partial batch, so they never recompile.
- `grad_clip=0` zeroed every gradient; now it disables clipping.
- `tensor_to_uint8` rounds instead of truncating.
- EXIF orientation is applied, so phone photos are not learned sideways.
- Unreadable images are skipped with a warning instead of aborting training.
- Unknown training params are logged as ignored.

**New**

- **DPM-Solver++(2M)** (`sampler="dpm++2m"`, log-SNR spacing; the GUI/CLI
  default at 20 steps).
  - With an exact denoiser its sample std is within 1.7 % of the truth at
    20 steps, against -10 to -19 % for DDIM.
  - On the trained MNIST model, 10 steps score FID 271.9 against 275.2 for
    DDIM with 50 steps.
- **Class-conditional training** from sub-folders, with **classifier-free
  guidance**:
  - API: `class_conditional`, `class_dropout`, and
    `generate(class_label=..., guidance_scale=...)`;
  - GUI: a class picker and a guidance field;
  - CLI: `--classes`, `--class`, `--guidance`.
  - On MNIST with one folder per digit, guidance 2 scores FID 52.7 (235 for
    the unconditional model at the same budget). 94 % of samples are the
    requested digit, against 75 % without guidance.
- **Held-out validation**:
  - `val_split` (GUI/CLI default 5 %) gives a deterministic held-out denoising
    loss: fixed timesteps, seeded noise, EMA weights. It is reported per
    epoch, plotted in the GUI, and summarised in `last_train_summary`.
  - `early_stopping_patience` and `restore_best_weights`.
- **CLI.** `auralite image-train` (presets, params JSON with typo
  suggestions, `--resume`, `--samples`) and `auralite image-generate` (grid
  and/or individual PNGs).
- **GUI.**
  - `.safetensors` in the save/load dialogs.
  - Sizes 96 and 128 in the image size combo.
  - *Save Samples* also writes `grid.png`.
- `scale_shift_norm` (AdaGN) and `zero_init` options. Zero-initialised output
  layers are now the default for new models; AdaGN stays off (mixed evidence,
  see docs).
- `make_image_grid`, `save_image_grid`, `load_image_folder`,
  `folder_class_labels`.

**Compatibility**

- 2.9 image checkpoints load and sample as before: legacy betas, their stored
  head count, no class embedding, EMA treated as warmed up.
- `ImageGenEngine.generate` still defaults to DDIM, and `train()` still returns
  the epoch losses.

**After the merge — the first CI run of `fc54eb6` (run 38733556830)**

Red: all six `tests` legs and `coverage`, each with the same single failure,
`TestImageTab::test_image_dialogs_offer_safetensors` (on Linux 1312 passed and
16 skipped besides it; Windows skips one more). Green: lint, package, docker,
server-smoke, benchmark-smoke, optional-deps and both integrations legs.

- **The test assumed an optional package.** It saved the image model as
  `gen.safetensors`, which needs `safetensors`. The `tests` legs install only
  `.[test]`, so `save_model` raised the "pip install safetensors (or save as
  .pt)" error, the GUI showed it, and no file appeared. The local environment
  had the package, so the test passed there. The application behaved
  correctly; the test was wrong. It is now three tests:
  - both dialogs list `*.safetensors`, and a `.pt` save/load round trip works.
    This runs everywhere.
  - the `.safetensors` round trip through the dialogs gives bit-identical
    weights. This one needs the package.
  - without the package, save and load both show the error with the install
    hint, and nothing is written. The package is hidden through `sys.modules`,
    so this also runs everywhere.
- **The image engine's `.safetensors` paths ran in no job.** The `tests` legs
  skip them by design, and optional-deps, which installs `safetensors`, did not
  run `tests/test_image_v210.py` or the GUI tests. It now runs both, under
  `AURALITE_REQUIRE_INTEGRATIONS=1`. All six safetensors tests use
  `require()` from `tests/_integration.py`, so a missing package fails the job
  instead of skipping. A new release test keeps it that way: no test may
  `importorskip("safetensors")`, and optional-deps must run every file that
  needs the package.
- **The pyright baseline is now 260** (from 266), the number CI measured. The
  local count of 266 came from extra packages installed locally; it is now
  measured in an environment with only `.[lint]`, like the lint job.
- **A local test run no longer overwrites your GUI session.** A full
  `pytest tests/` rewrote `~/.auralite/gui_session.json` with test defaults,
  so the next GUI start lost its paths and choices. The cause:
  `auralite.gui.config` computes its paths once, at import. Several test
  modules import the GUI while pytest collects them, so a test that set
  `AURALITE_GUI_SESSION` and then closed an app set it too late. `conftest.py`
  now points `AURALITE_HOME` at a temporary directory before collection, and a
  test checks that no GUI path resolves under the real home. On CI nothing
  changed, because the runners start with an empty home.
- Checks for this fix, in environments that install exactly what CI installs:
  - `.[test]` on 3.13 and on 3.11: 1316 passed, 17 skipped each, and no file
    appears in `~/.auralite`;
  - `.[test]` plus `safetensors` on 3.11, with `AURALITE_REQUIRE_INTEGRATIONS=1`,
    for the image, GUI image-tab, v2.6.5 and learning-sanity files: 175 passed,
    none skipped.

# 📦 v2.9.0 — training: one-pass epochs, honest validation, early stopping, faster steps

This release changes how the native engine trains, not how it generates. The
quality numbers are validation losses on the entire held-out 10 % of
tinyshakespeare, as the mean of two seeds. The speed numbers come from
`benchmarks/train_bench.py` (CPU, 2 threads). Details and tables are in
[docs/training.md](docs/training.md).

**Changed: an epoch is one pass over the text**

- Up to 2.8 the training set held a window at every token position, so one
  "epoch" was `seq_length` passes over the text. `recommend_epochs`, the GUI
  *Auto* button and the presets all count passes. With the *Small* preset on
  tinyshakespeare an epoch was 31,367 optimizer steps; it is now 491. The
  preset's 100 epochs drop from about 56 hours to about 53 minutes.
- Windows start every `sample_stride` tokens (default `seq_length`), from a
  random offset drawn per epoch. At an equal step budget both kinds of epoch
  train equally well: 1.6305 with stride 1 against 1.6355 with stride 64,
  with the two seeds of each setting 0.008 apart.
- `sample_stride=1` restores the 2.8 epoch. Scripts that chose an epoch count
  for 2.8 now run 1/`seq_length` of the steps: multiply the epochs or set
  `max_steps`.

**Fixed**

- **Validation looked at one passage.** 2.8 read the first 50 batches of
  stride-1 windows, which is the first ~1,700 tokens of the held-out split,
  each read up to 64 times. It was 0.14–0.19 nats (8–12 %) too optimistic and
  could rank runs the wrong way: it put lr 1e-3 ahead of 2e-3, while the
  entire split puts them the other way round. Validation now reads
  non-overlapping windows spread over the whole split, within the same budget
  (`val_max_tokens`, default 50 batches' worth). It matched the entire split
  to within 0.001 in every run. Batches are weighted by their token count.
- **Misspelt training parameters were silently ignored.** The quickstart's own
  example used `"seq_len"`, so those runs trained with a context of 64
  instead of 128. Unknown keys are now logged, with a suggestion
  (`'seq_len' (did you mean 'seq_length'?)`). Names from other trainers are
  recognised (`learning_rate`, `block_size`, `n_embd`, …). `auralite train`
  rejects a near-miss with exit code 2. The quickstart is fixed.
- **The `torch.compile` trial step compiled the wrong graph.** It ran one
  sequence under `no_grad`, an inference graph that training never used, so a
  failing backward only surfaced inside the loop. It is now a real training
  step (the loader's batch shape, forward and backward), so a failure falls
  back to eager before training starts. The compile time is logged. The
  compiled loop drops the short last batch of an epoch, which would otherwise
  compile a second graph.

**Faster**

- **Training step −8 to −14 % on CPU.** The step was timed with the 2.8 and
  2.9 layers in one process on the same weights, char-level and 6 M BPE
  models (dropout 0.1, with and without QK-norm). Two layers changed:
  - RMSNorm and QK-norm have a closed-form backward (`_RMSNormFunction`)
    instead of six autograd-recorded ops. Forward + backward on 32×128×128:
    2.52 → 0.92 ms. Gradients match to float32 rounding, and a float64
    gradcheck passes.
  - Residual dropout (`ResidualDropout`) draws a uniform mask instead of
    Bernoulli samples and keeps the scaled mask for a one-multiply backward.
    On 4096×128: 3.69 → 2.49 ms, with the same distribution.

  Both fall back to the plain code for inference, export and torch.compile.
- **No `DataLoader` worker processes.** A batch is one gather from the token
  tensor (`WindowBatches`, 0.03 ms). 2.8 started up to 4 workers on machines
  with 4+ threads. With spawn (Windows, macOS) that cost 1.2 s before the
  first batch and a pickled copy of the corpus per worker, plus 0.9 ms of IPC
  per batch.
- **Validation of a small split is up to `seq_length` × cheaper**: it is read
  once instead of in overlapping windows. 60 steps plus one validation on a
  200,000-character corpus: 12.1 → 8.1 s.
- **The *Medium* and *GQA* presets no longer turn on gradient
  checkpointing.** At that shape it made a step 36 % slower (0.43 vs 0.31 s
  at batch 16) to save about 0.9 GB at the preset's batch of 64. *Large*
  keeps it.

**New**

- `early_stopping_patience` (epochs without a better validation loss) and
  `restore_best_weights`, which is on by default with early stopping. An
  example: 40 epochs on 100,000 characters without dropout ended at
  val 2.4381. With patience 3 the run stopped after epoch 16 and restored
  epoch 13 at 1.5613, in 41 s instead of 110 s.
- `train()` returns a summary, also kept as `engine.last_train_summary`:
  epochs, optimizer steps, tokens, train/val/best loss, best epoch,
  `stop_reason`, seconds. A final log line states the same.
- GUI: an *Early stop* field next to *Val Split*. The status line reports an
  early stop and the restored epoch.
- `sample_stride` and `val_max_tokens` parameters.
- `docs/training.md` and `benchmarks/train_bench.py`. The script also runs on
  an older checkout for a before/after.

**Defaults**

- **Learning rate 3e-4 → 1e-3**: the engine default, the GUI field and the
  *Small* preset. 1,500 steps of the *Small* model gave 1.7016 at 3e-4 and
  1.6355 at 1e-3. 2e-3 (1.6310) and 3e-3 (1.6328) were within noise of 1e-3,
  which is safer for larger models. The *Tiny*, *Medium*, *Large* and *GQA*
  presets keep their values.
- **Dropout stays at 0.1.** For about three passes over a corpus, no dropout
  is better: 1.5840 against 1.6355. For 40 passes over 100,000 characters,
  the final val loss was 2.4087 without dropout, 1.6934 at 0.1 and 1.5581 at
  0.2.

**Tried and rejected**

- Random window starts (with replacement) instead of the shifted grid: 1.6380
  against 1.6355.
- `wsd_min_lr_ratio=0` instead of 0.2: 1.6384 against 1.6355.
- A custom-op dropout under torch.compile: 160 against 164 ms, within run-to-run
  noise.
- `DataLoader` workers for in-memory windows: the IPC per batch costs 30×
  the in-process gather.

**Compatibility**

- **Epoch semantics** (above). `sample_stride=1` restores the 2.8 epoch.
- `train()` returns a dict instead of `None`.
- A fixed `seed` draws a different batch order than 2.8.
- The checkpoint format is unchanged. `ResidualDropout` subclasses
  `nn.Dropout` and has no state.
- The 2.6 module aliases (`import model_engine`, `from gui_app import AIApp`,
  …) stay until 3.0 instead of being removed in 2.9. `python gui_app.py`
  keeps working after that.

**Numbers**: Python 3.13 — 1256 passed, 4 skipped (39 new tests in
`tests/test_training_v29.py`, one more in the GUI flows); Python 3.11.17 — 1254
passed, 6 skipped. The suite runs in about 2 minutes instead of about 5,
because its training tests no longer run `seq_length`-pass epochs. The ruff
gates are clean. The pyright ratchet baseline drops from 309 to 305.

# 📦 v2.8.0 — the engine core: KV cache, sampling, speculative decoding, MoE, BPE

This release changes the native engine, not the packaging. Each change is
measured against 2.7.0 with the same script (`benchmarks/core_bench.py`, CPU),
and each speed-up is tested for equivalence with the code it replaces. Tables:
[docs/engine.md](docs/engine.md).

**Fixed**

- **Sliding-window models gave wrong results for prompts longer than the
  window.** The 2.7 cache was trimmed to the window *before* attending, so the
  first positions of a long prompt lost keys they needed. The wrong hidden
  states were then cached and affected every later token (max |diff| 0.07 in
  the logits on the test model). Speculative-decoding verification chunks
  were affected the same way. The cache now attends with every key the
  chunk's windows need and trims afterwards.
- **KV-cache dtypes did not do what they said.**
  - `kv_cache_dtype="fp16"`/`"bf16"` was accepted and silently kept fp32,
    while `bench_generation_modes()` reported 2 bytes per element.
  - `"int8"` used one scale for the whole cache and re-quantized the entire
    history on every token: O(n) work per step, plus another rounding pass
    over old entries each time.

  Now fp16/bf16 store half precision, and int8/fp8 keep one scale per
  (token, head), written once. The reported bytes are measured on the real
  storage: int8 is 0.28× of fp32 including its scales.
- **The LR schedule ignored gradient accumulation.** It was sized in batches.
  With `accumulation_steps=4` a run therefore ended at a quarter of its
  schedule, so WSD never reached its decay phase and cosine stopped at a high
  LR. It is now sized in optimizer steps. Measured: 2.032 vs 2.056 nats/char
  after 150 steps with accumulation 4.
- **AdamW decayed RMSNorm/QK-norm gains and the token embedding.** Weight
  decay now applies to the weight matrices only, as the Muon path already
  did. Resuming a 2.7 optimizer state keeps its single parameter group, so
  the Adam moments carry over.
- **Restoring a scheduler state saved for a different number of parameter
  groups could crash the next step.** It used to be half-applied before
  failing. It is now refused before anything is assigned.

**Faster** (2-vCPU CPU, 4 layers, `d_model` 256; 2.7.0 → 2.8.0)

- **KV cache** (`auralite/engine/kv_cache.py`): preallocated, in-place
  writes, sized once by generation for prompt + max tokens. Before, every
  token ran a `torch.cat` of the whole history in every layer. Decode at
  1k+ tokens of context: fp32 2.26 → 2.18 ms per token, int8
  3.05 → 2.58 ms.
- **Prefill** computes logits for the last position only
  (`forward(..., logits_to_keep=1)`). First token after a 512-token prompt
  with a 32k vocabulary: 67.5 → 24.9 ms.
- **Sampling** (`auralite/engine/sampling.py`): min-p, top-p and the draw run
  on the top-k candidates, and the repetition penalty is vectorized. The
  sampling step is ×1.8–7.4 faster, e.g. 834 → 158 µs with
  `repetition_penalty=1.1`. End to end with that penalty: 460 → 615 tok/s.
  The kept tokens and probabilities are exactly 2.7's; a test compares the two
  implementations, ties included.
- **Speculative decoding**:
  - a rejected draft rolls the cache back instead of re-reading the whole
    context;
  - a draft model keeps its own cache instead of re-reading the context for
    every proposal.

  Prompt lookup at 89 % acceptance: 296 → 647 tok/s. That is ×1.5 faster than
  plain decoding, where 2.7 was *slower* than plain decoding. All drafts
  rejected: 21 → 138 tok/s.
- **MoE**: every expert runs only on the tokens routed to it, instead of every
  token followed by masking. The dense form is kept for torch.compile, export
  and tracing. Forward pass ×1.6 (4 experts) and ×2.5 (8 experts); training
  step ×1.5 and ×3.0. Outputs and gradients are equal.
- One shared decode loop for `generate`, streaming, chat and thinking mode
  (2.7 had four copies). It enters inference mode per step, so a paused
  stream no longer leaves the caller's thread in inference mode. A stream the
  client abandoned can no longer free a newer generation's cache.

**New**

- **BPE pre-tokenizer `"gpt"`**, the default for new BPE tokenizers. A word
  keeps its leading space, and punctuation and digits are split off. It
  gives 23–34 % fewer tokens for the same text (tinyshakespeare, 512–8 192
  tokens). At an equal step budget it measured
  2.142 vs 2.245 bits per character on held-out Shakespeare. 2.7 checkpoints
  keep the whitespace split; `bpe_pretokenizer="ws"` trains the old style.
- **Presence / frequency penalties** (OpenAI semantics, over the last 64
  tokens) in every native generation method. The server accepts
  `presence_penalty`/`frequency_penalty` on both OpenAI endpoints and in
  Ollama `options`; before 2.8 pydantic dropped them silently. GGUF models
  pass them to llama.cpp. Hugging Face models have no equivalent and ignore
  them.
- **`max_steps`** training parameter: a budget in optimizer steps, with the
  schedule sized to it.
- Model API: `reset_cache(capacity=)`, `truncate_cache(end)`, `cache_length`,
  `kv_cache_bytes()`, `forward(..., logits_to_keep=)`.
- `docs/engine.md` (how generation works, measured) and
  `benchmarks/core_bench.py` (the script behind the numbers; it also runs
  against older trees).

**Tried and rejected**: GPT-2's scaled init of the residual projections. It
was worse in the same runs: 1.662 vs 1.640 nats/char over 3 seeds.

**Compatibility**

- The checkpoint format is unchanged. 2.7 checkpoints load and generate the
  same greedy text, except sliding-window models (now correct) and
  `kv_cache_dtype="fp16"`/`"bf16"` (now really half precision).
- Sampling draws the same distribution with fewer random numbers. A fixed
  seed therefore yields different samples than 2.7.
- BPE tokenizer dicts gain `version`/`pretokenizer`. AuraLite 2.7 loads them
  with its whitespace split: valid, but less compact.
- `Attention.kv_cache` is now a read-only view of the new cache object.
  The private `_pack_cache_tensor`/`_unpack_cache_tensor`/`_set_cached_kv`
  helpers are gone.
- The 2.6 module aliases stay one more release: their removal moves to 2.9, so
  that this release changes the engine only.

**Numbers**: Python 3.13 — 1216 passed, 4 skipped (50 new tests in
`tests/test_engine_core_v28.py`); Python 3.11.17 — 1214 passed, 6 skipped.
ruff gates are clean. The pyright ratchet baseline drops from 318 to 309: the
shared decode loop removed ten errors in `_legacy.py` and added none
elsewhere.

# 📦 v2.7.0 — one `auralite` package, torch.export, torchao, ready for PyPI

2.6.6 ran into PyTorch's deprecations (TorchScript, `torch.ao.quantization`)
and the flat module layout kept AuraLite off PyPI. This release moves all code
into one package, exports through `torch.export`, makes the torchao path work,
drops Python 3.10 and prepares the first PyPI upload.

**Breaking: everything lives in the `auralite` package**

Until 2.6 every module sat at the top of the repository, and the wheel
installed 16 top-level names into site-packages (`model_engine`, `server`,
`agent`, `gui`, `export`, `eval`, `quantization`, `kernels`, …). Names this
generic collide with other distributions — Hugging Face ships `kernels` — and
pip silently overwrites the other package's files.

| 2.6 | 2.7 |
|---|---|
| `from model_engine import AuraLiteEngine` | `from auralite import AuraLiteEngine` (or `auralite.engine`) |
| `model_engine.layers`, `model_engine.model`, … | `auralite.engine.layers`, `auralite.engine.model`, … |
| `uvicorn server.openai_server:app` | `uvicorn auralite.server.openai_server:app` (or `auralite serve`) |
| `gui`, `gui.tabs.*`, `from gui_app import AIApp` | `auralite.gui`, `auralite.gui.tabs.*`, `auralite.gui.app.AIApp` |
| `quantization`, `quantization_backends`, `export`, `eval`, `evaluation`, `image_engine`, `hf_integration`, `chat_interface`, `web_tools`, `agent` | `auralite.<same name>` |
| `auralite_cli` | `auralite.cli` (`python -m auralite`) |
| `kernels` | `auralite.kernels` — **no alias** (Hugging Face's name) |
| `python gui_app.py` | `auralite-gui` or `python -m auralite.gui` |

- In a **source checkout** the old names keep working until 2.8: small shim
  files in the repository root warn once (`DeprecationWarning` that names the
  replacement and points at your import line) and register the *real* module
  under the old name, plus a meta-path finder for submodules. So
  `model_engine is auralite.engine`, `model_engine.layers is
  auralite.engine.layers`, and `mock.patch("model_engine._legacy.…")` still
  patches the code that runs. A package of your own called `server` or `gui` is
  left alone. `python gui_app.py`, `python auralite_cli.py …` and
  `python eval.py …` work from a checkout without warnings.
- An **installed** AuraLite (wheel, PyPI, the Docker image, and an editable
  install imported from outside the checkout) provides only `auralite`.
- Checkpoints are unaffected: `.pt`/`.safetensors` files store weights and JSON
  metadata, no pickled class paths.
- New entry points: `python -m auralite` (the CLI) and the `auralite-gui`
  GUI script (no console window on Windows). `import auralite` is cheap (no
  torch) and lazily exposes `AuraLiteEngine`, `ModernTransformer`,
  `ImageGenEngine`, `QuantizationEngine`, `QuantConfig`, `ModelExporter`.
  `auralite --version` no longer imports torch.
- Fixed on the way: `auralite serve` started uvicorn with
  `"server.openai_server:app"`, a string that only resolves inside a checkout
  — the installed command would have failed (no test ran `cmd_serve`; one does
  now). The agent's `web_search` tool inserted the parent directory into
  `sys.path` on every call. Eight dead `gui/tabs/*_tab.py` placeholders are
  gone.

**Export: `.pt2` and the torch.export-based ONNX exporter**

PyTorch 2.14 made the TorchScript deprecation loud (`FutureWarning` from
`torch.jit.trace/script/freeze/load`, "not supported on Python 3.14+"), and
its TorchScript-based ONNX exporter warns that the `torch.export` one has been
the default since 2.9.

- `ModelExporter.export_pt2()` — new and recommended: a `torch.export` program
  with dynamic `batch` and `seq_len` (up to `max_seq_len`). It runs with plain
  PyTorch (`torch.export.load("model.pt2").module()(input_ids)`), carries the
  tokenizer and the model shape inside (`auralite.export.load_pt2()` returns
  `(module, metadata)`), and needs nothing beyond torch. Bit-exact against
  eager for GQA, MHA, ALiBi, sliding-window, MoE and tied/QK-norm models. The
  example input is tiled to ≥ 2 in both dimensions: `torch.export`
  specialises size-1 dimensions, so a `(1, T)` example would have produced a
  batch-1-only program.
- `export_onnx()` uses `torch.onnx.export(dynamo=True)` when `onnxscript` is
  installed (now part of the `export` extra) and the opset is ≥ 18; the
  TorchScript exporter is the fallback (no onnxscript, `opset_version < 18`,
  or a failure of the new exporter). `exporter=` forces one;
  `last_onnx_exporter` reports which ran. The default opset is now the
  exporter's own (18). One self-contained file unless the weights exceed
  1.8 GB.
- `export_torchscript()` still works and warns (`FutureWarning`, pointing to
  `export_pt2()`).
- `export_all()` writes `model.pt2` + `model.onnx` (was TorchScript + ONNX).
- `auralite export --model m.pt [--format pt2|onnx|torchscript] [--out PATH]
  [--static] [--opset N] [--onnx-exporter …]` — new subcommand.
- GUI Export tab: a ".pt2 — recommended" section and button, TorchScript marked
  deprecated, ONNX opset 18 by default; the log names the ONNX exporter used.
- Model: the MoE layer computes its load-balancing loss in training mode only
  (`torch.export` warned about a tensor attribute assigned during export);
  RoPE reads `rope_cos.shape[0]` instead of `len()`.

**Quantization: torch.ao → torchao, measured**

- The torchao path was broken: it called `int8_weight_only()`, which current
  torchao releases no longer have, so `AURALITE_QUANT_BACKEND=torchao` failed
  on every recent install — no test had ever run it. It now uses
  `Int8WeightOnlyConfig` (old function as a fallback), gives clear errors for
  an unknown API or a broken install, and keeps torchao's import noise on
  CPU-only torch off the console.
- `auto` is the default and means **torch.ao while PyTorch ships it, torchao
  after that** (or when the torch.ao kernels fail at run time). 2.6's `auto`
  preferred torchao whenever it was installed — which made quantized models
  slower. Measured with torch 2.14 on a 2-vCPU x86 runner (eager, batch 1),
  tokens/s against fp32:

  | Model | torch.ao decode | torch.ao prefill | torchao (weight-only) decode | torchao prefill |
  |---|---|---|---|---|
  | d_model 256, 4 layers | 0.82× | 1.89× | 0.73× | 1.30× |
  | d_model 512, 6 layers | 1.83× | 1.94× | 0.68× | 0.88× |

- Reported sizes were wrong. Packed torch.ao INT8 weights are neither
  parameters nor buffers and were not counted, so dynamic INT8 claimed ~20×
  compression on the test model (INT8 against FP32 cannot exceed 4×); torchao's
  tensor-subclass weights reported FP32 sizes (1.0×). Both are counted now
  (3.5× and 3.3× on that model). docs/quantization.md and FAQ §5 replace the
  claims that torchao is the faster path and that INT8 "is not faster on CPU"
  with the measured table.
- New `torchao` extra. Static INT8 and QAT still need `torch.ao`; they fail with
  an explanation if it is gone.

**Python 3.11+**
- Python 3.10 (end-of-life 2026-10-01) is no longer supported:
  `requires-python >= 3.11`, CI tests 3.11–3.14 plus Windows/3.11 and
  ubuntu-26.04/3.14. The `tomli` fallbacks are gone; ruff and pyright target
  3.11.

**Ready for PyPI**
- The wheel contains `auralite/` and nothing else. Three checks enforce it:
  `tests/test_packaging.py` (statically, and by building a wheel offline from a
  tree that includes the shims), and `scripts/smoke_installed_wheel.py` in the
  CI `package` job (imports every module of the installed package; optional
  extras become notes; no deprecated name may be shipped; the GUI script must
  resolve).
- Project URLs and keywords in `pyproject.toml`. `README.md` is the PyPI page:
  it starts with a quickstart (its commands are parsed by a test) and links with
  absolute URLs (relative ones 404 on pypi.org; a test checks that each target
  exists).
- Releases: signed SLSA build-provenance attestations for the attached files
  (`actions/attest@v4`; verify with `gh attestation verify <file> -R
  AlexanderNyr/AuraLite-AI`). The release notes print `pip install
  auralite-ai[serve]==<version>` once PyPI publishing is enabled.
- **Publishing needs the maintainer, once** — docs/releasing.md: a pending
  Trusted Publisher on pypi.org for `auralite-ai`, the `pypi` environment, the
  repository variable `PYPI_PUBLISH=true`; then push the tag `v2.7.0`.

**CI**
- pyright ratchet: `pyright || true` became a blocking check that the error
  count only goes down (`scripts/pyright_ratchet.py`, baseline in
  `.github/pyright-baseline.json`, pyright pinned to 1.1.414): 318 errors,
  down from 362 at 2.6.6 with the same pyright. The lint job installs the CPU
  torch wheel.
- Coverage: one `--cov=auralite` (kernels and the new modules included), 86 %;
  the gate moved from 60 % to 80 %.
- `optional-deps` installs `[export,torchao]` and runs, with
  `AURALITE_REQUIRE_INTEGRATIONS=1`, the real torchao tests and the `.pt2` /
  torch.export-based ONNX checks — a missing package fails the job instead of
  skipping. `.pt2` round trips run in every test leg.

**Repository**
- `.gitignore` covers generated output: torch profiler traces
  (`benchmarks/profiles/`, written by `auralite.engine.profiling`), `build/`,
  `dist/`, PyInstaller's `.spec`, and the `coverage.json`/`pyright.json` reports.
  Ignored files are also safe from `git clean -fd`.

**Docker**
- The images serve `auralite.server.openai_server:app`;
  `PIP_ROOT_USER_ACTION=ignore` removes pip's root warning from the build; the
  unpinned `libgomp1` is a documented hadolint exception.

**Numbers**: Python 3.13 — 1159 passed, 4 skipped (CUDA, transformers,
llama.cpp); Python 3.11.17 with Tk 9.0 — 1157 passed, 6 skipped (torchao not
installed there). Warnings 50 → 12; the remaining ones are PyTorch's own
TorchScript/torch.ao deprecations in the tests of those deprecated paths, a
hostile-pickle test and a TypedStorage notice from `torch.save`.

**Not in this release**
- Static INT8 and QAT on torchao (pt2e).
- Removing the 2.6 aliases (2.8).
- From the plan: `docs/learn/` with doctested snippets, a demo checkpoint,
  server `logprobs`/`n`/JSON mode, `auralite quantize|eval`, splitting
  `_legacy.py`, one-shot `ruff format`, CodeQL/pip-audit.

# 🔧 v2.6.6 — real integrations, honest server, install without compiling

Everything in this release came out of running the code paths that CI only
ever exercised through fakes: Hugging Face with real transformers 5.19 / peft
0.21 *and* 4.46 / 0.13, llama.cpp with a real GGUF model, Python 3.14, and the
Docker image.

**Hugging Face / LoRA — bugs a real transformers 5 run exposed**
- The integration no longer needs `bitsandbytes`. An unused `import bitsandbytes`
  shared a `try` block with transformers/peft, so a missing bitsandbytes set
  `HAS_HF_SUPPORT = False`. That covered the `[hf]` extra (which never listed it)
  and the `[full]` extra on macOS (where its marker excludes it). bitsandbytes is
  now checked only for 4-/8-bit loading, with a clear error and the new
  `[qlora]` extra.
- Trainer precision: `fp16=cuda_available, bf16=bf16_supported` set both flags
  on every bf16-capable GPU, and transformers refuses that ("At most one of fp16
  and bf16 can be True") before the first step. Now bf16 is used when the GPU
  supports it natively (`including_emulation=False`), otherwise fp16, never
  both.
- `trust_remote_code` defaults to **False** (it was True, and nothing in the
  GUI or CLI overrode it, so loading a repository executed its Python code).
  The GUI has an opt-in checkbox that asks for confirmation.
- Loading a LoRA adapter on top of an applied one (the GUI's default "Apply
  LoRA on load") nested a second `PeftModel`: peft reported "missing adapter
  keys" and the saved weights were silently not loaded. The current adapter is
  now replaced. The loaded adapter stays trainable, and a test compares every
  loaded tensor with the saved file.
- `dtype` instead of the deprecated `torch_dtype` on transformers ≥ 4.56 (with
  a version gate for older releases).
- The manual training loop ignored `output_dir` and wrote to
  `./hf_lora_manual`. It now saves where asked.
- Trainer: `dataloader_num_workers=0` (worker processes forked from the
  multi-threaded GUI process can deadlock) and `pin_memory` only with CUDA.
- Trainer progress and stop: `progress_callback` and `stop_event` now reach
  the Trainer through a `TrainerCallback`.
- The GUI fine-tune asks for the output folder (it was a hard-coded relative
  path, read-only for an installed `.exe`), shows epoch/loss and has a
  **Stop** button.
- `generate_streaming` re-raises an exception from the generation thread
  instead of waiting on the streamer forever.
- Greedy decoding no longer sends sampling knobs (transformers warned about
  each one), and `pad_token_id=0` is respected.
- Only `input_ids` and `attention_mask` reach `generate()`. Tokenizers without
  explicit `model_input_names` also return `token_type_ids`, which transformers
  4.x rejects for decoder models — every generation failed on such tokenizers.
- The `hf` extra's lower bounds are now the oldest stack CI actually tests
  (transformers ≥ 4.46, peft ≥ 0.13, accelerate ≥ 1.1; was 4.40 / 0.11 / 0.30,
  never tested).
- Padding positions are `-100` in the manual loop's labels.
- `finetune_hf("short text")` trained on `[[]]`; it now trains on the text.
- `from_pretrained(revision=, token=)` were ignored and are now forwarded.
- `push_to_hub(token=)` no longer calls `huggingface_hub.login()`, which
  stored the token on disk for every later process.

**Server — honest OpenAI/Ollama compatibility**
- Streamed chat reported `usage.prompt_tokens = 0`; it now reports the same
  count as the non-streamed answer. Ollama `/api/chat` counts the prompt too.
- `n>1`, `logprobs`/`top_logprobs`, `response_format` (JSON mode / schema),
  `tools`/`functions`, `best_of`, `echo`, `suffix` and Ollama's `format`/`tools`
  used to be dropped silently with HTTP 200. They are now rejected with **400**
  and `code: unsupported_parameter`; default values stay accepted.
- Streams use OpenAI framing: one id per stream, `role` in the first delta, and
  a final chunk carrying `finish_reason`.
- Error bodies are OpenAI-shaped (`{"error": {...}}` at the top level) for 401,
  429, 503 and 404 too.
- Ollama `/api/chat` no longer turns every generation error into an empty 200
  answer. It falls back to plain generation like `/v1/chat/completions`, and
  real errors return 500.

**Install without compiling**
- `llama-cpp-python` moved from `full` to its own `gguf` extra. PyPI only has
  its source, so `.[full]` and `pip install -r requirements.txt` compiled
  llama.cpp, which failed on Windows without build tools. README, quickstart and
  every GGUF error message now give the prebuilt-wheel command
  (`--only-binary llama-cpp-python --extra-index-url …/whl/cpu`, `cu125` for
  CUDA).
- `requirements.txt` is the core dependency list only. A test keeps it equal
  to `pyproject.toml`.
- New extras: `gguf` and `qlora` (`[hf]` + bitsandbytes).
- README (EN/RU) install sections were rewritten, with a Docker section.

**Platform**
- Python 3.14 joins the CI matrix (the full suite passed locally on 3.14.8 +
  torch 2.14.1), together with the classifiers. A test keeps them equal to the
  matrix.
- An `ubuntu-26.04` test leg: `ubuntu-latest` moves to 26.04 between
  2026-10-19 and 2026-11-19.
- Linux test legs fail instead of silently skipping ~90 GUI tests when tkinter
  is missing; the fallback also handles Tk-9-only images.
- **Python 3.10 reached end-of-life on 2026-10-01.** 2.6.x is the last series
  that supports it; 2.7.0 will require Python ≥ 3.11 (onnxruntime ≥ 1.31
  already does).

**CI and release**
- New `integrations` job, in two legs: the latest transformers/peft and the
  extra's minimum versions. It runs real transformers + peft (a tiny random
  Llama built in the test, no network) and real llama.cpp (`stories260K.gguf`,
  1.2 MB, cached). It runs without bitsandbytes, and
  `AURALITE_REQUIRE_INTEGRATIONS=1` turns any skip into a failure.
- The `docker` job runs the image it builds. It checks that the container is
  not root, trains a tiny model in a volume, serves it and probes `/health` and
  `/v1/completions`. It needs only `lint` now, instead of waiting ~9 minutes for
  the Windows leg.
- `release.yml` gets a **dry run** (the default for manual runs): verify +
  build + image build, nothing published. Manual releases now check out the
  tag they release, not the branch. The release notes no longer advertise a
  PyPI package that does not exist.
- Faster suite:
  - quantization and engine tests train once per module instead of once per
    test;
  - the busy-server test no longer waits out the 10-second queue;
  - both `compile_for_inference` branches are tested deterministically
    instead of paying for a real Inductor compile (~17 s per leg).

**Docker**
- Both images run as the unprivileged user `auralite`, with state in `/data`
  (`AURALITE_HOME`).
- AuraLite is installed as a regular package, no longer editable.
- Dependencies get their own cached layer, derived from `pyproject.toml` by
  `scripts/print_requirements.py`.
- `runtime-cuda` no longer compiles llama.cpp on an end-of-life Ubuntu
  22.04 / Python 3.10 base. It uses `python:3.12-slim` with the CUDA-bundling
  torch wheel; the dead `builder-cuda` stage and its `|| true` are gone.

**Tests that pin behaviour, not just "no exception"**
- `tests/test_learning_sanity.py`:
  - one epoch must bring the validation loss from ~3.4 to < 0.5 (measured
    0.037);
  - the next character must be predicted correctly ≥ 90 % of the time, and a
    memorised sentence must continue greedily;
  - a negative control with re-initialised weights must fail the same bar.
- Golden checkpoints: `tests/data/golden_v2_6_4.pt` was written by the 2.6.4
  code itself (commit `26baeb8`) and `golden_v2_6_6.safetensors` by this
  release. Both must load with identical tokenisation and logits
  (|Δ| ≤ 1e-4; measured 5e-7).

**Not in this release (2.7.0)**
- One `auralite` package instead of 16 top-level modules. This is required
  before PyPI: Hugging Face's `kernels` package owns the same import name.
- Dropping Python 3.10.
- `torch.export` instead of TorchScript, and torchao instead of the deprecated
  `torch.ao.quantization`.

# 🚀 v2.6.5 — roadmap implementation, release engineering, honest status

Release of the improvement roadmap (P0 + P1 + actionable P2 items) on top of the
`fix/bugfixes` audit pass. Full details: commit `6814ea5` (accepted upstream as
`13d9f47`) and `docs/` — this entry reflects what is *in the code today*.

**Safety**
- `model_engine/safe_io.py`: `.pt` checkpoints load with `weights_only=True`
  (scoped numpy allowlist keeps pre-2.6.5 checkpoints working), pickle-free
  `.safetensors` support (text + image models), RNG state stored as builtins.
- Server: constant-time multi-key auth (`AURALITE_API_KEY=k1,k2`), `/metrics`
  in Prometheus text format, graceful SSE shutdown that survives a restart.
- Agent: AST-whitelisted `calculate` (no `eval`), hardened subprocess sandbox.

**Features that were previously stubs — now real**
- `generate_speculative`: prompt-lookup drafting + batched verification with
  exact speculative sampling (token-identical to greedy `generate()`;
  measured ×1.5 tokens/s on repetitive text, acceptance rate ~0.7).
- `use_flex_attention=True`: real FlexAttention path with automatic SDPA
  fallback; parity with SDPA verified ≤1e-4.
- GGUF scoring: `engine.gguf_perplexity()` / `gguf_loglikelihood_rolling()`
  through llama.cpp per-token scores; `evaluation.py` uses lm-eval's llama.cpp
  wrapper and points to the perplexity helper when it is unavailable.
- `generate_chat_streaming()` joins to exactly `generate_chat()` — leading *and*
  trailing whitespace (the first version only fixed the leading space; see
  "After the merge" below);
  `generate_batch()` deduplicates identical prompts.

**GUI**
- Every tab is covered by a headless smoke suite (`tests/test_gui_tabs_smoke.py`,
  20 tests): all nine tabs build, key widgets exist, no-model handlers return
  early, result-view round-trips, and no tab raises on construction.
- **Driver-level GUI tests** (`tests/_gui_harness.py` + `tests/test_gui_tab_flows.py`,
  158 tests): each tab is *driven* end-to-end — a real `AIApp` with a real engine,
  mocked tkinter, worker threads executed inline and dialogs faked — so training,
  generation, evaluation, console, model, quantisation, image and chat flows are
  asserted on their actual output. Three real bugs fell out of it:
  `ImageTabMixin._parse_int_list` was written without `self` *and* without
  `@staticmethod`, so `start_image_training()` always raised `TypeError` (the
  image tab could not train at all); `_save_hf_lora` called
  `filedialog.asksaveasdirectory`, which does not exist in tkinter, so the button
  silently did nothing; and the training progress strip formatted `val_loss` with
  `:.4f`, which raised `ValueError` as soon as the engine reported a string.
- Session restore + `GuiConfig` persistence (atomic writes, tolerant of
  corrupt/missing files), English/Russian UI with a live language switch,
  `TkAsyncBridge` for background work with proper shutdown, and Chat-tab
  insights: token-frequency bars and this layer's attention map
  (`engine.attention_maps()` / `token_frequencies()`).

**Performance**
- `torch.compile` for inference is opt-in (`auralite generate --compile`,
  `info --bench --bench-compile`) and routed to *prompt processing only*:
  measured ×1.1–1.7 on prefill, and a measured slowdown on T=1 decode, so
  decode stays eager. Kernels are cached in `$AURALITE_HOME/torch_inductor`.
- `auralite info --bench N --bench-modes` compares fp32/fp16/int8 KV caches
  on identical weights and prints tokens/s next to bytes per token.

**Product / performance (P2)**
- **GGUF `llama-server` backend**: `load_gguf_model("http://127.0.0.1:8080")`
  or `AURALITE_LLAMA_SERVER_URL` talks to a running llama.cpp server, so one
  model load serves the GUI and the API at once. Perplexity is explicitly
  unsupported there (no per-token logits over HTTP) instead of being
  approximated.
- **Cached GGUF perplexity**: `auralite info --model m.gguf --perplexity
  --text corpus.txt [--n-ctx N] [--no-cache] [--clear-cache]`, results keyed
  by file identity + context window + corpus hash in
  `$AURALITE_HOME/gguf_ppl_cache.json`.
- **Server batching (P2.11) — queue, verified under real threads**: the
  roadmap asked for a queue of independent requests instead of a `503` storm
  from the generation-slot semaphore. That behaviour was already in place
  (`AURALITE_QUEUE_TIMEOUT`, `Retry-After`), but it was only tested by poking
  the semaphore by hand; `tests/test_server_openai.py` now fires six real
  concurrent requests through `TestClient` and asserts that every one of them
  answers `200`, that all of them reach the engine, and that the slot limit is
  respected (`peak <= slots`, and exactly `1` with a single slot). Merging
  *different* requests into one engine batch is documented as a deliberate
  non-goal in `docs/faq.md` §9 — it would silently change sampling, delay
  streaming clients and put two conversations into one KV cache.
- **Release engineering**: `.github/workflows/release.yml` turns a `v*` tag into
  a GitHub Release (verify → build → release → GHCR image). `verify` refuses
  a tag whose number disagrees with the code: `scripts/check_version_consistency.py`
  compares `pyproject.toml`, `model_engine.__version__`, the server's imported
  version and the CHANGELOG heading, and `server/openai_server.py` no longer
  carries a hardcoded `"2.6.4"` fallback. `build` runs `twine check` and
  imports the built wheel in a clean venv; `release` attaches the artifacts
  with generated notes; `image` pushes `ghcr.io/<owner>/auralite-ai:<version>`
  (CPU runtime target) with `packages: write`.
- **CI coverage now includes the user-facing surface**: `gui/`,
  `image_engine.py` and `auralite_cli.py` are measured (84 % overall: engine
  84 %, server 94 %, gui 86 %, image engine 89 %, CLI 87 %), the threshold is
  60 %, and the job installs the Tcl/Tk runtime when tkinter is missing so the
  GUI suite cannot silently skip. The twelve least-covered GUI files are
  printed as an advisory.
- **Documentation**: `docs/quickstart.md`, `docs/faq.md` (measured answers to
  "why isn't it faster"), `docs/quantization.md`, plus a Russian README.
  The FAQ states the numbers it argues with (e.g. compiled prefill ×1.43 at
  B=4 T=64, compiled single-token decode ×0.86) and includes the commands to
  reproduce them.

**Distribution & CI — found by installing the wheel and mirroring CI on clean runners**
- **The wheel shipped a dead `auralite` command.** `[tool.setuptools] py-modules`
  listed neither `auralite_cli` (the console-script target) nor `image_engine`, so
  after `pip install auralite-ai` (or `pip install .`) `auralite` died with
  `ModuleNotFoundError` and the GUI silently lost its Image tab. CI never saw it:
  every job uses an editable install, which puts the whole checkout on
  `sys.path`, and `twine check` only reads metadata. Fixed, and guarded three
  ways: `tests/test_packaging.py` (top-level modules/packages ⇄ `pyproject.toml`
  in both directions, a real offline wheel build whose file list is checked, and
  "every module the test suite imports is installed by `.[test]`"), a new CI
  `package` job, and `scripts/smoke_installed_wheel.py`, which installs nothing
  itself but proves an installed distribution is complete (every module imports
  from site-packages, `auralite --version`/`--help` exit 0, metadata/package/CLI/
  server versions agree). `auralite --version` is new.
- **The release workflow could not have succeeded**: its smoke step installed the
  wheel *without* `[serve]` and then imported the FastAPI server. It now installs
  `"$(ls dist/*.whl)[serve]"` and runs the smoke script.
- **CI could not collect the suite on a clean runner**: `tests/test_release.py`
  imports PyYAML, which `.[test]` never installed (dev machines get it through
  unrelated packages) — one collection error stops pytest before any test runs.
  `pyyaml` is now in the `test` extra.
- **Python 3.10 was red upstream**: `tomllib` is 3.11+, and GitHub CI on `13d9f47`
  fails `tests (3.10)` with exactly the 4 `_pyproject()` failures reproduced in a
  clean 3.10 environment. `tomli` fallback + `tomli; python_version < '3.11'` in
  the `test` extra. Upstream's `tests (3.13)` and `optional-deps` failures on the
  same commit did **not** reproduce in clean mirrors (3.13: 611 passed; 3.11 with
  onnx 1.23.2 / onnxruntime 1.31.0: green) — the logs need repository access.
- **The blocking lint gate was red on this branch**: CI's
  `ruff check --select E9,F,B …` step flags `B009` in `gui/session.py` and a
  duplicate `FakeAxis.imshow` (`F811`) in `tests/_gui_harness.py`, both from
  earlier v2.6.5 commits that had only been checked with the default
  `ruff check .`. Fixed; both ruff invocations are part of the checks now.
- The suite is now seeded: an autouse fixture seeds `random`, NumPy and torch
  before every test (`AURALITE_TEST_SEED`, default 0). Tiny random-weight models
  used to draw new weights on every run, so a rare unlucky draw could turn one CI
  job red without any way to reproduce it.
- Every GitHub Action moved to its Node 24 major (checkout v7, setup-python v7,
  upload-artifact v7, download-artifact v8, docker/* v4/v4/v6/v7,
  action-gh-release v3; upstream CI already warns that Node 20 actions are being
  forced onto Node 24); all inputs re-checked against each `action.yml`.
  `actionlint` + `shellcheck`: clean. `server-smoke` prints the server log when
  `/health` never answers; the documented `gh workflow run ci.yml -f pyinstaller=…`
  now has its input declared (GitHub rejects undeclared inputs).
- `project.license` is an SPDX string with `license-files` (setuptools ≥ 77): the
  TOML-table form is deprecated and stops building after 2027-02-18.
- **PyPI without a token**: an opt-in `pypi` job publishes the verified artifacts
  through Trusted Publishing (OIDC). Off until the maintainer registers the
  publisher and sets `PYPI_PUBLISH=true` — steps in `docs/releasing.md`.
- Checks for this round: dev environment **1008 passed, 2 skipped**; clean CI
  mirrors — `tests` on 3.10 and 3.13 with `.[test]`: 1004 passed / 6 skipped each
  (optional dependencies and CUDA), `optional-deps` on 3.11: 103 passed with the
  ONNX/TorchScript exports really executed, `package`: the wheel installs into a
  clean venv and passes the smoke script.


**After the merge — the first CI run of `30c9d52` (run 38398453687)**

Green: lint, package, server-smoke, benchmark-smoke, `tests` 3.10 and 3.13. Red:
`tests` 3.11 and 3.12, `coverage`, `optional-deps` (one test) and
`tests (windows-latest, 3.11)` (another one); `docker` was skipped as a result.
Both failures were real bugs that the local runs and the clean mirrors could not
show.
- **The chat stream did not match the batch answer.** The entry above promised
  `generate_chat_streaming()` == `generate_chat()`, but only the leading space had
  been fixed. `generate_chat()` strips the decoded answer; the stream never
  stripped the end. So whenever the last token before the stop marker was
  whitespace, an SSE client got `'laLiGLiGLU. '` and a plain JSON client
  `'laLiGLiGLU.'`. The regression test compared the real output of a tiny model,
  and that output depends on the CPU's floating-point details. With the same
  torch 2.14.1 and the same seeds, the model ended in a space on four runners
  (3.11, 3.12, `coverage`, `optional-deps`) and not on three (3.10, 3.13,
  Windows). The red `tests` jobs were also about 1.5× slower (305–326 s against
  191–212 s for the green ones), which points to a different CPU type. The model
  did not end in a space locally or in the clean mirrors either, so the test
  passed there. Fix: `generate_chat_streaming()` holds back trailing
  whitespace and emits it only once more text follows, so whitespace at the very
  end is never sent. The streamed text now equals `generate_chat()` on the native,
  Hugging Face and GGUF paths. The GGUF chat-completion *batch* path did not strip
  at all (the opposite mismatch); it strips now. New
  `tests/test_chat_streaming_parity.py` (6 tests) scripts the sampled tokens
  instead of relying on what random weights produce: trailing, leading, both ends
  with internal runs, whitespace only, chunking preserved, and a fake llama.cpp
  chat-completion model. These fail on any machine without the fix (4 of 6 did).
  This is also the most likely cause of upstream's unexplained `tests (3.13)` and
  `optional-deps` failures on `13d9f47` mentioned above. That cannot be checked
  without those logs.
- **Windows: source files were read as cp1252.**
  `test_library_modules_do_not_print[web_tools.py]` called `Path.read_text()`
  without an encoding, which means cp1252 on Windows. `web_tools.py` contains a
  full-width `！` (U+FF01, UTF-8 `EF BC 81`) in its sentence-splitting regex, so
  the read failed with `UnicodeDecodeError: 'charmap' codec can't decode byte
  0x81`. Fixed there and in the two other test spots with the same pattern
  (`tests/test_model_engine.py`, `tests/test_engine_api.py`). Library code
  already passed `encoding=`. A new **blocking** lint step,
  `ruff check --preview --select PLW1514 .` (unspecified-encoding), keeps it that
  way. The bug can be reproduced on Linux too:
  `python -X warn_default_encoding -W error::EncodingWarning -m pytest …` fails on
  the old test and passes now.
- **The advisory "Report GUI coverage" step never printed anything.** With several
  `--cov` packages, `coverage.xml` stores each path relative to its own package
  (`app.py`, not `gui/app.py`), so the step's `gui/` filter matched nothing on
  every run. The step now reads the JSON report through `scripts/coverage_report.py`
  (unit-tested in `tests/test_release.py`). For the record, the run itself
  reached **84.06 %** total coverage, the same as locally.
- `httpx2` joins the `test` extra. Starlette ≥ 1.6 deprecates plain `httpx` for
  `TestClient`: every job printed `StarletteDeprecationWarning … install httpx2`,
  and a later Starlette will remove the shim. With `httpx2` installed the warning
  is gone and the three test files that use `TestClient` (143 tests) pass. `httpx` stays for older Starlette.
- Heads-up, not acted on yet: torch 2.14 deprecates the TorchScript API used by
  the `torchscript` export (`torch.jit.trace`/`freeze`/`optimize_for_inference`/
  `load`, all `FutureWarning`) and `torch.ao.quantization`, which backs dynamic INT8
  behind the guard in `quantization_backends.py`. Both still work on 2.14.1 and
  are exercised by the suite, but a future torch will remove them. ONNX export
  and the opt-in `torchao` backend are the ways forward.
- Not yet run on GitHub: the `docker` job (skipped because `tests` failed) and
  `release.yml` (there is no `v2.6.5` tag yet).

**Training**
- The anonymous corpus memmap (`--mmap` without `--corpus-cache`) is deleted when
  training ends — on success, Ctrl+C and errors alike (a file Windows still has
  mapped is removed at interpreter exit). Its name was unique per run, so it was
  never reusable, yet every run left one in the temp directory (on a tmpfs `/tmp`
  that is RAM until reboot; a 1 GB char-level corpus becomes a file of up to
  4 GB). The docs
  had claimed the file was kept "for reuse" — no such reuse existed; they now say
  so. An explicit `--corpus-cache PATH` is still kept.

**Engineering**
- `gui_app.py` (4 475 lines) split into `gui/common.py` + `gui/app.py` +
  `gui/tabs/*` mixins (104/104 methods moved verbatim, legacy imports preserved).
- `model_engine/_legacy.py` (4 989 lines) decomposed: tokenizers, layers, model,
  schedulers, optimizers and the GGUF proxies now live in their own modules
  (`model_engine/tokenizers.py`, `layers.py`, `model.py`, `scheduler.py`,
  `optimizers.py`, `gguf_proxy.py`); the module keeps the engine plus the glue
  and re-exports every name it used to define, so no import path changed.
- `print()` → `logging`: the engine, `image_engine`, `hf_integration`, `export` and
  `web_tools` report through the `auralite` logger (message wording unchanged,
  INFO visible by default, `$AURALITE_LOG_LEVEL` respected). The CLI keeps its
  historical output by pointing the logger at stdout (default level INFO,
  `--quiet` silences it); `DynamicStreamHandler` re-resolves the stream per
  record so the GUI console tab and pytest capture keep working.
- Training can run from a memory-mapped token cache: `--mmap` /
  `--corpus-cache PATH` (or `AURALITE_CORPUS_CACHE=mmap`) streams the corpus into
  a `uint32` memmap instead of materialising it twice in RAM; identical seeds
  give bit-identical losses/weights/generation versus the RAM path.
- `quantization_backends.py`: single place for the deprecated `torch.ao`
  quantization guard plus an opt-in `torchao` path (`AURALITE_QUANT_BACKEND`).
- CLI: `--quiet`, `--log-level`, `info --bench N`, `info --backends`, safe
  checkpoint reading; training prints the *actual* built parameter count.
- `tests/conftest.py` with real tiny fixtures + `tests/test_improvements_v265.py`
  (62 regression tests). Suite: 616 passed, 2 skipped.
- Metrics: 1748 tokens/s CPU decode (d512/4L/256), full core coverage 68 %.
- The GUI suites share `tests/_gui_harness.py`, whose `build_gui_app()` shuts the
  app's `TkAsyncBridge` down on teardown. Its daemon asyncio thread plus the
  executor keep the bridge alive, the bridge holds the Tk root and the root holds
  the app, so every test leaked one whole app graph (engine, tensors, figures):
  the GUI suite grew to ~1.3 GB peak RSS and the full run swap-thrashed on a 2 GB
  machine. With the bridge stopped the suite stays flat (~0.5 GB peak).
- Suite: **988 passed, 2 skipped** (previous round: 830/2); measured coverage
  rose from 72 % to **84 %** overall, with `gui/` at 86 % (was 55 %) and the
  image tab alone from 43 % to 88 %.

# 🐛 Bug-fix pass (branch `fix/bugfixes`) — export, static INT8, sandbox, lm-eval

Audit: `ruff --select F,E9,B` + runtime smokes on real checkpoints + source
review. Functional bugs fixed:

- **TorchScript export of real models crashed** with
  `IndexError: index out of range in self`: `export.py` built the dummy input
  from `getattr(model, "vocab_size", 1000)`, but `ModernTransformer` has no
  `vocab_size` attribute (it lives on `embedding.num_embeddings`), so token ids
  went up to 1000 against a real vocabulary of e.g. 138. The vocab size is now
  resolved from every known location (`_resolve_vocab_size`).
- **ONNX export**: GQA models failed with "conversion of
  scaled_dot_product_attention not implemented if enable_gqa is True"; torch≥2.9
  routed `torch.onnx.export` through the dynamo exporter (extra `onnxscript`
  dependency); and `start_pos: int = 0` leaked into the graph as a *required*
  input, so calling the model with `input_ids` alone raised
  "Required inputs (['start_pos']) are missing from input feed". Now: native-GQA
  fast path is temporarily disabled during export, the classic exporter is
  preferred with a dynamo fallback, and the model is wrapped so the exported
  signature is exactly `input_ids → logits`.
- **Static INT8 quantization could never succeed on a real model** (whole-model
  `prepare()` fails on the Embedding and on RMSNorm's custom float math; the
  exception was swallowed and the *unquantized* model returned). Each
  `nn.Linear` is now wrapped in its own `QuantStub → Linear → DeQuantStub`
  block (`_StaticLinear`); the result stays a usable `ModernTransformer`
  (~7× smaller, vanilla PPL unchanged on tiny checkpoints).
- **Agent sandbox path escape**: the containment check used a string prefix
  test, so sibling directories sharing the prefix (e.g. `/tmp/sbx` →
  `/tmp/sbx_evil`) were readable. Replaced with real `Path.relative_to`
  containment after `resolve()` (also blocks symlink escapes).
- **`AuraLiteLM.loglikelihood` crashed on an empty context with a single-token
  continuation** (`torch.tensor([[]])` produced an empty float tensor fed into
  the embedding). Guarded and the tensor is now explicitly `torch.long`.
- **Server version** is read from `model_engine.__version__` (was hardcoded
  "2.6.2" while the package is 2.6.4).
- Hardening: `zip(..., strict=True)` at 11 sites (LR schedulers, checkpoint
  restore, EMA, chained optimizers, batched decoding, cosine similarity),
  `raise ... from` chains, explicit loop-variable binding for the GPTQ input
  hook, HF streamer fallback no longer re-generates after partial output, dead
  variables removed, GUI f-string cleanup.
- New regression tests: `tests/test_bugfixes_regression.py` (real
  `ModernTransformer` export round-trips, static INT8, sandbox escapes,
  lm-eval empty-context), plus updates to `tests/test_export.py`.

Verified: full suite **553 passed, 2 skipped, 0 failed**; `ruff check .` clean;
ONNX numeric parity vs PyTorch < 3e-6 on a real checkpoint.

---

# 🖼️ Changelog — AuraLite AI (2026-09-29) — from-scratch image generator (modern stack)

Adds a new **Image** tab (right after **Train**) that trains your own image
generator **from scratch** — no pretrained weights — with the same
"tune-everything + modern techniques" depth as the text trainer.

## New module — `image_engine.py`

- **`TinyUNet`** — a compact, time-conditioned U-Net with **multi-head
  self-attention** blocks at configurable resolutions, residual blocks
  (GroupNorm + SiLU), sinusoidal timestep embedding, and optional
  gradient checkpointing. Depth/attention auto-scale with the image size;
  output shape always equals the input.
- **`DDPM`** — **linear / cosine / sigmoid** noise schedules, forward
  `q_sample`, **ε / x0 / v-prediction** parameterizations, **Min-SNR-γ** loss
  weighting, and a unified **DDIM/DDPM** sampler with step respacing and an
  `eta` stochasticity knob (eta=0 → deterministic DDIM, eta=1 → ancestral DDPM).
- **`EMA`** — exponential moving average of the weights, used for sampling.
- **`ImageFolderDataset`** — recursive folder load, center-crop, resize,
  `[-1, 1]` normalization (RAM-cached), optional random h-flip augmentation.
  RGB or grayscale.
- **`ImageGenEngine`** — `train / generate / save_model / load_model`, mirroring
  `AuraLiteEngine`. Training supports AMP (fp16 GradScaler on CUDA / bf16),
  gradient accumulation, warmup+cosine LR schedules, weight decay, seeding,
  continue-training and autosave. Checkpoints use `auralite-image-ddpm-v2`
  (config + weights + EMA), and still load the older v1 format.
- **`IMAGE_PRESETS`** — Tiny / Small / Medium / Large presets.

## GUI — new **Image** tab (fully tunable)

- **Presets** with one-click apply, plus grouped controls: **Architecture**
  (image size, color, base channels, channel mults, res-blocks/level, attention
  resolutions & heads, time-emb dim, dropout), **Diffusion & Modern Stack**
  (steps `T`, schedule, prediction type, Min-SNR-γ, AMP, EMA + decay, gradient
  checkpointing, torch.compile, augmentation), and **Optimization** (epochs,
  batch, LR, LR schedule + warmup, accumulation, weight decay, grad clip, seed,
  autosave, continue-training).
- Start/Stop training with a live progress bar (loss + lr + ETA) and loss plot.
- Generation panel: sample count, **DDIM/DDPM** sampler, step count,
  stochasticity **η**, seed, **EMA-weights** toggle, an in-app preview grid,
  **Save Samples**, and **Save/Load Model**.
- Degrades gracefully: if `Pillow` is missing the tab shows an install hint.

## Tests

- `tests/test_image_engine.py` (25 tests) — U-Net + attention shape preservation
  (16/32/48/64 px, 1/3 ch), all prediction types (loss + backward), all noise
  schedules, Min-SNR weighting, x0/eps recovery, gradient checkpointing, EMA
  tracking, dataset load/normalize/augment, param validation, preset validity,
  and a full modern-stack train→generate(DDIM+DDPM)→save→load roundtrip with
  seed determinism and EMA restore.

## Dependencies

- Adds optional `Pillow>=10.0` (image I/O for the Image tab).

---

# 🚀 Changelog — AuraLite AI v2.6.4 (2026-09-27) — untied input/output embeddings

Fixes a training-speed / convergence regression caused by weight tying.

## Model — untie the input embedding from the output head (default)

The token embedding and the LM head are **two mathematically distinct layers**:
the input matrix wants to *cluster* related tokens (read/context), while the
output matrix wants to *separate* them for a sharp softmax (write/classification).
Sharing a single matrix (weight tying) forces both jobs onto one tensor, so the
two gradient signals partially cancel (destructive interference) and convergence
slows down.

- `ModernTransformer(..., tie_word_embeddings=False)` is now the **default** — the
  input embedding and the output projection are independent parameters, each with
  its own initialization and gradients.
- `AuraLiteEngine.train()` defaults to untied; pass `{"tie_word_embeddings": True}`
  to restore the legacy shared-matrix behavior.
- `AuraLiteConfig.tie_word_embeddings` default flipped to `False`.
- `estimate_n_params()` now counts the embedding **and** the head (they are no
  longer a single shared matrix).
- **Backward compatible**: existing checkpoints record the flag; older checkpoints
  that predate it still load as tied, so their weights are reproduced exactly.
  Use `model.tie_weights()` / `model.untie_weights()` to switch explicitly.

---

# ⚡ Changelog — AuraLite AI v2.6.3 (2026-09-21) — CPU performance pass

Goal: everything runs well on CPU. Measured on a 2-vCPU container
(`benchmarks/benchmark_cpu_decode.py`, 128d/4L GQA+BPE model, 40-token greedy
decode): **500 → 581 tok/s (+16%)** for fp32, plus the groundwork below.

## Engine — CPU optimizations (`model_engine/_legacy.py`)

- **Native GQA in SDPA** (`enable_gqa=True`, torch ≥ 2.5): the KV cache is no
  longer materialized with `repeat_interleave` on every layer of every decode
  step — one full-cache copy per layer per token less. Verified numerically
  *identical* to the repeated variant on all masking paths (causal, sliding
  window, ALiBi bias, single-token decode) with dedicated equivalence tests;
  automatic fallback on older torch.
- **`torch.inference_mode()`** instead of `no_grad` in all native generation
  loops (`_generate_ids`, `generate_streaming`, `_generate_batch_group`,
  chat streaming) — less bookkeeping per token.
- **Top-p sampling sorts only the top-k candidates** (when `top_k` is set)
  instead of the full vocabulary — same nucleus semantics (asserted against a
  reference implementation in tests), O(V log V) → O(K log K) per token.
- **Sane CPU thread defaults, env-tunable**: `AURALITE_NUM_THREADS`
  (default cpu_count, capped 64) and `AURALITE_INTEROP_THREADS` (default **1**,
  capped 8 — the old default of cpu_count inter-op threads mostly added
  scheduling overhead). Also exposed as `configure_cpu_threads()`.
- **Opt-in CPU INT8 dynamic quantization at load**:
  `load_model(path, cpu_quantize=True)` or `AURALITE_CPU_INT8=1` (honored by
  the API server). Inference-only path using the existing, tested dynamic
  quantization. NOTE: on ≤2-core containers fp32 was *faster* in our
  measurements (581 vs 380 tok/s) — INT8 pays off on wider models with
  AVX-512 VNNI/AMX kernels. Benchmark on your hardware; hence strictly opt-in.

## Server

- Docstring updated: `AURALITE_CPU_INT8=1` behavior documented.

## Tooling

- New `benchmarks/benchmark_cpu_decode.py` — one command to measure fp32 vs
  INT8 decode tok/s on your own hardware (small and `--big` configs, model
  cached under /tmp between runs).

## Tests

- New `tests/test_cpu_v263.py` (17 tests): thread config + caps, native-GQA
  vs repeat parity on every attention path, nucleus-sort semantics vs
  reference, INT8 load via kwarg and env, fp32-by-default guarantee.
- Full suite: **510 passed / 2 skipped**.

---

# 🚀 Changelog — AuraLite AI v2.6.2 (2026-09-21)

Improvement pass on top of the tests/CI update — repo hygiene, server parity
with the OpenAI API surface, training reproducibility, and a much faster BPE
trainer. All of it is covered by the new `tests/test_improvements_v262.py`
(38 tests); the full suite is **493 passed / 2 skipped**.

## Repo hygiene

- Removed **31 tracked `.pyc`/`__pycache__` artifacts** from git and hardened
  `.gitignore` (caches, coverage, egg-info). Clones and diffs stay clean; a
  regression test (`test_no_pyc_files_tracked_in_git`) guards it.

## Server (OpenAI compatibility)

- **`usage`** token accounting on `/v1/completions` and `/v1/chat/completions`
  (prompt/completion/total), plus the `created` timestamp the OpenAI SDK expects.
- **`GET /v1/models`** — clients (Open WebUI, LangChain, …) probe it on connect.
- **`POST /v1/embeddings`** — deterministic hashed bag-of-words vectors shared
  with the RAG stack (`web_tools.hash_embedding`), so retrieval and the API
  serve identical embeddings with zero extra dependencies.
- **API-key auth**: set `AURALITE_API_KEY` and every endpoint except `/health`
  requires `Authorization: Bearer <key>` (HTTP 401 otherwise).
- **Concurrency guard**: bounded semaphore (`AURALITE_MAX_CONCURRENT`, default 4)
  protects the engine's mutable KV-cache; excess requests fail fast with
  HTTP 503 + `Retry-After` instead of interleaving generation state.

## Engine

- **`seed` training param** — torch+numpy RNG seeded before tokenizer training,
  model init and DataLoader shuffling: full runs reproduce bit-for-bit.
- **`amp_dtype`** — `"fp16"` (legacy default, CUDA+GradScaler), `"bf16"` (autocast
  without scaler, works on CUDA *and* CPU), `"none"` (pure fp32).
- **`chat_template` persists in checkpoints** and becomes the engine default —
  `generate_chat()` without an explicit template now uses the template the model
  was trained with (older checkpoints fall back to `chatml`).
- **Atomic + versioned checkpoints**: saves go through a temp file + `os.replace`
  (an interrupted save can no longer corrupt the model), and checkpoints carry
  `checkpoint_version: 3` / `format: "auralite"`.
- **BPE trainer rewritten incrementally** (heap + per-piece pair index instead of
  full corpus rescans per merge): **~10× faster**, and verified *bit-for-bit
  identical* vocabulary/merges to the naive trainer across english/unicode/
  forced-tie/random corpora (regression test ships the reference implementation).

## CLI

- New `auralite` console entry point (`auralite_cli.py`): `train`, `generate`,
  `chat` (interactive or one-shot), `serve` (single-worker uvicorn by design),
  `info` (checkpoint inspector).

## Config

- `AuraLiteConfig` (pydantic + dataclass) gains `seed`, `amp_dtype`,
  `chat_template` fields explicitly.

---

# 🧪 Changelog — Testing & CI Update (2026-09-21)

## Test expansion (335 → 455 tests, +120)

New test files on top of the v2.6.1 bugfixes:

- **`tests/test_server_openai.py`** — FastAPI TestClient suite: `/health`,
  `/v1/completions` (+ batch, sanitize, SSE JSON validity, pydantic 422s),
  `/v1/chat/completions` (+ SSE), rate-limit 429/window expiry, 500 JSON error shape.
- **`tests/test_attention_extended.py`** — KV-cache incremental vs full-forward parity
  (incl. chunked prompts, GQA, QK-norm, ALiBi, all RoPE scalings), GQA unrepeated cache
  layout, sliding-window eviction and positional correctness, ALiBi causality,
  QK-norm scale-invariance of attention weights, RoPE auto-extension, past-window
  forward, INT8/FP16 cache packing.
- **`tests/test_engine_api.py`** — config save/load, autosave per-epoch/per-steps,
  optimizer/scheduler resume on continue-training, stop_event early halt, val-loss
  callback, generation edges (length 0, empty prompt), batch grouping/order/parity,
  backend guards (GGUF/HF save/quantize), speculative+compile fallbacks,
  GGUF-missing dependency error, checkpoint internals, legacy `chars` checkpoint load,
  full modern-stack smoke (bpe+muon+wsd+qk_norm+gqa+sliding_window), estimate_n_params.
- **`tests/test_package_extras.py`** — AuraLiteConfig validation, PagedDataset roundtrip/
  bounds/dtypes/DataLoader, profiling helpers, sanitize_prompt/safe_path, backends
  facade, kernels/ parity with engine implementations, estimate_n_params accuracy.
- **`tests/test_rag_v24.py`** — SimpleVectorStore add/search/persist/corrupt-recovery/
  metadata, semantic chunking (sizes, overlap continuity, no empty), HyDE,
  build_rag_context citations + web fusion + offline tolerance.
- **`tests/test_property_extended.py`** — hypothesis: BPE round-trip/id bounds/
  serialization, CharTokenizer round-trip, KV-cache parity over random lengths,
  rotate_half involution, PackedLinear INT8 error bounds, FakeQuantize scale bound.
- **`tests/test_e2e_pipeline.py`** — end-to-end: train (BPE+Muon+WSD+QK-norm+GQA) →
  generate/stream/batch parity → chat → checkpoint regeneration equivalence →
  perplexity metrics → dynamic-quantize + save pipeline → thinking mode.

## Bug fix (found by the new tests)

- **`web_tools.semantic_chunks`** — the documented "character fallback" never worked:
  texts without sentence boundaries (or a single oversized sentence) produced one
  unbounded chunk. Now oversized sentences are hard-split with overlap.

## CI

- Test matrix: Python **3.10–3.13** on Ubuntu + Windows-latest (3.11) with pip caching.
- New **`server-smoke`** job: trains a tiny checkpoint, boots uvicorn and curls
  `/health`, `/v1/completions`, `/v1/chat/completions` over real HTTP.
- New **`coverage`** job publishing `coverage.xml` artifact
  (model_engine/server/agent/quantization/chat/web/eval/export scopes).
- Lint job: ruff (critical, per pyproject) + extended hygiene report (non-blocking) +
  pyright smoke; docker job now depends on lint+tests green.
- `pyproject` test extras gain `fastapi`, `uvicorn`, `httpx`, `pydantic` so the
  server suite runs in any `[test]` environment.

---

# 🐞 Changelog — AuraLite AI v2.6.1 (2026-09-21)

## Bug fixes

### Engine / checkpoints
- **Unloadable checkpoints after long generation (critical)** — RoPE `rope_cos`/`rope_sin`
  buffers were persistent, so a generation that extrapolated past `max_seq_len` enlarged
  them, and the next `load_model()` crashed with a state_dict size mismatch. The buffers
  are now non-persistent (derived data, rebuilt on demand), and `load_model()` strips
  legacy `*.rope_cos` / `*.rope_sin` keys for backward compatibility.
- **`val_split=0` rejected** — `validate_params()` required `val_split` in `(0, 1)` while
  `train()` and the GUI both documented/treated `0` as "validation disabled". Now `[0, 1)`.
- **`recommend_gen_length` docstring** updated to the v2.6 contract (the recommendation may
  exceed the training window because RoPE extrapolates).

### Chat
- **Stop sequences were silently ignored** — `generate_chat(..., stop_tokens=...)` accepted
  the argument but never applied it, and template stop markers (`<|im_end|>`, `</s>`, …)
  were never honored on the native backend, so answers ran past the assistant turn and
  leaked template artifacts. Now all backends resolve stop strings (explicit argument →
  template defaults → none), use single-token stop ids for early exit, and truncate the
  decoded text at the earliest stop marker; streaming holds back tails that are prefixes
  of a stop string, so multi-token markers split across streamed tokens are cut correctly.

### Serving
- **SSE streams were not valid JSON** — `/v1/completions` and `/v1/chat/completions`
  (stream=true) yielded Python dict reprs (`data: {'choices': ...}`). Now proper
  `json.dumps` payloads with OpenAI-style chunk ids/objects.

### Evaluation (lm-eval wrapper)
- `loglikelihood()` hardcoded `is_greedy=True` (inflated metrics) and could index log
  probs at a negative position for an empty-context edge case. Both fixed.
- `loglikelihood_rolling()` crashed unpacking 1-element request args and returned the
  wrong type (tuples instead of floats). Now computes proper non-overlapping-window
  rolling log-likelihood and returns `list[float]`.
- `generate_until()` was a stub returning empty strings (broke all generative tasks).
  Now generates via the engine and honours `until` / `max_gen_toks` gen_kwargs.

### Hugging Face proxy
- `HuggingFaceProxy.generate()` decoded the whole id sequence with
  `skip_special_tokens=True`; with chat-template prompts containing special tokens the
  result did not start with the prompt, so callers slicing `text[len(prompt):]`
  mis-sliced. Now only the continuation ids are decoded and the original prompt is
  prepended verbatim.

### Misc
- Removed extraneous `f`-string prefixes (GUI status labels, quantization messages).

## Tests
- Updated 3 tests to the documented v2.6 generation-length/prompt semantics.
- Added regression tests: checkpoint save/load after RoPE extrapolation, legacy rope
  buffer stripping, `val_split=0` validation, chat stop handling (batch + streaming),
  HF prompt preservation.

---

# ⚡ Changelog — AuraLite AI v2.6.0 (2026-09-20)

## Modern Training Stack (QK-norm + Muon + WSD)

### Architecture
- **`HeadwiseRMSNorm`** — per-head RMS normalization with `(num_heads, head_dim)` weights.
- **QK-norm** (`use_qk_norm`, model + engine + GUI checkbox) — normalizes q/k per head **before** RoPE. Dehghani et al. 2023 (ViT-22B) → OLMo-2 / Gemma-2/3 / Qwen3 practice. Checkpoint field `use_qk_norm` keeps old `.pt` files loading transparently (flag off ⇒ bitwise-compatible state dict).

### Optimizer
- **`Muon`** — Newton–Schulz orthogonalized momentum optimizer for hidden 2-D matrices (quintic NS iteration, bf16 on CUDA / fp32 on CPU, nesterov momentum, shape-aware LR: `original` / `match_rms_adamw` / `spectral_unclamped`, decoupled weight decay).
- **`split_parameters_for_muon()`** — embeddings / norm scales / ndim<2 → AdamW without decay; 2-D matrices inside transformer blocks → Muon; untied LM head → AdamW with decay.
- **`_ChainedOptimizers`** — steps Muon + AdamW as one optimizer; AMP scaler path handles per-optimizer unscale/step.
- Engine param `optimizer="muon"|"adamw"` (LoRA runs auto-fallback to AdamW), `muon_lr`, `muon_momentum`, `muon_adjust_lr`; validation rules added.

### Scheduler
- **`WSDScheduler`** — Warmup-Stable-Decay (trapezoidal) schedule: linear warmup → constant LR until `stable_ratio` → cosine / linear / sqrt decay to `min_lr_ratio`. API-compatible with `CosineWarmupScheduler` (step/get_lr/state_dict/load_state_dict). Selected with `lr_schedule="wsd"` (**new default**; `"cosine"` still available), tuned via `wsd_stable_ratio`, `wsd_min_lr_ratio`, `wsd_decay`.

### GUI
- Training tab row: "QK-norm" checkbox (on by default), Optimizer combobox (muon/adamw, default muon), Muon LR field, LR Schedule combobox (wsd/cosine, default wsd).
- Configuration save/load round-trips the new options.

### Tests
- `tests/test_modern_stack.py` — 42 tests: QK-norm math/shapes/flag persistence, NS orthogonalization spectrum, Muon mechanics & state, WSD phase boundaries/monotonic decay/state round-trip, validation, engine integration (muon+wsd+qknorm training, checkpoint round-trip, legacy checkpoint compat, continue-training, cosine still available, LoRA fallback).

---

# 🤖 Changelog — AuraLite AI v2.5.0 (2026-09-01)

## Agent Framework (NEW)

### `agent/` package
- **`Sandbox`** — subprocess-based isolated execution environment that works on Windows 10, Linux, and macOS without Docker or root privileges.
  - Watchdog thread kills runaway processes after configurable timeout
  - Separate `tempfile.TemporaryDirectory` working directory per session (auto-cleaned)
  - Command whitelist for shell mode (`HARD_BLOCKED` + `DEFAULT_SHELL_WHITELIST`)
  - Path-escape prevention (`_safe_path` enforces sandbox root)
  - stdout/stderr size-capped at 64 KB / 500 lines
  - `run_python()`, `run_shell()`, `write_file()`, `read_file()`, `list_files()`, `install_package()`
  - Context-manager API (`with Sandbox() as sb:`)

- **`TOOL_REGISTRY`** — 8 built-in tools exposed via XML-style `<tool name="...">` tags:
  - `python` — execute Python code in the sandbox
  - `shell` — run whitelisted shell commands
  - `write_file` / `read_file` / `list_files` — filesystem access (sandbox-only)
  - `install` — `pip install` in sandbox Python
  - `web_search` — DuckDuckGo/Wikipedia search (via existing `web_tools.py`)
  - `calculate` — safe math expression evaluator
  - `parse_tool_calls()` — XML parser that handles attributes + body, multi-call per response
  - `build_system_prompt()` — generates the system prompt section for the agent

- **`AuraLiteAgent`** — ReAct-style reasoning loop:
  - Works with ANY backend (GGUF, HuggingFace, native torch)
  - `run()` — synchronous full-loop, returns final answer
  - `run_streaming()` — async generator, yields tokens and `[TOOL RESULT]` blocks in real-time
  - `stop()` / `reset()` — safe interruption from GUI thread
  - `on_step` callback for custom UI hooks
  - Configurable `max_iterations`, sampling parameters, `chat_template`

### GUI: Agent Mode in Chat Tab
- New **"🤖 Agent Mode"** section in the Chat tab (extends existing tab, not a new one)
- Toggle checkbox enables/disables agent mode per-session
- Sandbox log widget (dark terminal-style) shows tool calls and results in real-time
- **⏹ Stop Agent** button halts the running loop immediately
- Available tools listed directly in the UI
- Agent mode integrates with GGUF models (Llama, Mistral, Qwen, etc.) via `generate_chat_streaming`

## Bug Fixes

### `model_engine/_legacy.py`
- **KV-cache sliding window**: fixed `kv_cache_start_pos` tracking — on first call (no cache), the eviction overflow was double-counted. Now correctly set to `key_start_pos + overflow` (absolute position of new cache[0]).

### `quantization.py`
- **Deprecated `torch.quantization` API**: replaced `torch.quantization.quantize_dynamic`, `prepare`, `convert`, `get_default_qconfig`, `QuantStub`, `DeQuantStub` with `torch.ao.quantization` equivalents (with graceful fallback for older PyTorch versions). Eliminates `DeprecationWarning` in PyTorch ≥2.9.

### `tests/test_gui_export_extras.py`
- **SyntaxError: too many statically nested blocks**: replaced deeply-nested `with patch(...), patch(...), ...` chains with `contextlib.ExitStack`. File now compiles correctly on all Python 3.11+ versions.
- Added `pytest.importorskip("tkinter")` so the file auto-skips in headless/CI environments where tkinter is unavailable.

### `agent/sandbox.py`
- **Timeout detection**: when watchdog thread kills the process before `subprocess.TimeoutExpired` is raised (common on Linux), `timed_out=True` is now correctly set based on returncode + elapsed time.

### `agent/tools.py`
- **XML parser**: `parse_tool_calls` now correctly maps the body to the first *unset* parameter (not always the first parameter). Fixes `write_file` body mapping to `content` when `filename` is provided as an attribute.

## Tests
- Added `tests/test_agent.py` — 30 tests covering Sandbox, Tool dispatch, XML parser, and Agent loop.
- CI updated to `--ignore=tests/test_gui_export_extras.py` for headless builds.

# 🔧 Changelog — AuraLite AI v2.4.2 (2026-06-20)

## CI / Docker stability fix
- Relaxed Ruff to critical correctness rules so legacy educational files do not fail CI on style-only modernization debt.
- Made Pyright and coverage report non-blocking during the monolith-to-package migration while retaining test execution as blocking.
- Fixed real Ruff `F821` issues in `gui_app.py` where exception variables were captured by delayed tkinter lambdas after Python cleared the exception binding.
- Removed `vllm` from the default `serve` optional dependency; it now lives in a separate `vllm` extra to keep CPU Docker builds small and reliable.
- Replaced Dockerfile heredoc health check with a shell-safe one-line Python command.

---

# 🔧 Changelog — AuraLite AI v2.4.1 (2026-06-20)

## PyInstaller / Windows frozen build fix
- Fixed a crash where `model_engine/__init__.py` dynamically loaded `../model_engine.py`, which is not bundled by PyInstaller in `dist/.../_internal/`.
- Added bundled `model_engine/_legacy.py` and changed the shim to import it normally so PyInstaller discovers it.
- Updated `build_exe.bat` with explicit `--collect-submodules` / `--hidden-import` flags.
- Removed duplicate `model_engine` from `pyproject.toml` `py-modules` because the package now owns that import name.

---

# 🚀 Changelog — AuraLite AI v2.4 (2026-06-20)

## Production-Grade Core
- Added `model_engine/` package layout with compatibility shim for legacy `model_engine.py` imports.
- Added typed `AuraLiteConfig`, backend abstractions, `PagedDataset`, profiler utilities, optional kernels, and OpenAI-compatible FastAPI server.

## Model Architecture
- Reworked RoPE to the LLaMA/Hugging Face `rotate_half` formula with exact inverse frequencies.
- Added improved Linear / Dynamic-NTK / YaRN scaling.
- Hardened GQA KV-cache: stores unrepeated KV heads, supports sliding-window eviction, optional low-precision cache storage.
- Added explicit `tie_weights()` / `untie_weights()` and optional untied embedding mode.
- Added optional Top-2 MoE, sliding-window attention, FlexAttention flag with SDPA fallback, and speculative decoding API fallback.

## Quantization
- Added HQQ and FP8 enum support.
- Improved GPTQ Hessian handling with Cholesky inversion fallback.
- Added AWQ alpha + clip-ratio grid search.

## RAG / Serving / DevOps
- Added persistent optional vector store, semantic chunking, HyDE query expansion, and citation context.
- Added Docker multi-stage CPU/CUDA runtime, CI workflow, pre-commit, pyproject optional dependency groups.

---

# 🚀 Changelog — AuraLite AI v2.3 (2026-06-12)

## Major New Features

### 🧠 Gradient Checkpointing
- Added `use_gradient_checkpointing` parameter
- Uses `torch.utils.checkpoint.checkpoint` with `use_reentrant=False`
- 2–3× memory savings during training
- Exposed in Training tab as checkbox
- Works with LoRA and mixed precision

### 💬 Chat / Instruction Interface
- New dedicated **💬 Chat** tab
- Structured messages: `system` / `user` / `assistant`
- Multiple templates: ChatML, Llama-2, Mistral, Gemma, Phi, Simple
- Real-time token streaming in chat
- Conversation history with scrolling
- Works with native, GGUF, and HF models

### 🔄 YaRN / NTK RoPE Scaling
- Extend context beyond training length (e.g. 2k → 16k–32k)
- Methods: `linear`, `ntk`, `yarn`
- Configurable scaling factor
- Exposed in Training tab
- Updated presets use scaling by default

### 🌙 Dark Theme
- Full dark mode toggle in header ("🌙 Dark")
- Affects all tabs, console, chat, plots
- Modern VS Code / PyCharm style palette

### ☁️ Hugging Face Hub Integration
- `push_to_hub()` — upload models and LoRA adapters
- `load_hf_model_from_hub()` — load directly from Hub
- New buttons: "☁️ Push to Hub" and "📥 Load from Hub"
- Supports private repositories and 4-bit models

### 📊 Model Evaluation
- New **📊 Evaluation** tab
- Integration with `lm-evaluation-harness`
- Benchmarks: ARC, HellaSwag, Winogrande, GSM8K, MMLU, etc.
- Configurable few-shot, batch size, limit
- Save results to JSON
- Works with all backends

### 🖥️ Multi-GPU Training (DDP)
- Automatic detection when running under `torchrun`
- Manual toggle "Multi-GPU (DDP)" in Training tab
- Automatic wrapping with `DistributedDataParallel`
- Compatible with Gradient Checkpointing, LoRA, and RoPE scaling

---

## Other Improvements
- All features are fully integrated and work together
- Updated presets for different hardware profiles
- Comprehensive documentation in README
- Unit tests for new components

---

*All improvements above are included in v2.3*