"""AuraLite audio engine: a text-to-speech model trained from scratch on a folder of WAV files.

The folder holds ``*.wav`` clips and their transcripts: either ``metadata.csv`` /
``metadata.txt`` (one ``name|text`` line per clip, as in LJSpeech) or a ``.txt`` file with the
same name next to each clip. Only the standard library and torch are used (see audio_dsp).

2.29: the engine caches the decoded clips, converts the transcripts with a chosen
``phone_style`` (accents dropped, compatibility forms folded), speaks a long text in pieces
the model has seen, weighs the two terms of its loss separately, can put a share of the
batches into a synthetic room, measures the audio itself (not only the mel spectrogram) and
keeps the vocabulary its checkpoint carries. Old checkpoints load as before - every change
is additive, and every new setting defaults to the 2.28 behaviour.

2.30: the waveform behind a predicted mel spectrogram comes either from Griffin-Lim
(with optional Fast-GL ``griffin_momentum``) or from a learned vocoder (the ``vocoder``
parameter: a :class:`~auralite.audio_vocoder.NeuralVocoder` fitted on the same clips as
the voice model, saved inside the checkpoint - a v2 checkpoint loads and speaks as before).
The prosody of a run is learned too (``prosody``: pitch and energy heads with a
conditioning of the decoder, controlled at speaking time by ``pitch`` and ``energy``),
and a text is spoken with pauses at its clause marks (``pauses``).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import time
import unicodedata
from typing import Any, Callable, Iterator, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from auralite.audio_dsp import (AUDIO_EXTENSIONS, audio_quality, clean_clip, f0_metrics,
                                log_mel, mel_to_hz, mel_to_wav, read_audio,
                                utterance_prosody, write_wav)
from auralite.audio_vocoder import VOCODER_FORMAT, upsample_factors
from auralite.engine.layers import sinusoid
from auralite.engine.model import LoRALayer

__all__ = ["AUDIO_PRESETS", "CHECKPOINT_FORMAT", "SAMPLE_RATES", "VOCODER_FORMAT",
           "is_audio_checkpoint", "load_audio_pt2", "normalize_text", "scan_audio_folder",
           "sinusoid", "split_text", "validate_audio_params"]

#: 2.28 created the format; 2.29 adds ``checkpoint_version`` (the vocabulary's text form and
#: the training history travel with it) - a v1 file still loads, unchanged. 2.30 writes v3:
#: a learned vocoder's weights and spec, when the run trained one.
CHECKPOINT_FORMAT = "auralite-audio-tts-v1"
CHECKPOINT_VERSION = 3
SAMPLE_RATES = (8000, 16000, 22050, 24000, 44100)
#: 2.29: the choices of ``phone_style`` - which characters of the transcripts become one
#: token, so that "Aerger" and "aerger" (`lower`), an accented vowel and its base
#: (`strip_accent`) or a full-width letter and its ASCII form (`fold`) train as one sound.
PHONE_STYLES = ("lower", "strip_accent", "fold", "lower_strip_accent", "lower_fold")


# ======================================================================
#  Parameter validation
# ======================================================================
def validate_audio_params(params: dict) -> list[str]:
    """Return a list of human-readable validation errors (empty == valid)."""
    errors: list[str] = []

    def _int(name: str, lo: int, hi: int | None = None) -> None:
        v = params.get(name)
        if v is None:
            return
        if not isinstance(v, int) or isinstance(v, bool) or v < lo:
            errors.append(f"{name} must be an integer >= {lo}, got {v!r}")
        elif hi is not None and v > hi:
            errors.append(f"{name} must be <= {hi}, got {v}")

    def _number(name: str, default: float) -> float:
        try:
            return float(params.get(name, default))
        except (TypeError, ValueError):
            errors.append(f"{name} must be a number, got {params.get(name)!r}")
            return float(default)

    if params.get("sample_rate", 22050) not in SAMPLE_RATES:
        errors.append(f"sample_rate must be one of {SAMPLE_RATES}, got {params.get('sample_rate')!r}")
    _int("n_fft", 64, 4096)
    _int("hop", 16, 2048)
    _int("n_mels", 16, 256)
    _int("d_model", 16, 1024)
    _int("n_layers", 1, 12)
    _int("n_heads", 1, 16)
    _int("epochs", 1, 1000000)
    _int("batch_size", 1, 1024)
    _int("early_stopping_patience", 0)
    _int("griffin_iters", 1, 500)
    _int("cache_max_clips", 0)                     # 2.29: 0 = no cache
    _int("max_phones", 0)                          # 2.29: 0 = the vocabulary has no limit
    n_fft, hop = params.get("n_fft", 1024), params.get("hop", 256)
    if isinstance(n_fft, int) and isinstance(hop, int) and hop > n_fft:
        errors.append("hop must not exceed n_fft")
    d_model, heads = params.get("d_model", 128), params.get("n_heads", 4)
    if isinstance(d_model, int) and isinstance(heads, int) and heads > 0 and d_model % heads:
        errors.append("d_model must be divisible by n_heads")
    if not (0.0 < _number("lr", 5e-4) < 1.0):
        errors.append("lr must be in (0, 1)")
    if not (0.0 <= _number("dropout", 0.1) < 1.0):
        errors.append("dropout must be in [0, 1)")
    if not (0.0 <= _number("val_split", 0.0) <= 0.5):
        errors.append("val_split must be in [0, 0.5]")
    if _number("weight_decay", 0.0) < 0:
        errors.append("weight_decay must be >= 0")
    if _number("grad_clip", 1.0) < 0:
        errors.append("grad_clip must be >= 0 (0 = off)")
    if _number("max_seconds", 12.0) <= 0:
        errors.append("max_seconds must be > 0")
    # 2.29
    if params.get("phone_style", "lower") not in PHONE_STYLES:
        errors.append(f"phone_style must be one of {PHONE_STYLES}, got "
                      f"{params.get('phone_style')!r}")
    if not (0.0 < _number("mel_weight", 1.0) <= 1000.0):
        errors.append("mel_weight must be in (0, 1000]")
    if not (0.0 <= _number("len_weight", 0.1) <= 100.0):
        errors.append("len_weight must be in [0, 100]")
    if _number("max_parse_seconds", 45.0) <= 0:
        errors.append("max_parse_seconds must be > 0")
    if _number("rt60_seconds", 0.0) < 0:
        errors.append("rt60_seconds must be >= 0 (0 = no augmentation)")
    if not (0.0 <= _number("augment_prob", 0.0) <= 1.0):
        errors.append("augment_prob must be in [0, 1]")
    # 2.30: the vocoder and Fast Griffin-Lim
    if params.get("vocoder", "griffin") not in ("griffin", "neural"):
        errors.append(f"vocoder must be 'griffin' or 'neural', got {params.get('vocoder')!r}")
    _int("vocoder_epochs", 1)
    _int("vocoder_channels", 8)
    _int("vocoder_batch_size", 1)
    if not (0.0 < _number("vocoder_lr", 1e-3) < 1.0):
        errors.append("vocoder_lr must be in (0, 1)")
    if not (0.0 <= _number("griffin_momentum", 0.0) < 1.0):
        errors.append("griffin_momentum must be in [0, 1)")
    if params.get("vocoder", "griffin") == "neural" and isinstance(hop, int) and hop > 0:
        try:
            upsample_factors(hop)
        except ValueError as err:
            errors.append(str(err))
    # 2.30: the prosody heads
    if not (0.0 <= _number("f0_weight", 0.1) <= 100.0):
        errors.append("f0_weight must be in [0, 100]")
    if not (0.0 <= _number("energy_weight", 0.05) <= 100.0):
        errors.append("energy_weight must be in [0, 100]")
    # 2.30: cleaning the clips and the batch augmentations
    if not (-100.0 <= _number("trim_silence_db", 0.0) <= 0.0):
        errors.append("trim_silence_db must be in [-100, 0] (0 = no trimming)")
    if not (-60.0 <= _number("loudness_dbfs", 0.0) <= 0.0):
        errors.append("loudness_dbfs must be in [-60, 0] (0 = no levelling)")
    if not (0.0 <= _number("gain_prob", 0.0) <= 1.0):
        errors.append("gain_prob must be in [0, 1]")
    if not (0.0 <= _number("gain_db", 6.0) <= 24.0):
        errors.append("gain_db must be in [0, 24]")
    if not (0.0 <= _number("pitch_aug_prob", 0.0) <= 1.0):
        errors.append("pitch_aug_prob must be in [0, 1]")
    _int("pitch_aug_bins", 0)
    if not (0.0 <= _number("specaug_prob", 0.0) <= 1.0):
        errors.append("specaug_prob must be in [0, 1]")
    _int("specaug_time", 0)
    _int("specaug_freq", 0)
    _int("specaug_masks", 0)
    return errors


# ======================================================================
#  Data: a folder of WAV clips with transcripts
# ======================================================================
def _read_table(path: str) -> dict[str, str]:
    """``name|text`` lines of a metadata file as ``{clip name without extension: text}``;
    with three columns (LJSpeech) the last one, the normalised text, wins."""
    table: dict[str, str] = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("|")
            if len(parts) >= 2 and parts[0].strip():
                table[os.path.splitext(parts[0].strip())[0]] = parts[-1].strip()
    return table


def scan_audio_folder_ex(root: str) -> list[tuple[str, str, str]]:
    """``(clip path, transcript, speaker)`` triples under `root` (2.30), sorted.

    The speaker of a clip is the first sub-folder on its way from `root` -
    ``clips/alice/001.wav`` is speaker ``"alice"`` - and :data:`DEFAULT_SPEAKER` for a
    clip in the root itself. :func:`scan_audio_folder` is the two-tuple form.
    """
    triples: list[tuple[str, str, str]] = []
    for folder, _dirs, files in os.walk(root):
        table: dict[str, str] = {}
        for meta in ("metadata.csv", "metadata.txt"):
            if meta in files:
                table.update(_read_table(os.path.join(folder, meta)))
        for name in sorted(files):
            stem, ext = os.path.splitext(name)
            if ext.lower() not in AUDIO_EXTENSIONS:
                continue
            text = table.get(stem)
            side = os.path.join(folder, stem + ".txt")
            if text is None and os.path.isfile(side):
                with open(side, encoding="utf-8", errors="replace") as f:
                    text = f.read().strip()
            if text:
                rel = os.path.relpath(folder, root)
                speaker = rel.split(os.sep)[0] if rel not in (".", "") else DEFAULT_SPEAKER
                triples.append((os.path.join(folder, name), text, speaker))
    return sorted(triples)


def scan_audio_folder(root: str) -> list[tuple[str, str]]:
    """``(clip path, transcript)`` pairs under `root`, sorted; a clip without a transcript
    is skipped. The clip formats of :data:`auralite.audio_dsp.AUDIO_EXTENSIONS` (2.30:
    WAV, FLAC, Ogg, MP3 - the last three need the ``[audio]`` extra)."""
    return [(path, text) for path, text, _ in scan_audio_folder_ex(root)]


# ======================================================================
#  Defaults and presets
# ======================================================================
DEFAULT_PARAMS: dict[str, Any] = dict(
    sample_rate=22050, n_fft=1024, hop=256, n_mels=80, fmin=0.0, fmax=0.0, max_seconds=12.0,
    d_model=128, n_layers=3, n_heads=4, dropout=0.1,
    epochs=50, batch_size=8, lr=5e-4, weight_decay=0.0, grad_clip=1.0,
    use_ema=True, ema_decay=0.999, val_split=0.0, early_stopping_patience=0,
    restore_best_weights=True, seed=0, griffin_iters=48, progress_every_seconds=0.5,
    # 2.29: the conversion, the loss' two parts, the cache and augmentation
    phone_style="lower", mel_weight=1.0, len_weight=0.1, cache_max_clips=0, max_phones=0,
    augment_prob=0.0, rt60_seconds=0.0, max_parse_seconds=45.0,
    # 2.30: the vocoder ("griffin" = Griffin-Lim as before, "neural" = a learned net on
    # the same clips) and Fast Griffin-Lim's momentum for the first
    vocoder="griffin", vocoder_epochs=10, vocoder_lr=1e-3, vocoder_channels=96,
    vocoder_batch_size=4, griffin_momentum=0.0,
    # 2.30: the prosody heads (pitch & energy) and what their loss weighs
    prosody=True, f0_weight=0.1, energy_weight=0.05,
    # 2.30: cleaning the clips (before they are cached) and the batch augmentations
    trim_silence_db=0.0, loudness_dbfs=0.0,
    gain_prob=0.0, gain_db=6.0, pitch_aug_prob=0.0, pitch_aug_bins=4,
    specaug_prob=0.0, specaug_time=8, specaug_freq=4, specaug_masks=2,
)

AUDIO_PRESETS: dict[str, dict[str, Any]] = {
    "tiny": dict(sample_rate=16000, n_fft=512, hop=128, n_mels=64, d_model=96, n_layers=2,
                 n_heads=4, batch_size=8, epochs=40),
    "small": dict(sample_rate=22050, n_fft=1024, hop=256, n_mels=80, d_model=192, n_layers=4,
                  n_heads=4, batch_size=8, epochs=80),
}


# ======================================================================
#  Text encoder: a character vocabulary built from the transcripts
# ======================================================================
PAD, BOS, EOS, UNK = 0, 1, 2, 3
_SPECIALS = 4
#: Log-mel values are shifted and scaled to roughly [-1, 2] before the model sees them.
MEL_SHIFT, MEL_SCALE = 5.0, 3.0
#: 2.30: the speaker of a clip that sits in the folder's root - a folder organised by
#: speaker names its speakers with its sub-folders' names (scan_audio_folder_ex).
DEFAULT_SPEAKER = "default"


def normalize_text(text: str, style: str = "lower") -> str:
    """The form the character vocabulary works on: `style` (:data:`PHONE_STYLES`).

    Up to 2.28 this was lower-casing alone, which is right for a language whose letters map
    to sounds one to one and wrong for most others: ``"Aerger"`` and ``"aerger"`` were two
    characters, so a capitalised word was spoken as UNK, and a voice trained on accented
    text learnt ``é`` and ``e`` as two different sounds. The styles compose:

    * ``lower`` - lower case (the historical behaviour, still the default);
    * ``strip_accent`` - Unicode decomposition drops every combining mark: ``é`` -> ``e``,
      ``ñ`` -> ``n``, and a voiced kana ``が`` becomes its base ``か`` (for Japanese that
      merges two sounds, so a kana voice wants ``lower`` - the styles are a choice);
    * ``fold`` - the NFKC compatibility form: full-width Latin and digits become ASCII,
      ``㈱`` becomes ``(株)``; a language written in compatibility characters trains on
      the characters it actually uses;
    * ``lower_strip_accent`` / ``lower_fold`` - lower case and one of the two.

    Whitespace runs collapse to one space in every style.
    """
    if style not in PHONE_STYLES:
        raise ValueError(f"unknown phone_style {style!r} (choose from {', '.join(PHONE_STYLES)})")
    text = str(text)
    if style.startswith("lower"):
        text = text.lower()
    if style.endswith("strip_accent"):
        text = "".join(c for c in unicodedata.normalize("NFD", text)
                       if not unicodedata.combining(c))
    if style.endswith("fold"):
        text = unicodedata.normalize("NFKC", text)
    return " ".join(text.split())


#: 2.29: where :func:`split_text` prefers to end a piece - a sentence end, then a clause.
_SENTENCE_MARKS = ".!?\u2026"
_CLAUSE_MARKS = ",;:-\u2013\u2014"


def split_text(text: str, max_seconds: float, chars_per_second: float = 14.0) -> list[str]:
    """`text` as pieces short enough to be spoken in `max_seconds` each.

    The decoder predicts one length for the whole text it is given and the engine cuts a clip
    at ``max_seconds`` in training, so a paragraph pasted into *Speak* used to grow into one
    utterance the model never saw. Pieces end at a sentence mark (then a clause mark) and
    break ``chars_per_second`` - about 12-16 characters a second of speech - so the join of
    the pieces is the original text with its spaces normalised.
    """
    text = " ".join(str(text).split())
    if not text:
        return []
    limit = max(8, int(float(max_seconds) * float(chars_per_second)))
    if len(text) <= limit:
        return [text]
    pieces: list[str] = []
    rest = text
    while len(rest) > limit:
        window = rest[:limit]
        cut = -1
        for marks in _SENTENCE_MARKS, _CLAUSE_MARKS:   # a full stop before a comma
            cut = max(window.rfind(mark) for mark in marks)
            if cut >= limit // 3:
                break
        if cut < limit // 3:                      # no useful mark: break at a space
            cut = window.rfind(" ")
        if cut < limit // 3:                      # one very long word: break it
            cut = limit - 1
        pieces.append(rest[:cut + 1].strip())
        rest = rest[cut + 1:].lstrip()
    if rest:
        pieces.append(rest)
    return [p for p in pieces if p]


#: 2.30: the clause marks a text is paused at, and the silence each adds (seconds at
#: ``pauses`` = 1.0). Sentence marks are not here on purpose - the voice model makes those
#: pauses itself; these are the commas and dashes a small model tends to run through.
CLAUSE_PAUSES = {",": 0.08, ";": 0.10, ":": 0.12, "-": 0.08, "\u2013": 0.10, "\u2014": 0.12}


def pause_segments(text: str, scale: float = 1.0) -> list[tuple[str, float]]:
    """`text` cut at its clause marks: ``(segment, pause after it in seconds)`` pairs.

    2.30: a text is spoken clause by clause, with a short silence where a comma, a
    semicolon, a colon or a dash stood - the pause is `scale` times the mark's natural
    gap (:data:`CLAUSE_PAUSES`; 0.0 speaks the text in one piece, as in 2.29). The mark
    stays with the segment it ends, so the model sees it as it saw it in training. The
    pause of the last segment only travels with it: a speaker joins the segments with the
    pauses *between* them.
    """
    if scale <= 0:
        return [(text, 0.0)]
    segments: list[tuple[str, float]] = []
    start = 0
    for i, ch in enumerate(text):
        gap = CLAUSE_PAUSES.get(ch)
        if gap is not None:
            segments.append((text[start:i + 1], gap * float(scale)))
            start = i + 1
    if start < len(text):
        segments.append((text[start:], 0.0))
    return segments or [(text, 0.0)]


class CharVocab:
    """Characters of the transcripts as ids; 0-3 are PAD, BOS, EOS and UNK.

    2.29: built through :func:`normalize_text` with a `style`, and able to say which
    characters of a text it does not know (``unknown``) - the question a conversion raises
    before a run, when the answer can still change the training.
    """

    def __init__(self, chars: Optional[Sequence[str]] = None, style: str = "lower"):
        self.chars = list(chars or [])
        self.style = style if style in PHONE_STYLES else "lower"
        self.index = {c: i + _SPECIALS for i, c in enumerate(self.chars)}

    @classmethod
    def build(cls, texts: Sequence[str], max_size: int = 512, style: str = "lower") -> "CharVocab":
        counts: dict[str, int] = {}
        for text in texts:
            for ch in normalize_text(text, style):
                counts[ch] = counts.get(ch, 0) + 1
        if max_size > 0:
            common = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_size]
            counts = dict(common)
        return cls(sorted(counts), style)

    def __len__(self) -> int:
        return len(self.chars) + _SPECIALS

    def encode(self, text: str) -> torch.Tensor:
        ids = [BOS] + [self.index.get(ch, UNK) for ch in normalize_text(text, self.style)] + [EOS]
        return torch.tensor(ids, dtype=torch.long)

    def unknown(self, text: str) -> dict[str, int]:
        """The characters of `text` this vocabulary lacks and how often each occurs."""
        found: dict[str, int] = {}
        for ch in normalize_text(text, self.style):
            if ch not in self.index:
                found[ch] = found.get(ch, 0) + 1
        return dict(sorted(found.items(), key=lambda kv: (-kv[1], kv[0])))

    def to_dict(self) -> dict[str, Any]:
        """The vocabulary as checkpoint text (2.29: the style travels with the characters)."""
        return {"chars": list(self.chars), "style": self.style}

    @classmethod
    def from_checkpoint(cls, chars: Sequence[str], meta: Optional[dict] = None) -> "CharVocab":
        """The vocabulary of a checkpoint: a 2.28 one has characters only, and is `lower`.

        2.28 stored the characters already normalised, so re-normalising with ``lower`` leaves
        them as they were - an old checkpoint speaks exactly what it spoke before.
        """
        meta = meta or {}
        style = meta.get("style") or meta.get("phone_style") or "lower"
        return cls(chars, style=str(style))


# ======================================================================
#  Dataset: clips as normalised log-mel frames and token ids
# ======================================================================
def _item_key(cfg: dict) -> dict[str, Any]:
    """The settings that change the content of a cached clip (everything else may differ)."""
    keys = ("sample_rate", "n_fft", "hop", "n_mels", "fmin", "fmax", "max_seconds",
            "phone_style", "prosody", "trim_silence_db", "loudness_dbfs", "speakers")
    return {k: cfg.get(k) for k in keys}


def _cache_dir(cfg: dict) -> str:
    """Where the decoded clips of these settings live (``$AURALITE_HOME/audio_cache``)."""
    root = os.environ.get("AURALITE_HOME") or os.path.join(os.path.expanduser("~"), ".auralite")
    digest = hashlib.sha256(json.dumps(_item_key(cfg), sort_keys=True).encode()).hexdigest()[:16]
    return os.path.join(root, "audio_cache", digest)


def _entry_key(path: str, mtime: float, size: int, text: str) -> str:
    """A clip's identity in the cache: its path, its modification time and size, its text."""
    raw = f"{os.path.abspath(path)}\0{int(mtime)}\0{int(size)}\0{text}"
    return hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest()[:32]


def _room_mel(mel: torch.Tensor, rt60: float, hop: int, sample_rate: int) -> torch.Tensor:
    """`mel` as it would be heard in a room that rings for `rt60` seconds (``(frames, bands)``).

    2.29 (``augment_prob`` / ``rt60_seconds``): a voice trained on studio-dry clips and then
    played through a laptop speaker is in a room the model never saw. The model predicts a
    spectrogram, so the room is applied the way it appears in one - every frame smeared into
    the next with an exponential tail whose length is ``rt60`` - and each band is normalised
    again, because a room changes the fine structure of a spectrogram, not its scale. The
    tail is fixed for a given `rt60`, so a seeded run stays reproducible.
    """
    frames = max(1, int(float(rt60) * sample_rate / max(1, int(hop))))
    kernel = torch.exp(-torch.arange(frames).float() / max(1.0, frames / 3.0))
    kernel = (kernel / kernel.sum()).view(1, 1, -1)
    signal = mel.T.unsqueeze(0)                     # (1, bands, frames)
    padded = torch.nn.functional.pad(signal, (frames - 1, 0))
    out = torch.nn.functional.conv1d(padded, kernel.expand(signal.shape[1], 1, -1),
                                     groups=signal.shape[1])
    out = out.squeeze(0).T
    mean = out.mean(dim=0, keepdim=True)
    std = out.std(dim=0, keepdim=True).clamp(min=1e-4)
    return ((out - mean) / std) * mel.std(dim=0, keepdim=True).clamp(min=1e-4) + \
        mel.mean(dim=0, keepdim=True)


#: 2.30: a gain of g dB multiplies the power by 10^(g/10) - and the natural log of the
#: mel spectrogram by g * ln(10) / 10.
_LN10_OVER_10 = math.log(10.0) / 10.0


def _mel_band_hz(sample_rate: int, n_mels: int, fmin: float, fmax: float) -> list[float]:
    """The Hz of every mel band's centre - what a band shift is worth in pitch (2.30)."""
    hi = float(fmax) or float(sample_rate) / 2.0
    lo_mel = 2595.0 * math.log10(1.0 + max(0.0, float(fmin)) / 700.0)
    hi_mel = 2595.0 * math.log10(1.0 + hi / 700.0)
    axis = [lo_mel + (hi_mel - lo_mel) * k / max(1, int(n_mels) - 1) for k in range(int(n_mels))]
    return [float(mel_to_hz(m)) for m in axis]


def _augment_mel_batch(batch: dict, cfg: dict, rng: random.Random) -> None:
    """2.30: gain, pitch and SpecAugment over the mel of one training batch, in place.

    Three independent augmentations, each behind its own probability (all 0 = the runs
    of 2.29). Only the real frames of a clip are touched (``mel_len``); the padding stays
    zero. A pitch shift moves the mel bands (a resampling pitch shift moves the whole
    spectrum) and corrects the clip's prosody target by the ``log2`` of the frequency
    ratio the shift is worth at the middle of the band range. SpecAugment fills up to
    ``specaug_masks`` frame and band masks with the clip's own mean (Park et al., 2019).
    """
    gain_prob = float(cfg.get("gain_prob") or 0.0)
    pitch_prob = float(cfg.get("pitch_aug_prob") or 0.0)
    spec_prob = float(cfg.get("specaug_prob") or 0.0)
    if gain_prob <= 0 and pitch_prob <= 0 and spec_prob <= 0:
        return
    n_mels = int(batch["mel"].shape[2])
    band_hz = _mel_band_hz(int(cfg["sample_rate"]), n_mels,
                           float(cfg.get("fmin") or 0.0), float(cfg.get("fmax") or 0.0))
    mid = n_mels // 2
    for i in range(int(batch["mel"].shape[0])):
        n = int(batch["mel_len"][i])
        if n == 0:
            continue
        mel = batch["mel"][i]
        if gain_prob > 0 and rng.random() < gain_prob:
            span = float(cfg.get("gain_db") or 6.0)
            mel[:n] += rng.uniform(-span, span) * _LN10_OVER_10
        if pitch_prob > 0 and rng.random() < pitch_prob:
            reach = int(cfg.get("pitch_aug_bins") or 0)
            shift = rng.randint(-reach, reach) if reach else 0
            shift = max(-mid, min(n_mels - 1 - mid, shift))
            if shift > 0:
                mel[:, shift:] = mel[:, :-shift].clone()
                mel[:, :shift] = 0.0
            elif shift < 0:
                mel[:, :shift] = mel[:, -shift:].clone()
                mel[:, shift:] = 0.0
            if shift:
                batch["prosody"][i, 0] += math.log2(
                    float(band_hz[min(n_mels - 1, mid + shift)]) / max(1e-6, band_hz[mid]))
        if spec_prob > 0 and rng.random() < spec_prob:
            fill = float(mel[:n].mean())
            for _ in range(max(0, int(cfg.get("specaug_masks") or 0))):
                width = rng.randint(0, max(0, int(cfg.get("specaug_time") or 0)))
                if width:
                    start = rng.randint(0, max(0, n - width))
                    mel[start:start + width, :] = fill
                width = rng.randint(0, max(0, int(cfg.get("specaug_freq") or 0)))
                if width:
                    start = rng.randint(0, max(0, n_mels - width))
                    mel[:n, start:start + width] = fill


class AudioClipDataset:
    """Every readable clip of `pairs` as ``(tokens, mel, prosody, speaker)``; `mel` is
    ``(frames, n_mels)``, `prosody` is the clip's ``(pitch, energy)`` scalars (2.30,
    zeros when the run does not learn prosody) and `speaker` is the clip's speaker id
    (2.30, always 0 for a one-speaker run).

    `pairs` holds ``(path, text)`` or ``(path, text, speaker)`` tuples
    (:func:`scan_audio_folder_ex`); the speaker ids come from ``cfg['speakers']``, the
    run's sorted speaker list. A clip that cannot be read, is too short or has no text
    is skipped; a clip longer than ``max_seconds`` is cut. `progress(done, total)` is
    called while the clips are decoded.

    2.29: with ``cache_max_clips`` > 0 the decoded clips are stored in
    ``$AURALITE_HOME/audio_cache/<settings hash>`` and a later run with the same settings
    reads them back instead of decoding the WAVs again - the decoding stage is the slow part
    of a short run on a big folder, and a fine-tune of the same data usually differs in the
    optimization only. A file whose modification time, size or text changed is decoded again.
    The cache is a ``.pt`` of tensors, loaded with ``weights_only=True``.
    """

    def __init__(self, pairs: Sequence[tuple[str, ...]], vocab: CharVocab, cfg: dict,
                 progress: Optional[Callable[[int, int], None]] = None):
        self.items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.cache_hits = 0
        rate = int(cfg["sample_rate"])
        limit = int(float(cfg["max_seconds"]) * rate)
        speakers = [str(s) for s in (cfg.get("speakers") or [DEFAULT_SPEAKER])]
        cache: dict[str, tuple] = {}
        cache_folder = ""
        if int(cfg.get("cache_max_clips") or 0) > 0:
            cache_folder = _cache_dir(cfg)
            cache = self._load_cache(cache_folder)
        fresh: dict[str, tuple] = {}
        kept: set[str] = set()
        for i, item in enumerate(pairs):
            path, text = item[0], item[1]
            speaker = str(item[2]) if len(item) > 2 else DEFAULT_SPEAKER
            speaker_id = speakers.index(speaker) if speaker in speakers else 0
            if progress is not None:
                progress(i, len(pairs))
            try:
                stat = os.stat(path)
                key = _entry_key(path, stat.st_mtime, stat.st_size, text)
            except OSError:
                continue
            entry = cache.get(key)
            if entry is not None:
                tokens, mel, prosody = entry
                fresh[key] = entry
                kept.add(key)
                self.cache_hits += 1
            else:
                try:
                    wav, _ = read_audio(path, rate)
                except Exception:            # an unreadable or unsupported clip is skipped
                    continue
                # 2.30: the clip a trainer should see - silence trimmed, loudness levelled
                wav = clean_clip(wav, rate, float(cfg.get("trim_silence_db") or 0.0),
                                 float(cfg.get("loudness_dbfs") or 0.0))[:limit]
                if wav.numel() < 2 * int(cfg["n_fft"]) or not normalize_text(
                        text, vocab.style):
                    continue
                mel = log_mel(wav, rate, int(cfg["n_fft"]), int(cfg["hop"]), int(cfg["n_mels"]),
                              float(cfg.get("fmin") or 0.0), float(cfg.get("fmax") or 0.0))
                tokens = vocab.encode(text)
                mel = ((mel + MEL_SHIFT) / MEL_SCALE).T.contiguous()
                # 2.30: the pitch and the energy this clip teaches the prosody heads
                prosody = (torch.tensor(utterance_prosody(wav, rate, int(cfg["n_fft"]),
                                                          int(cfg["hop"])),
                                        dtype=torch.float32)
                           if cfg.get("prosody") else torch.zeros(2))
                fresh[key] = (tokens, mel, prosody)
            self.items.append((tokens, mel, prosody,
                               torch.tensor(speaker_id, dtype=torch.long)))
        if progress is not None:
            progress(len(pairs), len(pairs))
        if cache_folder and (fresh != cache or not os.path.isfile(self._cache_file(cache_folder))):
            self._save_cache(cache_folder, fresh)

    @staticmethod
    def _cache_file(folder: str) -> str:
        return os.path.join(folder, "clips.pt")

    def _load_cache(self, folder: str) -> dict[str, tuple]:
        path = self._cache_file(folder)
        if not os.path.isfile(path):
            return {}
        try:
            data = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:                    # a cache written by another version, or damaged
            return {}
        return data if isinstance(data, dict) else {}

    def _save_cache(self, folder: str, entries: dict[str, tuple]) -> None:
        try:
            os.makedirs(folder, exist_ok=True)
            tmp = self._cache_file(folder) + ".tmp"
            torch.save(entries, tmp)
            os.replace(tmp, self._cache_file(folder))
        except OSError:                      # a read-only home is not a reason to fail a run
            return

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                            torch.Tensor]:
        return self.items[i]


def collate_clips(batch: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                       torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Pad a batch: ``tokens`` (B, L), ``mel`` (B, T, n_mels), ``mel_len`` (B,), the
    ``prosody`` scalars (B, 2), the ``speaker`` ids (B,) and the boolean masks
    ``token_mask`` (B, L) and ``mel_mask`` (B, T), True where there is data."""
    size = len(batch)
    max_tokens = max(int(t.numel()) for t, _, _, _ in batch)
    max_frames = max(int(m.shape[0]) for _, m, _, _ in batch)
    n_mels = int(batch[0][1].shape[1])
    tokens = torch.full((size, max_tokens), PAD, dtype=torch.long)
    mel = torch.zeros(size, max_frames, n_mels)
    mel_len = torch.zeros(size, dtype=torch.long)
    prosody = torch.zeros(size, 2)
    speaker = torch.zeros(size, dtype=torch.long)
    for i, (t, m, p, s) in enumerate(batch):
        tokens[i, :t.numel()] = t
        mel[i, :m.shape[0]] = m
        mel_len[i] = m.shape[0]
        prosody[i] = p
        speaker[i] = s
    token_mask = tokens != PAD
    mel_mask = torch.arange(max_frames).unsqueeze(0) < mel_len.unsqueeze(1)
    return {"tokens": tokens, "token_mask": token_mask, "mel": mel, "mel_len": mel_len,
            "mel_mask": mel_mask, "prosody": prosody, "speaker": speaker}


# ======================================================================
#  Acoustic model: text -> mel frames (non-autoregressive, no external aligner)
# ======================================================================
#  The frame positions are made features by `sinusoid` of auralite.engine.layers (2.29): one
#  implementation shared with the text models, imported at the top of this module.


class LoRALinear(nn.Module):
    """A linear layer with a trainable low-rank adapter over its frozen weight (2.30).

    The weight and the bias stay the layer's own registered parameters - the state
    dict keys do not change, so a checkpoint with LoRA loads into a model with LoRA
    and a plain one into a plain one - while
    :class:`~auralite.engine.model.LoRALayer` adds ``scale * x @ A.T @ B.T`` to the
    output. :meth:`merge_lora_` folds the adapter into the weight and re-zeros it.
    """

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float | None = None,
                 rslora: bool = False):
        super().__init__()
        self.weight = base.weight
        self.bias = base.bias
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self.lora = LoRALayer(self.in_features, self.out_features, rank,
                              alpha=alpha, rslora=rslora)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias) + self.lora(x)

    def merge_lora_(self) -> None:
        """Fold the adapter into the weight and leave a zeroed one behind."""
        with torch.no_grad():
            self.weight.data += self.lora.delta_weight().to(self.weight.dtype)
            self.lora.lora_B.data.zero_()

    def extra_repr(self) -> str:
        return (f'in_features={self.in_features}, out_features={self.out_features}, '
                f'bias={self.bias is not None}')


class AudioTTS(nn.Module):
    '''A character encoder (transformer), a length predictor and a decoder whose queries are
    the frame positions: they read the encoded text by cross-attention and give mel frames.
    The decoder is told the clip length (the true one in training, the predicted one when
    generating), so the model learns the alignment itself, with no aligner or durations.'''

    def __init__(self, vocab_size: int, n_mels: int, d_model: int = 128, n_layers: int = 3,
                 n_heads: int = 4, dropout: float = 0.1, prosody: bool = False,
                 num_speakers: int = 0):
        super().__init__()
        self.d_model = int(d_model)
        self.lora_rank = 0                 # 2.30: the adapters, when enabled
        self.lora_config: dict = {}
        # 2.30: two scalar heads (the pitch and the energy the text implies) and the
        # embeddings that condition the decoder on them - the FastSpeech2 variance
        # adaptor, reduced to the utterance level and its two useful numbers
        self.prosody = bool(prosody)
        # 2.30: one voice per speaker - the speaker's embedding joins the characters
        # at the encoder's input (a folder organised by speaker names the voices)
        self.num_speakers = int(num_speakers)
        self.speaker_embed = (nn.Embedding(self.num_speakers, d_model)
                              if self.num_speakers else None)
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        enc = nn.TransformerEncoderLayer(d_model, n_heads, d_model * 4, dropout,
                                         batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, n_layers, enable_nested_tensor=False)
        self.len_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        if self.prosody:
            self.f0_head = nn.Linear(d_model, 1)
            self.energy_head = nn.Linear(d_model, 1)
            self.f0_embed = nn.Linear(1, d_model)
            self.energy_embed = nn.Linear(1, d_model)
        dec = nn.TransformerDecoderLayer(d_model, n_heads, d_model * 4, dropout,
                                         batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec, n_layers)
        self.out_norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, n_mels)

    def encode(self, tokens: torch.Tensor, token_mask: torch.Tensor,
               speaker: Optional[torch.Tensor] = None):
        '''(memory (B, L, D), predicted log of the frame count (B,)).'''
        pos = torch.arange(tokens.shape[1], device=tokens.device).float().expand(tokens.shape[0], -1)
        x = self.embed(tokens) * math.sqrt(self.d_model) + sinusoid(pos, self.d_model)
        if self.speaker_embed is not None and speaker is not None:
            x = x + self.speaker_embed(speaker).unsqueeze(1)
        memory = self.encoder(x, src_key_padding_mask=~token_mask)
        per_token = torch.exp(self.len_head(memory).squeeze(-1).clamp(max=6.0)) * token_mask
        return memory, torch.log(per_token.sum(dim=1) + 1e-3)

    def predict_prosody(self, memory: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        '''``(B, 2)``: the utterance's (pitch, energy) scalars the encoder implies - the
        mean-pooled text through the two heads. Zeros without the prosody module.'''
        if not self.prosody:
            return memory.new_zeros(memory.shape[0], 2)
        pooled = ((memory * token_mask.unsqueeze(-1)).sum(1)
                  / token_mask.sum(1, keepdim=True).clamp(min=1).float())
        return torch.cat([self.f0_head(pooled), self.energy_head(pooled)], dim=-1)

    def decode(self, memory: torch.Tensor, token_mask: torch.Tensor, frames: torch.Tensor,
               max_frames: int, prosody: Optional[torch.Tensor] = None) -> torch.Tensor:
        t = torch.arange(max_frames, device=memory.device).float().expand(memory.shape[0], -1)
        rel = t / frames.clamp(min=1).unsqueeze(1).float()
        query = sinusoid(t, self.d_model) + sinusoid(rel * 100.0, self.d_model)
        if self.prosody and prosody is not None:      # 2.30: what the voice sounds like
            query = (query + self.f0_embed(prosody[:, :1]).unsqueeze(1)
                     + self.energy_embed(prosody[:, 1:]).unsqueeze(1))
        h = self.decoder(query, memory, tgt_key_padding_mask=t >= frames.unsqueeze(1),
                         memory_key_padding_mask=~token_mask)
        return self.out(self.out_norm(h))

    def forward(self, tokens: torch.Tensor, token_mask: torch.Tensor, frames: torch.Tensor,
                max_frames: int, prosody: Optional[torch.Tensor] = None,
                speaker: Optional[torch.Tensor] = None):
        '''``(mel, log_len, prosody_pred)``. `prosody` is the ground truth the decoder is
        conditioned on in training (teacher forcing); without it the decoder hears the
        model's own prediction. ``prosody_pred`` is ``None`` without the prosody module;
        `speaker` is the batch's speaker ids (2.30).'''
        memory, log_len = self.encode(tokens, token_mask, speaker)
        if not self.prosody:
            return self.decode(memory, token_mask, frames, max_frames), log_len, None
        predicted = self.predict_prosody(memory, token_mask)
        conditioned = predicted if prosody is None else prosody
        mel = self.decode(memory, token_mask, frames, max_frames, conditioned)
        return mel, log_len, predicted

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    #: the parts of the model a LoRA adapter can take (2.30)
    LORA_PARTS = ("attn", "ffn", "head")

    def _linear_slots(self):
        """``(parent, attribute, part)`` of every linear layer an adapter can take."""
        for layer in self.encoder.layers:
            yield layer.self_attn, "out_proj", "attn"
            yield layer, "linear1", "ffn"
            yield layer, "linear2", "ffn"
        for layer in self.decoder.layers:
            yield layer.self_attn, "out_proj", "attn"
            yield layer.multihead_attn, "out_proj", "attn"
            yield layer, "linear1", "ffn"
            yield layer, "linear2", "ffn"
        yield self, "out", "head"
        yield self.len_head, "1", "head"

    def enable_lora(self, rank: int = 8, targets: Sequence[str] = ("attn", "ffn"),
                    alpha: float | None = None, rslora: bool = False) -> int:
        '''2.30: low-rank adapters over a frozen voice - the text engine's LoRA over
        this model's linear layers (LoRA, Hu et al., 2021).

        ``"attn"`` adapts every attention output projection (the encoder's
        self-attention, the decoder's self- and cross-attention), ``"ffn"`` the two
        feed-forward linears of every block, ``"head"`` the mel head and the length
        head. The base model is frozen; the adapters are submodules, so they move
        with ``.to(device)`` and live in the state dict under their own keys. Returns
        the number of adapted layers.
        '''
        targets = tuple(str(t) for t in targets)
        unknown = sorted(set(targets) - set(self.LORA_PARTS))
        if unknown:
            raise ValueError(f"unknown LoRA targets {unknown}: use "
                             f"{list(self.LORA_PARTS)}")
        if self.lora_rank:
            raise RuntimeError("LoRA is already enabled on this model")
        for param in self.parameters():
            param.requires_grad_(False)
        self.lora_rank = int(rank)
        self.lora_config = {"rank": int(rank), "targets": list(targets),
                            "alpha": float(alpha) if alpha else float(rank),
                            "rslora": bool(rslora)}
        adapted = 0
        for parent, attr, part in self._linear_slots():
            if part not in targets:
                continue
            base = getattr(parent, attr, None)
            if isinstance(base, nn.Linear):
                setattr(parent, attr, LoRALinear(base, rank, alpha=alpha, rslora=rslora))
                adapted += 1
        return adapted

    def merge_lora(self) -> int:
        '''2.30: fold every adapter into the weight it adapts and return to a plain
        model - nothing is learned away, and the state dict keys are the plain ones
        again. Returns the number of merged layers.
        '''
        merged = 0
        for parent, attr, _part in self._linear_slots():
            mod = getattr(parent, attr, None)
            if isinstance(mod, LoRALinear):
                mod.merge_lora_()
                plain = nn.Linear(mod.in_features, mod.out_features,
                                  bias=mod.bias is not None)
                plain.weight = mod.weight
                plain.bias = mod.bias
                setattr(parent, attr, plain)
                merged += 1
        self.lora_rank = 0
        return merged

    def lora_state(self) -> dict[str, torch.Tensor]:
        '''The adapters' parameters, keyed like the state dict (2.30).'''
        out: dict[str, torch.Tensor] = {}
        for name, mod in self.named_modules():
            if isinstance(mod, LoRALinear):
                out[f"{name}.lora.lora_A"] = mod.lora.lora_A.detach().cpu()
                out[f"{name}.lora.lora_B"] = mod.lora.lora_B.detach().cpu()
        return out


# ======================================================================
#  Progress events and stop requests (the image engine's stage fields)
# ======================================================================
class _TrainingStopped(Exception):
    """A stop request while audio training is being set up."""

    def __init__(self, stage: str):
        super().__init__(stage)
        self.stage = stage


class _AudioProgress:
    """Progress events of audio training: ``callback(epoch, epochs, loss, val, info=dict)``.

    Setup stages (decoding the clips, building the model) carry ``stage``, ``stage_label``,
    ``stage_done`` / ``stage_total``, ``stage_unit``, ``stage_percent`` and a ready
    ``message``; training batches carry their epoch as the stage.
    """

    def __init__(self, callback: Optional[Callable], epochs: int, every_s: float,
                 stop_event=None):
        self.callback = callback
        self.epochs = max(1, int(epochs))
        self.every_s = max(0.0, float(every_s))
        self.stop_event = stop_event
        self.t0 = time.time()
        self._last = 0.0

    def stopped(self) -> bool:
        return self.stop_event is not None and self.stop_event.is_set()

    def check(self, stage: str) -> None:
        if self.stopped():
            raise _TrainingStopped(stage)

    def send(self, epoch: int, loss: float, val: Optional[float], info: dict) -> None:
        if self.callback is not None:
            info.setdefault("elapsed", time.time() - self.t0)
            info.setdefault("is_epoch_end", False)
            self.callback(epoch, self.epochs, loss, val, info=info)

    def note(self, stage: str, label: str, *, phase: str = "setup", epoch: int = 0,
             percent: float = 0.0, loss: float = 0.0) -> None:
        """A stage without a count (building the model)."""
        self.send(epoch, loss, None, {"phase": phase, "stage": stage, "stage_label": label,
                                      "message": label + "\u2026", "percent": percent})

    def count(self, stage: str, label: str, done: int, total: int, unit: str, *,
              phase: str = "setup") -> None:
        """A stage with a count (decoding the clips); sent at most every ``every_s``."""
        now = time.time()
        if done < total and now - self._last < self.every_s:
            return
        self._last = now
        elapsed = now - self.t0
        rate = done / elapsed if elapsed > 0.05 and done else None
        percent = 100.0 * done / max(1, total)
        self.send(0, 0.0, None, {
            "phase": phase, "stage": stage, "stage_label": label, "stage_done": done,
            "stage_total": total, "stage_unit": unit, "stage_percent": percent,
            "stage_rate": rate,
            "stage_eta_seconds": (total - done) / rate if rate else None,
            "message": f"{label}: {done}/{total} {unit}", "percent": percent})

    @staticmethod
    def batch_stage(epoch: int, epochs: int, seen: int, batches: int, epoch_elapsed: float
                    ) -> dict:
        """Stage fields of a training batch: the epoch, with its rate and time left."""
        rate = seen / epoch_elapsed if epoch_elapsed > 0.05 and seen else None
        return {"stage": "train", "stage_label": f"Epoch {epoch}/{epochs}",
                "stage_step": "batches", "stage_done": seen, "stage_total": batches,
                "stage_unit": "batches", "stage_percent": 100.0 * seen / max(1, batches),
                "stage_rate": rate,
                "stage_eta_seconds": (batches - seen) / rate if rate else None,
                "stage_elapsed": epoch_elapsed}


# ======================================================================
#  Engine
# ======================================================================
_ARCH_KEYS = ('sample_rate', 'n_fft', 'hop', 'n_mels', 'fmin', 'fmax', 'max_seconds', 'd_model',
              'n_layers', 'n_heads', 'dropout', 'vocoder', 'vocoder_channels', 'prosody',
              'speakers')


def is_audio_checkpoint(path: str) -> bool:
    """True when `path` is an audio (TTS) checkpoint (2.30): its format tag says so.

    The light way for a caller that must tell a voice checkpoint from a text one
    (``auralite export``): reads the tag and nothing else. A missing, damaged or
    foreign file is simply not an audio checkpoint.
    """
    try:
        if str(path).lower().endswith('.safetensors'):
            from auralite.engine.safe_io import load_safetensors_checkpoint
            raw = load_safetensors_checkpoint(path, meta_key='auralite-audio')
        else:
            from auralite.engine.safe_io import safe_torch_load
            raw = safe_torch_load(path, map_location='cpu')
        return isinstance(raw, dict) and raw.get('format') == CHECKPOINT_FORMAT
    except Exception:
        return False


def load_audio_pt2(path: str):
    '''Load a ``.pt2`` file written by :meth:`AudioTTSEngine.export_pt2` (2.30):
    ``(module, metadata)`` - ``module(tokens)`` gives the normalised log-mel, and the
    metadata holds the config, the characters and ``max_frames``. Only load files you
    trust, as with any serialized model.
    '''
    from auralite.export import PT2_METADATA_FILE
    extra = {PT2_METADATA_FILE: ''}
    program = torch.export.load(path, extra_files=extra)
    raw = extra.get(PT2_METADATA_FILE) or '{}'
    raw = raw.decode('utf-8') if isinstance(raw, bytes) else raw
    return program.module(), json.loads(raw)


class _MelExportWrapper(nn.Module):
    """The voice model as ``tokens (batch, length) -> mel (batch, max_frames, n_mels)``
    for torch.export (2.30).

    A ``torch.export`` program cannot count its own frames, so every utterance is
    padded to the static `max_frames` (the metadata records it); the frames a run
    predicted stay known to the caller that trims. Prosody-bearing models speak at
    their own predicted scalars - the ``pitch`` / ``energy`` multipliers live in the
    Python API, not in the graph.
    """

    def __init__(self, net: Any, max_frames: int):
        super().__init__()
        self.net = net
        self.max_frames = int(max_frames)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        mask = torch.ones_like(tokens, dtype=torch.bool)
        memory, log_len = self.net.encode(tokens, mask)
        frames = torch.exp(log_len).round().clamp(min=4, max=self.max_frames).long()
        return self.net.decode(memory, mask, frames, self.max_frames)


class _VocoderExportWrapper(nn.Module):
    """The learned vocoder as ``mel (batch, n_mels, frames) -> wav (batch, frames * hop)``
    for torch.export (2.30)."""

    def __init__(self, vocoder: Any):
        super().__init__()
        self.vocoder = vocoder

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        return self.vocoder(mel)


class AudioTTSEngine:
    '''Train a small text-to-speech model from scratch on a folder of WAV clips.'''

    DEFAULTS: dict[str, Any] = dict(DEFAULT_PARAMS)

    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model: Optional[AudioTTS] = None
        self.ema: Optional[AudioTTS] = None
        self.vocab: Optional[CharVocab] = None
        self.vocoder: Optional[Any] = None    # 2.30: NeuralVocoder or None (Griffin-Lim)
        self.config: dict[str, Any] = dict(self.DEFAULTS)
        self.last_train_summary: dict[str, Any] = {}
        self.mel_weight = float(self.DEFAULTS['mel_weight'])     # 2.29: the loss' weights
        self.len_weight = float(self.DEFAULTS['len_weight'])
        self.f0_weight = float(self.DEFAULTS['f0_weight'])       # 2.30: the prosody loss
        self.energy_weight = float(self.DEFAULTS['energy_weight'])
        self.cache_hits = 0
        self.history: list[dict[str, Any]] = []

    def _build(self, cfg: dict, vocab_size: int) -> AudioTTS:
        return AudioTTS(vocab_size, int(cfg['n_mels']), int(cfg['d_model']),
                        int(cfg['n_layers']), int(cfg['n_heads']), float(cfg['dropout']),
                        prosody=bool(cfg.get('prosody')),
                        num_speakers=len(cfg.get('speakers') or []))

    @staticmethod
    def _loss(model: AudioTTS, batch: dict, device,
              mel_weight: float = 1.0, len_weight: float = 0.1,
              f0_weight: float = 0.0, energy_weight: float = 0.0) -> torch.Tensor:
        """The mel L1 of the predicted frames plus ``len_weight`` times the length error
        (2.29), plus the prosody heads' pitch and energy errors at their weights (2.30).

        All four weights are settings (``mel_weight``, ``len_weight``, ``f0_weight``,
        ``energy_weight`` - the engine passes the run's); a voice whose length predictor
        is already close can spend the loss on the frames instead, and ``prosody: false``
        runs have nothing to weigh.
        """
        b = {k: v.to(device) for k, v in batch.items()}
        pred, log_len, prosody_pred = model(b['tokens'], b['token_mask'], b['mel_len'],
                                            b['mel'].shape[1], b.get('prosody'),
                                            b.get('speaker'))
        mask = b['mel_mask'].unsqueeze(-1).float()
        mel_loss = ((pred - b['mel']).abs() * mask).sum() / (mask.sum() * pred.shape[-1] + 1e-6)
        len_loss = (log_len - torch.log(b['mel_len'].float())).abs().mean()
        loss = float(mel_weight) * mel_loss + float(len_weight) * len_loss
        if prosody_pred is not None and b.get('prosody') is not None:
            target = b['prosody']
            loss = (loss + float(f0_weight) * (prosody_pred[:, 0] - target[:, 0]).abs().mean()
                    + float(energy_weight) * (prosody_pred[:, 1] - target[:, 1]).abs().mean())
        return loss

    def _eval_loss(self, model: AudioTTS, items: list, batch_size: int) -> float:
        model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(items), batch_size):
                chunk = items[i:i + batch_size]
                total += float(self._loss(model, collate_clips(chunk), self.device,
                                          self.mel_weight, self.len_weight,
                                          self.f0_weight, self.energy_weight)) * len(chunk)
                n += len(chunk)
        return total / max(1, n)

    def train(self, folder: str, params: dict, progress_callback: Optional[Callable] = None,
              stop_event=None) -> list[float]:
        '''Train on `folder`; returns the loss of each epoch. A stop request ends the training
        after the current batch and keeps the weights trained so far.'''
        cfg = dict(self.DEFAULTS)
        cfg.update({k: v for k, v in params.items() if v is not None})
        resume = bool(params.get('continue_training')) and self.model is not None
        if resume:
            cfg.update({k: self.config[k] for k in _ARCH_KEYS if k in self.config})
        errors = validate_audio_params(cfg)
        if errors:
            raise ValueError('; '.join(errors))
        progress = _AudioProgress(progress_callback, int(cfg['epochs']),
                                  float(cfg['progress_every_seconds']), stop_event)
        self.last_train_summary = {}
        try:
            pairs = scan_audio_folder_ex(folder)
            if not pairs:
                raise ValueError(f'no WAV clips with transcripts under {folder}')
            # 2.30: the voices of the folder - its sub-folders name the speakers; a
            # continued run keeps the speaker list its checkpoint was trained with, and
            # a `speakers` setting keeps only the voices it names (one voice of many)
            speakers = sorted({str(item[2]) for item in pairs})
            wanted = params.get('speakers')
            if wanted:
                keep = {str(s) for s in wanted}
                pairs = [item for item in pairs if str(item[2]) in keep]
                speakers = [s for s in speakers if s in keep]
                if not pairs:
                    raise ValueError(f"no clips for speakers {sorted(keep)} under {folder}")
            if not (resume and self.config.get('speakers')):
                cfg['speakers'] = speakers
            vocab = self.vocab if resume and self.vocab is not None else CharVocab.build(
                [t for _, t, *_ in pairs], style=str(cfg['phone_style']),
                max_size=int(cfg['max_phones']) or 512)

            def decoded(done: int, total: int) -> None:
                progress.check('decode')
                progress.count('decode', 'Decoding clips', done, total, 'clips')

            data = AudioClipDataset(pairs, vocab, cfg, progress=decoded)
            if len(data) == 0:
                raise ValueError('no clip could be read (is it a PCM WAV, long enough?)')
            progress.check('build')
            torch.manual_seed(int(cfg['seed']))
            rng = random.Random(int(cfg['seed']))
            items = list(data.items)
            rng.shuffle(items)
            n_val = int(len(items) * float(cfg['val_split']))
            val_items, train_items = items[:n_val], items[n_val:] or items
            # 2.29: how fast this voice speaks - characters of text per second of audio - so
            # `describe()` and the CLI can say which text length a model expects
            audio_seconds = sum(int(mel.shape[0]) for _, mel, _, _ in items) * float(cfg['hop']) / \
                float(cfg['sample_rate'])
            n_chars = sum(max(0, int(tokens.numel()) - 2) for tokens, _, _, _ in items)
            chars_per_second = round(n_chars / audio_seconds, 2) if audio_seconds > 0 else None
            progress.note('build', 'Building the model')
            if not resume:
                self.model = self._build(cfg, len(vocab))
            # the model this call trains, not the attribute: `self.model` is Optional and the
            # loop below reads it dozens of times
            net = self.model
            if net is None:                     # a resume without a model, or a failed build
                raise RuntimeError('No model to train: build one or load a checkpoint first.')
            # 2.29: the loss' two weights and the cache counter, used by the loop below
            self.mel_weight = float(cfg['mel_weight'])
            self.len_weight = float(cfg['len_weight'])
            self.f0_weight = float(cfg['f0_weight'])           # 2.30: the prosody loss
            self.energy_weight = float(cfg['energy_weight'])
            self.cache_hits = getattr(data, 'cache_hits', 0)
            self.history = []                       # one row per epoch (the summary keeps it)
            self.vocab, self.config = vocab, cfg
            net.to(self.device)
            self.ema = None
            if cfg['use_ema']:
                import copy
                self.ema = copy.deepcopy(net)
        except _TrainingStopped as stop:
            self.last_train_summary = {'stopped_during': stop.stage}
            return []
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                                lr=float(cfg['lr']),
                                weight_decay=float(cfg['weight_decay']))
        bs, epochs = int(cfg['batch_size']), int(cfg['epochs'])
        batches = math.ceil(len(train_items) / bs)
        augment = float(cfg['augment_prob']) if float(cfg['rt60_seconds']) > 0 else 0.0
        losses: list[float] = []
        best, best_state, bad = float('inf'), None, 0
        stopped = False
        for epoch in range(1, epochs + 1):
            net.train()
            rng.shuffle(train_items)
            t0, running = time.time(), 0.0
            for b in range(batches):
                if progress.stopped():
                    stopped = True
                    break
                batch = collate_clips(train_items[b * bs:(b + 1) * bs])
                # 2.30: gain, pitch and SpecAugment over the batch's mel (each at its
                # own probability); the room below is a separate augmentation
                _augment_mel_batch(batch, cfg, rng)
                if augment > 0.0 and rng.random() < augment:
                    # 2.29: a synthetic room over every clip of the batch (frames and masks
                    # stay as they were - a room does not change what is said)
                    roomed = []
                    for mel, n in zip(batch['mel'], batch['mel_len'], strict=True):
                        out = mel.clone()
                        out[:int(n)] = _room_mel(mel[:int(n)], float(cfg['rt60_seconds']),
                                                 int(cfg['hop']), int(cfg['sample_rate']))
                        roomed.append(out)
                    batch['mel'] = torch.stack(roomed)
                loss = self._loss(net, batch, self.device, self.mel_weight, self.len_weight,
                                  self.f0_weight, self.energy_weight)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if float(cfg['grad_clip']) > 0:
                    nn.utils.clip_grad_norm_(net.parameters(), float(cfg['grad_clip']))
                opt.step()
                if self.ema is not None:
                    with torch.no_grad():
                        decay = min(float(cfg['ema_decay']), (1 + len(losses) * batches + b) / (10 + len(losses) * batches + b))
                        for pe, pm in zip(self.ema.parameters(), net.parameters(),
                                          strict=True):
                            pe.lerp_(pm, 1.0 - decay)
                running += float(loss.detach())
                progress.send(epoch, running / (b + 1), None,
                              progress.batch_stage(epoch, epochs, b + 1, batches, time.time() - t0))
            if stopped and running == 0.0:
                break
            seen = max(1, b + (0 if stopped else 1))
            losses.append(running / seen)
            val = None
            if val_items:
                val = self._eval_loss(self.ema or net, val_items, bs)
            self.history.append({'epoch': epoch, 'loss': losses[-1], 'val': val,
                                 'seconds': round(time.time() - t0, 3)})
            progress.send(epoch, losses[-1], val, {'phase': 'train', 'is_epoch_end': True,
                                                   **progress.batch_stage(epoch, epochs, seen, batches, time.time() - t0)})
            if stopped:
                break
            score = val if val is not None else losses[-1]
            if score < best - 1e-6:
                best, bad = score, 0
                if cfg['restore_best_weights'] and val is not None:
                    best_state = {k: v.detach().clone() for k, v in (self.ema or net).state_dict().items()}
            else:
                bad += 1
                if int(cfg['early_stopping_patience']) and bad >= int(cfg['early_stopping_patience']):
                    break
        if best_state is not None:
            (self.ema or net).load_state_dict(best_state)
        net.eval()
        # 2.30: the last stage of a `vocoder: "neural"` run - a learned mel-to-waveform
        # net on the same clips; a stop request keeps the TTS weights and skips the stage
        vocoder_summary: dict[str, Any] = {}
        if str(cfg['vocoder']) == 'neural' and not stopped and not progress.stopped():
            vocoder_summary = self._train_vocoder_stage(pairs, cfg, progress)
        self.last_train_summary = {'epochs_run': len(losses), 'final_loss': losses[-1] if losses else None,
                                   'best_score': None if best == float('inf') else best,
                                   'best_epoch': (max(self.history, key=lambda r: -(r['val']
                                                  if r['val'] is not None else r['loss']))['epoch']
                                                  if self.history else None),
                                   'clips': len(data), 'stopped': stopped,
                                   'parameters': net.count_parameters(),
                                   # 2.29
                                   'cache_hits': self.cache_hits, 'phone_style': vocab.style,
                                   'chars_per_second': chars_per_second,
                                   'audio_seconds': round(audio_seconds, 1),
                                   'vocabulary': len(vocab), 'history': list(self.history),
                                   'seconds': round(sum(r['seconds'] for r in self.history), 3),
                                   # 2.30
                                   'vocoder': str(cfg['vocoder']), **vocoder_summary}
        return losses

    def _train_vocoder_stage(self, pairs: list, cfg: dict, progress: '_AudioProgress'
                             ) -> dict[str, Any]:
        """2.30: fit the learned vocoder on the run's clips (``vocoder: "neural"``).

        A checkpoint that already carries a vocoder (a continued run) keeps training it;
        a fresh run builds one of ``vocoder_channels``. Returns the summary keys the run
        reports about the stage.
        """
        from auralite.audio_vocoder import NeuralVocoder, train_vocoder
        vocoder = self.vocoder
        if vocoder is None:
            vocoder = NeuralVocoder(int(cfg['n_mels']), int(cfg['hop']),
                                    int(cfg['vocoder_channels'])).to(self.device)
            self.vocoder = vocoder
        else:
            vocoder.to(self.device)
        progress.note('vocoder', 'Training the vocoder')
        result = train_vocoder(vocoder, pairs, cfg, device=self.device,
                               should_stop=progress.stopped,
                               on_batch=lambda done, total, loss: progress.count(
                                   'vocoder', 'Training the vocoder', done, total, 'clips'))
        return {'vocoder_parameters': vocoder.count_parameters(),
                'vocoder_epochs_run': result['epochs_run'],
                'vocoder_loss': result['losses'][-1] if result['losses'] else None}

    def _need_model(self) -> CharVocab:
        """The vocabulary of the model in memory, or the error that says there is none.

        Kept apart from :meth:`_net` so a caller that needs both (text to tokens, frames to
        a waveform) gets a vocabulary the type checker sees as present, not ``| None``.
        """
        if self.vocab is None or (self.ema is None and self.model is None):
            raise RuntimeError('No model in memory: train or load one first.')
        return self.vocab

    def _net(self) -> AudioTTS:
        net = self.ema or self.model
        if net is None:
            raise RuntimeError('No model in memory: train or load one first.')
        return net

    def _speaker_id(self, speaker: Optional[str]) -> Optional[torch.Tensor]:
        '''The batch-shaped id of `speaker` (2.30): the checkpoint's speaker list says
        who speaks - without a name the first voice does - and a voice with one speaker
        has no list and says so when a name is asked for.
        '''
        speakers = [str(s) for s in (self.config.get('speakers') or [])]
        if not speakers:
            if speaker:
                raise ValueError('this voice speaks with one speaker (its checkpoint '
                                 'has no speaker list)')
            return None
        if speaker is None:
            return torch.zeros(1, dtype=torch.long, device=self.device)
        if str(speaker) not in speakers:
            raise ValueError(f"unknown speaker {speaker!r}: this voice knows "
                             + ', '.join(repr(s) for s in speakers))
        return torch.tensor([speakers.index(str(speaker))], dtype=torch.long,
                            device=self.device)

    def generate_mel(self, text: str, speed: float = 1.0, pitch: float = 1.0,
                     energy: float = 1.0, speaker: Optional[str] = None) -> torch.Tensor:
        '''Normalised log-mel ``(n_mels, frames)`` of `text`; `speed` > 1 is faster speech.

        2.30: `pitch` and `energy` are spoken-time multipliers on the two scalars the
        prosody heads predict (1.0 = the voice as it was trained): 1.2 raises the voice,
        0.8 lowers it; `energy` scales the loudness the model aims at. A checkpoint
        without prosody heads speaks the same at every setting.
        '''
        net = self._net().to(self.device).eval()
        tokens = self._need_model().encode(text).unsqueeze(0).to(self.device)
        mask = torch.ones_like(tokens, dtype=torch.bool)
        speaker_id = self._speaker_id(speaker)
        with torch.no_grad():
            memory, log_len = net.encode(tokens, mask, speaker_id)
            frames = torch.exp(log_len).round().clamp(min=4, max=4000) / max(0.25, float(speed))
            frames = frames.round().long().clamp(min=4)
            prosody = None
            if net.prosody:
                prosody = net.predict_prosody(memory, mask).clone()
                prosody[:, 0] += math.log2(max(1e-3, float(pitch)))
                prosody[:, 1] += math.log(max(1e-3, float(energy)))
            mel = net.decode(memory, mask, frames, int(frames.max()), prosody)
        return mel[0].T.cpu()

    def _mel_to_wav(self, mel: torch.Tensor,
                    iterations: Optional[int] = None) -> torch.Tensor:
        '''A waveform from a real log-mel: the trained vocoder when the checkpoint has one,
        else Griffin-Lim with ``iterations`` steps and the ``griffin_momentum`` of the run
        (2.30). Peak-normalised, like :func:`auralite.audio_dsp.mel_to_wav`.'''
        cfg = self.config
        if self.vocoder is not None:
            with torch.no_grad():
                wav = self.vocoder(mel.unsqueeze(0).to(self.device))[0].cpu()
            peak = float(wav.abs().max()) if wav.numel() else 0.0
            return wav / peak * 0.95 if peak > 0 else wav
        return mel_to_wav(mel, int(cfg['sample_rate']), int(cfg['n_fft']), int(cfg['hop']),
                          float(cfg['fmin']), float(cfg['fmax']),
                          int(iterations or cfg['griffin_iters']),
                          momentum=float(cfg.get('griffin_momentum', 0.0)))

    def generate(self, text: str, path: Optional[str] = None, speed: float = 1.0,
                 iterations: Optional[int] = None, max_seconds: Optional[float] = None,
                 gap_seconds: float = 0.12, pitch: float = 1.0, energy: float = 1.0,
                 pauses: float = 1.0, speaker: Optional[str] = None) -> torch.Tensor:
        '''Speak `text`: returns the waveform and, with `path`, writes it as a WAV file.

        2.29: a text longer than ``max_seconds`` (the clip length the model was trained on;
        the setting ``max_parse_seconds`` by default) is split into pieces by
        :func:`split_text`, each spoken on its own and joined with `gap_seconds` of silence -
        the model keeps predicting lengths it has seen instead of one utterance of a minute.
        A short text is one piece, as before.

        2.30: `pitch` and `energy` scale the voice (:meth:`generate_mel`), `pauses`
        speaks the text clause by clause (:func:`pause_segments`) with the silence its
        commas and dashes ask for, `pauses` times the natural gap - 0.0 speaks every piece
        in one breath, as in 2.29 - and `speaker` names the voice of a checkpoint that
        learned several (:meth:`_speaker_id`). The speech arrives piece by piece through
        :meth:`generate_streaming`; this method joins the pieces and levels them.
        '''
        parts = list(self.generate_streaming(
            text, speed=speed, iterations=iterations, max_seconds=max_seconds,
            gap_seconds=gap_seconds, pitch=pitch, energy=energy, pauses=pauses,
            speaker=speaker))
        wav = torch.cat(parts) if parts else torch.zeros(0)
        if wav.numel():
            # each piece is peak-normalised by mel_to_wav: one level for the whole text
            wav = wav / wav.abs().max().clamp(min=1e-8) * 0.95
        if path:
            write_wav(path, wav, int(self.config['sample_rate']))
        return wav

    def generate_streaming(self, text: str, speed: float = 1.0,
                           iterations: Optional[int] = None,
                           max_seconds: Optional[float] = None,
                           gap_seconds: float = 0.12, pitch: float = 1.0,
                           energy: float = 1.0, pauses: float = 1.0,
                           speaker: Optional[str] = None) -> Iterator[torch.Tensor]:
        '''Speak `text` piece by piece (2.30): every step of the iterator returns the
        next waveform piece as soon as it is ready - a clause's audio, or a join's
        silence - so a player can start while the rest is still being generated.

        The pieces join to what :meth:`generate` returns, except for its final peak
        normalization (every piece is peak-normalized already). ``last_generation``
        fills in as the iterator runs out.
        '''
        if not normalize_text(text, self.vocab.style if self.vocab is not None else 'lower'):
            raise ValueError('text is empty')
        if pitch <= 0 or energy <= 0:
            raise ValueError('pitch and energy must be > 0')
        if pauses < 0:
            raise ValueError('pauses must be >= 0')
        cfg = self.config
        rate = int(cfg['sample_rate'])
        limit = float(max_seconds if max_seconds is not None else cfg['max_parse_seconds'])
        pieces = split_text(text, limit)
        gap = torch.zeros(max(0, int(float(gap_seconds) * rate)))
        segments = 0
        paused = 0.0
        samples = 0
        for i, piece in enumerate(pieces):
            if i:
                samples += gap.numel()
                yield gap
            segments_of_piece = pause_segments(piece, pauses)
            for j, (segment, _gap) in enumerate(segments_of_piece):
                if j:
                    # the silence the mark at the end of the previous clause asks for
                    after = float(segments_of_piece[j - 1][1])
                    paused += after
                    silence = torch.zeros(max(0, int(after * rate)))
                    samples += silence.numel()
                    yield silence
                mel = self.generate_mel(segment, speed, pitch, energy,
                                        speaker) * MEL_SCALE - MEL_SHIFT
                piece_wav = self._mel_to_wav(mel, iterations)
                samples += piece_wav.numel()
                yield piece_wav
                segments += 1
        self.last_generation = {'pieces': len(pieces), 'segments': segments,
                                'pauses': paused,
                                'seconds': samples / max(1, rate)}

    def speak_to_folder(self, texts: Sequence[str], folder: str, speed: float = 1.0,
                        iterations: Optional[int] = None, pitch: float = 1.0,
                        energy: float = 1.0, pauses: float = 1.0,
                        speaker: Optional[str] = None) -> list[str]:
        """Speak every text of `texts` into `folder` as ``0001.wav``, ``0002.wav``, ...

        2.29: a batch of texts (a list of sentences, a whole document split by
        :func:`split_text`) without a loop and a WAV write of one's own; returns the files.
        2.30: `pitch`, `energy`, `pauses` and `speaker` reach every clip (:meth:`generate`).
        """
        os.makedirs(folder, exist_ok=True)
        written: list[str] = []
        for text in texts:
            if not normalize_text(text, self.vocab.style if self.vocab is not None else 'lower'):
                continue                          # an empty line is no clip, and no number
            path = os.path.join(folder, f'{len(written) + 1:04d}.wav')
            self.generate(text, path, speed=speed, iterations=iterations, pitch=pitch,
                          energy=energy, pauses=pauses, speaker=speaker)
            written.append(path)
        return written

    def evaluate(self, folder: str, max_clips: int = 64, audio: bool = False,
                 iterations: Optional[int] = None, asr: Optional[Any] = None
                 ) -> dict[str, float]:
        '''Mean mel L1 loss and the mean relative error of the predicted length on a folder.

        2.29: with ``audio=True`` every clip is also spoken and compared with its recording
        (:func:`auralite.audio_dsp.audio_quality`): ``audio_lsd_db``, ``audio_snr_db`` and
        ``audio_length_ratio`` are the means. The mel numbers say how the model's
        spectrograms compare; these say what the vocoder produces - two models with the same
        mel L1 can sound different once Griffin-Lim has its say.

        2.30: with ``asr`` a recognizer (an
        :class:`~auralite.asr_engine.AudioASREngine`) listens to every spoken clip and
        ``audio_wer`` is how wrong its transcript is - the intelligibility of the voice
        through a listener's ears, not its spectrogram.
        '''
        net = self._net().to(self.device).eval()
        pairs = scan_audio_folder(folder)[:max(1, int(max_clips))]
        data = AudioClipDataset(pairs, self._need_model(), self.config)
        if len(data) == 0:
            raise ValueError(f'no usable clips under {folder}')
        loss = self._eval_loss(net, data.items, int(self.config['batch_size']))
        rel = 0.0
        with torch.no_grad():
            for tokens, mel, _prosody, _speaker in data.items:
                t = tokens.unsqueeze(0).to(self.device)
                _, log_len = net.encode(t, torch.ones_like(t, dtype=torch.bool))
                rel += abs(float(torch.exp(log_len)) - mel.shape[0]) / mel.shape[0]
        result: dict[str, float] = {'mel_l1': loss, 'length_error': rel / len(data),
                                    'clips': float(len(data))}
        if audio:
            measured = [(path, text) for path, text in pairs[:len(data)]]
            scores = []
            pitches = []
            heard: list[tuple[str, torch.Tensor]] = []
            for path, text in measured:
                try:
                    wav, _ = read_audio(path, int(self.config['sample_rate']))
                except Exception:
                    continue
                spoken = self.generate(text, iterations=iterations)
                heard.append((text, spoken))
                quality = audio_quality(spoken, wav, int(self.config['sample_rate']),
                                        int(self.config['n_fft']), int(self.config['hop']),
                                        int(self.config['n_mels']))
                scores.append(quality)
                # 2.30: what the voice does with the pitch beside the timbre
                pitches.append(f0_metrics(spoken, wav, int(self.config['sample_rate']),
                                          int(self.config['n_fft']), int(self.config['hop'])))
            if scores:
                for key in ('lsd_db', 'snr_db', 'length_ratio', 'mel_l1'):
                    result[f'audio_{key}'] = sum(s[key] for s in scores) / len(scores)
                result['audio_clips'] = float(len(scores))
                result['audio_f0_rmse_semitones'] = (sum(p['f0_rmse_semitones'] for p in pitches)
                                                     / len(pitches))
                result['audio_vuv_error'] = sum(p['vuv_error'] for p in pitches) / len(pitches)
                corrs = [p['f0_corr'] for p in pitches if 'f0_corr' in p]
                if corrs:
                    result['audio_f0_corr'] = sum(corrs) / len(corrs)
                # 2.30: how wrong a listener hears the spoken words (a recognizer)
                if asr is not None:
                    from auralite.asr_engine import word_error_rate
                    wers = [word_error_rate(text, asr.transcribe(spoken))
                            for text, spoken in heard]
                    if wers:
                        result['audio_wer'] = sum(wers) / len(wers)
        return result

    def save_model(self, path: str) -> None:
        '''A checkpoint: `*.safetensors` (pickle-free, with JSON metadata) or a `.pt` file.'''
        if self.model is None or self.vocab is None:
            raise RuntimeError('Nothing to save: no model in memory.')
        state = {k: v.detach().contiguous().cpu() for k, v in self.model.state_dict().items()}
        ema = ({k: v.detach().contiguous().cpu() for k, v in self.ema.state_dict().items()}
               if self.ema is not None else None)
        # 2.29: everything a later run needs to say what this model is, not only to load it
        extra: dict[str, Any] = {'checkpoint_version': CHECKPOINT_VERSION,
                                 'vocab': self.vocab.to_dict(),
                                 'history': list(self.history),
                                 'summary': {k: v for k, v in self.last_train_summary.items()
                                             if k != 'history'}}
        # 2.30: the adapters travel in the state under their own keys; their config
        # says which layers they are, and a merged model has neither
        if getattr(self.model, 'lora_rank', 0):
            extra['lora_config'] = dict(self.model.lora_config)
        # 2.30: a learned vocoder travels with the checkpoint (weights and its spec)
        vocoder = self.vocoder
        vocoder_state = ({k: v.detach().contiguous().cpu()
                          for k, v in vocoder.state_dict().items()}
                         if vocoder is not None else None)
        if vocoder_state is not None and vocoder is not None:
            extra['vocoder_state'] = vocoder_state
            extra['vocoder_spec'] = dict(vocoder.spec)
        if str(path).lower().endswith('.safetensors'):
            from auralite.engine.safe_io import save_safetensors_checkpoint
            tensors = {f'model.{k}': v for k, v in state.items()}
            meta: dict[str, Any] = {'format': CHECKPOINT_FORMAT, 'config': self.config,
                                    'chars': self.vocab.chars, **extra}
            meta.pop('vocoder_state', None)
            if ema is not None:
                tensors.update({f'ema.{k}': v for k, v in ema.items()})
                meta['has_ema'] = True
            if vocoder_state is not None:
                tensors.update({f'vocoder.{k}': v for k, v in vocoder_state.items()})
                meta['has_vocoder'] = True
            save_safetensors_checkpoint(path, tensors, meta, meta_key='auralite-audio')
            return
        torch.save({'format': CHECKPOINT_FORMAT, 'config': self.config,
                    'chars': self.vocab.chars, 'model_state': state, 'ema_state': ema, **extra},
                   path)

    def load_model(self, path: str, allow_unsafe: bool = False) -> dict[str, Any]:
        '''Load a checkpoint written by :meth:`save_model`; returns its config.'''
        if str(path).lower().endswith('.safetensors'):
            from auralite.engine.safe_io import load_safetensors_checkpoint
            raw = load_safetensors_checkpoint(path, meta_key='auralite-audio')

            def part(prefix: str) -> dict:
                return {k[len(prefix):]: v for k, v in raw['model_state'].items()
                        if k.startswith(prefix)}

            ckpt = {'format': raw.get('format'), 'config': raw.get('config', {}),
                    'chars': raw.get('chars', []), 'model_state': part('model.'),
                    'ema_state': part('ema.') if raw.get('has_ema') else None,
                    'vocoder_state': part('vocoder.') if raw.get('has_vocoder') else None,
                    'vocoder_spec': raw.get('vocoder_spec'),
                    'vocab': raw.get('vocab'), 'history': raw.get('history'),
                    'summary': raw.get('summary')}
        else:
            from auralite.engine.safe_io import safe_torch_load
            ckpt = safe_torch_load(path, map_location='cpu', allow_unsafe=allow_unsafe)
        if not isinstance(ckpt, dict) or ckpt.get('format') != CHECKPOINT_FORMAT:
            raise ValueError('Not an AuraLite audio (TTS) checkpoint.')
        cfg = dict(self.DEFAULTS)
        cfg.update(ckpt['config'])
        # 2.29: a v2 checkpoint carries the conversion and the loss weights of its run
        vocab_meta = ckpt.get('vocab') or {}
        if vocab_meta and not cfg.get('phone_style'):    # the text form, if the config lacks it
            cfg['phone_style'] = vocab_meta.get('style') or 'lower'
        vocab = CharVocab.from_checkpoint(ckpt['chars'], vocab_meta)
        self.phone_style = vocab.style
        # 2.30: the prosody heads are architecture - a checkpoint that has them says so
        # with its weights (the config key follows), so v2 and 2.30's v3 files without
        # prosody load into a model without prosody and speak exactly as they spoke
        prosody = any(str(k).startswith('f0_head.') for k in ckpt['model_state'])
        cfg['prosody'] = prosody
        # 2.30: the speakers likewise - a multi-voice checkpoint carries its speaker
        # list in the config and its embedding in the weights
        has_speakers = any(str(k).startswith('speaker_embed.') for k in ckpt['model_state'])
        speakers = [str(s) for s in (cfg.get('speakers') or [])]
        if has_speakers and not speakers:
            rows = int(ckpt['model_state']['speaker_embed.weight'].shape[0])
            speakers = [f'speaker-{i}' for i in range(rows)]    # a checkpoint without names
        cfg['speakers'] = speakers if has_speakers else []
        model = self._build(cfg, len(vocab))
        # 2.30: a checkpoint that trained with LoRA rebuilds its adapters first, so
        # the state dict finds every key it had
        lora_config = ckpt.get('lora_config')
        if lora_config:
            model.enable_lora(int(lora_config.get('rank') or 8),
                              tuple(lora_config.get('targets') or ("attn", "ffn")),
                              alpha=lora_config.get('alpha'),
                              rslora=bool(lora_config.get('rslora')))
        model.load_state_dict(ckpt['model_state'])
        model.eval()
        self.config, self.vocab, self.model, self.ema = cfg, vocab, model, None
        self.vocoder = None
        self.f0_weight = float(cfg.get('f0_weight', 0.1))
        self.energy_weight = float(cfg.get('energy_weight', 0.05))
        # 2.30: a checkpoint that trained a learned vocoder carries it; one that did not
        # (v1 and v2, or a griffin run) speaks through Griffin-Lim exactly as before
        state, spec = ckpt.get('vocoder_state'), ckpt.get('vocoder_spec')
        if state is not None or spec is not None:
            from auralite.audio_vocoder import VOCODER_FORMAT as _VF, NeuralVocoder
            if not (state and spec) or spec.get('format') != _VF:
                raise ValueError('Not an AuraLite audio (TTS) checkpoint: '
                                 'a vocoder without its own spec.')
            self.vocoder = NeuralVocoder(int(spec['n_mels']), int(spec['hop']),
                                         int(spec.get('channels', 96)),
                                         int(spec.get('branches', 2)), int(spec.get('depth', 3)))
            self.vocoder.load_state_dict(state)
            self.vocoder.to(self.device)
            self.vocoder.eval()
        self.mel_weight = float(cfg.get('mel_weight', 1.0))
        self.len_weight = float(cfg.get('len_weight', 0.1))
        self.history = list(ckpt.get('history') or [])
        self.last_train_summary = dict(ckpt.get('summary') or {})
        if ckpt.get('ema_state'):
            import copy
            self.ema = copy.deepcopy(model)
            self.ema.load_state_dict(ckpt['ema_state'])
            self.ema.eval()
        return self.config

    def export_pt2(self, out: str, dynamic: bool = True, max_frames: Optional[int] = None
                   ) -> dict[str, Any]:
        '''Export the voice as a ``torch.export`` program (2.30): ``mel = module(tokens)``.

        `tokens` is ``(batch, length)``; the output is the normalised log-mel
        ``(batch, max_frames, n_mels)``, padded to the static `max_frames` (a program
        cannot count its own frames - the metadata records the number, the caller trims
        to the frames its use needs). Batch and length are dynamic unless `dynamic` is
        False. The metadata inside the file (:data:`auralite.export.PT2_METADATA_FILE`)
        holds the config, the characters and the vocoder's file name: a run with a
        learned vocoder writes ``<name>.vocoder.pt2`` beside it (``wav = module(mel)``,
        ``frames * hop`` samples). Load with :func:`load_audio_pt2` or, without AuraLite,
        ``torch.export.load(path).module()``.
        '''
        export_api = getattr(torch, 'export', None)
        if export_api is None or not hasattr(export_api, 'export'):
            raise RuntimeError(f'.pt2 export needs torch.export (PyTorch >= 2.1); this is '
                               f'torch {torch.__version__}.')
        if self.model is None or self.vocab is None:
            raise RuntimeError('Nothing to export: no model in memory.')
        from auralite.export import PT2_METADATA_FILE
        cfg = self.config
        if max_frames is None:
            max_frames = min(4000, int(float(cfg['max_seconds']) * int(cfg['sample_rate'])
                                       / max(1, int(cfg['hop']))) + 1)
        net = self._net().to(self.device).eval()
        wrapper = _MelExportWrapper(net, int(max_frames)).eval()
        # dynamic export: an example of 2 in both dims (torch.export specialises
        # size-1 dims to constants); static: the one-utterance program
        example = torch.randint(4, max(5, len(self.vocab)),
                                (2, 8) if dynamic else (1, 8), device=self.device)
        dynamic_shapes = None
        if dynamic:
            from torch.export import Dim
            dynamic_shapes = {'tokens': {0: Dim('batch', min=1),
                                         1: Dim('length', min=2, max=16384)}}
        with torch.no_grad():
            program = torch.export.export(wrapper, (example,), dynamic_shapes=dynamic_shapes)
        try:
            from auralite import __version__
        except Exception:                        # pragma: no cover - partial installs
            __version__ = 'unknown'
        vocoder_out = None
        vocoder = self.vocoder
        if vocoder is not None:
            vocoder_out = os.path.splitext(out)[0] + '.vocoder.pt2'
        meta: dict[str, Any] = {'format': 'auralite-audio-pt2',
                                'auralite_version': __version__,
                                'config': {k: cfg.get(k) for k in
                                           ('sample_rate', 'n_fft', 'hop', 'n_mels',
                                            'fmin', 'fmax')},
                                'chars': list(self.vocab.chars),
                                'vocab_size': len(self.vocab),
                                'phone_style': self.vocab.style,
                                'max_frames': int(max_frames),
                                'inputs': {'tokens': ['batch', 'length']},
                                'outputs': {'mel': ['batch', 'max_frames', 'n_mels']},
                                'vocoder': (os.path.basename(vocoder_out)
                                            if vocoder_out else None)}
        torch.export.save(program, out, extra_files={PT2_METADATA_FILE: json.dumps(meta)})
        if vocoder_out is not None and vocoder is not None:
            vwrap = _VocoderExportWrapper(vocoder.to(self.device).eval()).eval()
            vexample = torch.zeros(2, int(cfg['n_mels']), 8, device=self.device)
            vshapes = ({'mel': {2: Dim('frames', min=1)}} if dynamic else None)
            with torch.no_grad():
                vprogram = torch.export.export(vwrap, (vexample,), dynamic_shapes=vshapes)
            torch.export.save(vprogram, vocoder_out,
                              extra_files={PT2_METADATA_FILE: json.dumps({
                                  'format': 'auralite-audio-vocoder-pt2',
                                  'auralite_version': __version__,
                                  'hop': int(cfg['hop']), 'n_mels': int(cfg['n_mels']),
                                  'inputs': {'mel': ['batch', 'n_mels', 'frames']},
                                  'outputs': {'wav': ['batch', 'frames * hop']}})})
        return {'path': out, 'vocoder': vocoder_out, 'max_frames': int(max_frames),
                'dynamic': bool(dynamic)}

    def quantize_int8(self) -> Any:
        '''2.30: dynamically INT8-quantize the mel model for faster inference - the
        text engine's dynamic INT8 backend over this model's linear layers.

        Inference-only, like every dynamic quantization: quantize a voice in memory
        and speak (the server does it at load with ``AURALITE_CPU_INT8=1``); save the
        checkpoint *before* quantizing - a quantized state dict does not load into
        the float model. Returns the :class:`~auralite.quantization.QuantResult` of
        the measurement; the learned vocoder is convolutions and stays as it is.
        '''
        if self.model is None:
            raise RuntimeError('No model in memory: train or load one first.')
        from auralite.quantization import (BitWidth, QuantConfig, QuantizationEngine,
                                           QuantMethod)
        model, result = QuantizationEngine().quantize(
            self.model, QuantConfig(method=QuantMethod.DYNAMIC, bits=BitWidth.INT8),
            device=self.device)
        if getattr(result, 'errors', None):
            raise RuntimeError('; '.join(result.errors))
        self.model = model
        self.ema = None                    # the EMA copy is the float model
        # the stock PyTorch MHA fastpath reads the linear layers' weights as
        # attributes and a dynamic-quantized layer has none (its weight is a
        # method): the standard forward path is the one a quantized model walks
        torch.backends.mha.set_fastpath_enabled(False)
        return result

    def enable_lora(self, rank: int = 8, targets: Sequence[str] = ("attn", "ffn"),
                    alpha: float | None = None, rslora: bool = False) -> int:
        '''2.30: low-rank adapters over the frozen voice - fine-tune a speaker, a style
        or a domain on a few clips without touching the base (LoRA, Hu et al., 2021).
        Returns the number of adapted layers (:meth:`AudioTTS.enable_lora`).'''
        if self.model is None:
            raise RuntimeError('No model in memory: train or load one first.')
        return self.model.enable_lora(rank, targets, alpha=alpha, rslora=rslora)

    def merge_lora(self) -> int:
        '''2.30: fold the adapters into the voice and return to a plain model: the
        merged checkpoint needs nothing special to load. The EMA copy of the adapters'
        training is dropped with them (the merged weights are the model). Returns the
        merged count.'''
        if self.model is None:
            raise RuntimeError('No model in memory: train or load one first.')
        if not self.model.lora_rank:
            raise RuntimeError('No LoRA adapters on this model.')
        merged = self.model.merge_lora()
        self.ema = None
        return merged

    def save_adapter(self, path: str) -> None:
        '''2.30: save the LoRA adapter alone - a small file that travels beside the
        base model it was trained on and says which layers it adapts.'''
        if self.model is None or self.vocab is None or not self.model.lora_rank:
            raise RuntimeError('No LoRA adapters on this model: train with LoRA first.')
        torch.save({'format': 'auralite-audio-lora-v1',
                    'lora_config': dict(self.model.lora_config),
                    'chars': list(self.vocab.chars),
                    'speakers': list(self.config.get('speakers') or []),
                    'state': dict(self.model.lora_state())}, path)

    def load_adapter(self, path: str) -> dict[str, Any]:
        '''2.30: put the adapter of `path` onto the model in memory. The base must be
        the voice the adapter was trained on - the characters must match - and the
        adapter's own targets decide the layers. Returns its config.'''
        if self.model is None or self.vocab is None:
            raise RuntimeError('No model in memory: train or load one first.')
        from auralite.engine.safe_io import safe_torch_load
        ckpt = safe_torch_load(path, map_location='cpu')
        if not isinstance(ckpt, dict) or ckpt.get('format') != 'auralite-audio-lora-v1':
            raise ValueError('Not an AuraLite audio LoRA adapter.')
        if list(ckpt.get('chars') or []) != list(self.vocab.chars):
            raise ValueError('the adapter was trained on another vocabulary: it does '
                             'not fit this model')
        config = dict(ckpt.get('lora_config') or {})
        if not self.model.lora_rank:
            self.model.enable_lora(int(config.get('rank') or 8),
                                   tuple(config.get('targets') or ("attn", "ffn")),
                                   alpha=config.get('alpha'),
                                   rslora=bool(config.get('rslora')))
        result = self.model.load_state_dict(dict(ckpt.get('state') or {}), strict=False)
        left = [k for k in result.missing_keys if '.lora.' in k]
        if result.unexpected_keys or left:
            raise ValueError('the adapter does not fit this model (it adapts other '
                             'layers than this model has)')
        return config

    def count_parameters(self) -> int:
        return self.model.count_parameters() if self.model is not None else 0

    def describe(self) -> dict[str, Any]:
        """What is in memory, as a dictionary a report, a CLI line or a window can print.

        2.29: the parameters, the vocabulary size and its conversion, the sample rate, the
        mel bands, the width and depth, the rate of speech the training set implies
        (characters per second of audio) and, when the checkpoint kept it, the history. A
        voice whose ``chars_per_second`` is far from a text's will speak it at the wrong
        speed - that number is the one to look at first.
        """
        cfg = self.config
        out: dict[str, Any] = {
            'parameters': self.count_parameters(),
            'vocabulary': len(self.vocab) if self.vocab is not None else 0,
            'phone_style': self.vocab.style if self.vocab is not None else cfg.get('phone_style'),
            'sample_rate': cfg.get('sample_rate'), 'n_mels': cfg.get('n_mels'),
            'd_model': cfg.get('d_model'), 'n_layers': cfg.get('n_layers'),
            'n_heads': cfg.get('n_heads'),
            # 2.30: what turns the spectrogram into sound, and what the voice does with it
            'vocoder': 'neural' if self.vocoder is not None else 'griffin',
            'prosody': bool(getattr(self.model, 'prosody', False)),
            'speakers': list(self.config.get('speakers') or []),
            'lora': int(getattr(self.model, 'lora_rank', 0) or 0),
            'chars_per_second': (self.last_train_summary or {}).get('chars_per_second'),
            'audio_seconds': (self.last_train_summary or {}).get('audio_seconds'),
        }
        if self.vocoder is not None:
            out['vocoder_parameters'] = self.vocoder.count_parameters()
        history = [r for r in self.history if r.get('seconds')]
        if history:
            out['seconds_trained'] = round(sum(r['seconds'] for r in history), 1)
            out['epochs_run'] = len(self.history)
        summary = self.last_train_summary or {}
        if summary.get('clips'):
            out['clips'] = summary['clips']
        return out


# ======================================================================
#  Comparing voices (2.30)
# ======================================================================
def compare_voices(paths: Sequence[str], folder: str, max_clips: int = 32,
                   iterations: Optional[int] = None) -> dict[str, Any]:
    '''How several checkpoints speak one folder (2.30): every voice measured with
    :meth:`AudioTTSEngine.evaluate` (``audio=True``) - the mel numbers and what is
    heard, the pitch included - and grouped by model. Returns ``{"models": [...]}``;
    :func:`format_voice_comparison` draws the table of it.
    '''
    rows: list[dict[str, Any]] = []
    for path in paths:
        engine = AudioTTSEngine()
        try:
            engine.load_model(path)
        except (ValueError, RuntimeError) as err:
            raise ValueError(f'{path}: {err}') from err
        scores = engine.evaluate(folder, max_clips=max_clips, audio=True,
                                 iterations=iterations)
        rows.append({'model': os.path.abspath(str(path)),
                     'speakers': list(engine.config.get('speakers') or []),
                     'vocoder': 'neural' if engine.vocoder is not None else 'griffin',
                     **scores})
    return {'models': rows}


def format_voice_comparison(result: dict) -> str:
    '''The comparison of :func:`compare_voices` as a table (2.30): one row per model,
    the numbers the ear cares about to the right.'''
    rows = list(result.get('models') or [])
    header = ('model', 'mel L1', 'len err', 'LSD dB', 'SNR dB', 'F0 st', 'V/UV', 'clips')

    def line(cells: Sequence[str]) -> str:
        return '  '.join(str(c).ljust(width[i]) for i, c in enumerate(cells))

    def cells(row: dict) -> tuple:
        snr = row.get('audio_snr_db')
        corr = row.get('audio_f0_corr')
        return (os.path.basename(str(row.get('model') or '')),
                f"{row.get('mel_l1', 0.0):.3f}",
                f"{100.0 * float(row.get('length_error') or 0.0):.1f}%",
                f"{row.get('audio_lsd_db', float('nan')):.1f}",
                ('inf' if snr == float('inf') else f"{snr:.1f}") if snr is not None else '-',
                (f"{row.get('audio_f0_rmse_semitones', 0.0):.1f}" +
                 (f"/{corr:.2f}" if corr is not None else '')),
                f"{100.0 * float(row.get('audio_vuv_error') or 0.0):.0f}%"
                if row.get('audio_vuv_error') is not None else '-',
                str(int(row.get('clips') or 0)))

    body = [cells(row) for row in rows]
    width = [max(len(str(c[i])) for c in [header, *body]) for i in range(len(header))]
    out = [line(header), line(tuple('-' * w for w in width))]
    out.extend(line(cells_row) for cells_row in body)
    return '\n'.join(out)
