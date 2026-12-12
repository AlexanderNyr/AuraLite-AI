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
from typing import Any, Callable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from auralite.audio_dsp import (AUDIO_EXTENSIONS, audio_quality, log_mel, mel_to_wav, read_wav,
                                write_wav)
from auralite.engine.layers import sinusoid

__all__ = ["AUDIO_PRESETS", "CHECKPOINT_FORMAT", "SAMPLE_RATES", "normalize_text",
           "scan_audio_folder", "sinusoid", "split_text", "validate_audio_params"]

#: 2.28 created the format; 2.29 adds ``checkpoint_version`` (the vocabulary's text form and
#: the training history travel with it) - a v1 file still loads, unchanged.
CHECKPOINT_FORMAT = "auralite-audio-tts-v1"
CHECKPOINT_VERSION = 2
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


def scan_audio_folder(root: str) -> list[tuple[str, str]]:
    """``(wav path, transcript)`` pairs under `root`, sorted; a clip without a transcript is
    skipped."""
    pairs: list[tuple[str, str]] = []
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
                pairs.append((os.path.join(folder, name), text))
    return sorted(pairs)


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
    keys = ("sample_rate", "n_fft", "hop", "n_mels", "fmin", "fmax", "max_seconds", "phone_style")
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


class AudioClipDataset:
    """Every readable clip of `pairs` as ``(tokens, mel)``; `mel` is ``(frames, n_mels)``.

    A clip that cannot be read, is too short or has no text is skipped; a clip longer than
    ``max_seconds`` is cut. `progress(done, total)` is called while the clips are decoded.

    2.29: with ``cache_max_clips`` > 0 the decoded clips are stored in
    ``$AURALITE_HOME/audio_cache/<settings hash>`` and a later run with the same settings
    reads them back instead of decoding the WAVs again - the decoding stage is the slow part
    of a short run on a big folder, and a fine-tune of the same data usually differs in the
    optimization only. A file whose modification time, size or text changed is decoded again.
    The cache is a ``.pt`` of tensors, loaded with ``weights_only=True``.
    """

    def __init__(self, pairs: Sequence[tuple[str, str]], vocab: CharVocab, cfg: dict,
                 progress: Optional[Callable[[int, int], None]] = None):
        self.items: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.cache_hits = 0
        rate = int(cfg["sample_rate"])
        limit = int(float(cfg["max_seconds"]) * rate)
        cache: dict[str, tuple] = {}
        cache_folder = ""
        if int(cfg.get("cache_max_clips") or 0) > 0:
            cache_folder = _cache_dir(cfg)
            cache = self._load_cache(cache_folder)
        fresh: dict[str, tuple] = {}
        kept: set[str] = set()
        for i, (path, text) in enumerate(pairs):
            if progress is not None:
                progress(i, len(pairs))
            try:
                stat = os.stat(path)
                key = _entry_key(path, stat.st_mtime, stat.st_size, text)
            except OSError:
                continue
            entry = cache.get(key)
            if entry is not None:
                tokens, mel = entry
                fresh[key] = entry
                kept.add(key)
                self.cache_hits += 1
            else:
                try:
                    wav, _ = read_wav(path, rate)
                except Exception:            # an unreadable or unsupported clip is skipped
                    continue
                wav = wav[:limit]
                if wav.numel() < 2 * int(cfg["n_fft"]) or not normalize_text(
                        text, vocab.style):
                    continue
                mel = log_mel(wav, rate, int(cfg["n_fft"]), int(cfg["hop"]), int(cfg["n_mels"]),
                              float(cfg.get("fmin") or 0.0), float(cfg.get("fmax") or 0.0))
                tokens = vocab.encode(text)
                mel = ((mel + MEL_SHIFT) / MEL_SCALE).T.contiguous()
                fresh[key] = (tokens, mel)
            self.items.append((tokens, mel))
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

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.items[i]


def collate_clips(batch: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Pad a batch: ``tokens`` (B, L), ``mel`` (B, T, n_mels), ``mel_len`` (B,) and the
    boolean masks ``token_mask`` (B, L) and ``mel_mask`` (B, T), True where there is data."""
    size = len(batch)
    max_tokens = max(int(t.numel()) for t, _ in batch)
    max_frames = max(int(m.shape[0]) for _, m in batch)
    n_mels = int(batch[0][1].shape[1])
    tokens = torch.full((size, max_tokens), PAD, dtype=torch.long)
    mel = torch.zeros(size, max_frames, n_mels)
    mel_len = torch.zeros(size, dtype=torch.long)
    for i, (t, m) in enumerate(batch):
        tokens[i, :t.numel()] = t
        mel[i, :m.shape[0]] = m
        mel_len[i] = m.shape[0]
    token_mask = tokens != PAD
    mel_mask = torch.arange(max_frames).unsqueeze(0) < mel_len.unsqueeze(1)
    return {"tokens": tokens, "token_mask": token_mask, "mel": mel, "mel_len": mel_len,
            "mel_mask": mel_mask}


# ======================================================================
#  Acoustic model: text -> mel frames (non-autoregressive, no external aligner)
# ======================================================================
#  The frame positions are made features by `sinusoid` of auralite.engine.layers (2.29): one
#  implementation shared with the text models, imported at the top of this module.


class AudioTTS(nn.Module):
    '''A character encoder (transformer), a length predictor and a decoder whose queries are
    the frame positions: they read the encoded text by cross-attention and give mel frames.
    The decoder is told the clip length (the true one in training, the predicted one when
    generating), so the model learns the alignment itself, with no aligner or durations.'''

    def __init__(self, vocab_size: int, n_mels: int, d_model: int = 128, n_layers: int = 3,
                 n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.d_model = int(d_model)
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        enc = nn.TransformerEncoderLayer(d_model, n_heads, d_model * 4, dropout,
                                         batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, n_layers, enable_nested_tensor=False)
        self.len_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        dec = nn.TransformerDecoderLayer(d_model, n_heads, d_model * 4, dropout,
                                         batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec, n_layers)
        self.out_norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, n_mels)

    def encode(self, tokens: torch.Tensor, token_mask: torch.Tensor):
        '''(memory (B, L, D), predicted log of the frame count (B,)).'''
        pos = torch.arange(tokens.shape[1], device=tokens.device).float().expand(tokens.shape[0], -1)
        x = self.embed(tokens) * math.sqrt(self.d_model) + sinusoid(pos, self.d_model)
        memory = self.encoder(x, src_key_padding_mask=~token_mask)
        per_token = torch.exp(self.len_head(memory).squeeze(-1).clamp(max=6.0)) * token_mask
        return memory, torch.log(per_token.sum(dim=1) + 1e-3)

    def decode(self, memory: torch.Tensor, token_mask: torch.Tensor, frames: torch.Tensor,
               max_frames: int) -> torch.Tensor:
        t = torch.arange(max_frames, device=memory.device).float().expand(memory.shape[0], -1)
        rel = t / frames.clamp(min=1).unsqueeze(1).float()
        query = sinusoid(t, self.d_model) + sinusoid(rel * 100.0, self.d_model)
        h = self.decoder(query, memory, tgt_key_padding_mask=t >= frames.unsqueeze(1),
                         memory_key_padding_mask=~token_mask)
        return self.out(self.out_norm(h))

    def forward(self, tokens: torch.Tensor, token_mask: torch.Tensor, frames: torch.Tensor,
                max_frames: int):
        memory, log_len = self.encode(tokens, token_mask)
        return self.decode(memory, token_mask, frames, max_frames), log_len

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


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
              'n_layers', 'n_heads', 'dropout')


class AudioTTSEngine:
    '''Train a small text-to-speech model from scratch on a folder of WAV clips.'''

    DEFAULTS: dict[str, Any] = dict(DEFAULT_PARAMS)

    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model: Optional[AudioTTS] = None
        self.ema: Optional[AudioTTS] = None
        self.vocab: Optional[CharVocab] = None
        self.config: dict[str, Any] = dict(self.DEFAULTS)
        self.last_train_summary: dict[str, Any] = {}
        self.mel_weight = float(self.DEFAULTS['mel_weight'])     # 2.29: the loss' weights
        self.len_weight = float(self.DEFAULTS['len_weight'])
        self.cache_hits = 0
        self.history: list[dict[str, Any]] = []

    def _build(self, cfg: dict, vocab_size: int) -> AudioTTS:
        return AudioTTS(vocab_size, int(cfg['n_mels']), int(cfg['d_model']),
                        int(cfg['n_layers']), int(cfg['n_heads']), float(cfg['dropout']))

    @staticmethod
    def _loss(model: AudioTTS, batch: dict, device,
              mel_weight: float = 1.0, len_weight: float = 0.1) -> torch.Tensor:
        """The mel L1 of the predicted frames plus ``len_weight`` times the length error.

        2.29: both weights are settings (``mel_weight``, ``len_weight``); a voice whose
        length predictor is already close can spend the loss on the frames instead.
        """
        b = {k: v.to(device) for k, v in batch.items()}
        pred, log_len = model(b['tokens'], b['token_mask'], b['mel_len'], b['mel'].shape[1])
        mask = b['mel_mask'].unsqueeze(-1).float()
        mel_loss = ((pred - b['mel']).abs() * mask).sum() / (mask.sum() * pred.shape[-1] + 1e-6)
        len_loss = (log_len - torch.log(b['mel_len'].float())).abs().mean()
        return float(mel_weight) * mel_loss + float(len_weight) * len_loss

    def _eval_loss(self, model: AudioTTS, items: list, batch_size: int) -> float:
        model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(items), batch_size):
                chunk = items[i:i + batch_size]
                total += float(self._loss(model, collate_clips(chunk), self.device,
                                          self.mel_weight, self.len_weight)) * len(chunk)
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
            pairs = scan_audio_folder(folder)
            if not pairs:
                raise ValueError(f'no WAV clips with transcripts under {folder}')
            vocab = self.vocab if resume and self.vocab is not None else CharVocab.build(
                [t for _, t in pairs], style=str(cfg['phone_style']),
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
            audio_seconds = sum(int(mel.shape[0]) for _, mel in items) * float(cfg['hop']) / \
                float(cfg['sample_rate'])
            n_chars = sum(max(0, int(tokens.numel()) - 2) for tokens, _ in items)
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
        opt = torch.optim.AdamW(net.parameters(), lr=float(cfg['lr']),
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
                loss = self._loss(net, batch, self.device, self.mel_weight, self.len_weight)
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
                                   'seconds': round(sum(r['seconds'] for r in self.history), 3)}
        return losses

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

    def generate_mel(self, text: str, speed: float = 1.0) -> torch.Tensor:
        '''Normalised log-mel ``(n_mels, frames)`` of `text`; `speed` > 1 is faster speech.'''
        net = self._net().to(self.device).eval()
        tokens = self._need_model().encode(text).unsqueeze(0).to(self.device)
        mask = torch.ones_like(tokens, dtype=torch.bool)
        with torch.no_grad():
            memory, log_len = net.encode(tokens, mask)
            frames = torch.exp(log_len).round().clamp(min=4, max=4000) / max(0.25, float(speed))
            frames = frames.round().long().clamp(min=4)
            mel = net.decode(memory, mask, frames, int(frames.max()))
        return mel[0].T.cpu()

    def generate(self, text: str, path: Optional[str] = None, speed: float = 1.0,
                 iterations: Optional[int] = None, max_seconds: Optional[float] = None,
                 gap_seconds: float = 0.12) -> torch.Tensor:
        '''Speak `text`: returns the waveform and, with `path`, writes it as a WAV file.

        2.29: a text longer than ``max_seconds`` (the clip length the model was trained on;
        the setting ``max_parse_seconds`` by default) is split into pieces by
        :func:`split_text`, each spoken on its own and joined with `gap_seconds` of silence -
        the model keeps predicting lengths it has seen instead of one utterance of a minute.
        A short text is one piece, as before.
        '''
        if not normalize_text(text, self.vocab.style if self.vocab is not None else 'lower'):
            raise ValueError('text is empty')
        cfg = self.config
        rate = int(cfg['sample_rate'])
        limit = float(max_seconds if max_seconds is not None else cfg['max_parse_seconds'])
        pieces = split_text(text, limit)
        gap = torch.zeros(max(0, int(float(gap_seconds) * rate)))
        parts: list[torch.Tensor] = []
        for i, piece in enumerate(pieces):
            if i:
                parts.append(gap)
            mel = self.generate_mel(piece, speed) * MEL_SCALE - MEL_SHIFT
            parts.append(mel_to_wav(mel, rate, int(cfg['n_fft']), int(cfg['hop']),
                                    float(cfg['fmin']), float(cfg['fmax']),
                                    int(iterations or cfg['griffin_iters'])))
        wav = torch.cat(parts) if parts else torch.zeros(0)
        if wav.numel():
            # each piece is peak-normalised by mel_to_wav: one level for the whole text
            wav = wav / wav.abs().max().clamp(min=1e-8) * 0.95
        if path:
            write_wav(path, wav, rate)
        self.last_generation = {'pieces': len(pieces), 'seconds': wav.numel() / max(1, rate)}
        return wav

    def speak_to_folder(self, texts: Sequence[str], folder: str, speed: float = 1.0,
                        iterations: Optional[int] = None) -> list[str]:
        """Speak every text of `texts` into `folder` as ``0001.wav``, ``0002.wav``, …

        2.29: a batch of texts (a list of sentences, a whole document split by
        :func:`split_text`) without a loop and a WAV write of one's own; returns the files.
        """
        os.makedirs(folder, exist_ok=True)
        written: list[str] = []
        for text in texts:
            if not normalize_text(text, self.vocab.style if self.vocab is not None else 'lower'):
                continue                          # an empty line is no clip, and no number
            path = os.path.join(folder, f'{len(written) + 1:04d}.wav')
            self.generate(text, path, speed=speed, iterations=iterations)
            written.append(path)
        return written

    def evaluate(self, folder: str, max_clips: int = 64, audio: bool = False,
                 iterations: Optional[int] = None) -> dict[str, float]:
        '''Mean mel L1 loss and the mean relative error of the predicted length on a folder.

        2.29: with ``audio=True`` every clip is also spoken and compared with its recording
        (:func:`auralite.audio_dsp.audio_quality`): ``audio_lsd_db``, ``audio_snr_db`` and
        ``audio_length_ratio`` are the means. The mel numbers say how the model's
        spectrograms compare; these say what the vocoder produces - two models with the same
        mel L1 can sound different once Griffin-Lim has its say.
        '''
        net = self._net().to(self.device).eval()
        pairs = scan_audio_folder(folder)[:max(1, int(max_clips))]
        data = AudioClipDataset(pairs, self._need_model(), self.config)
        if len(data) == 0:
            raise ValueError(f'no usable clips under {folder}')
        loss = self._eval_loss(net, data.items, int(self.config['batch_size']))
        rel = 0.0
        with torch.no_grad():
            for tokens, mel in data.items:
                t = tokens.unsqueeze(0).to(self.device)
                _, log_len = net.encode(t, torch.ones_like(t, dtype=torch.bool))
                rel += abs(float(torch.exp(log_len)) - mel.shape[0]) / mel.shape[0]
        result: dict[str, float] = {'mel_l1': loss, 'length_error': rel / len(data),
                                    'clips': float(len(data))}
        if audio:
            measured = [(path, text) for path, text in pairs[:len(data)]]
            scores = []
            for path, text in measured:
                try:
                    wav, _ = read_wav(path, int(self.config['sample_rate']))
                except Exception:
                    continue
                spoken = self.generate(text, iterations=iterations)
                quality = audio_quality(spoken, wav, int(self.config['sample_rate']),
                                        int(self.config['n_fft']), int(self.config['hop']),
                                        int(self.config['n_mels']))
                scores.append(quality)
            if scores:
                for key in ('lsd_db', 'snr_db', 'length_ratio', 'mel_l1'):
                    result[f'audio_{key}'] = sum(s[key] for s in scores) / len(scores)
                result['audio_clips'] = float(len(scores))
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
        if str(path).lower().endswith('.safetensors'):
            from auralite.engine.safe_io import save_safetensors_checkpoint
            tensors = {f'model.{k}': v for k, v in state.items()}
            meta: dict[str, Any] = {'format': CHECKPOINT_FORMAT, 'config': self.config,
                                    'chars': self.vocab.chars, **extra}
            if ema is not None:
                tensors.update({f'ema.{k}': v for k, v in ema.items()})
                meta['has_ema'] = True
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
        model = self._build(cfg, len(vocab))
        model.load_state_dict(ckpt['model_state'])
        model.eval()
        self.config, self.vocab, self.model, self.ema = cfg, vocab, model, None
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
            'chars_per_second': (self.last_train_summary or {}).get('chars_per_second'),
            'audio_seconds': (self.last_train_summary or {}).get('audio_seconds'),
        }
        history = [r for r in self.history if r.get('seconds')]
        if history:
            out['seconds_trained'] = round(sum(r['seconds'] for r in history), 1)
            out['epochs_run'] = len(self.history)
        summary = self.last_train_summary or {}
        if summary.get('clips'):
            out['clips'] = summary['clips']
        return out
