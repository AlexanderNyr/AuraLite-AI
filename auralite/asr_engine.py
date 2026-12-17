"""AuraLite ASR engine: speech-to-text trained from scratch on a folder of WAV clips (2.30).

The other half of the audio engine: the same mel front-end (:mod:`auralite.audio_dsp`)
and the same folder format, but the model *listens* - a transformer encoder over the
spectrogram trained with CTC loss (Graves et al., 2006), decoded greedily, with no
aligner and no pretrained weights. :func:`word_error_rate` and :func:`char_error_rate`
say what a transcript gets wrong - and, with a voice model, what a voice sounds like
through a listener's ears (``auralite audio-eval --asr``).

Only torch and the standard library, as everywhere in the audio engine.
"""
from __future__ import annotations

import math
import os
import time
from typing import Any, Callable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from auralite.audio_dsp import clean_clip, log_mel, read_audio
from auralite.audio_engine import (MEL_SCALE, MEL_SHIFT, SAMPLE_RATES, AudioClipDataset,
                                   CharVocab, _AudioProgress, _TrainingStopped,
                                   collate_clips, normalize_text, scan_audio_folder_ex)
from auralite.engine.layers import sinusoid

__all__ = ["ASR_PRESETS", "AudioASR", "AudioASREngine", "CHECKPOINT_FORMAT",
           "char_error_rate", "validate_asr_params", "word_error_rate"]

#: What a saved recognizer says it is.
CHECKPOINT_FORMAT = "auralite-audio-asr-v1"

#: The model sizes of ``asr-train --preset`` (2.30).
ASR_PRESETS: dict[str, dict[str, Any]] = {
    "tiny": dict(sample_rate=16000, n_fft=400, hop=160, n_mels=64, d_model=96,
                 n_layers=4, n_heads=4, batch_size=8, epochs=30),
    "small": dict(sample_rate=16000, n_fft=400, hop=160, n_mels=80, d_model=192,
                  n_layers=6, n_heads=4, batch_size=8, epochs=50),
}

#: Every setting of a run (2.30) and its default.
DEFAULT_ASR_PARAMS: dict[str, Any] = dict(
    sample_rate=16000, n_fft=400, hop=160, n_mels=64, fmin=0.0, fmax=0.0,
    max_seconds=12.0, d_model=128, n_layers=4, n_heads=4, dropout=0.1,
    epochs=30, batch_size=8, lr=1e-3, weight_decay=0.0, grad_clip=1.0,
    val_split=0.05, early_stopping_patience=0, restore_best_weights=True,
    seed=0, phone_style="lower", trim_silence_db=0.0, loudness_dbfs=0.0,
    progress_every_seconds=0.5,
)


# ======================================================================
#  How wrong a transcript is (2.30)
# ======================================================================
def _edit_distance(a: Sequence, b: Sequence) -> int:
    """The Levenshtein distance of two sequences (one row of the table at a time)."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def word_error_rate(reference: str, hypothesis: str) -> float:
    """The share of the reference's words a transcript gets wrong (2.30).

    The Levenshtein distance of the two word sequences over the number of reference
    words: 0.0 is perfect, 1.0 means nothing of the reference survived (and a longer
    hallucination can score above 1). Empty reference with a non-empty transcript is
    1.0; two empty strings are 0.0.
    """
    ref = normalize_text(reference).split()
    hyp = normalize_text(hypothesis).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return _edit_distance(ref, hyp) / len(ref)


def char_error_rate(reference: str, hypothesis: str) -> float:
    """The same over characters (2.30): the metric a small voice's WER is measured
    against, because one character wrong is one character wrong."""
    ref = normalize_text(reference).replace(" ", "")
    hyp = normalize_text(hypothesis).replace(" ", "")
    if not ref:
        return 0.0 if not hyp else 1.0
    return _edit_distance(ref, hyp) / len(ref)


# ======================================================================
#  The model: mel frames -> one character per frame (CTC)
# ======================================================================
class AudioASR(nn.Module):
    """A transformer encoder over the log-mel spectrogram, one class per frame (2.30).

    The frame count is the input length - no subsampling, so CTC can align a character
    to any frame - and class 0 is the CTC blank (the vocabulary's PAD). The encoder is
    stock ``nn.TransformerEncoder`` with sinusoidal positions, exactly as the voice
    model's encoder.
    """

    def __init__(self, vocab_size: int, n_mels: int, d_model: int = 128,
                 n_layers: int = 4, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.d_model = int(d_model)
        self.in_proj = nn.Linear(int(n_mels), d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_model * 4, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.out = nn.Linear(d_model, vocab_size)

    def forward(self, mel: torch.Tensor, mask: Optional[torch.Tensor] = None
                ) -> torch.Tensor:
        """``(batch, frames, n_mels)`` -> per-frame logits ``(batch, frames, vocab)``."""
        pos = torch.arange(mel.shape[1], device=mel.device).float().expand(mel.shape[0], -1)
        x = self.in_proj(mel) + sinusoid(pos, self.d_model)
        h = self.encoder(x, src_key_padding_mask=None if mask is None else ~mask)
        return self.out(h)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ======================================================================
#  The engine
# ======================================================================
def validate_asr_params(params: dict) -> list[str]:
    """Human-readable validation errors of an ASR run (empty == valid, 2.30)."""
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

    if params.get("sample_rate", 16000) not in SAMPLE_RATES:
        errors.append(f"sample_rate must be one of {SAMPLE_RATES}, "
                      f"got {params.get('sample_rate')!r}")
    _int("n_fft", 64, 4096)
    _int("hop", 16, 2048)
    _int("n_mels", 16, 256)
    _int("d_model", 16, 1024)
    _int("n_layers", 1, 24)
    _int("n_heads", 1, 16)
    _int("epochs", 1, 1000000)
    _int("batch_size", 1, 1024)
    n_fft, hop = params.get("n_fft", 400), params.get("hop", 160)
    if isinstance(n_fft, int) and isinstance(hop, int) and hop > n_fft:
        errors.append("hop must not exceed n_fft")
    d_model, heads = params.get("d_model", 128), params.get("n_heads", 4)
    if isinstance(d_model, int) and isinstance(heads, int) and heads > 0 and d_model % heads:
        errors.append("d_model must be divisible by n_heads")
    if not (0.0 < _number("lr", 1e-3) < 1.0):
        errors.append("lr must be in (0, 1)")
    if not (0.0 <= _number("dropout", 0.1) < 1.0):
        errors.append("dropout must be in [0, 1)")
    if not (0.0 <= _number("val_split", 0.05) <= 0.5):
        errors.append("val_split must be in [0, 0.5]")
    if _number("grad_clip", 1.0) < 0:
        errors.append("grad_clip must be >= 0 (0 = off)")
    return errors


class AudioASREngine:
    """Train, save and run a from-scratch recognizer (2.30).

    The folder is the voice engine's (clips and transcripts, the speakers' sub-folders
    included - only the text is learned); the checkpoint is ``.pt`` or ``.safetensors``
    like every other AuraLite model.
    """

    DEFAULTS: dict[str, Any] = dict(DEFAULT_ASR_PARAMS)

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[AudioASR] = None
        self.vocab: Optional[CharVocab] = None
        self.config: dict[str, Any] = dict(self.DEFAULTS)
        self.history: list[dict[str, Any]] = []
        self.last_train_summary: dict[str, Any] = {}

    def _build(self, cfg: dict, vocab_size: int) -> AudioASR:
        return AudioASR(vocab_size, int(cfg["n_mels"]), int(cfg["d_model"]),
                        int(cfg["n_layers"]), int(cfg["n_heads"]), float(cfg["dropout"]))

    @staticmethod
    def _loss(model: AudioASR, batch: dict, device) -> torch.Tensor:
        """The CTC loss of one batch: the frames say which character was spoken when."""
        b = {k: v.to(device) for k, v in batch.items()}
        logits = model(b["mel"], b["mel_mask"])
        log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)     # (T, B, V)
        targets, lengths = [], []
        for row in b["tokens"]:
            kept = row[(row != 0) & (row != 1) & (row != 2)]           # no PAD/BOS/EOS
            targets.append(kept)
            lengths.append(int(kept.numel()))
        flat = torch.cat(targets) if targets else torch.zeros(0, dtype=torch.long,
                                                              device=device)
        return F.ctc_loss(log_probs, flat, b["mel_len"],
                          torch.tensor(lengths, device=device),
                          blank=0, zero_infinity=True)

    def train(self, folder: str, params: dict, progress_callback: Optional[Callable] = None,
              stop_event=None) -> list[float]:
        """Train on `folder` (2.30); returns the loss of every epoch. A stop request
        ends the run after the current batch and keeps the weights trained so far."""
        cfg = dict(self.DEFAULTS)
        cfg.update({k: v for k, v in params.items() if v is not None})
        errors = validate_asr_params(cfg)
        if errors:
            raise ValueError("; ".join(errors))
        cfg["prosody"] = False            # the dataset only needs the mel and the text
        progress = _AudioProgress(progress_callback, int(cfg["epochs"]),
                                  float(cfg["progress_every_seconds"]), stop_event)
        self.last_train_summary = {}
        try:
            pairs = scan_audio_folder_ex(folder)
            if not pairs:
                raise ValueError(f"no clips with transcripts under {folder}")
            vocab = CharVocab.build([t for _, t, _ in pairs], style=str(cfg["phone_style"]))
            if len(vocab) <= 4:
                raise ValueError("the transcripts have no characters to learn")

            def decoded(done: int, total: int) -> None:
                progress.check("decode")
                progress.count("decode", "Decoding clips", done, total, "clips")

            data = AudioClipDataset(pairs, vocab, cfg, progress=decoded)
            if len(data) == 0:
                raise ValueError("no clip could be read (is it a PCM WAV, long enough?)")
            progress.check("build")
            torch.manual_seed(int(cfg["seed"]))
            import random
            rng = random.Random(int(cfg["seed"]))
            items = list(data.items)
            rng.shuffle(items)
            n_val = int(len(items) * float(cfg["val_split"]))
            val_items, train_items = items[:n_val], items[n_val:] or items
            progress.note("build", "Building the model")
            self.model = self._build(cfg, len(vocab))
            self.vocab, self.config = vocab, cfg
            self.history = []
            net = self.model.to(self.device)
        except _TrainingStopped as stop:
            self.last_train_summary = {"stopped_during": stop.stage}
            return []
        opt = torch.optim.AdamW(net.parameters(), lr=float(cfg["lr"]),
                                weight_decay=float(cfg["weight_decay"]))
        bs, epochs = int(cfg["batch_size"]), int(cfg["epochs"])
        batches = math.ceil(len(train_items) / bs)
        losses: list[float] = []
        best, best_state, bad = float("inf"), None, 0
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
                loss = self._loss(net, batch, self.device)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if float(cfg["grad_clip"]) > 0:
                    nn.utils.clip_grad_norm_(net.parameters(), float(cfg["grad_clip"]))
                opt.step()
                running += float(loss.detach())
                progress.send(epoch, running / (b + 1), None,
                              progress.batch_stage(epoch, epochs, b + 1, batches,
                                                   time.time() - t0))
            if stopped and running == 0.0:
                break
            seen = max(1, b + (0 if stopped else 1))
            losses.append(running / seen)
            val = self._eval_loss(net, val_items, bs) if val_items else None
            self.history.append({"epoch": epoch, "loss": losses[-1], "val": val,
                                 "seconds": round(time.time() - t0, 3)})
            progress.send(epoch, losses[-1], val,
                          {"phase": "train", "is_epoch_end": True,
                           **progress.batch_stage(epoch, epochs, seen, batches,
                                                  time.time() - t0)})
            if stopped:
                break
            score = val if val is not None else losses[-1]
            if score < best - 1e-6:
                best, bad = score, 0
                if cfg["restore_best_weights"] and val is not None:
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if int(cfg["early_stopping_patience"]) and \
                        bad >= int(cfg["early_stopping_patience"]):
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self.last_train_summary = {
            "epochs_run": len(losses), "final_loss": losses[-1] if losses else None,
            "best_score": None if best == float("inf") else best,
            "clips": len(data), "stopped": stopped,
            "parameters": net.count_parameters(),
            "vocabulary": len(vocab), "history": list(self.history),
            "seconds": round(sum(r["seconds"] for r in self.history), 3)}
        return losses

    def _eval_loss(self, model: AudioASR, items: list, batch_size: int) -> float:
        model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(items), batch_size):
                chunk = items[i:i + batch_size]
                total += float(self._loss(model, collate_clips(chunk), self.device)) \
                    * len(chunk)
                n += len(chunk)
        return total / max(1, n)

    def _need_model(self) -> AudioASR:
        if self.model is None or self.vocab is None:
            raise RuntimeError("No model in memory: train or load one first.")
        return self.model

    def decode_ids(self, ids: Sequence[int]) -> str:
        """The text of CTC-collapsed ids (2.30): specials fall away, the rest joins."""
        assert self.vocab is not None
        return "".join(self.vocab.chars[i - 4] for i in ids if i >= 4)

    def transcribe(self, source) -> str:
        """What the model hears in one clip (2.30): a WAV path or a waveform tensor.

        The clip is cleaned and mel-analyzed exactly as the training data was, and the
        greedy CTC decode collapses repeats and drops the blanks.
        """
        net = self._need_model().to(self.device).eval()
        assert self.vocab is not None
        cfg = self.config
        rate = int(cfg["sample_rate"])
        if isinstance(source, (str, os.PathLike)):
            wav, _ = read_audio(str(source), rate)
        else:
            wav = source.detach().float().flatten()
        wav = clean_clip(wav, rate, float(cfg.get("trim_silence_db") or 0.0),
                         float(cfg.get("loudness_dbfs") or 0.0))
        wav = wav[:int(float(cfg["max_seconds"]) * rate)]
        if wav.numel() < 2 * int(cfg["n_fft"]):
            return ""
        mel = log_mel(wav, rate, int(cfg["n_fft"]), int(cfg["hop"]), int(cfg["n_mels"]),
                      float(cfg.get("fmin") or 0.0), float(cfg.get("fmax") or 0.0))
        mel = ((mel + MEL_SHIFT) / MEL_SCALE).T.unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = net(mel, torch.ones_like(mel[..., 0], dtype=torch.bool))
        ids = logits[0].argmax(dim=-1).tolist()
        kept: list[int] = []
        prev = None
        for i in ids:
            if i != 0 and i != prev:                # 0 is the CTC blank
                kept.append(i)
            prev = i
        return normalize_text(self.decode_ids(kept), self.vocab.style)

    def evaluate(self, folder: str, max_clips: int = 64) -> dict[str, float]:
        """How wrong the transcripts of `folder` come out (2.30): the mean **wer** and
        **cer** over up to `max_clips` clips, and the share of clips transcribed
        exactly (``exact``)."""
        net = self._need_model()
        assert self.vocab is not None
        net.eval()
        pairs = scan_audio_folder_ex(folder)[:max(1, int(max_clips))]
        if not pairs:
            raise ValueError(f"no clips with transcripts under {folder}")
        wers, cers, exact = [], [], 0
        for path, text, _speaker in pairs:
            hypothesis = self.transcribe(path)
            reference = normalize_text(text, self.vocab.style)
            wers.append(word_error_rate(reference, hypothesis))
            cers.append(char_error_rate(reference, hypothesis))
            exact += 1 if hypothesis == reference else 0
        return {"wer": sum(wers) / len(wers), "cer": sum(cers) / len(cers),
                "exact": exact / len(wers), "clips": float(len(wers))}

    def save_model(self, path: str) -> None:
        """A checkpoint (2.30): ``.safetensors`` (pickle-free) or ``.pt``."""
        if self.model is None or self.vocab is None:
            raise RuntimeError("Nothing to save: no model in memory.")
        state = {k: v.detach().contiguous().cpu()
                 for k, v in self.model.state_dict().items()}
        extra = {"checkpoint_version": 1, "vocab": self.vocab.to_dict(),
                 "history": list(self.history),
                 "summary": {k: v for k, v in self.last_train_summary.items()
                             if k != "history"}}
        if str(path).lower().endswith(".safetensors"):
            from auralite.engine.safe_io import save_safetensors_checkpoint
            meta = {"format": CHECKPOINT_FORMAT, "config": self.config,
                    "chars": self.vocab.chars, **extra}
            save_safetensors_checkpoint(
                path, {f"model.{k}": v for k, v in state.items()}, meta,
                meta_key="auralite-asr")
            return
        torch.save({"format": CHECKPOINT_FORMAT, "config": self.config,
                    "chars": self.vocab.chars, "model_state": state, **extra}, path)

    def load_model(self, path: str, allow_unsafe: bool = False) -> dict[str, Any]:
        """Load a checkpoint written by :meth:`save_model`; returns its config."""
        if str(path).lower().endswith(".safetensors"):
            from auralite.engine.safe_io import load_safetensors_checkpoint
            raw = load_safetensors_checkpoint(path, meta_key="auralite-asr")
            ckpt = {"format": raw.get("format"), "config": raw.get("config", {}),
                    "chars": raw.get("chars", []),
                    "model_state": {k[len("model."):]: v for k, v in
                                    raw.get("model_state", {}).items()
                                    if k.startswith("model.")},
                    "vocab": raw.get("vocab"), "history": raw.get("history"),
                    "summary": raw.get("summary")}
        else:
            from auralite.engine.safe_io import safe_torch_load
            ckpt = safe_torch_load(path, map_location="cpu", allow_unsafe=allow_unsafe)
        if not isinstance(ckpt, dict) or ckpt.get("format") != CHECKPOINT_FORMAT:
            raise ValueError("Not an AuraLite audio (ASR) checkpoint.")
        cfg = dict(self.DEFAULTS)
        cfg.update(ckpt["config"])
        vocab = CharVocab.from_checkpoint(ckpt["chars"], ckpt.get("vocab") or {})
        model = self._build(cfg, len(vocab))
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        self.config, self.vocab, self.model = cfg, vocab, model
        self.history = list(ckpt.get("history") or [])
        self.last_train_summary = dict(ckpt.get("summary") or {})
        return self.config

    def describe(self) -> dict[str, Any]:
        """What is in memory, as a dictionary a report or a CLI line can print (2.30)."""
        cfg = self.config
        return {
            "parameters": self.model.count_parameters() if self.model is not None else 0,
            "vocabulary": len(self.vocab) if self.vocab is not None else 0,
            "phone_style": self.vocab.style if self.vocab is not None
            else cfg.get("phone_style"),
            "sample_rate": cfg.get("sample_rate"), "n_mels": cfg.get("n_mels"),
            "d_model": cfg.get("d_model"), "n_layers": cfg.get("n_layers"),
            "n_heads": cfg.get("n_heads"),
            "epochs_run": len(self.history),
            "clips": (self.last_train_summary or {}).get("clips"),
        }
