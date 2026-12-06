"""AuraLite audio engine: a text-to-speech model trained from scratch on a folder of WAV files.

The folder holds ``*.wav`` clips and their transcripts: either ``metadata.csv`` /
``metadata.txt`` (one ``name|text`` line per clip, as in LJSpeech) or a ``.txt`` file with the
same name next to each clip. Only the standard library and torch are used (see audio_dsp).
"""
from __future__ import annotations

import math
import os
import random
import time
from typing import Any, Callable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from auralite.audio_dsp import AUDIO_EXTENSIONS, log_mel, mel_to_wav, read_wav, write_wav

__all__ = ["AUDIO_PRESETS", "CHECKPOINT_FORMAT", "SAMPLE_RATES", "scan_audio_folder",
           "validate_audio_params"]

CHECKPOINT_FORMAT = "auralite-audio-tts-v1"
SAMPLE_RATES = (8000, 16000, 22050, 24000, 44100)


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


def normalize_text(text: str) -> str:
    """Lower case with single spaces: the form the character vocabulary works on."""
    return " ".join(str(text).lower().split())


class CharVocab:
    """Characters of the transcripts as ids; 0-3 are PAD, BOS, EOS and UNK."""

    def __init__(self, chars: Optional[Sequence[str]] = None):
        self.chars = list(chars or [])
        self.index = {c: i + _SPECIALS for i, c in enumerate(self.chars)}

    @classmethod
    def build(cls, texts: Sequence[str], max_size: int = 512) -> "CharVocab":
        counts: dict[str, int] = {}
        for text in texts:
            for ch in normalize_text(text):
                counts[ch] = counts.get(ch, 0) + 1
        common = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_size]
        return cls(sorted(ch for ch, _ in common))

    def __len__(self) -> int:
        return len(self.chars) + _SPECIALS

    def encode(self, text: str) -> torch.Tensor:
        ids = [BOS] + [self.index.get(ch, UNK) for ch in normalize_text(text)] + [EOS]
        return torch.tensor(ids, dtype=torch.long)


# ======================================================================
#  Dataset: clips as normalised log-mel frames and token ids
# ======================================================================
class AudioClipDataset:
    """Every readable clip of `pairs` as ``(tokens, mel)``; `mel` is ``(frames, n_mels)``.

    A clip that cannot be read, is too short or has no text is skipped; a clip longer than
    ``max_seconds`` is cut. `progress(done, total)` is called while the clips are decoded.
    """

    def __init__(self, pairs: Sequence[tuple[str, str]], vocab: CharVocab, cfg: dict,
                 progress: Optional[Callable[[int, int], None]] = None):
        self.items: list[tuple[torch.Tensor, torch.Tensor]] = []
        rate = int(cfg["sample_rate"])
        limit = int(float(cfg["max_seconds"]) * rate)
        for i, (path, text) in enumerate(pairs):
            if progress is not None:
                progress(i, len(pairs))
            try:
                wav, _ = read_wav(path, rate)
            except Exception:  # an unreadable or unsupported clip is skipped
                continue
            wav = wav[:limit]
            if wav.numel() < 2 * int(cfg["n_fft"]) or not normalize_text(text):
                continue
            mel = log_mel(wav, rate, int(cfg["n_fft"]), int(cfg["hop"]), int(cfg["n_mels"]),
                          float(cfg["fmin"]), float(cfg["fmax"]))
            self.items.append((vocab.encode(text), ((mel + MEL_SHIFT) / MEL_SCALE).T.contiguous()))
        if progress is not None:
            progress(len(pairs), len(pairs))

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
def sinusoid(positions: torch.Tensor, dim: int) -> torch.Tensor:
    '''Sinusoidal features of float positions (B, T) -> (B, T, dim).'''
    half = dim // 2
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=positions.device) / max(1, half))
    angle = positions.unsqueeze(-1).float() * freq
    out = torch.cat([angle.sin(), angle.cos()], dim=-1)
    if out.shape[-1] < dim:
        out = F.pad(out, (0, dim - out.shape[-1]))
    return out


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

    def _build(self, cfg: dict, vocab_size: int) -> AudioTTS:
        return AudioTTS(vocab_size, int(cfg['n_mels']), int(cfg['d_model']),
                        int(cfg['n_layers']), int(cfg['n_heads']), float(cfg['dropout']))

    @staticmethod
    def _loss(model: AudioTTS, batch: dict, device) -> torch.Tensor:
        b = {k: v.to(device) for k, v in batch.items()}
        pred, log_len = model(b['tokens'], b['token_mask'], b['mel_len'], b['mel'].shape[1])
        mask = b['mel_mask'].unsqueeze(-1).float()
        mel_loss = ((pred - b['mel']).abs() * mask).sum() / (mask.sum() * pred.shape[-1] + 1e-6)
        len_loss = (log_len - torch.log(b['mel_len'].float())).abs().mean()
        return mel_loss + 0.1 * len_loss

    def _eval_loss(self, model: AudioTTS, items: list, batch_size: int) -> float:
        model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(items), batch_size):
                chunk = items[i:i + batch_size]
                total += float(self._loss(model, collate_clips(chunk), self.device)) * len(chunk)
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
                [t for _, t in pairs])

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
            progress.note('build', 'Building the model')
            if not resume:
                self.model = self._build(cfg, len(vocab))
            self.vocab, self.config = vocab, cfg
            self.model.to(self.device)
            self.ema = None
            if cfg['use_ema']:
                import copy
                self.ema = copy.deepcopy(self.model)
        except _TrainingStopped as stop:
            self.last_train_summary = {'stopped_during': stop.stage}
            return []
        opt = torch.optim.AdamW(self.model.parameters(), lr=float(cfg['lr']),
                                weight_decay=float(cfg['weight_decay']))
        bs, epochs = int(cfg['batch_size']), int(cfg['epochs'])
        batches = math.ceil(len(train_items) / bs)
        losses: list[float] = []
        best, best_state, bad = float('inf'), None, 0
        stopped = False
        for epoch in range(1, epochs + 1):
            self.model.train()
            rng.shuffle(train_items)
            t0, running = time.time(), 0.0
            for b in range(batches):
                if progress.stopped():
                    stopped = True
                    break
                batch = collate_clips(train_items[b * bs:(b + 1) * bs])
                loss = self._loss(self.model, batch, self.device)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if float(cfg['grad_clip']) > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), float(cfg['grad_clip']))
                opt.step()
                if self.ema is not None:
                    with torch.no_grad():
                        decay = min(float(cfg['ema_decay']), (1 + len(losses) * batches + b) / (10 + len(losses) * batches + b))
                        for pe, pm in zip(self.ema.parameters(), self.model.parameters()):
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
                val = self._eval_loss(self.ema or self.model, val_items, bs)
            progress.send(epoch, losses[-1], val, {'phase': 'train', 'is_epoch_end': True,
                                                   **progress.batch_stage(epoch, epochs, seen, batches, time.time() - t0)})
            if stopped:
                break
            score = val if val is not None else losses[-1]
            if score < best - 1e-6:
                best, bad = score, 0
                if cfg['restore_best_weights'] and val is not None:
                    best_state = {k: v.detach().clone() for k, v in (self.ema or self.model).state_dict().items()}
            else:
                bad += 1
                if int(cfg['early_stopping_patience']) and bad >= int(cfg['early_stopping_patience']):
                    break
        if best_state is not None:
            (self.ema or self.model).load_state_dict(best_state)
        self.model.eval()
        self.last_train_summary = {'epochs_run': len(losses), 'final_loss': losses[-1] if losses else None,
                                   'best_score': None if best == float('inf') else best,
                                   'clips': len(data), 'stopped': stopped,
                                   'parameters': self.model.count_parameters()}
        return losses

    def _net(self) -> AudioTTS:
        net = self.ema or self.model
        if net is None or self.vocab is None:
            raise RuntimeError('No model in memory: train or load one first.')
        return net

    def generate_mel(self, text: str, speed: float = 1.0) -> torch.Tensor:
        '''Normalised log-mel ``(n_mels, frames)`` of `text`; `speed` > 1 is faster speech.'''
        net = self._net().to(self.device).eval()
        tokens = self.vocab.encode(text).unsqueeze(0).to(self.device)
        mask = torch.ones_like(tokens, dtype=torch.bool)
        with torch.no_grad():
            memory, log_len = net.encode(tokens, mask)
            frames = torch.exp(log_len).round().clamp(min=4, max=4000) / max(0.25, float(speed))
            frames = frames.round().long().clamp(min=4)
            mel = net.decode(memory, mask, frames, int(frames.max()))
        return mel[0].T.cpu()

    def generate(self, text: str, path: Optional[str] = None, speed: float = 1.0,
                 iterations: Optional[int] = None) -> torch.Tensor:
        '''Speak `text`: returns the waveform and, with `path`, writes it as a WAV file.'''
        if not normalize_text(text):
            raise ValueError('text is empty')
        cfg = self.config
        mel = self.generate_mel(text, speed) * MEL_SCALE - MEL_SHIFT
        wav = mel_to_wav(mel, int(cfg['sample_rate']), int(cfg['n_fft']), int(cfg['hop']),
                         float(cfg['fmin']), float(cfg['fmax']),
                         int(iterations or cfg['griffin_iters']))
        if path:
            write_wav(path, wav, int(cfg['sample_rate']))
        return wav

    def evaluate(self, folder: str, max_clips: int = 64) -> dict[str, float]:
        '''Mean mel L1 loss and the mean relative error of the predicted length on a folder.'''
        net = self._net().to(self.device).eval()
        pairs = scan_audio_folder(folder)[:max(1, int(max_clips))]
        data = AudioClipDataset(pairs, self.vocab, self.config)
        if len(data) == 0:
            raise ValueError(f'no usable clips under {folder}')
        loss = self._eval_loss(net, data.items, int(self.config['batch_size']))
        rel = 0.0
        with torch.no_grad():
            for tokens, mel in data.items:
                t = tokens.unsqueeze(0).to(self.device)
                _, log_len = net.encode(t, torch.ones_like(t, dtype=torch.bool))
                rel += abs(float(torch.exp(log_len)) - mel.shape[0]) / mel.shape[0]
        return {'mel_l1': loss, 'length_error': rel / len(data), 'clips': float(len(data))}

    def save_model(self, path: str) -> None:
        '''A checkpoint: `*.safetensors` (pickle-free, with JSON metadata) or a `.pt` file.'''
        if self.model is None or self.vocab is None:
            raise RuntimeError('Nothing to save: no model in memory.')
        state = {k: v.detach().contiguous().cpu() for k, v in self.model.state_dict().items()}
        ema = ({k: v.detach().contiguous().cpu() for k, v in self.ema.state_dict().items()}
               if self.ema is not None else None)
        if str(path).lower().endswith('.safetensors'):
            from auralite.engine.safe_io import save_safetensors_checkpoint
            tensors = {f'model.{k}': v for k, v in state.items()}
            meta: dict[str, Any] = {'format': CHECKPOINT_FORMAT, 'config': self.config,
                                    'chars': self.vocab.chars}
            if ema is not None:
                tensors.update({f'ema.{k}': v for k, v in ema.items()})
                meta['has_ema'] = True
            save_safetensors_checkpoint(path, tensors, meta, meta_key='auralite-audio')
            return
        torch.save({'format': CHECKPOINT_FORMAT, 'config': self.config,
                    'chars': self.vocab.chars, 'model_state': state, 'ema_state': ema}, path)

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
                    'ema_state': part('ema.') if raw.get('has_ema') else None}
        else:
            from auralite.engine.safe_io import safe_torch_load
            ckpt = safe_torch_load(path, map_location='cpu', allow_unsafe=allow_unsafe)
        if not isinstance(ckpt, dict) or ckpt.get('format') != CHECKPOINT_FORMAT:
            raise ValueError('Not an AuraLite audio (TTS) checkpoint.')
        cfg = dict(self.DEFAULTS)
        cfg.update(ckpt['config'])
        vocab = CharVocab(ckpt['chars'])
        model = self._build(cfg, len(vocab))
        model.load_state_dict(ckpt['model_state'])
        model.eval()
        self.config, self.vocab, self.model, self.ema = cfg, vocab, model, None
        if ckpt.get('ema_state'):
            import copy
            self.ema = copy.deepcopy(model)
            self.ema.load_state_dict(ckpt['ema_state'])
            self.ema.eval()
        return self.config

    def count_parameters(self) -> int:
        return self.model.count_parameters() if self.model is not None else 0
