"""AuraLite audio vocoder: a small learned mel-to-waveform net, trained from scratch (2.30).

The voice model of :mod:`auralite.audio_engine` predicts a mel spectrogram; a waveform
comes out of it either through Griffin-Lim (no parameters, phase estimated by iteration)
or through this module: a small convolutional net fitted to the *same* clips as the voice
model with the multi-resolution STFT loss of :mod:`auralite.audio_dsp`. A learned vocoder
is where most of what a listener calls "metallic" about Griffin-Lim goes away - it knows
what speech at this sample rate sounds like instead of guessing the phase.

Design (a HiFi-GAN with the transposed convolutions and the adversarial training left out):

* the log-mel ``(n_mels, frames)`` is raised to the waveform rate by one linear
  interpolation and a convolution per upsampling stage (the stages' factors multiply to
  ``hop``, so the output is exactly ``frames * hop`` samples for any supported hop);
* the features pass through parallel branches of dilated residual convolutions with
  different dilation ranges (HiFi-GAN's multi-receptive-field fusion, in its simplest
  form); their outputs are averaged and added back to the features;
* a final convolution and ``tanh`` give ``[-1, 1]`` samples.

The net consumes the **real log-mel** - the same values :func:`auralite.audio_dsp.
mel_to_wav` takes - so it is a drop-in replacement for the Griffin-Lim path.

Only torch, no pretrained weights and no extra packages - the same contract as the rest
of the audio engine. ``train_vocoder`` fits a :class:`NeuralVocoder` to a folder's clips
and reports its loss per epoch; ``AudioTTSEngine`` calls it as the last stage of a run
whose ``vocoder`` parameter is ``"neural"``, and speaks through the trained net.
"""
from __future__ import annotations

import math
import random
import time
from typing import Any, Callable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from auralite.audio_dsp import clean_clip, log_mel, multi_resolution_stft_loss, read_audio

__all__ = ["VOCODER_FORMAT", "NeuralVocoder", "train_vocoder", "upsample_factors"]

#: What a saved vocoder says it is (stored in the audio checkpoint's ``vocoder_spec``).
VOCODER_FORMAT = "auralite-audio-vocoder-v1"

#: The stage factors a ``hop`` is split into: 8s first, then 4s, then 2s. Every hop of
#: the presets (64, 128, 256) and every power of two in the validated range works; a hop
#: with an odd factor (5, 3, ...) has no exact integer split and is refused.
_FACTORS = (8, 4, 2)


def upsample_factors(hop: int) -> tuple[int, ...]:
    """Split ``hop`` into upsampling stage factors whose product is exactly ``hop``.

    Raises ``ValueError`` for a hop that is not a product of 8s, 4s and 2s - the
    interpolation of every stage multiplies the frame count by one factor, and a
    leftover odd factor cannot be an integer multiplication.
    """
    factors: list[int] = []
    rest = int(hop)
    if rest < 1:
        raise ValueError(f"hop must be >= 1, got {hop}")
    for f in _FACTORS:
        while rest % f == 0:
            factors.append(f)
            rest //= f
    if rest != 1:
        raise ValueError(
            f"hop must be a product of the factors 8, 4 and 2 for the neural vocoder, "
            f"got hop={hop}")
    return tuple(factors)


class _DilatedBlock(nn.Module):
    """One residual dilated convolution: ``x + act(conv(x))`` at a fixed dilation."""

    def __init__(self, channels: int, kernel: int, dilation: int):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel,
                              dilation=dilation, padding=dilation * (kernel // 2))
        self.act = nn.LeakyReLU(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.act(self.conv(x))


class NeuralVocoder(nn.Module):
    """Log-mel ``(B, n_mels, frames)`` -> waveform ``(B, frames * hop)`` in ``[-1, 1]``.

    The stages of :func:`upsample_factors` interpolate and convolve the features up to the
    waveform rate, ``branches`` parallel stacks of ``depth`` dilated residual convolutions
    see them at different dilation ranges (kernel 3, dilations 1, 3, 9, ...), and the
    average of the branches is added back before the final ``tanh``. ``spec`` is what a
    checkpoint needs to rebuild the net (:data:`VOCODER_FORMAT` included).
    """

    def __init__(self, n_mels: int, hop: int, channels: int = 96,
                 branches: int = 2, depth: int = 3):
        super().__init__()
        factors = upsample_factors(hop)
        self.n_mels, self.hop = int(n_mels), int(hop)
        self.spec: dict[str, Any] = dict(format=VOCODER_FORMAT, n_mels=int(n_mels),
                                         hop=int(hop), channels=int(channels),
                                         branches=int(branches), depth=int(depth))
        self.in_conv = nn.Conv1d(int(n_mels), int(channels), 7, padding=3)
        ups: list[nn.Module] = []
        ch = int(channels)
        for _ in factors:
            nxt = max(16, ch // 2)
            ups.append(nn.Conv1d(ch, nxt, 3, padding=1))
            ch = nxt
        self.ups = nn.ModuleList(ups)
        self.factors = factors
        self.branches = nn.ModuleList(
            [nn.ModuleList([_DilatedBlock(ch, 3, 3 ** i) for i in range(int(depth))])
             for _ in range(int(branches))])
        self.out_conv = nn.Conv1d(ch, 1, 7, padding=3)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        if mel.dim() == 2:
            mel = mel.unsqueeze(0)
        x = F.leaky_relu(self.in_conv(mel), 0.1)
        for conv, factor in zip(self.ups, self.factors, strict=True):
            x = F.interpolate(x, scale_factor=int(factor), mode="linear", align_corners=False)
            x = F.leaky_relu(conv(x), 0.1)
        fused = x.new_zeros(x.shape)
        for blocks in self.branches:
            branch = x
            for block in blocks:
                branch = block(branch)
            fused = fused + branch
        fused = fused / max(1, len(self.branches))
        return torch.tanh(self.out_conv(x + fused)).squeeze(1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ======================================================================
#  Training the vocoder on the voice model's own clips
# ======================================================================
def _clip_tensors(path: str, cfg: dict, device: torch.device
                  ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """``(mel, wav)`` of one clip: the real log-mel and the waveform padded or cut to
    ``frames * hop`` samples, so the two sides of the loss are aligned frame by frame.
    The clip is cleaned (2.30: silence trimmed, loudness levelled) exactly as the voice
    model's dataset cleans it, so the two models hear the same recording."""
    rate = int(cfg["sample_rate"])
    hop, n_fft = int(cfg["hop"]), int(cfg["n_fft"])
    try:
        wav, _ = read_audio(path, rate)
    except Exception:                       # an unreadable clip is not a reason to fail
        return None
    wav = clean_clip(wav, rate, float(cfg.get("trim_silence_db") or 0.0),
                     float(cfg.get("loudness_dbfs") or 0.0))
    wav = wav[:int(float(cfg["max_seconds"]) * rate)]
    if wav.numel() < 2 * n_fft:
        return None
    mel = log_mel(wav, rate, n_fft, hop, int(cfg["n_mels"]),
                  float(cfg.get("fmin") or 0.0), float(cfg.get("fmax") or 0.0))
    frames = mel.shape[-1]
    # frames * hop is one hop longer than the clip: pad it out (or cut it, on the
    # defensive) so the two sides of the loss are aligned frame by frame
    wav = F.pad(wav, (0, frames * hop - wav.numel()))
    return mel.to(device), wav.to(device)


def train_vocoder(model: NeuralVocoder, pairs: Sequence[tuple[str, ...]], cfg: dict,
                  *, device: torch.device | str = "cpu",
                  on_batch: Optional[Callable[[int, int, float], None]] = None,
                  should_stop: Optional[Callable[[], bool]] = None,
                  progress_every: float = 0.5) -> dict[str, Any]:
    """Fit ``model`` to the clips of ``pairs`` (``(path, ...)``; only the path is read).

    Every clip is read as a waveform and a log-mel (the same front-end as the voice
    model) and the loss is :func:`auralite.audio_dsp.multi_resolution_stft_loss` between
    the vocoder's waveform and the recording. Clips that cannot be read are skipped, as
    in the voice training. ``on_batch(done, total, loss)`` reports progress at most every
    ``progress_every`` seconds; ``should_stop()`` checked between batches ends the run
    and keeps the weights trained so far.

    Returns ``{"losses": [...one per epoch...], "epochs_run": n, "stopped": bool}``.
    """
    epochs = max(1, int(cfg.get("vocoder_epochs", 10)))
    lr = float(cfg.get("vocoder_lr", 1e-3))
    batch_size = max(1, int(cfg.get("vocoder_batch_size", 4)))
    grad_clip = float(cfg.get("grad_clip", 1.0))
    seed = int(cfg.get("seed", 0))
    model.to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    order = [p[0] for p in pairs]           # the clip paths (the text is unused)
    losses: list[float] = []
    stopped = False
    t0, last = time.time(), 0.0
    done_total = epochs * max(1, math.ceil(len(order) / batch_size))
    step = 0
    for _epoch in range(epochs):
        if stopped:
            break
        rng.shuffle(order)
        running, seen = 0.0, 0
        for start in range(0, len(order), batch_size):
            if should_stop is not None and should_stop():
                stopped = True
                break
            chunk = order[start:start + batch_size]
            loss: Optional[torch.Tensor] = None
            ok = 0
            opt.zero_grad(set_to_none=True)
            for path in chunk:
                tensors = _clip_tensors(path, cfg, device)
                if tensors is None:
                    continue
                mel, wav = tensors
                pred = model(mel)[0]
                one = multi_resolution_stft_loss(pred, wav)
                loss = one if loss is None else loss + one
                ok += 1
            if loss is None or ok == 0:
                continue
            (loss / ok).backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            running += float(loss.detach()) / ok
            seen += 1
            step += 1
            now = time.time()
            if on_batch is not None and (now - last >= progress_every or step >= done_total):
                last = now
                on_batch(step, done_total, running / max(1, seen))
        if seen:
            losses.append(running / seen)
            if on_batch is not None:
                on_batch(min(step, done_total), done_total, losses[-1])
    model.eval()
    return {"losses": losses, "epochs_run": len(losses), "stopped": stopped}
