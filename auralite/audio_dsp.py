'''AuraLite audio DSP: WAV files, STFT, mel spectrograms and Griffin-Lim.

Only the standard library (``wave``) and torch: no torchaudio, soundfile or librosa, as the
project keeps its dependencies short. Waveforms are mono float32 tensors in [-1, 1];
spectrograms are ``(n_mels, frames)`` log-mel tensors.
'''
from __future__ import annotations

import functools
import math
import wave

import numpy as np
import torch
import torch.nn.functional as F

__all__ = ['AUDIO_EXTENSIONS', 'griffin_lim', 'log_mel', 'mel_basis', 'mel_to_wav', 'read_wav',
           'resample', 'write_wav']

AUDIO_EXTENSIONS = ('.wav',)


def resample(wav: torch.Tensor, rate: int, target: int) -> torch.Tensor:
    '''Linear-interpolation resampling of a 1-D waveform (enough for speech at one rate).'''
    if rate == target or wav.numel() == 0:
        return wav
    size = max(1, int(round(wav.numel() * target / rate)))
    return F.interpolate(wav.view(1, 1, -1), size=size, mode='linear',
                         align_corners=False).view(-1)


def read_wav(path: str, sample_rate: int | None = None) -> tuple[torch.Tensor, int]:
    '''A PCM WAV file (8, 16, 24 or 32 bit) as a mono float32 waveform and its rate;
    resampled to `sample_rate` when given.'''
    with wave.open(path, 'rb') as f:
        channels, width, rate = f.getnchannels(), f.getsampwidth(), f.getframerate()
        raw = f.readframes(f.getnframes())
    if width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        data = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw[:len(raw) // 3 * 3], dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        ints = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        data = np.where(ints >= 1 << 23, ints - (1 << 24), ints).astype(np.float32) / 8388608.0
    elif width == 4:
        data = np.frombuffer(raw, dtype='<i4').astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f'unsupported WAV sample width: {width} bytes')
    if channels > 1:
        data = data[:len(data) // channels * channels].reshape(-1, channels).mean(axis=1)
    wav = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))
    if sample_rate and int(sample_rate) != rate:
        wav, rate = resample(wav, rate, int(sample_rate)), int(sample_rate)
    return wav, rate


def write_wav(path: str, wav: torch.Tensor, sample_rate: int) -> None:
    '''A mono 16-bit PCM WAV file from a waveform in [-1, 1] (clipped).'''
    pcm = (wav.detach().float().clamp(-1.0, 1.0).cpu().numpy() * 32767.0).astype('<i2')
    with wave.open(path, 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(int(sample_rate))
        f.writeframes(pcm.tobytes())


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


@functools.lru_cache(maxsize=8)
def mel_basis(sample_rate: int, n_fft: int, n_mels: int, fmin: float = 0.0,
              fmax: float = 0.0) -> torch.Tensor:
    '''Triangular mel filters, ``(n_mels, n_fft // 2 + 1)`` (HTK scale, area-normalised).'''
    fmax = float(fmax) or sample_rate / 2.0
    freqs = np.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)
    points = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))
    basis = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for i in range(n_mels):
        lo, mid, hi = points[i], points[i + 1], points[i + 2]
        up = (freqs - lo) / max(mid - lo, 1e-9)
        down = (hi - freqs) / max(hi - mid, 1e-9)
        basis[i] = np.maximum(0.0, np.minimum(up, down))
        basis[i] *= 2.0 / max(hi - lo, 1e-9)
    return torch.from_numpy(basis)


def log_mel(wav: torch.Tensor, sample_rate: int, n_fft: int = 1024, hop: int = 256,
            n_mels: int = 80, fmin: float = 0.0, fmax: float = 0.0) -> torch.Tensor:
    '''The natural log of the mel spectrogram of `wav`: ``(n_mels, frames)``.'''
    window = torch.hann_window(n_fft)
    spec = torch.stft(wav, n_fft, hop, n_fft, window, center=True, return_complex=True)
    mel = mel_basis(int(sample_rate), n_fft, n_mels, float(fmin), float(fmax)) @ spec.abs()
    return torch.log(mel.clamp(min=1e-5))


def griffin_lim(magnitude: torch.Tensor, n_fft: int, hop: int, iterations: int = 48,
                seed: int = 0) -> torch.Tensor:
    '''A waveform from a linear magnitude spectrogram ``(n_fft // 2 + 1, frames)``: the
    phase is found by iterating STFT and inverse STFT (Griffin-Lim); no vocoder to train.'''
    window = torch.hann_window(n_fft)
    gen = torch.Generator().manual_seed(int(seed))
    phase = torch.rand(magnitude.shape, generator=gen) * (2.0 * math.pi)
    spec = torch.polar(magnitude, phase)
    for _ in range(max(1, int(iterations))):
        wav = torch.istft(spec, n_fft, hop, n_fft, window, center=True)
        rebuilt = torch.stft(wav, n_fft, hop, n_fft, window, center=True, return_complex=True)
        frames = min(rebuilt.shape[-1], magnitude.shape[-1])
        spec = torch.polar(magnitude[:, :frames], rebuilt[:, :frames].angle())
    return torch.istft(spec, n_fft, hop, n_fft, window, center=True)


def mel_to_wav(mel: torch.Tensor, sample_rate: int, n_fft: int = 1024, hop: int = 256,
               fmin: float = 0.0, fmax: float = 0.0, iterations: int = 48) -> torch.Tensor:
    '''A waveform from a log-mel spectrogram ``(n_mels, frames)``: the mel filters are
    inverted by a pseudo-inverse, then Griffin-Lim finds the phase. Peak-normalised.'''
    basis = mel_basis(int(sample_rate), n_fft, int(mel.shape[0]), float(fmin), float(fmax))
    linear = (torch.linalg.pinv(basis) @ torch.exp(mel.float())).clamp(min=1e-8)
    wav = griffin_lim(linear, n_fft, hop, iterations)
    peak = float(wav.abs().max()) if wav.numel() else 0.0
    return wav / peak * 0.95 if peak > 0 else wav
