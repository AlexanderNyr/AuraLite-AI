'''AuraLite audio DSP: WAV files, STFT, mel spectrograms and Griffin-Lim.

Only the standard library (``wave``) and torch: no torchaudio, soundfile or librosa, as the
project keeps its dependencies short. FLAC, Ogg and MP3 clips are read through the optional
``soundfile`` package (the ``[audio]`` extra) - :func:`read_audio` is the one door, a WAV
never needs it. Waveforms are mono float32 tensors in [-1, 1]; spectrograms are
``(n_mels, frames)`` log-mel tensors.

2.29: the analysis window is cached and shared by the analysis and the vocoder (phase
consistency needs the same window on both sides), ``log_mel_from_magnitude`` lets an engine
that already has a magnitude spectrogram skip a second STFT, ``mel_to_linear`` turns a
log-mel spectrogram into a magnitude one without a model, and :func:`audio_quality` measures
how close a waveform is to a reference one - the number that says whether a change to the
vocoder or to the model helped.
'''
from __future__ import annotations

import functools
import math
import wave
from typing import BinaryIO

import numpy as np
import torch
import torch.nn.functional as F

__all__ = ['AUDIO_EXTENSIONS', 'audio_quality', 'clean_clip', 'f0_metrics', 'frame_f0',
           'griffin_lim', 'log_mel', 'log_mel_from_magnitude', 'mel_basis', 'mel_to_hz',
           'mel_to_linear', 'mel_to_wav', 'multi_resolution_stft_loss', 'read_audio',
           'read_wav', 'resample', 'stft_window', 'utterance_prosody', 'write_wav']

#: The clip formats a training folder may hold (2.30): WAV through the standard library,
#: FLAC / Ogg / MP3 through the optional ``soundfile`` package (``[audio]`` extra).
AUDIO_EXTENSIONS = ('.wav', '.flac', '.ogg', '.mp3')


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


def write_wav(path: str | BinaryIO, wav: torch.Tensor, sample_rate: int) -> None:
    '''A mono 16-bit PCM WAV file from a waveform in [-1, 1] (clipped); `path` may be a
    file name or an open binary stream (2.30: the server writes its WAV into memory).'''
    pcm = (wav.detach().float().clamp(-1.0, 1.0).cpu().numpy() * 32767.0).astype('<i2')
    with wave.open(path, 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(int(sample_rate))
        f.writeframes(pcm.tobytes())


def read_audio(path: str, sample_rate: int | None = None) -> tuple[torch.Tensor, int]:
    '''Any clip a training folder may hold (2.30), as a mono float32 waveform and its rate.

    A PCM WAV goes through the standard library's :func:`read_wav`; FLAC, Ogg and MP3 go
    through the optional ``soundfile`` package (``pip install "auralite-ai[audio]"``) and
    a missing package raises a ``ValueError`` that names the extra. Multi-channel clips
    are mixed to mono, and `sample_rate` resamples on the way out.
    '''
    if str(path).lower().endswith('.wav'):
        return read_wav(path, sample_rate)
    try:
        import soundfile
    except ImportError as err:
        raise ValueError(f'{path}: reading non-WAV clips needs the [audio] extra '
                         f'(pip install "auralite-ai[audio]")') from err
    data, rate = soundfile.read(path, dtype='float32', always_2d=True)
    wav = torch.from_numpy(np.ascontiguousarray(data.mean(axis=1), dtype=np.float32))
    rate = int(rate)
    if sample_rate and int(sample_rate) != rate:
        wav, rate = resample(wav, rate, int(sample_rate)), int(sample_rate)
    return wav, rate


def clean_clip(wav: torch.Tensor, sample_rate: int, trim_silence_db: float = 0.0,
               loudness_dbfs: float = 0.0) -> torch.Tensor:
    '''The clip a trainer should see (2.30): silence trimmed, loudness levelled.

    `trim_silence_db` != 0 is the threshold in dBFS below which a 10 ms frame counts as
    silence: the leading and trailing silence is cut, with a 20 ms margin kept on each
    side (0.0 keeps the clip as it is). `loudness_dbfs` sets the RMS of the whole clip in
    dBFS (0.0 keeps it); a clip whose peak would pass 0.99 is scaled to the peak instead,
    so levelling never clips. Empty clips come back empty.
    '''
    if wav.numel() == 0:
        return wav
    out = wav.detach().float().flatten()
    if float(trim_silence_db) != 0.0:
        frame = max(1, int(sample_rate) // 100)            # 10 ms frames
        if out.numel() > frame:
            frames = out.unfold(0, frame, frame)
            loud = (20.0 * torch.log10(frames.pow(2).mean(dim=1).sqrt().clamp(min=1e-8))
                    > float(trim_silence_db))
            where = torch.where(loud)[0]
            if where.numel():
                margin = 2 * frame                          # 20 ms on each side
                first = max(0, int(where[0]) * frame - margin)
                last = min(out.numel(), int(where[-1]) * frame + frame + margin)
                out = out[first:last]
    if float(loudness_dbfs) != 0.0:
        rms = float(out.pow(2).mean().sqrt())
        if rms > 1e-8:
            gain = (10.0 ** (float(loudness_dbfs) / 20.0)) / rms
            peak = float(out.abs().max())
            if peak * gain > 0.99:
                gain = 0.99 / peak
            out = out * gain
    return out


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_to_hz(m):
    '''The Hz of a mel-scale value (the inverse of :func:`mel_basis`'s axis).'''
    return _mel_to_hz(m)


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


@functools.lru_cache(maxsize=8)
def stft_window(n_fft: int) -> torch.Tensor:
    '''The Hann window every STFT here uses (cached: it is the same table for every clip).

    2.29: analysis and vocoder must use the *same* window - Griffin-Lim's phase estimates
    are only consistent with the magnitudes when the forward and inverse STFT agree.
    '''
    return torch.hann_window(int(n_fft))


def log_mel_from_magnitude(magnitude: torch.Tensor, sample_rate: int, n_mels: int = 80,
                           fmin: float = 0.0, fmax: float = 0.0) -> torch.Tensor:
    '''The natural log of a mel spectrogram from a linear magnitude ``(freq, frames)``.

    2.29: an engine that needs the magnitude spectrogram anyway (the audio engine's mel
    loss does) takes the STFT once and projects it here, instead of transforming the same
    clip twice.
    '''
    basis = mel_basis(int(sample_rate), magnitude.shape[0] * 2 - 2, n_mels, float(fmin),
                      float(fmax))
    return torch.log((basis @ magnitude).clamp(min=1e-5))


def log_mel(wav: torch.Tensor, sample_rate: int, n_fft: int = 1024, hop: int = 256,
            n_mels: int = 80, fmin: float = 0.0, fmax: float = 0.0) -> torch.Tensor:
    '''The natural log of the mel spectrogram of `wav`: ``(n_mels, frames)``.'''
    spec = torch.stft(wav, n_fft, hop, n_fft, stft_window(n_fft), center=True,
                      return_complex=True)
    return log_mel_from_magnitude(spec.abs(), sample_rate, n_mels, fmin, fmax)


def griffin_lim(magnitude: torch.Tensor, n_fft: int, hop: int, iterations: int = 48,
                seed: int = 0, momentum: float = 0.0) -> torch.Tensor:
    '''A waveform from a linear magnitude spectrogram ``(n_fft // 2 + 1, frames)``: the
    phase is found by iterating STFT and inverse STFT (Griffin-Lim); no vocoder to train.

    2.30: ``momentum`` > 0 turns on Fast Griffin-Lim (Perraudin & Balazs, 2017): every
    iteration extrapolates past its estimate by ``momentum`` times the change since the
    previous one, which converges to a better phase in the same number of iterations.
    0.0 is the plain algorithm of 2.28-2.29.'''
    window = stft_window(n_fft)
    gen = torch.Generator().manual_seed(int(seed))
    phase = torch.rand(magnitude.shape, generator=gen) * (2.0 * math.pi)
    spec = torch.polar(magnitude, phase)
    mu, prev = max(0.0, float(momentum)), None
    for _ in range(max(1, int(iterations))):
        wav = torch.istft(spec, n_fft, hop, n_fft, window, center=True)
        if mu > 0.0 and prev is not None:
            wav = wav + mu * (wav - prev)
        prev = wav
        rebuilt = torch.stft(wav, n_fft, hop, n_fft, window, center=True, return_complex=True)
        frames = min(rebuilt.shape[-1], magnitude.shape[-1])
        spec = torch.polar(magnitude[:, :frames], rebuilt[:, :frames].angle())
    return torch.istft(spec, n_fft, hop, n_fft, window, center=True)


def mel_to_linear(mel: torch.Tensor, sample_rate: int, n_fft: int = 1024,
                  fmin: float = 0.0, fmax: float = 0.0) -> torch.Tensor:
    '''A linear magnitude spectrogram ``(n_fft // 2 + 1, frames)`` from a log-mel one.

    2.29: split out of :func:`mel_to_wav` so that the quality measure can compare two mel
    spectrograms in the linear domain as well; the mel filters are inverted by their
    pseudo-inverse (``pinv`` is computed for one model, not once per call, by the cache in
    ``mel_to_wav``).
    '''
    basis = mel_basis(int(sample_rate), n_fft, int(mel.shape[0]), float(fmin), float(fmax))
    return (torch.linalg.pinv(basis) @ torch.exp(mel.float())).clamp(min=1e-8)


def mel_to_wav(mel: torch.Tensor, sample_rate: int, n_fft: int = 1024, hop: int = 256,
               fmin: float = 0.0, fmax: float = 0.0, iterations: int = 48,
               momentum: float = 0.0) -> torch.Tensor:
    '''A waveform from a log-mel spectrogram ``(n_mels, frames)``: the mel filters are
    inverted by a pseudo-inverse, then Griffin-Lim finds the phase. Peak-normalised.
    2.30: ``momentum`` is Fast Griffin-Lim (see :func:`griffin_lim`).'''
    linear = mel_to_linear(mel, sample_rate, n_fft, fmin, fmax)
    wav = griffin_lim(linear, n_fft, hop, iterations, momentum=momentum)
    peak = float(wav.abs().max()) if wav.numel() else 0.0
    return wav / peak * 0.95 if peak > 0 else wav


def multi_resolution_stft_loss(pred: torch.Tensor, ref: torch.Tensor,
                               resolutions: tuple = ((2048, 512), (1024, 256), (512, 128))
                               ) -> torch.Tensor:
    '''How different two waveforms sound, as one differentiable scalar (2.30).

    The training loss of the neural vocoder (and any waveform-to-waveform model): for
    every ``(n_fft, hop)`` of `resolutions` the two magnitude spectrograms are compared
    by their spectral convergence (the mean absolute difference over the mean magnitude)
    and by the mean absolute difference of their logs; the mean over the resolutions is
    returned. Different windows see different artefacts - one resolution can look almost
    identical while another hears the difference. The waveforms are compared over the
    shorter of the two (a generated clip is a frame or so longer than its recording).
    '''
    total = pred.new_zeros(())
    used = 0
    for n_fft, hop in resolutions:
        if min(pred.numel(), ref.numel()) < int(n_fft):
            continue                       # too short for this window: the others count
        window = stft_window(int(n_fft))
        a = torch.stft(ref, int(n_fft), int(hop), int(n_fft), window,
                       center=True, return_complex=True).abs()
        b = torch.stft(pred, int(n_fft), int(hop), int(n_fft), window,
                       center=True, return_complex=True).abs()
        frames = min(a.shape[-1], b.shape[-1])
        a, b = a[:, :frames], b[:, :frames]
        convergence = (a - b).abs().mean() / a.mean().clamp(min=1e-8)
        logmag = (torch.log(a.clamp(min=1e-8)) - torch.log(b.clamp(min=1e-8))).abs().mean()
        total = total + convergence + logmag
        used += 1
    return total / max(1, used)


def _band_energy(magnitude: torch.Tensor, sample_rate: int, edges=(0, 300, 1000, 3000, None)
                 ) -> torch.Tensor:
    '''Energy per frequency band of a magnitude spectrogram: ``(freq, frames)`` -> ``(bands,)``.'''
    n_freq = magnitude.shape[0]
    bin_hz = (sample_rate / 2.0) / max(1, n_freq - 1)
    power = magnitude.float().pow(2).sum(dim=1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        first = int(lo / bin_hz)
        last = n_freq if hi is None else max(first, int(hi / bin_hz))
        out.append(power[first:last].sum())
    total = torch.stack(out).sum().clamp(min=1e-12)
    return torch.stack(out) / total


def _log_spectral_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    '''Log-spectral distance in dB between two magnitude spectrograms of one shape.'''
    frames = min(a.shape[-1], b.shape[-1])
    if frames == 0:
        return 0.0
    la = torch.log(a[:, :frames].float().pow(2).clamp(min=1e-8))
    lb = torch.log(b[:, :frames].float().pow(2).clamp(min=1e-8))
    return float((la - lb).pow(2).mean().sqrt() * (10.0 / math.log(10.0)))


def audio_quality(generated: torch.Tensor, reference: torch.Tensor, sample_rate: int,
                  n_fft: int = 1024, hop: int = 256, n_mels: int = 80) -> dict[str, float]:
    '''How close a generated waveform is to a reference one, without a model or a packet.

    2.29: mel L1 (the training loss, on ``(n_mels, frames)`` log-mels) says how the
    *spectrograms* compare but not what the ear gets - Griffin-Lim iterations, the window or
    a normalisation change all move the audio and leave the mel nearly untouched. The numbers
    here are computed from linear magnitude spectrograms, so they see those changes:

    * ``lsd_db`` - log-spectral distance: the RMS difference of the two log spectra, in dB
      (lower is better; 0 is identical);
    * ``band_ratio`` - the generated over the reference energy in four bands (0-300,
      300-1000, 1000-3000, 3000+ Hz): 1.0 is the same balance, above 1 is too bright;
    * ``snr_db`` - the reference energy over the energy of the difference, in dB, on the
      overlapping length (``inf`` for identical audio);
    * ``length_ratio`` - the generated length over the reference length, so a too-long or
      too-short clip shows up as well as a wrong timbre.
    '''
    if generated.numel() == 0 or reference.numel() == 0:
        raise ValueError('both waveforms must not be empty')
    gen = generated.detach().float().flatten()
    ref = reference.detach().float().flatten()
    gen_spec = torch.stft(gen, int(n_fft), int(hop), int(n_fft), stft_window(int(n_fft)),
                          center=True, return_complex=True).abs()
    ref_spec = torch.stft(ref, int(n_fft), int(hop), int(n_fft), stft_window(int(n_fft)),
                          center=True, return_complex=True).abs()
    frames = min(gen_spec.shape[-1], ref_spec.shape[-1])
    n = min(gen.numel(), ref.numel())
    diff = gen[:n] - ref[:n]
    energy = float(ref[:n].pow(2).sum())
    noise = float(diff.pow(2).sum())
    snr = float('inf') if noise <= 0.0 else (10.0 * math.log10(energy / noise) if energy > 0 else 0.0)
    mel_gen = log_mel_from_magnitude(gen_spec, sample_rate, n_mels)
    mel_ref = log_mel_from_magnitude(ref_spec, sample_rate, n_mels)
    mel_frames = min(mel_gen.shape[-1], mel_ref.shape[-1])
    bands_gen = _band_energy(gen_spec[:, :frames], sample_rate)
    bands_ref = _band_energy(ref_spec[:, :frames], sample_rate)
    return {
        'lsd_db': _log_spectral_distance(gen_spec, ref_spec),
        'snr_db': snr,
        'length_ratio': gen.numel() / max(1, ref.numel()),
        'mel_l1': float((mel_gen[:, :mel_frames] - mel_ref[:, :mel_frames]).abs().mean())
        if mel_frames else 0.0,
        'band_ratio_low': float(bands_gen[0] / bands_ref[0].clamp(min=1e-12)),
        'band_ratio_mid': float(bands_gen[1] / bands_ref[1].clamp(min=1e-12)),
        'band_ratio_high': float(bands_gen[2] / bands_ref[2].clamp(min=1e-12)),
        'band_ratio_top': float(bands_gen[3] / bands_ref[3].clamp(min=1e-12)),
    }


# ======================================================================
#  Prosody analysis (2.30): the pitch and the energy of a clip
# ======================================================================
def frame_f0(wav: torch.Tensor, sample_rate: int, n_fft: int, hop: int, fmin: float = 60.0,
             fmax: float = 500.0, threshold: float = 0.35) -> torch.Tensor:
    '''The fundamental frequency in Hz for every frame (``0.0`` where the frame is unvoiced).

    2.30: a from-scratch pitch track - no librosa or torchaudio. The waveform is cut into
    ``n_fft``-sample frames every ``hop`` samples (the mel frames of the engine), and each
    frame's pitch is the strongest periodicity of its windowed autocorrelation in the lag
    range ``[sample_rate / fmax, sample_rate / fmin]``, refined to a fraction of a sample
    by a parabolic interpolation around the peak. The peak must reach `threshold` of the
    zero-lag correlation and the frame must carry energy, or the frame counts as unvoiced -
    exactly the two rules a voiced/unvoiced decision is made of.
    '''
    signal = wav.detach().float().flatten()
    if signal.numel() < int(n_fft):
        return torch.zeros(0)
    frames = signal.unfold(0, int(n_fft), int(hop))
    spectrum = torch.fft.rfft(frames, n=2 * int(n_fft))
    ac = torch.fft.irfft(spectrum * spectrum.conj(), n=2 * int(n_fft))[:, :int(n_fft)]
    ac = ac / ac[:, :1].clamp(min=1e-8)
    lag_min = max(1, int(sample_rate / float(fmax)))
    lag_max = min(int(n_fft) - 2, int(sample_rate / float(fmin)))
    if lag_max <= lag_min:
        return torch.zeros(frames.shape[0])
    region = ac[:, lag_min:lag_max + 1]
    peak, index = region.max(dim=1)
    lag = index + lag_min
    rows = torch.arange(frames.shape[0])
    left = ac[rows, (lag - 1).clamp(min=0)]
    right = ac[rows, (lag + 1).clamp(max=ac.shape[1] - 1)]
    denom = left - 2.0 * peak + right
    safe = torch.where(denom.abs() > 1e-6, denom, torch.ones_like(denom))
    shift = torch.where(denom.abs() > 1e-6, 0.5 * (left - right) / safe,
                        torch.zeros_like(denom)).clamp(-0.5, 0.5)
    f0 = sample_rate / (lag.float() + shift).clamp(min=1.0)
    voiced = (peak >= float(threshold)) & (frames.pow(2).mean(dim=1) > 1e-8)
    return torch.where(voiced, f0, torch.zeros_like(f0))


def utterance_prosody(wav: torch.Tensor, sample_rate: int, n_fft: int, hop: int,
                      fmin: float = 60.0, fmax: float = 500.0) -> tuple[float, float]:
    '''``(pitch, energy)``: the two scalars the prosody heads learn (2.30).

    The pitch is the mean voiced F0 of :func:`frame_f0` as ``log2(mean / 100 Hz)`` -
    0.0 is a 100 Hz voice, 1.0 a 200 Hz one - clamped to ``[-3, 4]``; a clip without any
    voiced frame (or a silent one) gives 0.0. The energy is the log RMS of the whole clip,
    clamped to ``[-10, 2]``. Small numbers, stable gradients.
    '''
    f0 = frame_f0(wav, sample_rate, n_fft, hop, fmin, fmax)
    voiced = f0[f0 > 0]
    pitch = math.log2(float(voiced.mean()) / 100.0) if voiced.numel() else 0.0
    rms = float(wav.detach().float().pow(2).mean().sqrt())
    energy = math.log(rms + 1e-6)
    return max(-3.0, min(4.0, pitch)), max(-10.0, min(2.0, energy))


def f0_metrics(generated: torch.Tensor, reference: torch.Tensor, sample_rate: int,
               n_fft: int, hop: int, fmin: float = 60.0, fmax: float = 500.0
               ) -> dict[str, float]:
    '''What the voice does with the pitch (2.30), without a model or a packet: how far
    the generated F0 runs from the recording's, and how the two agree on what is voiced.

    * ``f0_rmse_semitones`` - the RMS pitch error over the frames where both waveforms
      are voiced, in semitones (0 is perfect; a clip without a voiced pair scores 0 and
      reports ``f0_pairs``: 0);
    * ``vuv_error`` - the share of frames where the two disagree on voiced/unvoiced
      (0 is perfect);
    * ``f0_corr`` - the correlation of the two log-F0 contours over the voiced pairs,
      only with three or more pairs of a varying contour.
    '''
    gen = frame_f0(generated, sample_rate, n_fft, hop, fmin, fmax)
    ref = frame_f0(reference, sample_rate, n_fft, hop, fmin, fmax)
    frames = min(gen.numel(), ref.numel())
    if frames == 0:
        return {'f0_rmse_semitones': 0.0, 'vuv_error': 0.0, 'f0_pairs': 0.0}
    gen, ref = gen[:frames], ref[:frames]
    voiced_gen, voiced_ref = gen > 0, ref > 0
    both = voiced_gen & voiced_ref
    pairs = int(both.sum())
    out: dict[str, float] = {'f0_rmse_semitones': 0.0,
                             'vuv_error': float((voiced_gen ^ voiced_ref).float().mean()),
                             'f0_pairs': float(pairs)}
    if pairs:
        semitones = 12.0 * torch.log2(gen[both] / ref[both].clamp(min=1e-6))
        out['f0_rmse_semitones'] = float(semitones.pow(2).mean().sqrt())
        if pairs >= 3:
            x, y = torch.log(gen[both]), torch.log(ref[both])
            if float(x.std()) > 0.0 and float(y.std()) > 0.0:
                out['f0_corr'] = float(torch.corrcoef(torch.stack([x, y]))[0, 1])
    return out
