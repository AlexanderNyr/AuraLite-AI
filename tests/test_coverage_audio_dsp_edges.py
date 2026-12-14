"""WAV-width decoding and empty-signal guards in the standalone DSP helpers."""
from __future__ import annotations

import pytest
import torch

from auralite import audio_dsp


class FakeWave:
    def __init__(self, width, raw, channels=1, rate=8000):
        self.width, self.raw, self.channels, self.rate = width, raw, channels, rate

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def getnchannels(self):
        return self.channels

    def getsampwidth(self):
        return self.width

    def getframerate(self):
        return self.rate

    def getnframes(self):
        return len(self.raw) // self.width // self.channels

    def readframes(self, _frames):
        return self.raw


@pytest.mark.parametrize("width,raw", [
    (1, bytes([0, 128, 255])),
    (3, bytes([0, 0, 128, 255, 255, 127])),
    (4, bytes([0, 0, 0, 128, 255, 255, 255, 127])),
])
def test_read_wav_decodes_less_common_pcm_widths(monkeypatch, width, raw):
    monkeypatch.setattr(audio_dsp.wave, "open", lambda *_args, **_kwargs: FakeWave(width, raw))
    waveform, rate = audio_dsp.read_wav("mock.wav")
    assert rate == 8000 and waveform.numel() == len(raw) // width
    assert waveform.dtype == torch.float32


def test_resampling_and_quality_handle_empty_waveforms():
    empty = torch.empty(0)
    assert audio_dsp.resample(empty, 8_000, 16_000) is empty
    with pytest.raises(ValueError, match="must not be empty"):
        audio_dsp.audio_quality(empty, torch.ones(16), 8_000)
    assert audio_dsp._log_spectral_distance(torch.empty(3, 0), torch.empty(3, 2)) == 0.0


def test_read_wav_rejects_an_unsupported_sample_width(monkeypatch):
    monkeypatch.setattr(audio_dsp.wave, "open", lambda *_args, **_kwargs: FakeWave(5, b"12345"))
    with pytest.raises(ValueError, match="unsupported WAV sample width: 5 bytes"):
        audio_dsp.read_wav("mock.wav")
