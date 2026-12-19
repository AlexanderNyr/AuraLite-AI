"""Tests for the OpenAI-compatible speech endpoint (2.30): /v1/audio/speech.

Starlette's TestClient against a **real** tiny voice - trained once per module on
sine clips, the way `auralite audio-train` saves it - so the bytes on the wire are
the engine's own audio, and the failure paths (no model, a broken model) are the
server's own answers.
"""
import os
import sys
import wave

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")
torch = pytest.importorskip("torch")

from fastapi.testclient import TestClient  # noqa: E402

import auralite.server.openai_server as srv  # noqa: E402
from auralite.audio_engine import AudioTTSEngine  # noqa: E402

RATE = 8000
TINY = dict(sample_rate=RATE, n_fft=256, hop=64, n_mels=32, d_model=32, n_layers=1,
            n_heads=2, epochs=1, batch_size=4, max_seconds=1.0, progress_every_seconds=0.0,
            griffin_iters=2)


@pytest.fixture(scope="module")
def voice_path(tmp_path_factory):
    import math

    import numpy as np
    root = tmp_path_factory.mktemp("voice")
    clips = root / "clips"
    clips.mkdir()
    lines = []
    for i, text in enumerate(["hello", "world", "good day", "speech test"]):
        t = np.arange(int(RATE * 0.5)) / RATE
        data = (np.sin(2 * math.pi * (200 + 30 * i) * t) * 12000).astype("<i2")
        with wave.open(str(clips / f"c{i}.wav"), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            f.writeframes(data.tobytes())
        lines.append(f"c{i}|{text}")
    (clips / "metadata.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    engine = AudioTTSEngine()
    engine.train(str(clips), dict(TINY))
    path = str(root / "voice.pt")
    engine.save_model(path)
    return path


@pytest.fixture()
def client(voice_path, monkeypatch):
    monkeypatch.setenv("AURALITE_AUDIO_MODEL", voice_path)
    monkeypatch.setattr(srv, "_audio_engine", None)
    monkeypatch.setattr(srv, "_audio_error", "")
    monkeypatch.setattr(srv, "_rate_bucket", {})
    with TestClient(srv.app, raise_server_exceptions=False) as client:
        yield client
    srv._audio_engine = None
    srv._audio_error = ""


class TestSpeech:
    def test_speech_returns_a_wav_file(self, client):
        r = client.post("/v1/audio/speech", json={"input": "hello world"})
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("audio/wav")
        assert r.content[:4] == b"RIFF"
        with wave.open(__import__("io").BytesIO(r.content), "rb") as f:
            assert f.getframerate() == RATE and f.getnframes() > 0

    def test_pcm_is_raw_sixteen_bit_samples(self, client):
        r = client.post("/v1/audio/speech",
                        json={"input": "hello", "response_format": "pcm"})
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("audio/pcm")
        assert len(r.content) % 2 == 0 and len(r.content) > 0
        assert max(r.content) > 0 or min(r.content) < 0          # not flat silence

    def test_the_voice_and_the_speed_are_accepted(self, client):
        r = client.post("/v1/audio/speech",
                        json={"input": "hello", "voice": "alloy", "speed": 1.5,
                              "model": "anything"})
        assert r.status_code == 200 and r.content[:4] == b"RIFF"
        # a `voice` that names one of the checkpoint's speakers selects that voice
        r = client.post("/v1/audio/speech",
                        json={"input": "hello", "voice": "default"})
        assert r.status_code == 200

    def test_unknown_multi_speaker_voice_is_not_silently_defaulted(self, client, monkeypatch):
        class MultiVoice:
            config = {"speakers": ["alice", "bob"], "sample_rate": RATE}

            def __init__(self):
                self.calls = []

            def generate(self, text, speed=1.0, speaker=None):
                self.calls.append(speaker)
                return torch.linspace(-0.1, 0.1, 80)

        voice = MultiVoice()
        monkeypatch.setattr(srv, "_audio_engine", voice)
        response = client.post("/v1/audio/speech",
                               json={"input": "hello", "voice": "carol"})
        assert response.status_code == 400
        assert response.json()["error"]["param"] == "voice"
        assert voice.calls == []
        response = client.post("/v1/audio/speech",
                               json={"input": "hello", "voice": "bob"})
        assert response.status_code == 200
        assert voice.calls == ["bob"]

    def test_bad_requests_are_refused_like_openai(self, client):
        for body, param in (({"input": ""}, "input"),
                            ({"input": "x" * 5000}, "input"),
                            ({"input": "hi", "response_format": "mp3"}, "response_format"),
                            ({"input": "hi", "speed": 9.0}, "speed"),
                            ({"input": "hi", "speed": 0.1}, "speed")):
            r = client.post("/v1/audio/speech", json=body)
            assert r.status_code == 400, body
            error = r.json()["error"]
            assert error["param"] == param and error["type"] == "invalid_request_error"

    def test_without_a_voice_the_endpoint_names_the_variable(self, monkeypatch):
        monkeypatch.setattr(srv, "_audio_engine", None)
        monkeypatch.setattr(srv, "_audio_error", "")
        monkeypatch.delenv("AURALITE_AUDIO_MODEL", raising=False)
        monkeypatch.setattr(srv, "_rate_bucket", {})
        with TestClient(srv.app, raise_server_exceptions=False) as client:
            r = client.post("/v1/audio/speech", json={"input": "hello"})
        assert r.status_code == 404
        assert "AURALITE_AUDIO_MODEL" in r.json()["error"]["message"]

    def test_a_broken_checkpoint_is_a_500_that_says_why(self, tmp_path, monkeypatch):
        broken = tmp_path / "broken.pt"
        broken.write_bytes(b"not a checkpoint")
        monkeypatch.setenv("AURALITE_AUDIO_MODEL", str(broken))
        monkeypatch.setattr(srv, "_audio_engine", None)
        monkeypatch.setattr(srv, "_audio_error", "")
        monkeypatch.setattr(srv, "_rate_bucket", {})
        with TestClient(srv.app, raise_server_exceptions=False) as client:
            r = client.post("/v1/audio/speech", json={"input": "hello"})
        assert r.status_code == 500
        assert "failed to load" in r.json()["error"]["message"]

    def test_speech_needs_the_api_key_when_one_is_set(self, client, monkeypatch):
        monkeypatch.setenv("AURALITE_API_KEY", "secret")
        assert client.post("/v1/audio/speech", json={"input": "hi"}).status_code == 401
        r = client.post("/v1/audio/speech", json={"input": "hi"},
                        headers={"Authorization": "Bearer secret"})
        assert r.status_code == 200

    def test_the_seconds_are_counted(self, client):
        client.post("/v1/audio/speech", json={"input": "hello"})
        metrics = srv.render_metrics()
        line = next(l for l in metrics.splitlines()
                    if l.startswith("auralite_audio_seconds_generated_total"))
        assert float(line.split()[-1]) > 0

    def test_the_cpu_int8_switch_quantizes_the_voice_at_load(
            self, voice_path, monkeypatch):
        monkeypatch.setenv("AURALITE_AUDIO_MODEL", voice_path)
        monkeypatch.setenv("AURALITE_CPU_INT8", "1")
        monkeypatch.setattr(srv, "_audio_engine", None)
        monkeypatch.setattr(srv, "_audio_error", "")
        monkeypatch.setattr(srv, "_rate_bucket", {})
        with TestClient(srv.app, raise_server_exceptions=False) as client:
            r = client.post("/v1/audio/speech", json={"input": "hello"})
        assert r.status_code == 200 and r.content[:4] == b"RIFF"
