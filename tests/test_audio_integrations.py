"""2.30.0: the voice where the rest of AuraLite reaches it - the agent's `speak` tool
and the dynamic INT8 quantization of a voice.

A real tiny voice behind the tool registry and behind the quantizer: the tool writes
an actual WAV, the quantizer measures and speaks, and both say what is missing when
there is nothing to work with.
"""
import math
import os
import wave

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from auralite import agent  # noqa: E402
from auralite.agent.tools import TOOL_REGISTRY, dispatch_tool, set_voice_engine  # noqa: E402
from auralite.audio_engine import AudioTTSEngine  # noqa: E402

RATE = 8000
TINY = dict(sample_rate=RATE, n_fft=256, hop=64, n_mels=32, d_model=32, n_layers=1,
            n_heads=2, epochs=1, batch_size=4, max_seconds=1.0, progress_every_seconds=0.0,
            griffin_iters=2)


@pytest.fixture(scope="module")
def voice(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("voice-agent")
    clips = tmp / "clips"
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
    return engine


class TestSpeakTool:
    def test_the_agent_can_speak_with_a_registered_voice(self, voice, tmp_path):
        set_voice_engine(voice)
        try:
            out = str(tmp_path / "hello.wav")
            result = dispatch_tool("speak", {"text": "hello world", "out": out}, None)
            assert result.success and os.path.isfile(out)
            with wave.open(out, "rb") as f:
                assert f.getframerate() == RATE and f.getnframes() > 0
        finally:
            set_voice_engine(None)

    def test_without_a_voice_the_tool_says_what_is_missing(self):
        set_voice_engine(None)
        result = dispatch_tool("speak", {"text": "hello"}, None)
        assert not result.success and "set_voice_engine" in result.error

    def test_an_empty_text_and_a_bad_path_are_errors(self, voice, tmp_path):
        set_voice_engine(voice)
        try:
            empty = dispatch_tool("speak", {"text": "   "}, None)
            assert not empty.success and "empty" in empty.error
            bad = dispatch_tool("speak", {"text": "hello",
                                          "out": str(tmp_path / "no" / "dir" / "x.wav")},
                                None)
            assert not bad.success and bad.error
        finally:
            set_voice_engine(None)

    def test_speak_is_a_registered_tool(self):
        tool = TOOL_REGISTRY["speak"]
        assert tool.name == "speak" and "text" in tool.parameters
        assert agent.set_voice_engine is set_voice_engine


class TestInt8:
    def test_a_voice_quantizes_and_still_speaks(self, voice):
        result = voice.quantize_int8()
        assert result.method == "dynamic" and result.bits == "int8"
        assert result.original_params > 0
        wav = voice.generate("hello", iterations=2)
        assert wav.numel() > 0 and bool(torch.isfinite(wav).all())

    def test_quantizing_without_a_model_is_an_error(self):
        with pytest.raises(RuntimeError, match="No model in memory"):
            AudioTTSEngine().quantize_int8()

    def test_a_failed_measurement_is_reported(self, voice, monkeypatch):
        from auralite.quantization import QuantizationEngine
        from types import SimpleNamespace

        def boom(self_, model, config, **kw):
            return model, SimpleNamespace(errors=["no kernels on this machine"],
                                          method="dynamic", bits="int8",
                                          original_params=0)

        monkeypatch.setattr(QuantizationEngine, "quantize", boom)
        with pytest.raises(RuntimeError, match="no kernels"):
            voice.quantize_int8()
