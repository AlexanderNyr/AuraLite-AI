"""2.30.0: a voice run in the run library - `auralite audio-train` records like any other.

The library entry of a real CLI run: its kind and method, its settings, its curve in
``metrics.jsonl``, its result and its stop state - and the two ways not to record.
"""
import math
import os
import wave

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from auralite import cli, runs as runlib  # noqa: E402

RATE = 8000
PARAMS = ('{"epochs": 2, "max_seconds": 1.0, "n_fft": 256, "hop": 64, "n_mels": 32,'
          ' "d_model": 32, "n_layers": 1, "n_heads": 2, "batch_size": 4,'
          ' "sample_rate": 8000, "griffin_iters": 2}')


@pytest.fixture()
def folder(tmp_path):
    root = tmp_path / "clips"
    root.mkdir()
    lines = []
    for i, text in enumerate(["hello", "world", "good day", "speech test"]):
        t = np.arange(int(RATE * 0.5)) / RATE
        data = (np.sin(2 * math.pi * (200 + 30 * i) * t) * 12000).astype("<i2")
        with wave.open(str(root / f"c{i}.wav"), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            f.writeframes(data.tobytes())
        lines.append(f"c{i}|{text}")
    (root / "metadata.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(root)


@pytest.fixture()
def home(tmp_path, monkeypatch):
    root = tmp_path / "home"
    root.mkdir()
    monkeypatch.setenv("AURALITE_HOME", str(root))
    monkeypatch.delenv("AURALITE_NO_RUNS", raising=False)
    return root


def _train(folder, home, name="voice.pt", extra=()):
    model = str(home / name)
    argv = ["audio-train", "--audio", folder, "--model", model, "--params", PARAMS, *extra]
    assert cli.main(argv) == 0
    return model


def test_a_voice_run_is_recorded_like_any_training_run(folder, home):
    model = _train(folder, home, extra=["--run-name", "my voice"])
    found = runlib.list_runs()
    assert len(found) == 1
    run = found[0]
    assert run.record["kind"] == "train" and run.record["method"] == "tts"
    assert run.record["source"] == "cli" and run.record["name"] == "my voice"
    assert run.record["data"]["kind"] == "audio"
    assert run.record["data"]["paths"][0].endswith("clips")
    assert run.record["params"]["sample_rate"] == RATE
    assert run.record["hardware"]["cores"] >= 1
    assert os.path.abspath(run.record["result"]) == os.path.abspath(model)
    assert run.status == "finished"
    assert run.record["summary"]["final_loss"] is not None
    assert run.record["summary"]["clips"] == 4
    # the curve of the run survives in metrics.jsonl
    metrics = (run.folder / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    rows = [__import__("json").loads(line) for line in metrics]
    assert any("loss" in row for row in rows)
    assert any(row.get("end") for row in rows)
    described = runlib.describe_run(run)
    assert any("tts" in str(value) or "audio" in str(value) for _, value in described)


def test_a_finetune_of_a_voice_is_a_finetune(folder, home):
    model = _train(folder, home)
    assert cli.main(["audio-train", "--audio", folder, "--model", str(home / "more.pt"),
                     "--params", PARAMS, "--resume", model]) == 0
    kinds = sorted(run.record["kind"] for run in runlib.list_runs())
    assert kinds == ["finetune", "train"]


def test_no_record_and_the_env_ask_for_silence(folder, home):
    _train(folder, home, extra=["--no-record"])
    assert runlib.list_runs() == []
    os.environ["AURALITE_NO_RUNS"] = "1"
    try:
        _train(folder, home, name="other.pt")
    finally:
        del os.environ["AURALITE_NO_RUNS"]
    assert runlib.list_runs() == []


def test_the_progress_adapter_records_the_curve(folder, home):
    # the mapping the CLI wires between the audio engine and the recorder
    recorder = runlib.RunRecorder(kind="train", source="cli", method="tts",
                                  data={"paths": [folder], "kind": "audio"},
                                  params={}, files="paths")
    progress = cli._runs_progress(recorder, None)
    progress(1, 2, 1.5, None, {"phase": "setup", "stage": "decode", "stage_done": 3})
    progress(1, 2, 1.2, None, {"stage": "train", "stage_done": 1, "is_epoch_end": False})
    progress(1, 2, 1.0, 0.9, {"phase": "train", "stage": "train", "stage_done": 2,
                              "is_epoch_end": True})
    recorder.finish({"epochs_run": 2, "final_loss": 1.0}, result=None)
    rows = [__import__("json").loads(line)
            for line in (recorder.folder / "metrics.jsonl").read_text(encoding="utf-8")
            .strip().splitlines()]
    losses = [row["loss"] for row in rows if "loss" in row and not row.get("end")]
    assert losses == [1.2]
    assert any(row.get("end") and row.get("val") == 0.9 for row in rows)
