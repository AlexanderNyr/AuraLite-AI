"""Tests for the Audio tab's shared logic (auralite.studio.audiogen)."""
import pytest

pytest.importorskip("torch")

from auralite.audio_engine import AUDIO_PRESETS
from auralite.studio import audiogen
from auralite.studio.recipes import SettingsError


def test_defaults_pass_the_engine_rules():
    params = audiogen.train_params(audiogen.defaults())
    assert params["sample_rate"] == 22050 and isinstance(params["n_fft"], int)
    assert params["use_ema"] is True and params["continue_training"] is False
    assert set(params) == set(audiogen.FIELD_BY_KEY)


def test_empty_boxes_that_mean_off():
    values = audiogen.defaults()
    values.update(val_split="", early_stopping_patience="")
    params = audiogen.train_params(values)
    assert params["val_split"] == 0.0 and params["early_stopping_patience"] == 0


@pytest.mark.parametrize("key,value", [
    ("epochs", "abc"), ("lr", "fast"), ("sample_rate", "12345"), ("epochs", "0"),
    ("val_split", "0.9"),
])
def test_bad_input_raises_settings_error(key, value):
    values = audiogen.defaults()
    values[key] = value
    with pytest.raises(SettingsError):
        audiogen.train_params(values)


def test_width_must_divide_by_heads():
    values = audiogen.defaults()
    values.update(d_model="30", n_heads="4")
    with pytest.raises(SettingsError):
        audiogen.train_params(values)


def test_presets_are_valid_field_values():
    assert audiogen.preset_values("no-such-preset") == {}
    assert AUDIO_PRESETS
    for name in AUDIO_PRESETS:
        values = audiogen.defaults()
        got = audiogen.preset_values(name)
        assert got and set(got) <= set(audiogen.FIELD_BY_KEY)
        values.update(got)
        audiogen.train_params(values)


def test_generation_kwargs():
    assert audiogen.generation_kwargs() == {"speed": 1.0, "iterations": None,
                                            "pitch": 1.0, "energy": 1.0, "pauses": 1.0,
                                            "speaker": None}
    assert audiogen.generation_kwargs(speed="", iterations="  ")["speed"] == 1.0
    assert audiogen.generation_kwargs(speed=99)["speed"] == audiogen.MAX_SPEED
    assert audiogen.generation_kwargs(speed=0.001)["speed"] == audiogen.MIN_SPEED
    assert audiogen.generation_kwargs(iterations="0")["iterations"] == 1
    assert audiogen.generation_kwargs(iterations="12")["iterations"] == 12
    with pytest.raises(ValueError):
        audiogen.generation_kwargs(speed="fast")
    with pytest.raises(ValueError):
        audiogen.generation_kwargs(iterations="many")


def test_describe_progress_setup():
    out = audiogen.describe_progress(0, 5, 0.0, {"phase": "setup", "message": ""})
    assert out["phase"] == "setup" and out["percent"] is None
    assert out["detail"] and out["status"]


def test_describe_progress_batches_and_epoch_end():
    out = audiogen.describe_progress(1, 5, 0.5, {"stage_percent": 40.0, "stage_rate": 2.5})
    assert out["phase"] == "train" and out["percent"] == 40.0
    assert "loss 0.5000" in out["detail"] and "2.5 batches/s" in out["detail"]
    assert "status" not in out
    end = audiogen.describe_progress(2, 5, 0.5, {"is_epoch_end": True}, val=0.4)
    assert end["phase"] == "epoch_end"
    assert "Epoch 2/5" in end["status"] and "val 0.4000" in end["status"]
    assert end["loss"] == 0.5 and end["val"] == 0.4
    assert audiogen.describe_progress(2, 5, 0.5, {"is_epoch_end": True})["val"] is None


def test_texts():
    assert audiogen.summary_text(None) == "" and audiogen.summary_text({}) == ""
    line = audiogen.summary_text({"epochs_run": 3, "clips": 8, "final_loss": 0.25,
                                  "best_score": 0.2, "stopped": True})
    for part in ("3 epochs", "8 clips", "loss 0.2500", "best 0.2000", "stopped"):
        assert part in line
    quality = audiogen.quality_text({"mel_l1": 0.5, "length_error": 0.1, "clips": 4})
    assert "Mel L1 0.500" in quality and "length error 10.0%" in quality
    assert "4 clips" in quality
    cfg = {"sample_rate": 8000, "n_mels": 32, "d_model": 64, "n_layers": 2}
    loaded = audiogen.loaded_text(cfg, None)
    assert "8000 Hz" in loaded and "32 mel bands" in loaded and "2 layers" in loaded

    class Fake:
        def count_parameters(self):
            return 530081

    text = audiogen.parameters_text(Fake())
    assert text.startswith("Parameters:") and "Text-to-speech" in text and "530" in text
