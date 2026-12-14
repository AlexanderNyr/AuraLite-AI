"""Small preset and summary branches in the image-generation Studio adapter."""
from __future__ import annotations

from types import SimpleNamespace

from auralite.studio import imagegen


def test_preset_ignores_unknown_keys_and_formats_list_values(monkeypatch):
    monkeypatch.setattr(imagegen, "IMAGE_PRESETS", {
        "temporary": {"model_type": "gan", "unknown_field": "ignore", "channel_mults": [1, 2, 4]}
    })
    assert imagegen.preset_values("temporary") == {
        "model_type": "gan", "channel_mults": "1,2,4"
    }


def test_diffaugment_summary_quality_without_floor_and_loaded_flow_text():
    assert imagegen.summary_text({"augment": "diffaug"}) == "DiffAugment"
    quality = imagegen.quality_text({"swd": 2.0, "images": 8})
    assert "Quality: SWD 2.0" in quality and "8 images" in quality
    loaded = imagegen.loaded_text({"model_type": "flow", "img_size": 32, "channels": 3},
                                  SimpleNamespace(class_names=[]))
    assert "flow matching" in loaded
