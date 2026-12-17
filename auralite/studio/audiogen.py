"""The audio (text-to-speech) model's settings and texts: the Studio's Audio tab and the
classic Audio tab show the same choices and say the same things.

:data:`FIELDS` lists every setting of a run; :func:`train_params` turns the values a window
holds (texts and check boxes) into the ``params`` of
:meth:`auralite.audio_engine.AudioTTSEngine.train`, checked, and :func:`generation_kwargs`
does the same for :meth:`~auralite.audio_engine.AudioTTSEngine.generate`. The rest are the
lines both windows show: a run's progress and summary, a measurement, a loaded model.
No toolkit here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from auralite.audio_engine import AUDIO_PRESETS, SAMPLE_RATES, validate_audio_params

from .i18n import N_, number, tr
from .progress import engine_text, format_duration, stage_text
from .recipes import SettingsError

__all__ = ["FIELDS", "FIELD_BY_KEY", "MAX_SPEED", "MIN_SPEED", "PLOT_TITLE", "SECTIONS",
           "Field", "defaults", "describe_progress", "generation_kwargs", "loaded_text",
           "parameters_text", "preset_values", "quality_text", "summary_text", "train_params"]

#: Title of the loss chart.
PLOT_TITLE = N_("Text-to-speech training loss")
#: The speech rates Generate accepts.
MIN_SPEED, MAX_SPEED = 0.25, 4.0
#: Number fields an empty box means 0 for (off).
_EMPTY_IS_ZERO = ("val_split", "early_stopping_patience", "augment_prob", "rt60_seconds",
                  "max_phones")


@dataclass(frozen=True)
class Field:
    """One setting of an audio run, as a window shows it."""

    key: str                      # the engine's name
    label: str
    default: Any                  # a text for a box, a bool for a check box
    kind: str = "int"             # "int", "float", "choice", "bool"
    section: str = "audio"         # one of SECTIONS
    choices: tuple[str, ...] = ()
    tip: str = ""


#: The sections of the settings, in order: key and title.
SECTIONS = (("audio", N_("Audio (sound and spectrogram)")),
            ("network", N_("Network (text-to-speech model)")),
            ("optimization", N_("Optimization")),
            ("text", N_("Text and loss")))

FIELDS: tuple[Field, ...] = (
    # the sound
    Field("sample_rate", N_("Sample rate (Hz)"), "22050", "choice", "audio",
          tuple(str(r) for r in SAMPLE_RATES),
          tip=N_("Clips are resampled to this rate; lower rates train faster")),
    Field("n_fft", N_("FFT size"), "1024", section="audio"),
    Field("hop", N_("Hop length"), "256", section="audio",
          tip=N_("Samples between spectrogram frames: smaller is finer and slower")),
    Field("n_mels", N_("Mel bands"), "80", section="audio"),
    Field("max_seconds", N_("Longest clip (s)"), "12.0", "float", "audio",
          tip=N_("Longer clips are cut to this length")),
    Field("griffin_iters", N_("Griffin-Lim iterations"), "48", section="audio",
          tip=N_("More iterations give cleaner sound when speaking, and take longer")),
    # 2.30: what turns the spectrogram into sound
    Field("vocoder", N_("Vocoder"), "griffin", "choice", "audio",
          ("griffin", "neural"),
          tip=N_("Griffin-Lim (no training) or a small learned vocoder trained on the same "
                 "clips - cleaner, less metallic sound")),
    Field("griffin_momentum", N_("Fast Griffin-Lim momentum"), "0.0", "float", "audio",
          tip=N_("Every iteration extrapolates past its estimate; 0 = the plain algorithm")),
    Field("vocoder_epochs", N_("Vocoder epochs"), "10", section="audio",
          tip=N_("How long the learned vocoder trains after the voice model")),
    Field("vocoder_lr", N_("Vocoder learning rate"), "0.001", "float", "audio"),
    Field("vocoder_channels", N_("Vocoder width"), "96", section="audio"),
    Field("vocoder_batch_size", N_("Vocoder batch size"), "4", section="audio"),
    # the network
    Field("d_model", N_("Model width"), "128", section="network",
          tip=N_("The width of the network: more learns more, and takes longer")),
    Field("n_layers", N_("Layers"), "3", section="network"),
    Field("n_heads", N_("Attention heads"), "4", section="network"),
    Field("dropout", N_("Dropout"), "0.1", "float", "network"),
    # the optimization
    Field("epochs", N_("Epochs"), "50", section="optimization"),
    Field("batch_size", N_("Batch size"), "8", section="optimization"),
    Field("lr", N_("Learning rate"), "0.0005", "float", "optimization"),
    Field("weight_decay", N_("Weight decay"), "0.0", "float", "optimization"),
    Field("grad_clip", N_("Gradient clip"), "1.0", "float", "optimization"),
    Field("use_ema", N_("EMA weights"), True, "bool", "optimization",
          tip=N_("Keep an average of the weights, which speaks better")),
    Field("ema_decay", N_("EMA decay"), "0.999", "float", "optimization"),
    Field("seed", N_("Seed"), "0", section="optimization"),
    Field("val_split", N_("Validation share"), "0.05", "float", "optimization",
          tip=N_("The share of the clips held out to measure progress (0 = none)")),
    Field("early_stopping_patience", N_("Early stop after N epochs (0 = off)"), "0",
          section="optimization",
          tip=N_("Stop when the validation loss has not improved for this many epochs")),
    Field("continue_training", N_("Continue training the model in memory"), False, "bool",
          "optimization"),
    # 2.29: how the text becomes characters, what the loss weighs, the cache and the room
    Field("phone_style", N_("Text conversion"), "lower", "choice", "text",
          ("lower", "strip_accent", "fold", "lower_strip_accent", "lower_fold"),
          tip=N_("How transcripts become characters: lower case (default), accents dropped, "
                 "compatibility forms (full-width to ASCII), or both")),
    Field("max_phones", N_("Most characters (0 = all)"), "0", section="text",
          tip=N_("The vocabulary keeps the most frequent characters only; 0 keeps them all")),
    Field("mel_weight", N_("Mel loss weight"), "1.0", "float", "text"),
    Field("len_weight", N_("Length loss weight"), "0.1", "float", "text",
          tip=N_("How much the length predictor counts next to the frames")),
    # 2.30: the prosody heads and what their loss weighs
    Field("prosody", N_("Pitch and energy (prosody)"), True, "bool", "text",
          tip=N_("Two heads learn the pitch and the energy of each clip; speaking can "
                 "then shift them (--pitch / --energy)")),
    Field("f0_weight", N_("Pitch loss weight"), "0.1", "float", "text"),
    Field("energy_weight", N_("Energy loss weight"), "0.05", "float", "text"),
    Field("cache_max_clips", N_("Remember decoded clips (0 = no)"), "0", section="text",
          tip=N_("A later run on the same folder and settings reads its clips instead of "
                 "decoding them again")),
    Field("augment_prob", N_("Room share"), "0.0", "float", "text",
          tip=N_("The share of the batches with a synthetic room over them (needs RT60)")),
    Field("rt60_seconds", N_("RT60 (s)"), "0.0", "float", "text",
          tip=N_("How long the synthetic room rings, e.g. 0.3 (0 = none)")),
    Field("max_parse_seconds", N_("Longest piece when speaking (s)"), "45.0", "float", "text",
          tip=N_("A longer text is spoken in pieces of this length, joined by a short gap")),
    # 2.30: cleaning the clips and the batch augmentations
    Field("trim_silence_db", N_("Silence trim (dBFS, 0 = off)"), "0.0", "float", "text",
          tip=N_("The leading and trailing silence below this level is cut (0 = keep the "
                 "clip as it is)")),
    Field("loudness_dbfs", N_("Loudness level (dBFS, 0 = off)"), "0.0", "float", "text",
          tip=N_("Every clip is levelled to this RMS (0 = keep its loudness)")),
    Field("gain_prob", N_("Gain augmentation share"), "0.0", "float", "text",
          tip=N_("The share of the batches spoken at a random gain")),
    Field("gain_db", N_("Gain range (±dB)"), "6.0", "float", "text"),
    Field("pitch_aug_prob", N_("Pitch augmentation share"), "0.0", "float", "text",
          tip=N_("The share of the batches shifted along the mel bands, with the pitch "
                 "target corrected")),
    Field("pitch_aug_bins", N_("Pitch shift (mel bands)"), "4", section="text"),
    Field("specaug_prob", N_("SpecAugment share"), "0.0", "float", "text",
          tip=N_("The share of the batches with random time and band masks over the "
                 "spectrogram")),
    Field("specaug_masks", N_("SpecAugment masks"), "2", section="text"),
    Field("specaug_time", N_("SpecAugment frame width"), "8", section="text"),
    Field("specaug_freq", N_("SpecAugment band width"), "4", section="text"),
)
FIELD_BY_KEY = {f.key: f for f in FIELDS}


def defaults() -> dict[str, Any]:
    """Every field's value at the start: what the classic Audio tab starts with."""
    return {f.key: f.default for f in FIELDS}


def preset_values(name: str) -> dict[str, Any]:
    """The preset `name` (:data:`AUDIO_PRESETS`) as field values; {} for an unknown name."""
    values: dict[str, Any] = {}
    for key, value in (AUDIO_PRESETS.get(name) or {}).items():
        field = FIELD_BY_KEY.get(key)
        if field is None:
            continue
        values[key] = bool(value) if field.kind == "bool" else str(value)
    return values


def train_params(values: dict[str, Any]) -> dict[str, Any]:
    """`values` (field key -> its text or check box) as the ``params`` of
    :meth:`AudioTTSEngine.train`, checked by the engine's own rules.
    :class:`SettingsError` says which field is wrong."""
    params: dict[str, Any] = {}
    for f in FIELDS:
        raw = values.get(f.key, f.default)
        if f.kind == "bool":
            params[f.key] = bool(raw)
            continue
        text = str(raw if raw is not None else "").strip()
        if f.kind == "choice":
            if f.choices and text not in f.choices:
                raise SettingsError(tr("{field}: {text!r} is not one of {choices}",
                                       field=tr(f.label), text=text,
                                       choices=", ".join(f.choices)))
            params[f.key] = int(text) if f.key == "sample_rate" else text
            continue
        try:
            if not text and f.key in _EMPTY_IS_ZERO:
                params[f.key] = 0.0 if f.kind == "float" else 0
            elif f.kind == "float":
                params[f.key] = float(text)
            else:
                params[f.key] = int(text)
        except ValueError:
            what = tr("a number") if f.kind == "float" else tr("a whole number")
            raise SettingsError(tr("{field}: {text!r} is not {what}", field=tr(f.label),
                                   text=text, what=what)) from None
    errors = validate_audio_params(params)
    if errors:
        raise SettingsError("; ".join(_labelled(e) for e in errors))
    return params


def _labelled(error: str) -> str:
    """An engine's message about a setting with the field's label for its name."""
    key, _, rest = error.partition(" ")
    field = FIELD_BY_KEY.get(key)
    return f"{tr(field.label)} {rest}" if field is not None and rest else error


def generation_kwargs(*, speed: Any = 1.0, iterations: Any = "", pitch: Any = 1.0,
                      energy: Any = 1.0, pauses: Any = 1.0,
                      speaker: Any = "") -> dict[str, Any]:
    """The Generate row as :meth:`AudioTTSEngine.generate` keyword arguments (ValueError on
    a box that is not a number); the speed, the pitch and the energy are kept between
    :data:`MIN_SPEED` and :data:`MAX_SPEED`, the pause scale is kept at or above 0, an
    empty iterations box means the model's own count and an empty speaker box means the
    checkpoint's first voice (2.30)."""

    def _rate(value: Any) -> float:
        return min(MAX_SPEED, max(MIN_SPEED, float(value if value not in (None, "") else 1.0)))

    text = str(iterations if iterations is not None else "").strip()
    pause = float(pauses if pauses not in (None, "") else 1.0)
    who = str(speaker if speaker is not None else "").strip()
    return {"speed": _rate(speed), "iterations": max(1, int(text)) if text else None,
            "pitch": _rate(pitch), "energy": _rate(energy), "pauses": max(0.0, pause),
            "speaker": who or None}


def summary_text(summary: dict | None) -> str:
    """A finished run in one line (from ``AudioTTSEngine.last_train_summary``): its epochs,
    clips, loss and best validation; "" when there is nothing to say."""
    if not isinstance(summary, dict):
        return ""
    parts = []
    if summary.get("epochs_run") is not None:
        parts.append(tr("{n} epochs", n=summary["epochs_run"]))
    if summary.get("clips") is not None:
        parts.append(tr("{n} clips", n=summary["clips"]))
    if summary.get("final_loss") is not None:
        parts.append(tr("loss {loss:.4f}", loss=float(summary["final_loss"])))
    if summary.get("best_score") is not None:
        parts.append(tr("best {score:.4f}", score=float(summary["best_score"])))
    if summary.get("stopped"):
        parts.append(tr("stopped"))
    return " · ".join(parts)


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def describe_progress(epoch: Any, total: Any, loss: Any, info: dict | None,
                      val: Any = None) -> dict[str, Any]:
    """One progress call of :meth:`AudioTTSEngine.train`, ready to show:

    * ``phase`` - ``"setup"``, ``"train"`` or ``"epoch_end"``;
    * ``percent`` - the bar in percent, None while the stage cannot tell, or absent when the
      call does not move the bar;
    * ``detail`` - the line under the bar; ``status`` - the status line, when it changes;
    * at an epoch's end ``loss`` and ``val`` (or None).
    """
    info = dict(info or {})
    phase = str(info.get("phase") or ("epoch_end" if info.get("is_epoch_end") else "train"))
    if info.get("is_epoch_end") and phase == "train":
        phase = "epoch_end"
    out: dict[str, Any] = {"phase": phase}
    if phase == "setup":
        out["percent"] = _number(info.get("stage_percent"))
        text = stage_text(info) if info.get("stage") else engine_text(
            str(info.get("message") or ""))
        out["detail"] = text or tr("Preparing…")
        out["status"] = engine_text(str(info.get("message") or "")) or tr("preparing…")
        return out
    if _number(info.get("stage_percent")) is not None:
        out["percent"] = _number(info.get("stage_percent"))
    loss_f = _number(loss) or 0.0
    eta = _number(info.get("stage_eta_seconds"))
    eta_str = " · " + tr("about {time} left", time=format_duration(eta)) if eta else ""
    rate = _number(info.get("stage_rate"))
    rate_str = " · " + tr("{rate:.1f} batches/s", rate=rate) if rate else ""
    label = str(info.get("stage_label") or "")
    out["detail"] = " · ".join(p for p in (label, tr("loss {loss:.4f}", loss=loss_f) +
                                           rate_str + eta_str) if p)
    if phase == "epoch_end":
        val_f = _number(val)
        val_str = " · " + tr("val {val:.4f}", val=val_f) if val_f is not None else ""
        out["status"] = (tr("Epoch {done}/{total}", done=epoch, total=total) +
                         " · " + tr("loss {loss:.4f}", loss=loss_f) + val_str)
        out.update(loss=loss_f, val=val_f)
    return out


def quality_text(result: dict) -> str:
    """A measurement (:meth:`AudioTTSEngine.evaluate`) in one line.

    2.29: with ``audio=True`` the engine also speaks every clip; its LSD and SNR against the
    recordings follow the mel numbers (a model can win on mel L1 and lose on what is heard).
    """
    parts = [tr("Mel L1 {loss:.3f} (lower is better)", loss=float(result["mel_l1"])),
             tr("length error {pct:.1f}%", pct=100.0 * float(result.get("length_error") or 0.0)),
             tr("{n} clips", n=int(result.get("clips") or 0))]
    if result.get("audio_lsd_db") is not None:
        snr = result.get("audio_snr_db")
        parts.append(tr("LSD {lsd:.1f} dB", lsd=float(result["audio_lsd_db"])))
        parts.append(tr("SNR inf dB") if snr == float("inf")
                     else tr("SNR {snr:.1f} dB", snr=float(snr or 0.0)))
    # 2.30: the pitch beside the timbre
    if result.get("audio_f0_rmse_semitones") is not None:
        parts.append(tr("F0 error {semitones:.1f} st",
                        semitones=float(result["audio_f0_rmse_semitones"])))
    if result.get("audio_vuv_error") is not None:
        parts.append(tr("V/UV {pct:.0f}%", pct=100.0 * float(result["audio_vuv_error"])))
    return " · ".join(parts)


def loaded_text(cfg: dict, engine: Any) -> str:
    """What a loaded text-to-speech model is: its rate, mel bands, width and layers."""
    return tr("Loaded a {rate} Hz model ({mels} mel bands, width {width}, {layers} layers).",
              rate=cfg.get("sample_rate"), mels=cfg.get("n_mels"), width=cfg.get("d_model"),
              layers=cfg.get("n_layers"))


def parameters_text(engine: Any) -> str:
    """``"Parameters: 530,081 · Text-to-speech"`` for the model in `engine`."""
    return tr("Parameters: {text} · {value}", text=number(engine.count_parameters()),
              value=tr("Text-to-speech"))
