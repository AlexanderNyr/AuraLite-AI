"""The Audio tab: a text-to-speech model of one's own, trained from scratch on a folder of
WAV clips with transcripts (the classic Audio tab).

Every setting of the classic tab (:data:`auralite.studio.audiogen.FIELDS`): the sound, the
network, the optimization with its validation share and early stop; the setup's stages and
the loss while it trains; speaking a text at a chosen rate, the audio and the model saved,
a model opened, and the quality measured against the folder (mel L1).
"""
from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QProgressBar, QPushButton,
                               QVBoxLayout, QWidget)

from .. import audiogen
from ..i18n import N_, tr
from ..recipes import SettingsError
from .common import (Job, ask_dir, ask_open, ask_save, compact_spins, confirm, heading, hint,
                     primary, show_error)
from .widgets import CurveChart

if TYPE_CHECKING:
    from .window import MainWindow

SAVE_FILTERS = N_("PyTorch checkpoint (*.pt);;safetensors, no pickle (*.safetensors)")
OPEN_FILTERS = N_("Text-to-speech models (*.pt *.safetensors);;All files (*)")
WAV_FILTER = N_("WAV audio (*.wav);;All files (*)")


class AudioTab(QWidget):
    def __init__(self, window: MainWindow):
        super().__init__()
        self.studio = window
        self.job: Job | None = None
        self.job_kind = ""                       # "train", "generate" or "quality"
        self.audio_engine: Any = None            # made on first use
        self.folder = ""
        self.last_wav = ""                       # the last spoken clip (a WAV file)
        self.unsaved = False                     # a trained model nobody saved yet
        self.losses: list[tuple[float, float]] = []
        self.val_losses: list[tuple[float, float]] = []
        self._last_progress = 0.0
        self._started = 0.0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.addWidget(heading(tr("Audio")))
        layout.addWidget(hint(tr(
            "Train your own text-to-speech model from scratch on a folder of WAV clips with "
            "their transcripts: no pretrained weights and no extra packages. Small sizes train "
            "even on a CPU.")))

        # ---- the presets ------------------------------------------------------------
        preset_box = QGroupBox(tr("Preset"))
        preset_row = QHBoxLayout(preset_box)
        preset_row.addWidget(QLabel(tr("Preset:")))
        self.preset = QComboBox()
        from auralite.audio_engine import AUDIO_PRESETS
        for name in AUDIO_PRESETS:
            self.preset.addItem(name, name)
        preset_row.addWidget(self.preset)
        self.preset_button = QPushButton(tr("Apply the preset"))
        preset_row.addWidget(self.preset_button)
        preset_row.addStretch(1)
        layout.addWidget(preset_box)

        # ---- the settings, section by section ---------------------------------------
        self.fields: dict[str, QWidget] = {}
        self.labels: dict[str, QLabel] = {}
        for section, title in audiogen.SECTIONS:
            box = QGroupBox(tr(title))
            grid = QGridLayout(box)
            grid.setHorizontalSpacing(10)
            own = [f for f in audiogen.FIELDS if f.section == section]
            boxes = [f for f in own if f.kind == "bool"]
            others = [f for f in own if f.kind != "bool"]
            for i, field in enumerate(others):
                row_index, column = divmod(i, 2)
                label = QLabel(tr(field.label))
                label.setToolTip(tr(field.tip) if field.tip else "")
                self.labels[field.key] = label
                grid.addWidget(label, row_index, column * 2)
                grid.addWidget(self._make_field(field), row_index, column * 2 + 1)
            if boxes:
                checks = QHBoxLayout()
                for field in boxes:
                    checks.addWidget(self._make_field(field))
                checks.addStretch(1)
                grid.addLayout(checks, (len(others) + 1) // 2, 0, 1, 4)
            grid.setColumnStretch(4, 1)
            layout.addWidget(box)

        # ---- training ---------------------------------------------------------------
        train_box = QGroupBox(tr("Train"))
        train_layout = QVBoxLayout(train_box)
        buttons = QHBoxLayout()
        self.folder_button = QPushButton(tr("Choose the audio folder…"))
        self.start_button = primary(QPushButton(tr("Start training")))
        self.stop_button = QPushButton(tr("Stop"))
        for button in (self.folder_button, self.start_button, self.stop_button):
            buttons.addWidget(button)
        buttons.addStretch(1)
        train_layout.addLayout(buttons)
        self.folder_label = hint(tr("No folder yet: a folder of WAV clips with a metadata.csv "
                                    "(name|text) or a .txt transcript next to each clip."))
        train_layout.addWidget(self.folder_label)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        train_layout.addWidget(self.bar)
        self.detail = hint("")
        train_layout.addWidget(self.detail)
        self.status = QLabel(tr("Choose a folder of WAV clips to train on."))
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        train_layout.addWidget(self.status)
        self.chart = CurveChart(empty_text=tr(audiogen.PLOT_TITLE) + ": " +
                                tr("the loss appears here while the model trains"),
                                x_label=tr("epoch"))
        train_layout.addWidget(self.chart)
        layout.addWidget(train_box)

        # ---- speaking ---------------------------------------------------------------
        gen_box = QGroupBox(tr("Speak"))
        gen_layout = QVBoxLayout(gen_box)
        row1 = QHBoxLayout()
        self.text = QLineEdit(tr("Hello world."))
        self.speed = QDoubleSpinBox()
        self.speed.setRange(audiogen.MIN_SPEED, audiogen.MAX_SPEED)
        self.speed.setSingleStep(0.1)
        self.speed.setValue(1.0)
        self.speed.setToolTip(tr("Speech rate: above 1 is faster"))
        self.iterations = QLineEdit()
        self.iterations.setPlaceholderText(tr("model's own"))
        self.iterations.setMaximumWidth(90)
        row1.addWidget(QLabel(tr("Text:")))
        row1.addWidget(self.text, 1)
        for caption, widget in ((tr("Speed:"), self.speed),
                                (tr("Griffin-Lim iterations:"), self.iterations)):
            row1.addWidget(QLabel(caption))
            row1.addWidget(widget)
        gen_layout.addLayout(row1)
        compact_spins(gen_box, 90)
        row2 = QHBoxLayout()
        self.generate_button = primary(QPushButton(tr("Speak")))
        self.play_button = QPushButton(tr("Play"))
        self.save_audio_button = QPushButton(tr("Save the audio…"))
        self.save_model_button = QPushButton(tr("Save the model…"))
        self.open_model_button = QPushButton(tr("Open a model…"))
        self.quality_button = QPushButton(tr("Measure the quality"))
        self.quality_button.setToolTip(tr("Mel L1 loss and length error on the folder's clips, "
                                          "plus the LSD and SNR of the spoken clips "
                                          "(lower is better)"))
        for button in (self.generate_button, self.play_button, self.save_audio_button,
                       self.save_model_button, self.open_model_button, self.quality_button):
            row2.addWidget(button)
        row2.addStretch(1)
        gen_layout.addLayout(row2)
        self.params_label = hint(tr("Parameters: —"))
        gen_layout.addWidget(self.params_label)
        layout.addWidget(gen_box)
        layout.addStretch(1)

        self.preset_button.clicked.connect(self.apply_preset)
        self.folder_button.clicked.connect(self.choose_folder)
        self.start_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.stop)
        self.generate_button.clicked.connect(self.generate)
        self.play_button.clicked.connect(self.play)
        self.save_audio_button.clicked.connect(self.save_audio)
        self.save_model_button.clicked.connect(self.save_model)
        self.open_model_button.clicked.connect(self.open_model)
        self.quality_button.clicked.connect(self.measure_quality)
        window.busy_changed.connect(lambda _busy: self._update_buttons())
        self._update_buttons()

    # ---- the settings ----------------------------------------------------------------
    def _make_field(self, field: audiogen.Field) -> QWidget:
        widget: QWidget
        if field.kind == "bool":
            check = QCheckBox(tr(field.label))
            check.setChecked(bool(field.default))
            widget = check
        elif field.kind == "choice":
            combo = QComboBox()
            combo.addItems(list(field.choices))
            combo.setCurrentText(str(field.default))
            widget = combo
        else:
            edit = QLineEdit(str(field.default))
            edit.setMaximumWidth(120)
            widget = edit
        if field.tip:
            widget.setToolTip(tr(field.tip))
        self.fields[field.key] = widget
        return widget

    def values(self) -> dict[str, Any]:
        """Every field's value: a check box's state, a list's choice, a box's text."""
        out: dict[str, Any] = {}
        for key, widget in self.fields.items():
            if isinstance(widget, QCheckBox):
                out[key] = widget.isChecked()
            elif isinstance(widget, QComboBox):
                out[key] = widget.currentText()
            elif isinstance(widget, QLineEdit):
                out[key] = widget.text()
        return out

    def set_values(self, values: dict[str, Any]) -> None:
        for key, value in values.items():
            widget = self.fields.get(key)
            if isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            elif isinstance(widget, QComboBox):
                widget.setCurrentText(str(value))
            elif isinstance(widget, QLineEdit):
                widget.setText(str(value))

    def apply_preset(self) -> None:
        name = str(self.preset.currentData() or self.preset.currentText())
        values = audiogen.preset_values(name)
        if not values:
            return
        self.set_values(values)
        self.status.setText(tr("Preset «{name}» applied.", name=name))

    # ---- the engine and the buttons --------------------------------------------------
    def engine(self) -> Any:
        if self.audio_engine is None:
            from auralite.audio_engine import AudioTTSEngine
            self.audio_engine = AudioTTSEngine()
        return self.audio_engine

    def has_model(self) -> bool:
        return self.audio_engine is not None and getattr(self.audio_engine, "model",
                                                         None) is not None

    def _update_buttons(self) -> None:
        idle = self.job is None
        free = idle and not self.studio.busy
        has_model = self.has_model()
        has_wav = bool(self.last_wav) and os.path.exists(self.last_wav)
        self.folder_button.setEnabled(idle)
        self.start_button.setEnabled(bool(self.folder) and free)
        self.stop_button.setEnabled(not idle and self.job_kind == "train")
        self.preset_button.setEnabled(idle)
        self.generate_button.setEnabled(has_model and free)
        self.play_button.setEnabled(has_wav and idle)
        self.save_audio_button.setEnabled(has_wav and idle)
        self.save_model_button.setEnabled(has_model and idle)
        self.open_model_button.setEnabled(free)
        self.quality_button.setEnabled(has_model and free and bool(self.folder))

    # ---- the folder ------------------------------------------------------------------
    def choose_folder(self) -> None:
        folder = ask_dir(self, tr("Choose a folder of WAV clips"), self.folder)
        if folder:
            self.set_folder(folder)

    def set_folder(self, folder: str) -> bool:
        from auralite.audio_engine import scan_audio_folder
        try:
            count = len(scan_audio_folder(folder))
        except OSError:
            count = 0
        if not count:
            show_error(self, SettingsError(tr("there are no WAV clips with transcripts in "
                                              "{folder}", folder=folder)))
            return False
        self.folder = folder
        name = os.path.basename(folder.rstrip("/\\")) or folder
        self.folder_label.setText(tr("{n} clips · {name}", n=f"{count:,}", name=name))
        self.folder_label.setToolTip(folder)
        self.status.setText(tr("Ready: {n} clips found.", n=f"{count:,}"))
        self._update_buttons()
        return True

    # ---- training --------------------------------------------------------------------
    def start(self) -> None:
        if not self.folder:
            show_error(self, SettingsError(tr("choose the folder of WAV clips to train on")))
            return
        try:
            params = audiogen.train_params(self.values())
        except SettingsError as err:
            show_error(self, err)
            return
        engine = self.engine()
        continuing = bool(params["continue_training"]) and engine.model is not None
        if not continuing and self.unsaved and not confirm(
                self, tr("Replace the text-to-speech model?"),
                tr("A new run replaces the text-to-speech model in memory, which is not "
                   "saved. Train a new one anyway?")):
            return
        if not self.studio.begin(tr("training speech")):
            return
        self.losses, self.val_losses = [], []
        self.chart.set_series([])
        self._set_bar(0.0)
        self.detail.setText("")
        self.status.setText(tr("Starting…"))
        folder = self.folder
        self._last_progress = 0.0

        def work(job: Job) -> Any:
            def callback(epoch: Any, total: Any, loss: Any, val: Any = None,
                         info: dict | None = None) -> None:
                info = dict(info or {})
                now = time.monotonic()
                important = bool(info.get("is_epoch_end")) or info.get("phase") == "setup"
                if not important and now - self._last_progress < 0.12:
                    return
                self._last_progress = now
                job.progress.emit((epoch, total, loss, val, info))

            engine.train(folder, params, progress_callback=callback, stop_event=job.stop_event)
            return dict(getattr(engine, "last_train_summary", None) or {})

        self._run("train", work, self._trained, tr("training speech"))

    def _run(self, kind: str, work: Any, done: Any, what: str) -> None:
        self.job = Job(f"audio: {kind}", work, self)
        self.job_kind = kind
        if kind == "train":
            self.job.progress.connect(self._progress)
        self.job.finished.connect(done)
        self.job.failed.connect(lambda exc: self._failed(exc, what))
        self._started = time.time()
        self._update_buttons()
        self.job.start()

    def _set_bar(self, percent: float | None) -> None:
        """The bar in percent, or (None) busy while a stage cannot tell how far it is."""
        if percent is None:
            self.bar.setRange(0, 0)
            return
        self.bar.setRange(0, 1000)
        self.bar.setValue(int(round(10 * max(0.0, min(100.0, float(percent))))))

    def _progress(self, event: tuple) -> None:
        epoch, total, loss, val, info = event
        view = audiogen.describe_progress(epoch, total, loss, info, val=val)
        if "percent" in view:
            self._set_bar(view["percent"])
        if view.get("detail"):
            self.detail.setText(view["detail"])
        if view.get("status"):
            self.status.setText(view["status"])
        if view["phase"] == "setup" or "loss" not in view:
            return
        x = float(len(self.losses) + 1)
        self.losses.append((x, float(view["loss"])))
        if view.get("val") is not None:
            self.val_losses.append((x, float(view["val"])))
        self.chart.set_series([(tr("training"), self.losses, self.val_losses)])

    def _trained(self, summary: Any) -> None:
        job, self.job = self.job, None
        self.job_kind = ""
        stopped = job is not None and job.stop_event.is_set()
        summary = summary if isinstance(summary, dict) else {}
        if summary.get("stopped_during"):
            text = tr("Stopped while reading the clips: the model in memory is unchanged.")
        elif stopped:
            text = tr("Stopped: the weights so far are kept - speak or save them.")
            self.unsaved = True
        else:
            text = tr("Training complete.")
            line = audiogen.summary_text(summary)
            if line:
                text += " " + line
            self.unsaved = True
        self._set_bar(100.0 if not stopped else self.bar.value() / 10.0)
        self.status.setText(text)
        if self.has_model():
            self._model_ready()
        self.studio.end(model_dirty=None)
        self._update_buttons()

    def _failed(self, exc: BaseException, what: str) -> None:
        kind, self.job, self.job_kind = self.job_kind, None, ""
        if kind == "train":
            self._set_bar(0.0)
            self.status.setText(tr("The training failed - see the message."))
        self.studio.end(model_dirty=None)
        self._update_buttons()
        self.studio.report_error(exc, what)

    def stop(self) -> None:
        if self.job is not None and self.job_kind == "train":
            self.job.stop_event.set()
            self.status.setText(tr("Stopping…"))

    def _model_ready(self) -> None:
        """After training or opening: the Speak row for the model in memory."""
        self.params_label.setText(audiogen.parameters_text(self.audio_engine))
        self._update_buttons()

    # ---- speaking --------------------------------------------------------------------
    def generation_kwargs(self) -> dict[str, Any]:
        return audiogen.generation_kwargs(speed=self.speed.value(),
                                          iterations=self.iterations.text())

    def generate(self) -> None:
        if not self.has_model():
            return
        text = self.text.text().strip()
        if not text:
            show_error(self, SettingsError(tr("type the text to speak")))
            return
        try:
            kwargs = self.generation_kwargs()
        except ValueError:
            show_error(self, SettingsError(tr("the Griffin-Lim iterations are a whole number, "
                                              "or empty for the model's own")))
            return
        if not self.studio.begin(tr("speaking")):
            return
        import tempfile
        path = os.path.join(tempfile.gettempdir(), f"auralite_speech_{os.getpid()}.wav")
        engine = self.audio_engine
        self.status.setText(tr("Speaking…"))

        def work(job: Job) -> Any:
            wav = engine.generate(text, path, **kwargs)
            return (path, int(wav.numel()), int(engine.config["sample_rate"]))

        self._run("generate", work, self._generated, tr("speaking"))

    def _generated(self, result: Any) -> None:
        self.job, self.job_kind = None, ""
        path, samples, rate = result
        self.last_wav = str(path)
        self.status.setText(tr("Spoke {sec:.2f} s of audio at {rate} Hz in {s:.1f} s.",
                               sec=samples / max(1, rate), rate=rate,
                               s=time.time() - self._started))
        self.studio.end(model_dirty=None)
        self._update_buttons()

    def play(self) -> None:
        if not self.last_wav or not os.path.exists(self.last_wav):
            return
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(self.last_wav)):
            show_error(self, SettingsError(tr("could not open {path} in a player",
                                              path=self.last_wav)))

    def measure_quality(self) -> None:
        """Mel L1 loss and length error against the folder's clips."""
        if not self.has_model():
            return
        if not self.folder:
            show_error(self, SettingsError(tr("choose the folder of WAV clips to compare "
                                              "with (Choose the audio folder…)")))
            return
        if not self.studio.begin(tr("measuring the speech quality")):
            return
        engine, folder = self.audio_engine, self.folder
        self.status.setText(tr("Measuring the quality…"))
        # 2.29: the same measurement as before, and the clips spoken and compared as well
        self._run("quality", lambda job: engine.evaluate(folder, max_clips=64, audio=True),
                  self._measured, tr("measuring the speech quality"))

    def _measured(self, result: Any) -> None:
        self.job, self.job_kind = None, ""
        self.status.setText(audiogen.quality_text(dict(result or {})))
        self.studio.end(model_dirty=None)
        self._update_buttons()

    # ---- files -----------------------------------------------------------------------
    def save_audio(self) -> None:
        if not self.last_wav or not os.path.exists(self.last_wav):
            return
        path = ask_save(self, tr("Save the audio"), tr(WAV_FILTER), "speech.wav")
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += ".wav"
        import shutil
        try:
            shutil.copyfile(self.last_wav, path)
        except OSError as exc:
            show_error(self, exc, tr("saving the audio"))
            return
        self.status.setText(tr("Saved the audio in {path}.", path=path))

    def save_model(self) -> None:
        if not self.has_model():
            return
        path = ask_save(self, tr("Save the text-to-speech model"), tr(SAVE_FILTERS),
                        "audio_model.pt")
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += ".pt"
        try:
            self.audio_engine.save_model(path)
        except Exception as exc:
            show_error(self, exc, tr("saving the text-to-speech model"))
            return
        self.unsaved = False
        self.status.setText(tr("Saved the text-to-speech model in {path}.", path=path))

    def open_model(self) -> None:
        path = ask_open(self, tr("Open a text-to-speech model"), tr(OPEN_FILTERS))
        if path:
            self.load_model(path)

    def load_model(self, path: str) -> bool:
        if self.unsaved and not confirm(
                self, tr("Replace the text-to-speech model?"),
                tr("The text-to-speech model in memory is not saved. Open another anyway?")):
            return False
        try:
            cfg = self.engine().load_model(path)
        except Exception as exc:
            show_error(self, exc, tr("opening the text-to-speech model"))
            return False
        self.unsaved = False
        self._model_ready()
        self.status.setText(audiogen.loaded_text(dict(cfg or self.audio_engine.config),
                                                 self.audio_engine))
        return True
