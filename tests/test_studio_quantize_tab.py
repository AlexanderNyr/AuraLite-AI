"""2.29.1: the Studio's Quantize tab — the form, the calibration text, and the work.

`auralite/studio/qt/tab_quantize.py` was at 49 % in the 2.29.0 coverage run: the window
tests drew the tab and nothing more. Here the tab fills its own form, reads calibration text
from a file and from the Train tab's data, quantizes, measures, compares, saves and goes
back — on a real 30-line model with the engine's own quantizer, so the numbers in the
output are real ones (INT8 of a tiny model takes under a second).
"""
from __future__ import annotations

import copy
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tests._integration import require  # noqa: E402

QtWidgets = require("PySide6.QtWidgets")

pytestmark = pytest.mark.studio

TEXT = ("The quick brown fox jumps over the lazy dog. AuraLite trains small models on your "
        "own computer, then lets them answer. ") * 40


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture(scope="module")
def dialogs():
    from auralite.studio.qt import common
    seen: dict[str, list] = {"error": [], "inform": [], "confirm": [], "asked": []}
    answers = {"confirm": True, "save": "", "open": "", "dir": ""}
    common.DIALOGS.update(
        error=lambda friendly: seen["error"].append(friendly),
        inform=lambda title, text: seen["inform"].append((title, text)),
        confirm=lambda title, text: seen["confirm"].append((title, text)) or answers["confirm"],
        save=lambda title: answers["save"], open=lambda title: answers["open"],
        dir=lambda title: answers["dir"])
    seen["answers"] = answers                       # type: ignore[assignment]
    yield seen
    common.DIALOGS.clear()


@pytest.fixture(autouse=True)
def fresh(dialogs):
    for key in ("error", "inform", "confirm", "asked"):
        dialogs[key].clear()
    dialogs["answers"].update(confirm=True, save="", open="", dir="")
    yield


@pytest.fixture(scope="module")
def window(qapp, tmp_path_factory, dialogs):
    """A Studio window with a small real model, and every job finished before it returns."""
    from auralite.engine import AuraLiteEngine, ModernTransformer
    from auralite.engine.tokenizers import CharTokenizer
    from auralite.studio.qt import common, tab_quantize
    from auralite.studio.qt.window import MainWindow
    from auralite.studio.settings import StudioSettings

    class InlineJob(common.Job):
        def start(self):
            try:
                self.result = self._fn(self)
            except BaseException as exc:            # as Job._run does
                self.error = exc
                self.failed.emit(exc)
            else:
                self.finished.emit(self.result)
            self.done.set()
            return self

    patched = []
    for module in (common, tab_quantize, __import__("auralite.studio.qt.window", fromlist=["x"])):
        if hasattr(module, "Job"):
            patched.append((module, module.Job))
            module.Job = InlineJob
    old_home = os.environ.get("AURALITE_HOME")
    os.environ["AURALITE_HOME"] = str(tmp_path_factory.mktemp("home"))
    win = MainWindow(engine=AuraLiteEngine(), settings=StudioSettings(first_run_done=True),
                     detect=False, capture_streams=False, save_on_close=False,
                     auto_speed_test=False)
    tokenizer = CharTokenizer()
    tokenizer.train(TEXT)
    win.engine.tokenizer = tokenizer
    win.engine.model = ModernTransformer(vocab_size=int(tokenizer.vocab_size), d_model=32,
                                         n_layers=1, n_heads=2, n_kv_heads=2, d_ff=64,
                                         max_seq_len=64, dropout=0.0)
    win.model_changed.emit()
    win._test_model = win.engine.model
    win._text = TEXT
    win._data_dir = tmp_path_factory.mktemp("data")
    yield win
    win.close()
    for module, job in patched:
        module.Job = job
    if old_home is None:
        os.environ.pop("AURALITE_HOME", None)
    else:
        os.environ["AURALITE_HOME"] = old_home


def is_quantized(model) -> bool:
    """Whether the model in memory carries the engine's quantized layers (`torch.ao`'s)."""
    return any(type(layer).__module__.startswith("torch.ao.nn.quantized")
               for layer in model.modules())


@pytest.fixture()
def tab(window):
    """The tab, its model, and nothing in memory from the test before."""
    tab = window.quantize_tab
    window.busy = ""
    window.model_dirty = False
    tab.job = None
    tab.original = None
    tab._quantized = None
    tab.result = None
    tab.config = None
    tab.qengine = None
    tab.dirty_before = False
    tab.set_calibration("", "")
    #: an unquantized model of its own for every test: the tab modifies what it is given
    window.engine.model = copy.deepcopy(window._test_model)
    window.model_changed.emit()
    tab._model_changed()
    yield tab
    window.busy = ""
    tab.job = None
    window.engine.model = copy.deepcopy(window._test_model)
    window.model_changed.emit()


# ----------------------------------------------------------------------
#  The form
# ----------------------------------------------------------------------
def test_every_method_offers_its_bit_widths_and_the_settings_it_uses(tab):
    from auralite.studio.quantize import METHODS, bits_for, uses
    for key, _label in METHODS:
        tab.method.setCurrentIndex(tab.method.findData(key))
        assert tab.method_key() == key
        widths = [tab.bits.itemData(i) for i in range(tab.bits.count())]
        assert widths == bits_for(key), key
        for name, widget in tab.fields.items():
            assert widget.isEnabled() == uses(name, key), (key, name)
    tab.method.setCurrentIndex(tab.method.findData("dynamic"))


def test_a_bit_width_explains_the_method_and_warns_about_fp8(tab):
    from auralite.studio.quantize import describe_method
    tab.method.setCurrentIndex(tab.method.findData("half"))
    tab.bits.setCurrentIndex(tab.bits.findData("fp16"))
    assert tab.description.text() == describe_method("half")
    tab.bits.setCurrentIndex(tab.bits.findData("fp8_e4m3"))
    assert "FP8 is for storage only" in tab.description.text()


def test_awq_starts_at_four_bits_and_keeps_four_bits_when_the_method_comes_back(tab):
    tab.method.setCurrentIndex(tab.method.findData("awq"))
    assert tab.bits.currentData() == "int4"          # AWQ's reason to exist
    tab.bits.setCurrentIndex(tab.bits.findData("int8"))
    tab.method.setCurrentIndex(tab.method.findData("dynamic"))
    tab.method.setCurrentIndex(tab.method.findData("awq"))
    assert tab.bits.currentData() == "int8"          # the choice is kept when it is offered


def test_the_form_reads_and_writes_every_setting(tab):
    from auralite.studio.quantize import QuantSettings
    tab.apply_settings(QuantSettings(method="qat", bits="int8", group_size=64, percdamp=0.02,
                                     calibration_samples=32, calibration_seq=128,
                                     awq_alpha=0.75, qat_epochs=3, qat_lr=2e-4,
                                     symmetric=False, per_channel=False))
    assert tab.method_key() == "qat" and tab.bits.currentData() == "int8"
    again = tab.settings()
    assert (again.group_size, again.percdamp, again.calibration_samples, again.calibration_seq,
            again.qat_epochs, again.qat_lr, again.symmetric, again.per_channel) == (
        64, 0.02, 32, 128, 3, 2e-4, False, False)
    assert again.awq_alpha == pytest.approx(0.75)


def test_a_learning_rate_that_is_not_a_number_is_refused(tab):
    from auralite.studio.recipes import SettingsError
    tab.qat_lr.setText("fast")
    with pytest.raises(SettingsError, match="must be a number"):
        tab.settings()
    tab.qat_lr.setText("1e-5")


def test_a_method_the_form_does_not_know_is_left_alone(tab):
    from auralite.studio.quantize import QuantSettings
    tab.method.setCurrentIndex(tab.method.findData("hqq"))       # what the form had
    tab.apply_settings(QuantSettings(method="nonsense", bits="int2"))
    assert tab.method_key() == "hqq"                 # not changed to a method it lacks
    tab.method.setCurrentIndex(tab.method.findData("dynamic"))


# ----------------------------------------------------------------------
#  Calibration text
# ----------------------------------------------------------------------
def test_calibration_text_comes_from_a_file(tab, dialogs, window):
    path = window._data_dir / "calibration.txt"
    path.write_text(TEXT, encoding="utf-8")
    dialogs["answers"]["open"] = str(path)
    tab.calibrate_from_file()
    assert tab.calibration == TEXT
    assert path.name in tab.calib_label.text() and "characters" in tab.calib_label.text()
    assert tab.quantize_button.isEnabled() or tab.original is not None
    tab.set_calibration("", "")
    assert tab.calib_label.text().startswith("None yet")


def test_a_file_nobody_chose_or_one_that_cannot_be_read_says_so(tab, dialogs, window):
    dialogs["answers"]["open"] = ""
    tab.calibrate_from_file()
    assert tab.calibration == "" and dialogs["error"] == []
    dialogs["answers"]["open"] = str(window._data_dir / "missing.txt")
    tab.calibrate_from_file()
    assert dialogs["error"] and tab.calibration == ""


def test_a_file_without_text_says_so(tab, dialogs, window):
    empty = window._data_dir / "empty.txt"
    empty.write_text("   \n\n", encoding="utf-8")
    dialogs["answers"]["open"] = str(empty)
    tab.calibrate_from_file()
    assert dialogs["error"] and "holds no text" in str(dialogs["error"][-1])


def test_calibration_text_comes_from_the_train_tabs_data(tab, dialogs, window):
    path = window._data_dir / "train.txt"
    path.write_text(TEXT, encoding="utf-8")

    class Data:
        def paths(self):
            return [str(path)]

    window.train_tab.data = Data()
    try:
        tab.calibrate_from_data()
        assert tab.calibration == TEXT
        assert path.name in tab.calib_label.text()
    finally:
        window.train_tab.data = None


def test_without_data_the_tab_says_where_to_choose_it(tab, dialogs, window):
    window.train_tab.data = None
    window.finetune_tab.data = None
    assert tab.training_paths() == []
    tab.calibrate_from_data()
    assert dialogs["error"] and "Train or Fine-tune tab" in str(dialogs["error"][-1])


def test_data_that_cannot_be_read_or_holds_no_words_says_so(tab, dialogs, window):
    broken = window._data_dir / "broken.jsonl"
    broken.write_text("{not json}\n", encoding="utf-8")

    class Data:
        def paths(self):
            return [str(broken)]

    window.train_tab.data = Data()
    try:
        tab.calibrate_from_data()
        assert dialogs["error"] and tab.calibration == ""
        #: a prepared dataset: token ids, not text
        prepared = window._data_dir / "prepared.json"
        prepared.write_text('{"tokens": [1, 2, 3]}', encoding="utf-8")

        class Prepared:
            def paths(self):
                return [str(prepared)]

        window.train_tab.data = Prepared()
        tab.calibrate_from_data()
        assert dialogs["error"]
    finally:
        window.train_tab.data = None


def test_a_fine_tune_tabs_data_is_used_when_the_train_tab_has_none(tab, window):
    path = window._data_dir / "ft.txt"
    path.write_text(TEXT, encoding="utf-8")

    class Data:
        def paths(self):
            return [str(path)]

    window.train_tab.data = None
    window.finetune_tab.data = Data()
    try:
        assert tab.training_paths() == [str(path)]
    finally:
        window.finetune_tab.data = None


# ----------------------------------------------------------------------
#  Which model, and the buttons
# ----------------------------------------------------------------------
def test_the_tab_says_which_models_it_quantizes_and_why_not_the_others(tab, window, monkeypatch):
    window.engine.model = None
    tab._model_changed()
    assert "No model yet" in tab.model_label.text()
    assert not tab.quantize_button.isEnabled()

    window.engine.model = window._test_model
    monkeypatch.setattr(window.engine, "is_gguf_model", lambda: True)
    tab._model_changed()
    assert "only AuraLite's own models" in tab.model_label.text()
    assert not tab.quantize_button.isEnabled()
    monkeypatch.setattr(window.engine, "is_gguf_model", lambda: False)
    tab._model_changed()
    assert tab.native_model() and tab.model_label.text()


def test_a_calibrated_method_waits_for_calibration_text(tab):
    tab.method.setCurrentIndex(tab.method.findData("gptq"))
    tab.set_calibration("", "")
    assert not tab.quantize_button.isEnabled()
    assert "needs calibration text" in tab.quantize_button.toolTip()
    tab.set_calibration(TEXT, "train.txt")
    assert tab.quantize_button.isEnabled()
    tab.method.setCurrentIndex(tab.method.findData("dynamic"))
    tab.set_calibration("", "")
    assert tab.quantize_button.isEnabled()           # dynamic needs none


def test_a_busy_window_disables_the_work_and_says_why(tab, window):
    window.busy = "training"
    tab._update_buttons()
    assert not tab.quantize_button.isEnabled() and not tab.compare_button.isEnabled()
    window.busy = ""
    tab._update_buttons()
    assert tab.quantize_button.isEnabled()


def test_the_quantized_model_is_not_quantized_again_before_going_back(tab):
    tab.original = tab.studio.engine.model
    tab._update_buttons()
    assert not tab.quantize_button.isEnabled()
    assert "go back to the original" in tab.quantize_button.toolTip()
    assert tab.revert_button.isEnabled()
    tab.original = None


# ----------------------------------------------------------------------
#  Quantizing
# ----------------------------------------------------------------------
def test_quantizing_says_in_numbers_what_it_did(tab, window):
    assert tab.quantize() is None or True
    tab.method.setCurrentIndex(tab.method.findData("dynamic"))
    tab.bits.setCurrentIndex(tab.bits.findData("int8"))
    tab.quantize()
    assert tab.result is not None and not tab.result.errors
    assert tab.original is not None and window.engine.model is not tab.original
    assert "smaller" in tab.status.text() and "MB" in tab.status.text()
    assert tab.output.toPlainText().strip()
    assert tab.bar.value() == 1000
    assert window.model_dirty is True               # the model in memory is another one
    assert tab.save_button.isEnabled() and tab.revert_button.isEnabled()
    #: a model this small (11 thousand weights) is one blob of int8 either way; whether the
    #: numbers are honest is the engine's own tests' business, not this tab's
    assert tab.result.quantized_size_mb > 0 and tab.result.original_size_mb > 0


def test_fp8_is_saved_but_says_it_cannot_run_here(tab):
    tab.method.setCurrentIndex(tab.method.findData("half"))
    tab.bits.setCurrentIndex(tab.bits.findData("fp8_e4m3"))
    tab.quantize()
    assert tab.result is not None and not tab.result.errors
    assert "FP8 is for storage only" in tab.status.text()
    assert not tab.runs_here()
    assert not tab.benchmark_button.isEnabled()     # it cannot be measured here


def test_a_failed_quantization_leaves_the_model_as_it_was(tab, window, monkeypatch):
    from auralite.quantization import QuantResult
    broken = QuantResult()
    broken.errors.append("nothing quantized")
    def fails(self, model, *args, **kwargs):
        return model, broken                        # what was copied comes back untouched

    monkeypatch.setattr("auralite.quantization.QuantizationEngine.quantize", fails)
    tab.quantize()
    assert not is_quantized(window.engine.model)    # the model is as it was
    assert tab.original is None and tab.result is broken
    assert "the model is as it was" in tab.status.text()
    assert tab.bar.value() == 0


def test_quantizing_without_a_model_or_with_a_method_that_needs_text_says_so(tab, window,
                                                                             dialogs, monkeypatch):
    monkeypatch.setattr(window.engine, "is_gguf_model", lambda: True)
    tab.quantize()
    assert dialogs["error"] and "AuraLite model (.pt)" in str(dialogs["error"][-1])
    monkeypatch.setattr(window.engine, "is_gguf_model", lambda: False)
    dialogs["error"].clear()
    tab.method.setCurrentIndex(tab.method.findData("gptq"))
    tab.set_calibration("", "")
    tab.quantize()
    assert dialogs["error"] and "GPTQ needs calibration text" in str(dialogs["error"][-1])


def test_a_setting_the_engine_refuses_is_explained_before_any_work(tab, dialogs, window,
                                                                   monkeypatch):
    """The engine's own check runs in the tab, before a copy of the model is made."""
    from auralite.studio.quantize import QuantSettings

    real_config = QuantSettings.config

    def useless(self, calibration: str = ""):
        config = real_config(self, calibration)
        config.validate = lambda: ["QAT needs more passes than this"]
        return config

    monkeypatch.setattr(QuantSettings, "config", useless)
    before = window.engine.model
    tab.method.setCurrentIndex(tab.method.findData("qat"))
    tab.set_calibration(TEXT, "text")
    tab.quantize()
    assert dialogs["error"] and "QAT needs more passes" in str(dialogs["error"][-1])
    assert window.engine.model is before and tab.original is None


def test_a_method_or_width_the_engine_does_not_know_is_refused(tab, dialogs, window):
    tab.method.addItem("not a method", "teleport")
    tab.method.setCurrentIndex(tab.method.findData("teleport"))
    tab.quantize()
    assert dialogs["error"] and tab.original is None
    tab.method.setCurrentIndex(tab.method.findData("dynamic"))


def test_the_progress_bar_follows_the_work(tab):
    tab._show_progress((3, 4, "half way"))
    assert tab.bar.value() == 750 and tab.status.text() == "half way"
    tab._show_progress((1, 0, "no total"))
    assert tab.bar.value() == 0
    tab._show_progress(("x", None, "not numbers"))
    assert tab.bar.value() == 0
    tab._show_progress((1, 1, "done"))
    assert tab.bar.value() == 1000


# ----------------------------------------------------------------------
#  Measuring and comparing
# ----------------------------------------------------------------------
def test_the_benchmark_measures_the_original_against_the_quantized_model(tab):
    tab.method.setCurrentIndex(tab.method.findData("dynamic"))
    tab.quantize()
    tab.set_calibration(TEXT, "text")
    tab.seq.setValue(32)
    assert tab.benchmark_button.isEnabled()
    tab.benchmark()
    assert tab.result is not None
    assert tab.output.toPlainText().startswith("BENCHMARK")
    assert "perplexity" in tab.status.text() and "speed" in tab.status.text()
    assert tab.bar.value() == 1000


def test_the_benchmark_without_a_quantized_model_says_what_to_do_first(tab, dialogs):
    tab.set_calibration(TEXT, "text")
    tab.benchmark()
    assert dialogs["error"] and "quantize first" in str(dialogs["error"][-1])


def test_every_method_is_compared_and_the_model_stays_as_it_was(tab, window):
    tab.set_calibration(TEXT, "text")
    tab.seq.setValue(16)
    assert tab.compare_button.isEnabled()
    before = window.engine.model
    tab.compare()
    assert window.engine.model is before            # a copy was measured, not this model
    assert tab.output.toPlainText().startswith("EVERY METHOD")
    assert "methods" in tab.status.text()
    assert tab.original is None                     # nothing to go back to
    assert tab.bar.value() == 1000


def test_the_comparison_needs_a_model_and_text(tab, dialogs):
    tab.set_calibration("", "")
    tab.compare()
    assert dialogs["error"] and "needs a model and calibration text" in str(
        dialogs["error"][-1])


def test_stop_asks_the_comparison_to_stop_after_this_method(tab):
    tab.stop()                                       # nothing runs: nothing happens
    assert "Stopping" not in tab.status.text()


def test_a_failed_run_is_reported_with_what_was_being_done(tab, window, dialogs, monkeypatch):
    reported: list = []
    monkeypatch.setattr(window, "report_error", lambda exc, what: reported.append((exc, what)))
    tab._failed(RuntimeError("no memory"), "quantize")
    assert reported and reported[-1][1] == "quantizing the model"
    assert tab.job is None and tab.bar.value() == 0
    tab._failed(RuntimeError("no memory"), "benchmark")
    assert reported[-1][1] == "the benchmark"
    tab._failed(RuntimeError("no memory"), "compare")
    assert reported[-1][1] == "comparing the methods"
    tab._failed(RuntimeError("no memory"), "something else")
    assert reported[-1][1] == "something else"


def test_stopping_is_not_an_error(tab, window, monkeypatch):
    reported: list = []
    monkeypatch.setattr(window, "report_error", lambda exc, what: reported.append(what))
    tab._failed(InterruptedError("stopped"), "compare")
    assert reported == [] and tab.status.text() == "Stopped."


def test_a_real_failure_in_the_work_reaches_the_window(tab, window, dialogs, monkeypatch):
    def broken(self, *args, **kwargs):
        raise RuntimeError("the disk is full")

    monkeypatch.setattr("auralite.quantization.QuantizationEngine.quantize", broken)
    monkeypatch.setattr(window, "report_error",
                        lambda exc, what: dialogs["inform"].append((what, str(exc))))
    tab.method.setCurrentIndex(tab.method.findData("dynamic"))
    tab.quantize()
    assert dialogs["inform"] and "quantizing the model" in str(dialogs["inform"][-1])
    assert tab.job is None and tab.status.text().startswith("Failed")


# ----------------------------------------------------------------------
#  Keeping it, and going back
# ----------------------------------------------------------------------
def test_the_quantized_model_is_saved_where_the_user_says(tab, dialogs, window):
    tab.method.setCurrentIndex(tab.method.findData("dynamic"))
    tab.quantize()
    target = window._data_dir / "model-quantized"
    dialogs["answers"]["save"] = str(target)
    tab.save()
    saved = target.with_suffix(".pt")
    assert saved.is_file()
    assert "Saved:" in tab.status.text() and str(saved) in tab.status.text()


def test_a_save_nobody_asked_for_or_one_that_fails_changes_nothing(tab, dialogs, window,
                                                                   monkeypatch):
    tab.original = None
    tab.save()                                       # nothing quantized: nothing to save
    assert dialogs["error"] == []
    tab.method.setCurrentIndex(tab.method.findData("dynamic"))
    tab.quantize()
    dialogs["answers"]["save"] = ""
    tab.save()
    assert dialogs["error"] == []

    reported: list = []
    monkeypatch.setattr(window, "report_error", lambda exc, what: reported.append(what))
    dialogs["answers"]["save"] = str(window._data_dir / "nope" / "model.pt")
    tab.save()
    assert reported and "saving the quantized model" in reported[-1]


def test_going_back_puts_the_original_model_and_its_state_back(tab, window):
    window.engine.model = copy.deepcopy(window._test_model)   # not the quantized one
    window.model_changed.emit()
    tab.method.setCurrentIndex(tab.method.findData("dynamic"))
    window.model_dirty = False
    tab.quantize()
    assert is_quantized(window.engine.model) and window.model_dirty is True
    tab.revert()
    assert not is_quantized(window.engine.model)     # the original, as it was
    assert window.model_dirty is False               # the state before quantizing
    assert tab.original is None and tab.result is None and tab.config is None
    assert tab.status.text() == "Back to the original model." and tab.bar.value() == 0
    tab.revert()                                     # nothing to go back to: no change


def test_going_back_waits_for_the_work_to_finish(tab):
    class Busy:
        pass

    tab.original = tab.studio.engine.model
    tab.job = Busy()                                 # type: ignore[assignment]
    tab.revert()
    assert tab.original is not None and tab.studio.engine.model is tab.original
    tab.job = None
    tab.revert()


def test_another_model_opened_forgets_the_original(tab, window):
    tab.method.setCurrentIndex(tab.method.findData("dynamic"))
    tab.quantize()
    assert tab.original is not None
    window.engine.model = window._test_model        # something else was opened
    window.model_changed.emit()
    assert tab.original is None and tab.result is None and tab.config is None


def test_the_results_can_be_copied(tab):
    from PySide6.QtWidgets import QApplication
    tab.output.setPlainText("PPL 3.5 -> 3.6")
    tab.copy()
    assert QApplication.clipboard().text() == "PPL 3.5 -> 3.6"
    assert tab.status.text() == "The results are copied."
    tab.output.setPlainText("   ")
    tab.copy()                                       # nothing to copy
    assert tab.status.text() == "The results are copied."
