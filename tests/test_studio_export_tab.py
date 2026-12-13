"""2.29.1: the Studio's Export tab — the formats, the path, and the run that writes them.

`auralite/studio/qt/tab_export.py` was at 76 % in the 2.29.0 coverage run (38 lines
missing): the window tests exported once. Seven formats, each with its own precision, its
package and its file name, and a folder's size to report: the engine's export and the
exporter class are replaced here, so nothing is written and nothing is converted.
"""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tests._integration import require  # noqa: E402

QtWidgets = require("PySide6.QtWidgets")

pytestmark = pytest.mark.studio


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture(scope="module")
def dialogs():
    from auralite.studio.qt import common
    seen: dict[str, list] = {"error": [], "inform": [], "confirm": []}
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
def fresh_log(dialogs):
    for key in ("error", "inform", "confirm"):
        dialogs[key].clear()
    dialogs["answers"].update(confirm=True, save="", open="", dir="")
    yield


@pytest.fixture(scope="module")
def window(qapp, tmp_path_factory, dialogs):
    from auralite.engine import AuraLiteEngine, ModernTransformer
    from auralite.engine.tokenizers import CharTokenizer
    from auralite.studio.qt import common, tab_export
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

    saved = (common.Job, tab_export.Job, os.environ.get("AURALITE_HOME"))
    common.Job = tab_export.Job = InlineJob
    os.environ["AURALITE_HOME"] = str(tmp_path_factory.mktemp("home"))
    win = MainWindow(engine=AuraLiteEngine(), settings=StudioSettings(first_run_done=True),
                     detect=False, capture_streams=False, save_on_close=False,
                     auto_speed_test=False)
    tokenizer = CharTokenizer()
    tokenizer.train("the quick brown fox jumps over the lazy dog. " * 20)
    win.engine.tokenizer = tokenizer
    win.engine.model = ModernTransformer(vocab_size=int(tokenizer.vocab_size), d_model=32,
                                         n_layers=1, n_heads=2, n_kv_heads=2, d_ff=64,
                                         max_seq_len=64, dropout=0.0)
    win.model_changed.emit()
    win._test_model = win.engine.model
    yield win
    win.close()
    common.Job, tab_export.Job = saved[0], saved[1]
    if saved[2] is None:
        os.environ.pop("AURALITE_HOME", None)
    else:
        os.environ["AURALITE_HOME"] = saved[2]


@pytest.fixture()
def tab(window, dialogs):
    tab = window.export_tab
    window.busy = ""
    window.model_dirty = False
    if window.engine.model is None:
        window.engine.model = window._test_model
        window.model_changed.emit()
    tab.job = None
    tab._model_changed()
    yield tab
    window.busy = ""


def test_every_format_is_explained_and_its_own_options_are_offered(tab):
    from auralite.studio.qt.tab_export import FORMATS
    for key, _label in FORMATS:
        tab.format_buttons[key].setChecked(True)
        assert tab.fmt() == key
        assert tab.quant.isEnabled() == (key == "gguf")
        assert tab.dtype.isEnabled() == (key == "hf")
        assert tab.optimizer.isEnabled() == (key == "pt")
        assert tab.dynamic.isEnabled() == (key in ("pt2", "onnx", "all"))
        assert tab.opset.isEnabled() == (key in ("onnx", "all"))
        assert tab.script.isEnabled() == (key == "torchscript")
    tab.format_buttons["gguf"].setChecked(True)


def test_the_path_follows_the_format(tab):
    tab.format_buttons["gguf"].setChecked(True)
    assert tab.path.text().endswith(".gguf")
    tab.format_buttons["hf"].setChecked(True)
    assert tab.path.text().endswith("-hf")
    tab.format_buttons["pt"].setChecked(True)
    assert tab.path.text().endswith(".pt")
    tab.path.setText("my own name")               # a name of the user's is left alone
    tab.format_buttons["onnx"].setChecked(True)
    assert tab.path.text() == "my own name"
    tab.path.setText("")
    tab.format_buttons["gguf"].setChecked(True)


def test_without_a_model_exporting_is_not_offered(window, dialogs):
    from auralite.studio.qt.tab_export import ExportTab
    model = window.engine.model
    window.engine.model = None
    try:
        tab = ExportTab(window)
        assert not tab.export_button.isEnabled()
        assert "No model" in tab.model_label.text()
        tab.export()                              # asking anyway asks for a path only
        assert tab.job is None
        tab.deleteLater()
    finally:
        window.engine.model = model
        window.model_changed.emit()


def test_a_gguf_model_is_not_exported_again(window):
    window.model_dirty = False
    tab = window.export_tab
    real = window.engine.is_gguf_model
    window.engine.is_gguf_model = lambda: True
    try:
        tab._model_changed()
        assert not tab.export_button.isEnabled()
    finally:
        window.engine.is_gguf_model = real
        tab._model_changed()


def test_a_path_is_chosen_with_a_dialog_or_a_folder(tab, tmp_path, dialogs):
    tab.format_buttons["gguf"].setChecked(True)
    target = tmp_path / "exported.gguf"
    dialogs["answers"]["save"] = str(target)
    tab._choose_path()
    assert tab.path.text() == str(target)
    dialogs["answers"]["save"] = ""
    tab._choose_path()
    assert tab.path.text() == str(target)         # a cancelled dialog changes nothing
    folder = tmp_path / "a-folder"
    folder.mkdir()
    tab.format_buttons["hf"].setChecked(True)
    dialogs["answers"]["dir"] = str(folder)
    tab._choose_path()
    assert tab.path.text() == str(folder)
    dialogs["answers"]["dir"] = ""
    tab._choose_path()
    assert tab.path.text() == str(folder)
    tab.format_buttons["gguf"].setChecked(True)


@pytest.mark.parametrize("fmt,attribute", [("gguf", "export_gguf_model"),
                                           ("hf", "export_hf_model")])
def test_an_export_writes_what_the_format_asks_for(tab, tmp_path, dialogs, monkeypatch, fmt,
                                                   attribute):
    from auralite.studio.qt import tab_export
    seen: dict = {}
    monkeypatch.setattr(tab_export, "remember_model",
                        lambda path, kind, **kwargs: seen.update(remembered=path))
    monkeypatch.setattr(tab.studio.engine, attribute,
                        lambda path, **options: seen.update(path=path, options=options)
                        or {"path": path, "bytes": 1024})
    tab.format_buttons[fmt].setChecked(True)
    target = tmp_path / f"exported{'-hf' if fmt == 'hf' else '.gguf'}"
    tab.path.setText(str(target))
    tab.export()
    assert tab.job is None
    assert seen["path"] == str(target)
    assert "Saved" in tab.result.text() and tab.show_button.isEnabled()
    assert seen.get("remembered") == str(target)
    assert tab.studio.busy == ""


def test_a_checkpoint_export_is_the_model_in_memory(tab, tmp_path, monkeypatch):
    seen: dict = {}
    monkeypatch.setattr(tab.studio.engine, "save_model",
                        lambda path, **options: seen.update(path=path, options=options))
    monkeypatch.setattr(tab.studio, "model_saved", lambda path: seen.update(saved=path))
    tab.format_buttons["pt"].setChecked(True)
    tab.optimizer.setChecked(True)
    target = tmp_path / "checkpoint.pt"
    tab.path.setText(str(target))
    tab.export()
    assert seen["path"] == str(target) and seen["options"]["include_optimizer"] is True
    assert seen["saved"] == str(target)


@pytest.mark.parametrize("fmt", ["pt2", "onnx", "torchscript", "all"])
def test_the_program_formats_are_written_by_their_own_exporter(tab, tmp_path, monkeypatch, fmt):
    import auralite.export as export_module
    seen: dict = {}

    class FakeExporter:
        last_onnx_exporter = "torch.onnx"

        def __init__(self, model, tokenizer, device):
            seen["model"] = model

        def export_pt2(self, path, dynamic=True):
            seen.update(pt2=(path, dynamic))

        def export_onnx(self, path, opset_version=None, dynamic_axes=True):
            seen.update(onnx=(path, opset_version, dynamic_axes))

        def export_torchscript(self, path, method="trace", optimize=True):
            seen.update(torchscript=(path, method, optimize))

        def export_all(self, path):
            seen.update(all=path)
            return (os.path.join(path, "model.pt2"), os.path.join(path, "model.onnx"))

    monkeypatch.setattr(export_module, "ModelExporter", FakeExporter)
    tab.format_buttons[fmt].setChecked(True)
    target = tmp_path / f"exported-{fmt}"
    target.mkdir()
    (target / "a file").write_bytes(b"0" * 1000)
    tab.opset.setValue(18)
    tab.path.setText(str(target))
    tab.export()
    assert tab.job is None and seen["model"] is tab.studio.engine.model
    assert "MB" in tab.result.text()
    assert tab.studio.busy == ""


def test_an_export_without_a_path_asks_for_one(tab, tmp_path, dialogs, monkeypatch):
    monkeypatch.setattr(tab.studio.engine, "export_gguf_model",
                        lambda path, **options: {"path": path, "bytes": 8})
    tab.format_buttons["gguf"].setChecked(True)
    tab.path.setText("")
    dialogs["answers"]["save"] = ""
    tab.export()
    assert tab.job is None and not dialogs["error"]


def test_an_export_that_fails_is_reported(tab, tmp_path, dialogs, monkeypatch):
    def explode(path, **options):
        raise RuntimeError("the conversion failed")

    monkeypatch.setattr(tab.studio.engine, "export_gguf_model", explode)
    tab.format_buttons["gguf"].setChecked(True)
    tab.path.setText(str(tmp_path / "exported.gguf"))
    tab.export()
    assert tab.job is None and dialogs["error"] and tab.studio.busy == ""
    assert "failed" in tab.result.text()


def test_an_export_while_busy_is_turned_down(tab, tmp_path, dialogs):
    tab.path.setText(str(tmp_path / "exported.gguf"))
    tab.studio.busy = "training a language model"
    tab.export()
    assert tab.job is None and dialogs["inform"]


def test_the_notes_of_an_export_are_shown(tab, tmp_path, monkeypatch):
    monkeypatch.setattr(tab.studio.engine, "export_gguf_model",
                        lambda path, **options: {"path": path, "bytes": 8,
                                                 "warnings": ["the tokenizer was simplified"]})
    tab.format_buttons["gguf"].setChecked(True)
    tab.path.setText(str(tmp_path / "exported.gguf"))
    tab.export()
    assert "Note:" in tab.result.text()


def test_the_size_of_a_folder_is_the_size_of_its_files(tmp_path):
    from auralite.studio.qt.tab_export import _size
    folder = tmp_path / "a model"
    (folder / "nested").mkdir(parents=True)
    (folder / "weights.bin").write_bytes(b"0" * 1500)
    (folder / "nested" / "config.json").write_bytes(b"0" * 500)
    assert _size(str(folder)) == 2000
    assert _size(str(folder / "weights.bin")) == 1500
    assert _size(str(tmp_path / "gone")) == 0
