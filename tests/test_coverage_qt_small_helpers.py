"""Small Qt-adjacent helpers whose fallback branches need no visible window."""
from __future__ import annotations

from types import SimpleNamespace


def test_export_format_defaults_to_gguf_and_folder_size_ignores_unreadable_file(
        tmp_path, monkeypatch):
    from auralite.studio.qt import tab_export

    buttons = {name: SimpleNamespace(isChecked=lambda: False) for name in ("pt", "hf", "gguf")}
    assert tab_export.ExportTab.fmt(SimpleNamespace(format_buttons=buttons)) == "gguf"

    (tmp_path / "file.bin").write_bytes(b"data")
    monkeypatch.setattr(tab_export.os.path, "getsize",
                        lambda _path: (_ for _ in ()).throw(OSError("vanished during scan")))
    assert tab_export._size(str(tmp_path)) == 0


def test_package_note_survives_an_invalid_import_spec_and_row_adds_stretch(monkeypatch):
    import importlib.util
    from auralite.studio.qt import common

    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda _module: (_ for _ in ()).throw(ValueError("bad spec")))
    monkeypatch.setattr("auralite.bundle.missing_part", lambda *_args: ["pip install extra"])
    assert common.package_note("broken.module").endswith("pip install extra")
    layout = common.row(None, stretch=True)
    assert layout.count() == 1 and layout.itemAt(0).spacerItem() is not None


def test_show_error_can_open_the_log_directory_from_its_help_button(monkeypatch, tmp_path):
    from auralite.studio.errors import FriendlyError
    from auralite.studio.qt import common

    opened = []

    class FakeMessageBox:
        Icon = SimpleNamespace(Warning=1, Critical=2)
        ButtonRole = SimpleNamespace(HelpRole=3)
        StandardButton = SimpleNamespace(Ok=4)

        def __init__(self, _parent):
            self.buttons = []

        def setIcon(self, _value):
            pass

        def setWindowTitle(self, _value):
            pass

        def setText(self, _value):
            pass

        def addButton(self, *_args):
            button = object()
            self.buttons.append(button)
            return button

        def exec(self):
            pass

        def clickedButton(self):
            return self.buttons[0]

    monkeypatch.setattr(common, "DIALOGS", {})
    monkeypatch.setattr(common, "QMessageBox", FakeMessageBox)
    monkeypatch.setattr(common, "log_dir", lambda: tmp_path)
    monkeypatch.setattr(common, "open_path", lambda path: opened.append(path) or True)
    common.show_error(None, FriendlyError("Problem", "Try again"))
    assert opened == [str(tmp_path)]


def test_start_page_continue_hardware_and_recent_model_helpers():
    from auralite.studio.qt.tab_start import StartTab

    called = []
    run = SimpleNamespace(id="run-1")
    studio = SimpleNamespace(
        library_tab=SimpleNamespace(continue_run=lambda value: called.append(("continue", value)),
                                   select_run=lambda value: called.append(("select", value))),
        goto=lambda tab: called.append(("goto", tab)),
        open_model=lambda path: called.append(("open", path)),
    )
    page = SimpleNamespace(interrupted_run=run, studio=studio)
    StartTab._continue_interrupted(page)
    StartTab._show_interrupted(page)
    assert called == [("continue", run), ("goto", "library"), ("select", "run-1")]

    shown = []
    StartTab.show_hardware(SimpleNamespace(hardware_label=SimpleNamespace(setText=shown.append)), None)
    assert shown
    StartTab._open_recent(SimpleNamespace(studio=studio), SimpleNamespace(data=lambda *_: "/models/a.pt"))
    StartTab._open_recent(SimpleNamespace(studio=studio), SimpleNamespace(data=lambda *_: ""))
    assert called[-1] == ("open", "/models/a.pt")


def test_wizard_goal_and_model_page_fallback_helpers(monkeypatch):
    from PySide6.QtWidgets import QApplication
    from auralite.studio.qt import wizard

    app = QApplication.instance() or QApplication([])
    page = wizard.GoalPage(SimpleNamespace(goal="unknown"))
    page.group.setExclusive(False)
    for button in page.buttons.values():
        button.setChecked(False)
    page.group.setExclusive(True)
    assert page.goal() == "finetune"

    saved = []
    wizard_ = SimpleNamespace(studio=SimpleNamespace(settings=SimpleNamespace(last_model_dir="/models")))
    fake_page = SimpleNamespace(wizard_=wizard_, file=SimpleNamespace(setText=saved.append))
    monkeypatch.setattr(wizard, "ask_open", lambda *_args: "/models/checkpoint.pt")
    wizard.ModelPage._pick_file(fake_page)
    assert saved == ["/models/checkpoint.pt"]

    items = []
    fake_table = SimpleNamespace(setItem=lambda *_args: items.append(_args[-1]))
    fake_page.palette = app.palette
    fake_page.table = fake_table
    wizard.ModelPage._fill(fake_page, 0, ["too large"], usable=False)
    assert items[0].text() == "too large"
