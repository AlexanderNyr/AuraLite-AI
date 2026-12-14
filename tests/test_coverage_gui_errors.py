"""Fallback logging and teardown paths in the classic GUI error layer."""
from __future__ import annotations

from types import SimpleNamespace


def test_friendly_error_falls_back_to_messagebox_when_dialog_cannot_open(monkeypatch):
    from auralite.studio.errors import FriendlyError
    from auralite.gui import errors

    shown = []
    monkeypatch.setattr(errors, "DIALOGS", {})
    monkeypatch.setattr(errors, "ErrorDialog", lambda *_args: (_ for _ in ()).throw(
        RuntimeError("Tk root is gone")))
    monkeypatch.setattr(errors.messagebox, "showerror", lambda *args: shown.append(args))
    friendly = FriendlyError("Problem", "Something failed")
    assert errors.show_error(object(), friendly) is friendly
    assert shown and shown[0][1] == friendly.text()


def test_error_dialog_close_ignores_already_destroyed_window():
    from auralite.gui.errors import ErrorDialog

    class Window:
        def grab_release(self):
            raise RuntimeError("already destroyed")

        def destroy(self):
            self.destroyed = True

    window = Window()
    ErrorDialog.close(SimpleNamespace(window=window))
    assert window.destroyed


def test_uncaught_error_report_ignores_a_destroyed_root(monkeypatch):
    from auralite.gui import errors

    callbacks = []
    monkeypatch.setattr(errors, "setup_logging", lambda _name: "log-path")
    monkeypatch.setattr(errors, "install_excepthooks", callbacks.append)
    app = SimpleNamespace(root=SimpleNamespace(after=lambda *_args: (_ for _ in ()).throw(
        RuntimeError("Tk root is gone"))))
    assert errors.attach_logging(app) == "log-path"
    callbacks[0](RuntimeError("worker failed"))
