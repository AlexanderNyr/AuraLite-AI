"""Read-only and partially destroyed GUI session edge cases."""
from __future__ import annotations

from types import SimpleNamespace

from auralite.gui import session


def test_update_and_clear_session_survive_os_errors(tmp_path, monkeypatch):
    path = tmp_path / "session.json"
    warnings = []
    monkeypatch.setattr(session, "save_session",
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("read only")))
    monkeypatch.setattr(session.logger, "warning", lambda *args: warnings.append(args))
    assert session.update_session(path, language="en") == {"language": "en"}

    def fail_unlink(_self, *args, **kwargs):
        raise OSError("read only")

    monkeypatch.setattr(session.Path, "unlink", fail_unlink)
    assert session.clear_session(path) is False
    assert len(warnings) == 2


def test_snapshot_tolerates_destroyed_notebook_and_records_explicit_path():
    notebook = SimpleNamespace(index=lambda _which: (_ for _ in ()).throw(RuntimeError("gone")))
    app = SimpleNamespace(notebook=notebook, _tab_names=[], gui_config=None)
    assert session.snapshot_from_app(app, "chosen.json") == {"_path": "chosen.json"}
