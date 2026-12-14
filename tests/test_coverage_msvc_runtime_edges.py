"""Windows DLL selection/loading paths tested without requiring Windows."""
from __future__ import annotations

import ctypes
from unittest.mock import Mock

from auralite.studio import msvc_runtime as runtime


def test_package_dir_handles_discovery_errors(monkeypatch):
    monkeypatch.setattr(runtime, "find_spec", lambda _name: (_ for _ in ()).throw(ImportError("bad import")))
    assert runtime._package_dir("broken") is None
    monkeypatch.setattr(runtime, "find_spec", lambda _name: (_ for _ in ()).throw(ValueError("bad spec")))
    assert runtime._package_dir("broken") is None


def test_loaded_module_windows_handle_and_path_cases(monkeypatch):
    monkeypatch.setattr(runtime.sys, "platform", "win32")

    class Kernel:
        def __init__(self, handle, length=0):
            self.GetModuleHandleW = Mock(return_value=handle)
            self.GetModuleFileNameW = Mock(side_effect=self._filename(length))

        @staticmethod
        def _filename(length):
            def fill(_handle, buffer, _size):
                buffer.value = "C:/Windows/System32/example.dll"
                return length
            return fill

    current = Kernel(None)
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_args, **_kwargs: current, raising=False)
    assert runtime.loaded_module("missing.dll") == ""

    current = Kernel(123, 10)
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_args, **_kwargs: current, raising=False)
    assert runtime.loaded_module("present.dll") == "C:/Windows"
    current.GetModuleHandleW.assert_called_once_with("present.dll")

    current = Kernel(123, 0)
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_args, **_kwargs: current, raising=False)
    assert runtime.loaded_module("present.dll") == "?"

    monkeypatch.setattr(ctypes, "WinDLL", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("no kernel32")), raising=False)
    assert runtime.loaded_module("present.dll") == ""


def test_prepare_runtime_cached_missing_and_dll_load_failure(monkeypatch):
    monkeypatch.setattr(runtime, "_preloaded", [])
    monkeypatch.setattr(runtime.sys, "platform", "linux")
    assert runtime.prepare_runtime() is None

    cached = runtime.RuntimeCopy("cached.dll", (14, 44, 0, 0), "system")
    handle = object()
    monkeypatch.setattr(runtime, "_preloaded", [(cached, handle)])
    assert runtime.prepare_runtime() is cached

    monkeypatch.setattr(runtime, "_preloaded", [])
    monkeypatch.setattr(runtime.sys, "platform", "win32")
    monkeypatch.setattr(runtime, "runtime_copies", lambda: [])
    monkeypatch.setattr(runtime, "loaded_runtime", lambda: "")
    assert runtime.prepare_runtime() is None

    selected = runtime.RuntimeCopy("runtime.dll", (14, 45, 1, 0), "system")
    monkeypatch.setattr(runtime, "runtime_copies", lambda: [selected])
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("bad dll")), raising=False)
    assert runtime.prepare_runtime() is None


def test_prepare_runtime_loads_selected_copy_and_keeps_handle(monkeypatch):
    monkeypatch.setattr(runtime, "_preloaded", [])
    monkeypatch.setattr(runtime.sys, "platform", "win32")
    selected = runtime.RuntimeCopy("runtime.dll", (14, 45, 1, 0), "system")
    monkeypatch.setattr(runtime, "runtime_copies", lambda: [selected])
    monkeypatch.setattr(runtime, "loaded_runtime", lambda: "")
    handle = object()
    paths = []
    monkeypatch.setattr(ctypes, "WinDLL", lambda path: paths.append(path) or handle, raising=False)
    assert runtime.prepare_runtime() is selected
    assert runtime._preloaded == [(selected, handle)]
    assert paths == ["runtime.dll"]


def test_runtime_copy_list_skips_nonexistent_and_unversioned_dlls(monkeypatch, tmp_path):
    root = tmp_path / "system"
    root.mkdir()
    (root / runtime.DLL).write_bytes(b"no version data")
    monkeypatch.setattr(runtime, "_package_dir", lambda _name: None)
    assert runtime.runtime_copies(root) == []


def test_system_dir_uses_windows_environment_fallbacks(monkeypatch):
    monkeypatch.setenv("SystemRoot", "C:/System")
    monkeypatch.setenv("windir", "D:/Windows")
    assert str(runtime._system_dir()) == "C:/System/System32"

    monkeypatch.delenv("SystemRoot")
    assert str(runtime._system_dir()) == "D:/Windows/System32"

    monkeypatch.delenv("windir")
    assert str(runtime._system_dir()) == "C:\\Windows/System32"
