"""Deterministic tests for sandbox policy, filesystem and subprocess edge paths."""
from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from auralite.agent import sandbox as sandbox_module
from auralite.agent.sandbox import Sandbox, SandboxResult


def test_result_properties_and_output_formatting():
    assert SandboxResult().success
    assert not SandboxResult(returncode=1).success
    assert not SandboxResult(timed_out=True).success
    assert not SandboxResult(blocked=True).success
    assert not SandboxResult(error="oops").success
    assert "Command blocked" in SandboxResult(blocked=True, error="policy").combined_output()
    result = SandboxResult(timed_out=True, stdout="out", stderr="err", error="bad")
    assert "timed out" in result.combined_output()
    assert "[stderr]" in result.combined_output()
    assert "[error] bad" in result.combined_output()
    assert "truncated" in SandboxResult(stdout="12345").combined_output(max_chars=3)


def test_sandbox_configuration_context_and_cleanup_errors(monkeypatch, tmp_path):
    owned = Sandbox(timeout="2", memory_limit_mb=3, file_limit_mb=4)  # type: ignore[arg-type]
    assert owned.timeout == 2.0 and owned.memory_limit_mb == 3 and owned.file_limit_mb == 4
    assert owned.__enter__() is owned
    monkeypatch.setattr(owned._workdir_obj, "cleanup", lambda: (_ for _ in ()).throw(OSError("busy")))
    owned.cleanup()
    assert owned._workdir_obj is None
    owned.cleanup()

    existing = Sandbox(workdir=str(tmp_path / "provided"), allow_network=False,
                       shell_whitelist={"echo", "curl"})
    assert existing._workdir_obj is None
    assert existing.shell_whitelist == {"echo"}
    assert (tmp_path / "provided").is_dir()
    existing.cleanup()


def test_python_and_file_methods_handle_filesystem_failures(monkeypatch, tmp_path):
    sb = Sandbox(workdir=str(tmp_path / "work"))
    original_write = Path.write_text

    def fail_script_write(path, *args, **kwargs):
        if path.name == "_agent_script.py":
            raise OSError("disk full")
        return original_write(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_script_write)
    assert "Could not write script" in sb.run_python("pass").error
    monkeypatch.setattr(Path, "write_text", original_write)

    assert "File not found" in sb.read_file("missing.txt").error
    assert "Not a directory" in sb.list_files("missing").error
    assert sb.write_file("nested/a.txt", "abcdef").success
    assert "abc" in sb.read_file("nested/a.txt", max_chars=3).stdout
    assert "truncated at 3" in sb.read_file("nested/a.txt", max_chars=3).stdout
    assert sb.list_files("nested").stdout.startswith("FILE")
    (sb.workdir / "nested" / "subdir").mkdir()
    assert "DIR   subdir/" in sb.list_files("nested").stdout
    assert sb.list_files("empty").error
    (sb.workdir / "empty").mkdir()
    assert sb.list_files("empty").stdout == "(empty directory)"

    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    (sb.workdir / "escape").symlink_to(outside)
    assert "Path escape attempt" in sb.read_file("escape").error
    assert "Path escape attempt" in sb.write_file("../outside.txt", "x").error
    assert "Path escape attempt" in sb.list_files("../").error


def test_shell_parse_empty_blocklist_windows_and_dispatch(monkeypatch, tmp_path):
    sb = Sandbox(workdir=str(tmp_path / "shell"))
    malformed = sb.run_shell("'unterminated")
    assert malformed.blocked and "parse error" in malformed.error
    assert "Empty command" in sb.run_shell("  ").error
    assert sb.run_shell("sudo id").blocked
    assert sb.run_shell("unknown-command").blocked
    assert sb.run_shell("/tmp/RM.EXE -rf /").blocked

    monkeypatch.setattr(sb, "_is_windows", True)
    sb.shell_whitelist.add("echo")
    called = {}

    def run_cmd(cmd, **kwargs):
        called["cmd"] = cmd
        called["kwargs"] = kwargs
        return SandboxResult(stdout="ok")

    monkeypatch.setattr(sb, "_run_cmd", run_cmd)
    assert sb.run_shell("echo hi").stdout == "ok"
    assert called["cmd"] == ["cmd", "/c", "echo hi"]


def test_install_package_validation_and_command_options(monkeypatch, tmp_path):
    sb = Sandbox(workdir=str(tmp_path / "install"))
    assert sb.install_package("name;rm -rf /").blocked
    observed = {}

    def run_cmd(cmd, **kwargs):
        observed["cmd"] = cmd
        observed["kwargs"] = kwargs
        return SandboxResult(stdout="installed")

    monkeypatch.setattr(sb, "_run_cmd", run_cmd)
    assert sb.install_package("demo>=1.0").stdout == "installed"
    assert observed["kwargs"] == {"label": "pip", "timeout_override": 120.0}
    assert observed["cmd"][-1] == "demo>=1.0"


def test_child_environment_secret_home_network_and_extra_env(monkeypatch, tmp_path):
    monkeypatch.setenv("AURALITE_TEST_TOKEN", "secret")
    monkeypatch.setenv("AURALITE_TEST_PRIVATE_KEY", "private")
    monkeypatch.setenv("AURALITE_SANDBOX_KEEP_HOME", "")
    sb = Sandbox(workdir=str(tmp_path / "env"), allow_network=False)
    env = sb._child_env({"CUSTOM_VALUE": 42, "AURALITE_TEST_TOKEN": "override"})
    assert "AURALITE_TEST_PRIVATE_KEY" not in env
    assert env["AURALITE_TEST_TOKEN"] == "override"
    assert env["CUSTOM_VALUE"] == "42"
    assert env["HOME"] == str(sb.workdir)
    assert env["USERPROFILE"] == str(sb.workdir)
    assert env["TMPDIR"] == str(sb.workdir / ".tmp")
    assert env["PYTHONPYCACHEPREFIX"] == str(sb.workdir / ".pycache")
    assert env["http_proxy"] == "http://127.0.0.1:9"
    assert env["NO_PROXY"] == ""

    monkeypatch.setenv("AURALITE_SANDBOX_KEEP_HOME", "1")
    no_strip = Sandbox(workdir=str(tmp_path / "unstripped"), strip_secret_env=False)
    env2 = no_strip._child_env()
    assert env2["AURALITE_TEST_TOKEN"] == "secret"
    assert "HOME" in env2


def test_preexec_resource_limits_and_windows_noop(monkeypatch, tmp_path):
    sb = Sandbox(workdir=str(tmp_path / "limits"), timeout=2,
                 file_limit_mb=3, memory_limit_mb=4)
    fake_resource = SimpleNamespace(
        RLIMIT_CPU=1, RLIMIT_FSIZE=2, RLIMIT_AS=3,
        calls=[],
    )
    fake_resource.setrlimit = lambda kind, limits: fake_resource.calls.append((kind, limits))
    monkeypatch.setitem(__import__("sys").modules, "resource", fake_resource)
    calls = []
    monkeypatch.setattr(os, "setsid", lambda: calls.append("setsid"))
    setup = sb._preexec()
    assert callable(setup)
    setup()
    assert calls == ["setsid"]
    assert fake_resource.calls == [(1, (7, 9)), (2, (3 * 1024**2, 3 * 1024**2)),
                                   (3, (4 * 1024**2, 4 * 1024**2))]

    monkeypatch.setattr(sb, "_is_windows", True)
    assert sb._preexec() is None

    monkeypatch.setattr(sb, "_is_windows", False)
    no_limits = Sandbox(workdir=str(tmp_path / "no-limits"), timeout=-5,
                        file_limit_mb=0, memory_limit_mb=0)
    assert no_limits._preexec() is None
    monkeypatch.setattr(os, "setsid", lambda: (_ for _ in ()).throw(OSError("unsupported")))
    fake_resource.setrlimit = lambda *_args: (_ for _ in ()).throw(RuntimeError("not permitted"))
    no_limits.timeout = 1
    no_limits.file_limit_mb = 1
    setup = no_limits._preexec()
    assert setup is not None
    setup()


def test_kill_tree_uses_process_group_then_fallback(monkeypatch, tmp_path):
    sb = Sandbox(workdir=str(tmp_path / "kill"))
    proc = SimpleNamespace(pid=123, kill=Mock())
    calls = []
    monkeypatch.setattr(os, "getpgid", lambda _pid: 42)
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: calls.append((pgid, sig)))
    sb._kill_tree(proc)
    assert calls == [(42, 9)] and not proc.kill.called

    monkeypatch.setattr(os, "killpg", lambda *_args: (_ for _ in ()).throw(OSError("no group")))
    sb._kill_tree(proc)
    proc.kill.assert_called_once()

    monkeypatch.setattr(sb, "_is_windows", True)
    proc.kill.side_effect = OSError("already dead")
    sb._kill_tree(proc)


def test_run_command_handles_spawn_errors(monkeypatch, tmp_path):
    sb = Sandbox(workdir=str(tmp_path / "spawn"))
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_k: (_ for _ in ()).throw(FileNotFoundError()))
    missing = sb._run_cmd(["not-found"])
    assert missing.returncode == 127 and "Executable not found" in missing.error

    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_k: (_ for _ in ()).throw(PermissionError("denied")))
    denied = sb._run_cmd(["forbidden"])
    assert denied.returncode == 1 and denied.error == "denied"


def test_run_command_timeout_and_output_capture(monkeypatch, tmp_path):
    sb = Sandbox(workdir=str(tmp_path / "proc"), timeout=0.01)

    class FakeProcess:
        pid = 9876
        returncode = 0

        def __init__(self):
            self.communicate_calls = 0

        def communicate(self, timeout=None):
            self.communicate_calls += 1
            if self.communicate_calls == 1:
                raise subprocess.TimeoutExpired("cmd", timeout)  # type: ignore[arg-type]
            return "o" * 100, "err"

    proc = FakeProcess()
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_k: proc)
    monkeypatch.setattr(sb, "_kill_tree", lambda _proc: None)
    monkeypatch.setattr(sb, "_child_env", lambda _extra: {})
    result = sb._run_cmd(["fake"])
    assert result.timed_out and result.returncode == -1
    assert result.stderr == "err"
    assert proc.communicate_calls == 2


def test_windows_spawn_flags_and_child_environment_forwarding(monkeypatch, tmp_path):
    sb = Sandbox(workdir=str(tmp_path / "windows"), timeout=1)
    monkeypatch.setattr(sb, "_is_windows", True)
    monkeypatch.setattr(sb, "_child_env", lambda extra: {"forwarded": extra["key"]})
    captured = {}

    class FakeProcess:
        pid = 321
        returncode = 0

        def communicate(self, timeout=None):
            return "ok", ""

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return FakeProcess()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    result = sb._run_cmd(["child"], extra_env={"key": "value"})
    assert result.stdout == "ok"
    assert captured["kwargs"]["creationflags"] == 0x08000000
    assert captured["kwargs"]["env"] == {"forwarded": "value"}
    assert "preexec_fn" not in captured["kwargs"]


def test_output_caps_utf8_bytes_and_line_count(tmp_path):
    sb = Sandbox(workdir=str(tmp_path / "caps"), max_output_bytes=8)
    assert "output truncated" in sb._cap("abcdefghijk")
    many_lines = "\n".join(str(i) for i in range(sandbox_module.MAX_OUTPUT_LINES + 3))
    capped = Sandbox(workdir=str(tmp_path / "linecaps"), max_output_bytes=10000)._cap(many_lines)
    assert "more lines truncated" in capped
    assert len(capped.splitlines()) == sandbox_module.MAX_OUTPUT_LINES + 1
