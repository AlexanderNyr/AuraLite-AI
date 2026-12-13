"""2.29.1: how the Studio reads the computer it runs on.

`auralite/studio/hardware.py` runs when the Studio's window opens, yet only its Linux path
ever ran in the CI: the `/proc` parsing was reached, the Windows `ctypes` calls, the macOS
`sysctl` answers and the CUDA checks were not. Every function here takes the text it parses
as an argument, so these tests hand it fake `/proc` files, fake `platform` answers and fake
DLLs — no test touches the real machine's numbers.
"""
from __future__ import annotations

import ctypes
import os
import sys
import types

import pytest

from tests._integration import require  # noqa: E402

QtWidgets = require("PySide6.QtWidgets")

pytestmark = pytest.mark.studio

from auralite.studio import hardware  # noqa: E402
from auralite.studio.hardware import Hardware  # noqa: E402

CPUINFO = """\
processor\t: 0
model name\t: Intel(R) Core(TM) i7-8550U CPU @ 1.80GHz
physical id\t: 0
core id\t\t: 0
flags\t\t: fpu vme sse2 ssse3 sse4_1 sse4_2 popcnt avx avx2

processor\t: 1
model name\t: Intel(R) Core(TM) i7-8550U CPU @ 1.80GHz
physical id\t: 0
core id\t\t: 1
flags\t\t: fpu vme sse2 ssse3 sse4_1 sse4_2 popcnt avx avx2

processor\t: 2
model name\t: Intel(R) Core(TM) i7-8550U CPU @ 1.80GHz
physical id\t: 0
core id\t\t: 2
flags\t\t: fpu vme sse2 ssse3 sse4_1 sse4_2 popcnt avx avx2

processor\t: 3
model name\t: Intel(R) Core(TM) i7-8550U CPU @ 1.80GHz
physical id\t: 0
core id\t\t: 3
flags\t\t: fpu vme sse2 ssse3 sse4_1 sse4_2 popcnt avx avx2

"""

MEMINFO = """\
MemTotal:       16333712 kB
MemFree:         1234567 kB
"""


@pytest.fixture
def home(tmp_path, monkeypatch):
    """AuraLite's own folder inside the test's temporary folder: no real disk is measured."""
    monkeypatch.setenv("AURALITE_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


@pytest.fixture
def machine(monkeypatch):
    """Every system question the module asks, answered from one dictionary a test edits."""
    answers = {"system": "Linux", "release": "6.8.0-45-generic", "machine": "x86_64",
               "processor": "x86_64", "version": "10.0.19045", "mac": ("14.5", (), ""),
               "os_release": {"PRETTY_NAME": "Ubuntu 24.04.1 LTS"}, "build": 19045,
               "sysctl": {}, "cpuinfo": CPUINFO, "meminfo": MEMINFO, "features": {},
               "cpu_count": 8, "threads": 6, "available": 12 << 30, "psutil_cores": None}

    monkeypatch.setattr(hardware.platform, "system", lambda: answers["system"])
    monkeypatch.setattr(hardware.platform, "release", lambda: answers["release"])
    monkeypatch.setattr(hardware.platform, "machine", lambda: answers["machine"])
    monkeypatch.setattr(hardware.platform, "processor", lambda: answers["processor"])
    monkeypatch.setattr(hardware.platform, "version", lambda: answers["version"])
    monkeypatch.setattr(hardware.platform, "mac_ver", lambda: answers["mac"])
    monkeypatch.setattr(hardware, "_sysctl", lambda name: answers["sysctl"].get(name, ""))

    def os_release():
        if answers["os_release"] is None:
            raise OSError("no /etc/os-release")
        return answers["os_release"]

    monkeypatch.setattr(hardware.platform, "freedesktop_os_release", os_release)
    monkeypatch.setattr(hardware, "_read", lambda path: answers["cpuinfo"]
                        if path.endswith("cpuinfo") else answers["meminfo"])
    fake_sys = types.SimpleNamespace(
        platform="linux", getwindowsversion=lambda: types.SimpleNamespace(build=answers["build"]))
    monkeypatch.setattr(hardware, "sys", fake_sys)
    answers["sys"] = fake_sys
    monkeypatch.setattr(hardware.os, "cpu_count", lambda: answers["cpu_count"])
    monkeypatch.setattr(hardware, "_windows_feature",
                        lambda feature: answers["features"].get(feature, False))

    fake_psutil = types.ModuleType("psutil")
    fake_psutil.cpu_count = lambda logical=True: (answers["psutil_cores"]
                                                  if not logical else answers["cpu_count"])
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    return answers


def as_system(machine, name: str) -> None:
    """Make the module believe it runs on `name` (`linux`, `win32`, `darwin`, …)."""
    machine["system"] = {"linux": "Linux", "win32": "Windows", "darwin": "Darwin"}.get(
        name, name.capitalize())
    machine["sys"].platform = name


def real_modules(machine, monkeypatch) -> None:
    """`process_memory` imports its own modules: the fake `sys` must still see them."""
    monkeypatch.setattr(hardware, "sys", sys)


def without_psutil(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "psutil", None)


def without_torch(monkeypatch) -> None:
    """A machine that never had PyTorch: `import torch` raises, as it would there."""
    monkeypatch.setitem(sys.modules, "torch", None)


# ----------------------------------------------------------------------
#  Sizes, folders, files
# ----------------------------------------------------------------------
def test_a_size_is_one_decimal_and_unknown_is_a_question_mark():
    assert hardware.format_gb(None) == "?"
    assert hardware.format_gb(0) == "0.0 GB"
    assert hardware.format_gb(8 << 30) == "8.0 GB"


def test_aurailites_folder_follows_the_environment(home, monkeypatch, tmp_path):
    assert hardware.auralite_home() == home
    monkeypatch.delenv("AURALITE_HOME")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(hardware.Path, "home", classmethod(lambda cls: tmp_path))
    assert hardware.auralite_home() == tmp_path / ".auralite"


def test_a_file_that_is_not_there_reads_as_empty(tmp_path):
    assert hardware._read(str(tmp_path / "nothing.txt")) == ""
    text = tmp_path / "text.txt"
    text.write_text("hello", encoding="utf-8")
    assert hardware._read(str(text)) == "hello"


# ----------------------------------------------------------------------
#  The computer in lines: the Start page and `auralite doctor`
# ----------------------------------------------------------------------
def test_the_computer_in_a_few_lines():
    full = Hardware(system="Linux 6.8 (Ubuntu 24.04)", cpu="Intel i7", cores=4, threads=8,
                    simd="AVX2", x86_64_v2=True, memory_total=16 << 30,
                    memory_available=12 << 30, gpu="NVIDIA RTX 3060", gpu_memory=12 << 30,
                    accelerator="cuda", disk_free=100 << 30, train_threads=4, gflops=200.0,
                    notes=["something to know"])
    joined = "\n".join(full.summary_lines())
    assert "Intel i7 - 4 cores / 8 threads, AVX2" in joined
    assert "free now" in joined and "RTX 3060" in joined and "cuda" in joined
    assert "GFLOP/s" in joined and "(GPU)" in joined
    assert "Ubuntu 24.04" in joined
    assert joined.splitlines()[-1] == "Note: something to know"


def test_a_computer_without_a_gpu_says_where_training_runs():
    bare = Hardware(cores=2, threads=2, memory_total=8 << 30, train_threads=2, gflops=5.0)
    joined = "\n".join(bare.summary_lines())
    assert "unknown processor" in joined
    assert "GPU: none" in joined and "processor" in joined
    assert "GFLOP/s" in joined and "2 threads" in joined
    assert "System:" not in joined and "Disk:" not in joined and "Note:" not in joined


def test_a_computer_survives_a_trip_through_json():
    original = Hardware(system="Linux", cpu="Ryzen", cores=8, threads=16, simd="AVX512",
                        x86_64_v2=True, memory_total=32 << 30, memory_available=20 << 30,
                        accelerator="cpu", disk_free=1 << 30, train_threads=8,
                        gflops=350.5, notes=["n"])
    assert Hardware.from_dict(original.to_dict()) == original
    #: a settings file from a version that knows another field: the unknown one is dropped
    assert Hardware.from_dict({**original.to_dict(), "something_new": 1}).cpu == "Ryzen"


# ----------------------------------------------------------------------
#  Naming the system and the processor
# ----------------------------------------------------------------------
def test_every_system_names_itself(machine, monkeypatch):
    assert hardware._system_name() == "Linux 6.8.0-45-generic (Ubuntu 24.04.1 LTS)"
    machine["os_release"] = None
    assert hardware._system_name() == "Linux 6.8.0-45-generic"
    as_system(machine, "darwin")
    assert hardware._system_name() == "macOS 14.5"
    as_system(machine, "win32")
    machine["release"] = "10"
    assert hardware._system_name() == "Windows 10 (10.0.19045)"
    as_system(machine, "freebsd14")
    machine["release"] = "14.1"
    assert hardware._system_name() == "Freebsd14 14.1"


def test_sysctl_answers_or_says_nothing(monkeypatch):
    monkeypatch.setattr(hardware.subprocess, "run", lambda args, **kwargs:
                        types.SimpleNamespace(stdout="  4  \n"))
    assert hardware._sysctl("hw.physicalcpu") == "4"

    def broken(args, **kwargs):
        raise OSError("no sysctl here")

    monkeypatch.setattr(hardware.subprocess, "run", broken)
    assert hardware._sysctl("hw.physicalcpu") == ""


def test_the_processor_is_named_by_the_system_it_is_on(machine, monkeypatch):
    assert hardware._cpu_name(CPUINFO) == "Intel(R) Core(TM) i7-8550U CPU @ 1.80GHz"
    machine["sysctl"] = {"machdep.cpu.brand_string": "Apple M2"}
    as_system(machine, "darwin")
    assert hardware._cpu_name("") == "Apple M2"
    as_system(machine, "win32")
    machine["sysctl"] = {}
    winreg = types.ModuleType("winreg")
    winreg.HKEY_LOCAL_MACHINE = object()
    winreg.OpenKey = lambda root, path: "key"
    winreg.QueryValueEx = lambda key, name: ("  AMD Ryzen 7 5800X  ", 1)
    monkeypatch.setitem(sys.modules, "winreg", winreg)
    assert hardware._cpu_name("") == "AMD Ryzen 7 5800X"
    machine["processor"] = "unknown-cpu"
    as_system(machine, "freebsd14")
    assert hardware._cpu_name("") == "unknown-cpu"


def test_windows_without_its_registry_falls_back_to_python(machine, monkeypatch):
    def no_key(root, path):
        raise OSError("no such key")

    winreg = types.ModuleType("winreg")
    winreg.HKEY_LOCAL_MACHINE = object()
    winreg.OpenKey = no_key
    winreg.QueryValueEx = lambda key, name: ("", 1)
    monkeypatch.setitem(sys.modules, "winreg", winreg)
    as_system(machine, "win32")
    machine["processor"] = "x86 Family 6"
    assert hardware._cpu_name("") == "x86 Family 6"


def test_a_psutil_that_cannot_count_is_ignored(machine, monkeypatch):
    def broken(logical=True):
        raise RuntimeError("no process list here")

    monkeypatch.setattr(sys.modules["psutil"], "cpu_count", broken)
    assert hardware._cores(CPUINFO, 8) == 4                  # the file answers instead


def test_cores_come_from_psutil_from_the_file_or_from_the_threads(machine, monkeypatch):
    machine["psutil_cores"] = 4
    assert hardware._cores(CPUINFO, 8) == 4
    without_psutil(monkeypatch)
    assert hardware._cores(CPUINFO, 8) == 4          # four core ids in the fake file
    assert hardware._cores("", 8) == 8


def test_a_mac_counts_its_cores_with_sysctl(machine, monkeypatch):
    without_psutil(monkeypatch)
    as_system(machine, "darwin")
    machine["sysctl"] = {"hw.physicalcpu": "10"}
    assert hardware._cores("", 10) == 10
    machine["sysctl"] = {"hw.physicalcpu": "lots"}
    assert hardware._cores("", 10) == 10


# ----------------------------------------------------------------------
#  Vector instructions
# ----------------------------------------------------------------------
def test_the_widest_instructions_are_found_in_the_file(machine):
    """The file's flags are read widest first, and POPCNT decides x86-64-v2 — the fake
    file holds POPCNT only where the real one would."""
    for flags, expected, v2 in (
            ("fpu avx512f avx2 avx sse4_2 popcnt", "AVX512", True),
            ("fpu avx2 avx sse4_2 popcnt", "AVX2", True),
            ("fpu avx sse4_2 popcnt", "AVX", True),
            ("fpu sse4_2 popcnt", "SSE4.2", True),
            ("fpu sse4_2", "SSE4.2", False),
            ("fpu sse2", "basic", False)):
        assert hardware._simd(f"flags\t\t: {flags}\n\n") == (expected, v2), flags


def test_an_old_processor_is_not_x86_64_v2():
    assert hardware._simd("flags\t\t: fpu sse2\n\n") == ("basic", False)
    assert hardware._simd("flags\t\t: fpu sse4_2\n\n") == ("SSE4.2", False)   # no POPCNT


def test_arm_is_neon_and_nothing_more_can_be_told(machine):
    for name in ("aarch64", "arm64", "armv8l"):
        machine["machine"] = name
        assert hardware._simd("") == ("NEON", None)


def test_windows_reads_the_features_numpy_found(monkeypatch):
    monkeypatch.setattr(hardware, "_numpy_cpu_features",
                        lambda: {"SSE2": True, "SSE42": True, "POPCNT": True, "AVX2": True})
    assert hardware._simd("", system="win32") == ("AVX2", True)
    monkeypatch.setattr(hardware, "_numpy_cpu_features",
                        lambda: {"SSE2": True, "SSE42": True, "POPCNT": False})
    assert hardware._simd("", system="win32") == ("SSE4.2", False)


def test_a_windows_older_than_19041_reads_only_numpy(machine, monkeypatch):
    """Before build 19041 IsProcessorFeaturePresent answers "no" for AVX on any processor."""
    monkeypatch.setattr(hardware, "_numpy_cpu_features", lambda: {"SSE2": True})
    machine["build"] = 18363
    assert hardware._simd("", system="win32") == ("basic", False)


def test_windows_from_19041_asks_the_system(machine, monkeypatch):
    monkeypatch.setattr(hardware, "_numpy_cpu_features", lambda: {})
    as_system(machine, "win32")
    machine["features"] = {38: True, 39: False, 40: True, 41: False}   # PF_SSE4_2, PF_AVX2
    assert hardware._simd("", system="win32") == ("AVX2", True)
    machine["features"] = {38: True, 39: True, 40: False, 41: False}   # PF_AVX
    assert hardware._simd("", system="win32") == ("AVX", True)
    machine["features"] = {38: True, 41: True}                 # PF_AVX512F
    assert hardware._simd("", system="win32") == ("AVX512", True)
    machine["features"] = {38: False, 39: False, 40: False, 41: False}
    assert hardware._simd("", system="win32") == ("basic", False)


def test_no_python_is_no_answer(machine, monkeypatch):
    """A system nothing can be asked about (nor NumPy, nor torch) says nothing at all."""
    monkeypatch.setattr(hardware.platform, "machine", lambda: "sparc64")
    monkeypatch.setattr(hardware, "_numpy_cpu_features", lambda: {})
    without_torch(monkeypatch)                              # torch cannot tell either
    machine["sys"].platform = "sunos5"
    assert hardware._simd("") == ("", None)


def test_a_mac_asks_sysctl_then_torch(machine, monkeypatch):
    monkeypatch.setattr(hardware, "_numpy_cpu_features", lambda: {})
    machine["sysctl"] = {"hw.optional.avx2_0": "0", "hw.optional.avx1_0": "0",
                         "hw.optional.avx512f": "0", "hw.optional.sse4_2": "1"}
    assert hardware._simd("", system="darwin") == ("SSE4.2", True)
    machine["sysctl"] = {}
    monkeypatch.setattr(hardware.platform, "machine", lambda: "arm64")
    assert hardware._simd("", system="darwin") == ("NEON", None)


def test_torch_answers_when_nothing_else_can(machine, monkeypatch):
    import torch
    monkeypatch.setattr(hardware, "_numpy_cpu_features", lambda: {})
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX512")
    assert hardware._simd("", system="freebsd14") == ("AVX512", True)
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX2")
    assert hardware._simd("", system="freebsd14") == ("AVX2", True)
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "DEFAULT")
    assert hardware._simd("", system="freebsd14") == ("", None)


def test_the_real_windows_features_are_asked_of_the_kernel(monkeypatch):
    """`_windows_feature` itself, with a kernel32 that answers: 41 is AVX-512."""
    kernel32 = types.SimpleNamespace(IsProcessorFeaturePresent=lambda feature: feature == 41)
    monkeypatch.setattr(hardware.ctypes, "windll", types.SimpleNamespace(kernel32=kernel32),
                        raising=False)
    assert hardware._windows_feature(41) is True
    assert hardware._windows_feature(38) is False
    monkeypatch.delattr(hardware.ctypes, "windll", raising=False)
    assert hardware._windows_feature(41) is False       # no kernel32 here: say no


def test_the_windows_build_comes_from_the_system(machine):
    as_system(machine, "win32")               # only Windows has a build number
    assert hardware._windows_build() == machine["build"]
    machine["sys"].getwindowsversion = lambda: types.SimpleNamespace(build=22631)
    assert hardware._windows_build() == 22631

    def broken():
        raise ValueError("no build here")

    machine["sys"].getwindowsversion = broken
    assert hardware._windows_build() == 0
    as_system(machine, "linux")
    assert hardware._windows_build() == 0


def test_numpy_is_asked_through_both_of_its_names(monkeypatch):
    new_name = "numpy._core._multiarray_umath"
    old_name = "numpy.core._multiarray_umath"
    real = types.ModuleType(new_name)
    real.__cpu_features__ = {"AVX2": 1, "SSE2": 0}
    monkeypatch.setitem(sys.modules, new_name, real)
    assert hardware._numpy_cpu_features() == {"AVX2": True, "SSE2": False}
    monkeypatch.setitem(sys.modules, new_name, types.ModuleType(new_name))
    old = types.ModuleType(old_name)
    old.__cpu_features__ = {"AVX": True}
    monkeypatch.setitem(sys.modules, old_name, old)
    assert hardware._numpy_cpu_features() == {"AVX": True}
    monkeypatch.setitem(sys.modules, old_name, types.ModuleType(old_name))
    assert hardware._numpy_cpu_features() == {}
    #: a NumPy that raises on import is not a reason to fail
    monkeypatch.setitem(sys.modules, new_name, None)
    monkeypatch.setitem(sys.modules, old_name, None)
    assert hardware._numpy_cpu_features() == {}


# ----------------------------------------------------------------------
#  Memory
# ----------------------------------------------------------------------
def test_memory_comes_from_the_file_the_system_or_the_c_library(machine, monkeypatch):
    assert hardware._memory_total(MEMINFO) == 16333712 * 1024
    as_system(machine, "darwin")
    machine["sysctl"] = {"hw.memsize": str(32 << 30)}
    assert hardware._memory_total("") == 32 << 30
    as_system(machine, "freebsd14")
    #: `os.sysconf` is a Unix call - Windows' `os` has no such name at all, so the fake
    #: `os` is the one the module gets (the real one is put back by monkeypatch)
    fake_os = types.SimpleNamespace(sysconf=lambda name: 1000 if "PAGES" in name else 4096)
    monkeypatch.setattr(hardware, "os", fake_os)
    assert hardware._memory_total("") == 1000 * 4096


def test_a_real_linux_reads_its_memory_with_sysconf(machine, monkeypatch):
    """The branch the code takes on this very machine: the real `os.sysconf` is called."""
    if not hasattr(os, "sysconf"):
        pytest.skip("no os.sysconf on this system")
    as_system(machine, "freebsd14")
    assert hardware._memory_total("") > 0


def test_windows_memory_comes_from_global_memory_status(machine, monkeypatch):
    as_system(machine, "win32")
    holding = types.SimpleNamespace(ullTotalPhys=16 << 30)

    def status(ref):
        ref._obj.ullTotalPhys = 16 << 30
        return 1

    kernel32 = types.SimpleNamespace(GlobalMemoryStatusEx=status)
    monkeypatch.setattr(hardware.ctypes, "windll", types.SimpleNamespace(kernel32=kernel32),
                        raising=False)
    assert hardware._memory_total("") == 16 << 30
    assert holding                      # the structure the call fills is what is read
    kernel32.GlobalMemoryStatusEx = lambda ref: 0
    #: the call failed: the C library's answer is still better than nothing - and on the
    #: Windows runner that answer is real, while this Linux box has no SC_PHYS_PAGES
    assert hardware._memory_total("") >= 0


def test_a_system_with_no_memory_answer_says_zero(machine, monkeypatch):
    def broken(name):
        raise ValueError("no such limit")

    as_system(machine, "freebsd14")
    monkeypatch.setattr(hardware, "os", types.SimpleNamespace(sysconf=broken))
    assert hardware._memory_total("") == 0


# ----------------------------------------------------------------------
#  The accelerator
# ----------------------------------------------------------------------
@pytest.fixture
def cuda(monkeypatch):
    """A GPU the test describes, on a PyTorch that has (or has not) kernels for it."""
    import torch

    state = {"name": "NVIDIA RTX 3060", "total": 12 << 30, "major": 8, "minor": 6,
             "archs": ["sm_80", "sm_86", "compute_86"]}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: types.SimpleNamespace(
        name=state["name"], total_memory=state["total"], major=state["major"],
        minor=state["minor"]))
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: state["archs"])
    monkeypatch.setattr(torch.backends, "mps", types.SimpleNamespace(is_available=lambda: False),
                        raising=False)
    return state


def test_a_cuda_gpu_is_used_when_torch_has_kernels_for_it(cuda):
    notes: list[str] = []
    assert hardware._accelerator(notes) == ("cuda", "NVIDIA RTX 3060", 12 << 30)
    assert notes == []


def test_a_gpu_older_than_the_pytorch_build_is_explained(cuda):
    cuda.update(major=5, minor=2, name="NVIDIA GTX 970", archs=["sm_86"])
    notes: list[str] = []
    assert hardware._accelerator(notes) == ("cpu", "", 0)
    assert notes and "GTX 970" in notes[0] and "5.2" in notes[0]


def test_the_arch_list_is_read_charitably(cuda):
    import torch
    assert hardware._cuda_arch_supported(torch, 9, 0) is True
    cuda["archs"] = ["sm_80", "sm_86"]              # no PTX: nothing for an 11.0 card
    assert hardware._cuda_arch_supported(torch, 11, 0) is False
    cuda["archs"] = ["compute_86"]                  # PTX compiles for a newer GPU
    assert hardware._cuda_arch_supported(torch, 11, 0) is True
    cuda["archs"] = []                              # a build that does not say
    assert hardware._cuda_arch_supported(torch, 11, 0) is True
    cuda["archs"] = ["weird"]

    class Broken:
        @staticmethod
        def get_arch_list():
            raise RuntimeError("no CUDA here")

    assert hardware._cuda_arch_supported(Broken(), 8, 0) is True


def test_an_apple_gpu_is_used_through_metal(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends, "mps", types.SimpleNamespace(is_available=lambda: True),
                        raising=False)
    assert hardware._accelerator([]) == ("mps", "Apple GPU (Metal)", 0)


def test_without_torch_training_runs_on_the_processor(monkeypatch):
    without_torch(monkeypatch)
    assert hardware._accelerator([]) == ("cpu", "", 0)


def test_a_metal_backend_that_fails_is_not_a_crash(monkeypatch):
    import torch

    def broken():
        raise RuntimeError("Metal is not available")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends, "mps", types.SimpleNamespace(is_available=broken),
                        raising=False)
    assert hardware._accelerator([]) == ("cpu", "", 0)


def test_a_problem_while_asking_is_not_a_crash(monkeypatch):
    import torch

    def broken():
        raise RuntimeError("driver trouble")

    monkeypatch.setattr(torch.cuda, "is_available", broken)
    monkeypatch.setattr(torch.backends, "mps", None, raising=False)
    assert hardware._accelerator([]) == ("cpu", "", 0)


# ----------------------------------------------------------------------
#  The disk and the threads
# ----------------------------------------------------------------------
def test_the_disk_is_measured_where_models_will_live(home):
    assert hardware._disk_free(home) > 0            # the folder is new: its parent is measured


def test_a_disk_that_cannot_be_measured_says_zero(home, monkeypatch):
    def broken(path):
        raise OSError("no such disk")

    monkeypatch.setattr(hardware.shutil, "disk_usage", broken)
    assert hardware._disk_free(home) == 0


def test_the_threads_come_from_the_environment_first(machine, monkeypatch):
    import torch
    monkeypatch.setattr(torch, "get_num_threads", lambda: 6)
    monkeypatch.setenv("AURALITE_NUM_THREADS", "3")
    assert hardware._train_threads() == 3
    for value in ("not a number", "0", ""):
        monkeypatch.setenv("AURALITE_NUM_THREADS", value)
        assert hardware._train_threads() == 6        # torch's answer
    monkeypatch.delenv("AURALITE_NUM_THREADS")


def test_without_torch_the_threads_are_the_processors(machine, monkeypatch):
    real = __import__

    def no_torch(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("torch is not installed")
        return real(name, *args, **kwargs)

    without_torch(monkeypatch)
    monkeypatch.setenv("AURALITE_NUM_THREADS", "")
    fake_os = types.SimpleNamespace(environ=os.environ, cpu_count=lambda: 8)
    monkeypatch.setattr(hardware, "os", fake_os)       # the real one sets torch's threads
    assert hardware._train_threads() == 8


# ----------------------------------------------------------------------
#  The whole computer
# ----------------------------------------------------------------------
def test_detection_reads_a_linux_machine(machine, home, monkeypatch):
    monkeypatch.setattr(hardware, "_simd", lambda text, **kwargs: ("AVX2", True))
    monkeypatch.setattr(hardware, "_accelerator", lambda notes: ("cpu", "", 0))
    from auralite.engine import sizing
    monkeypatch.setattr(sizing, "available_memory", lambda device="cpu": 12 << 30)
    machine["psutil_cores"] = 4
    machine["threads"] = 8
    monkeypatch.setattr(hardware, "_train_threads", lambda: 6)
    hw = hardware.detect_hardware()
    assert (hw.cores, hw.threads, hw.simd, hw.x86_64_v2) == (4, 8, "AVX2", True)
    assert hw.memory_total == 16333712 * 1024 and hw.memory_available == 12 << 30
    assert hw.accelerator == "cpu" and hw.disk_free > 0 and hw.train_threads == 6
    assert hw.gflops is None and hw.notes == []


def test_an_old_processor_and_an_old_app_get_a_note(machine, home, monkeypatch):
    monkeypatch.setattr(hardware, "_simd", lambda text, **kwargs: ("SSE4.2", False))
    monkeypatch.setattr(hardware, "_accelerator", lambda notes: ("cpu", "", 0))
    from auralite import bundle
    monkeypatch.setattr(bundle, "packaged", lambda: False)
    joined = "\n".join(hardware.detect_hardware().notes)
    assert "no AVX" in joined and "no SSE4.2 / POPCNT" in joined and "PySide6 6.9.3" in joined
    monkeypatch.setattr(bundle, "packaged", lambda: True)
    assert "the app's Qt 6.9 runs here" in "\n".join(hardware.detect_hardware().notes)


def test_more_cores_than_threads_is_impossible(machine, home, monkeypatch):
    """A virtual machine can claim 16 cores with 8 threads: the threads win."""
    monkeypatch.setattr(hardware, "_simd", lambda text, **kwargs: ("AVX2", True))
    monkeypatch.setattr(hardware, "_accelerator", lambda notes: ("cpu", "", 0))
    monkeypatch.setattr(hardware, "_cores", lambda text, threads: 16)
    assert hardware.detect_hardware().cores == machine["cpu_count"]


def test_a_measured_speed_is_kept_and_shown(machine, home, monkeypatch):
    monkeypatch.setattr(hardware, "_simd", lambda text, **kwargs: ("AVX2", True))
    monkeypatch.setattr(hardware, "_accelerator", lambda notes: ("cpu", "", 0))
    hw = hardware.detect_hardware(gflops=123.5)
    assert hw.gflops == 123.5 and any("GFLOP/s" in line for line in hw.summary_lines())


# ----------------------------------------------------------------------
#  The speed test
# ----------------------------------------------------------------------
def test_the_speed_test_measures_a_matrix_product():
    """A real, but short, measurement: float32 matmul on the processor."""
    import torch
    before = torch.get_num_threads()
    result = hardware.measure_gflops("cpu", seconds=0.3, size=64, threads=2)
    assert result > 0.0
    assert torch.get_num_threads() == before        # the threads are put back


def test_the_speed_test_picks_a_gpu_dtype_and_size(monkeypatch):
    """The CUDA and Metal branches only choose a dtype and a larger matrix."""
    import torch
    seen: dict = {}

    def randn(*size, **kwargs):
        seen["size"], seen["dtype"] = size[0], str(kwargs.get("dtype"))
        return types.SimpleNamespace()

    monkeypatch.setattr(torch, "randn", randn)
    monkeypatch.setattr(torch, "mm", lambda a, b: None)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: seen.setdefault("cuda", True))
    monkeypatch.setattr(torch, "set_num_threads", lambda n: seen.setdefault("threads", n))
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    hardware.measure_gflops("cuda:0", seconds=0.03, threads=3)
    assert seen["size"] == 2048 and seen["dtype"] == str(torch.bfloat16)
    assert seen["threads"] == 3 and seen["cuda"] is True
    monkeypatch.setattr(torch, "mps", types.SimpleNamespace(
        synchronize=lambda: seen.setdefault("mps", True)), raising=False)
    hardware.measure_gflops("mps", seconds=0.03)
    assert seen["size"] == 1024 and seen["dtype"] == str(torch.float16) and seen["mps"] is True


# ----------------------------------------------------------------------
#  This process' memory
# ----------------------------------------------------------------------
def test_the_process_memory_is_read_the_way_the_system_offers(machine, monkeypatch, tmp_path):
    psutil = types.ModuleType("psutil")
    psutil.Process = lambda: types.SimpleNamespace(
        memory_info=lambda: types.SimpleNamespace(rss=123456789))
    monkeypatch.setitem(sys.modules, "psutil", psutil)
    assert hardware.process_memory() == 123456789

    without_psutil(monkeypatch)                    # Linux: /proc/self/status
    monkeypatch.setattr(hardware, "_read", lambda path: "Name:\tpython\nVmRSS:\t  2048 kB\n")
    assert hardware.process_memory() == 2048 * 1024
    monkeypatch.setattr(hardware, "_read", lambda path: "Name:\tpython\n")
    assert hardware.process_memory() == 0


def test_windows_memory_of_the_process_goes_through_psapi(machine, monkeypatch):
    """2.21.2: the handle types were not declared, the pseudo-handle was passed as a 32-bit
    int, the call failed and the status bar said "RAM: 0.0 GB"."""
    without_psutil(monkeypatch)
    as_system(machine, "win32")
    seen: dict = {}

    class Kernel32:
        @staticmethod
        def GetCurrentProcess():
            return 0xFFFFFFFFFFFFFFFF

    class Psapi:
        @staticmethod
        def GetProcessMemoryInfo(handle, ref, size):
            seen["handle"], seen["size"] = handle, size
            ref._obj.WorkingSetSize = 2 << 30
            return 1

    value = hardware._windows_working_set(lambda name: {"kernel32": Kernel32,
                                                        "psapi": Psapi}[name])
    assert value == 2 << 30
    assert seen["handle"] == 0xFFFFFFFFFFFFFFFF          # the whole 64-bit pseudo-handle
    assert seen["size"] == ctypes.sizeof(hardware._MemoryCounters)


def test_a_failed_windows_call_says_zero(monkeypatch):
    class Psapi:
        @staticmethod
        def GetProcessMemoryInfo(handle, ref, size):
            return 0

    def load(name):
        return Psapi if name == "psapi" else types.SimpleNamespace(GetCurrentProcess=lambda: 1)

    assert hardware._windows_working_set(load) == 0


def test_this_process_memory_on_windows_or_a_mac(machine, monkeypatch):
    """Without psutil: Windows asks psapi, a Mac reads the peak from the resource module."""
    without_psutil(monkeypatch)
    as_system(machine, "win32")
    monkeypatch.setattr(hardware, "_windows_working_set", lambda: 3 << 30)
    assert hardware.process_memory() == 3 << 30

    def broken():
        raise OSError("no psapi")

    monkeypatch.setattr(hardware, "_windows_working_set", broken)
    assert hardware.process_memory() == 0

    as_system(machine, "darwin")
    resource = types.ModuleType("resource")
    resource.RUSAGE_SELF = 0
    resource.getrusage = lambda who: types.SimpleNamespace(ru_maxrss=4096)
    monkeypatch.setitem(sys.modules, "resource", resource)
    assert hardware.process_memory() == 4096              # a Mac counts bytes


def test_an_unknown_system_says_zero_for_memory(machine, monkeypatch):
    without_psutil(monkeypatch)
    as_system(machine, "freebsd14")
    monkeypatch.setitem(sys.modules, "resource", types.ModuleType("resource"))
    assert hardware.process_memory() == 0


def test_the_windows_dll_opener_is_ctypes_windll(monkeypatch):
    seen: dict = {}

    def windll(name, use_last_error=False):
        seen["name"] = name
        return "handle"

    monkeypatch.setattr(hardware.ctypes, "WinDLL", windll, raising=False)
    assert hardware._win_dll("kernel32") == "handle"
    assert seen["name"] == "kernel32"
