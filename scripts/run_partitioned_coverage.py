#!/usr/bin/env python3
"""Run the CI coverage suite file-by-file, appending data and retaining a failure log.

This mirrors ``pytest tests/ --cov=auralite`` while isolating collection/runtime stalls to
one test module. The CI coverage job excludes only ``tests/bench_generation.py`` (which does
not match pytest's default test filename patterns anyway). Run from the repository root.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
LOG = ROOT / "partitioned-coverage.log"
RESULTS = ROOT / "partitioned-coverage-results.txt"
files = sorted(TESTS.rglob("test*.py"))

# This is also the explicit exclusion in the CI coverage workflow.
files = [p for p in files if p.relative_to(ROOT).as_posix() != "tests/bench_generation.py"]

env = os.environ.copy()
env.setdefault("QT_QPA_PLATFORM", "offscreen")
env.setdefault("OMP_NUM_THREADS", "1")
env.setdefault("MKL_NUM_THREADS", "1")
env.setdefault("AURALITE_NUM_THREADS", "1")

passed: list[str] = []
failed: list[tuple[str, int]] = []
with LOG.open("w", encoding="utf-8") as log:
    log.write(f"Running {len(files)} test files with per-file pytest-cov append.\n")
    log.flush()
    for index, path in enumerate(files, 1):
        rel = path.relative_to(ROOT).as_posix()
        command = [sys.executable, "-m", "pytest", "-q", "--tb=line", rel,
                   "--cov=auralite", "--cov-append", "--cov-report="]
        log.write(f"\n[{index}/{len(files)}] {rel}\n")
        log.flush()
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                                stderr=subprocess.STDOUT, check=False)
        if result.returncode == 0:
            passed.append(rel)
            state = "PASS"
        else:
            failed.append((rel, result.returncode))
            state = f"FAIL({result.returncode})"
        log.write(f"[{index}/{len(files)}] {state} {rel}\n")
        log.flush()
        RESULTS.write_text(
            f"Completed {index}/{len(files)} test files.\n"
            f"Passed: {len(passed)}\nFailed: {len(failed)}\n\n"
            + "\n".join(f"PASS {name}" for name in passed)
            + ("\n" if passed else "")
            + "\n".join(f"FAIL({code}) {name}" for name, code in failed),
            encoding="utf-8",
        )

with LOG.open("a", encoding="utf-8") as log:
    log.write(f"\nFinished: {len(passed)} passed files, {len(failed)} failed files.\n")
print(f"Finished {len(files)} files: {len(passed)} passed, {len(failed)} failed.")
if failed:
    print("See partitioned-coverage-results.txt and partitioned-coverage.log for details.")
    sys.exit(1)
