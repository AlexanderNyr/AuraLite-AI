"""Every branch of ``auralite/cli.py`` the rest of the suite does not reach.

The suite's coverage gate is 100% (pyproject ``fail_under`` and
``--cov-fail-under`` in CI), and `cli.py` is the largest file in the package:
its missing lines are the error paths (bad flags, unreadable files, engines
that refuse to load), the direct unit branches of the progress printers and
the run-library corners.  The tests below drive `main([...])` exactly the way
a user would — with monkeypatched engines where the real work would download,
train or open a window — and call the small helpers directly where a command
line cannot reach them (a signal handler in another thread, a stream whose
``isatty`` raises).

Every test asserts the exit code and, where it matters, the message the CLI
printed, so the branches stay covered for behavioural reasons, not for the
percentage alone.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import os
import shutil
import signal
import struct
import sys
import threading
import types
import wave
from pathlib import Path

import pytest

from auralite import cli
from auralite import runs as runlib
from auralite.cli import main

TEXT = ("The quick brown fox jumps over the lazy dog. A stitch in time saves nine. "
        "Where there is a will, there is a way. 0123456789 plus is ?\n") * 30
TINY = {"d_model": 32, "n_heads": 4, "n_layers": 1, "d_ff": 64, "seq_length": 16,
        "batch_size": 8, "epochs": 2, "seed": 0, "bpe_vocab_size": 120, "val_split": 0.1,
        "progress_every_seconds": 100}


# ----------------------------------------------------------------------#
#  fixtures
# ----------------------------------------------------------------------#
@pytest.fixture()
def home(tmp_path, monkeypatch):
    """A run library of its own, like ``tests/test_runs_v220.py``."""
    path = tmp_path / "home"
    monkeypatch.setenv("AURALITE_HOME", str(path))
    monkeypatch.delenv(runlib.NO_RUNS_ENV, raising=False)
    monkeypatch.setattr(runlib, "METRIC_SECONDS", 0.0)
    return path


@pytest.fixture()
def files(tmp_path, monkeypatch):
    """The working folder of a train command: data and tiny parameters."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "t.txt").write_text(TEXT, encoding="utf-8")
    (tmp_path / "p.json").write_text(json.dumps(TINY), encoding="utf-8")
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")
    return tmp_path


def _fake_engine_train(monkeypatch, *, summary=None, train_exc=None, save_exc=None):
    """`AuraLiteEngine.train`/`save_model` that answer without training."""
    from auralite.engine import AuraLiteEngine
    summary = {"stop_reason": "finished", "val_loss": 0.5} if summary is None else summary

    def train(self, data, params, **kwargs):
        if train_exc is not None:
            raise train_exc
        self.last_train_summary = dict(summary)
        return dict(summary)

    def save(self, path, **kwargs):
        if save_exc is not None:
            raise save_exc
        Path(path).write_bytes(b"fake checkpoint")

    monkeypatch.setattr(AuraLiteEngine, "train", train)
    monkeypatch.setattr(AuraLiteEngine, "save_model", save)


def _unfinished_checkpoint(trained_ckpt_path: str, tmp_path) -> str:
    """A checkpoint that holds an unfinished run (its ``run_state``)."""
    from auralite.engine import AuraLiteEngine
    engine = AuraLiteEngine()
    engine.load_model(trained_ckpt_path)
    engine._run_state = {"finished": False, "run_opt_steps": 42,
                         "params": {"epochs": 5, "lr": 0.01}}
    auto = str(tmp_path / "auto.pt")
    engine.save_model(auto)
    return auto


def _make_run(tmp_path, trained_ckpt_path, *, folder: bool = False, checkpoint: bool = True,
              discard: bool = True, **record):
    """A recorded run that can continue: its checkpoint is the tiny model."""
    rec = runlib.RunRecorder(kind="train", source="cli",
                             files="folder" if folder else "paths",
                             data={"paths": [str(tmp_path / "t.txt")], "kind": "text"},
                             params={"epochs": 1})
    if checkpoint:
        if folder:
            shutil.copy(trained_ckpt_path, rec.folder / runlib.CHECKPOINT_FILE)
            rec.record["checkpoint"] = runlib.CHECKPOINT_FILE
        else:
            point = tmp_path / f"{rec.id}.pt"
            shutil.copy(trained_ckpt_path, point)
            rec.record["checkpoint"] = str(point)
    rec.record.update(record)
    rec._write()
    if discard:
        runlib._ACTIVE.discard(rec.id)          # the program "died"
    return rec


def _wav_folder(folder: Path) -> Path:
    """One WAV clip with its transcript, so ``scan_audio_folder`` accepts it."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "clip.wav"
    with wave.open(str(path), "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(b"".join(struct.pack("<h", (i % 40) - 20) * 8
                               for i in range(1000)))
    (folder / "clip.txt").write_text("hello world", encoding="utf-8")
    return folder


def _png_folder(folder: Path) -> Path:
    from PIL import Image
    folder.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), (255, 0, 0)).save(folder / "a.png")
    return folder


# ----------------------------------------------------------------------#
#  units: parameters, signals, logging, the progress printers
# ----------------------------------------------------------------------#
def test_read_params_refuses_a_directory(tmp_path):
    with pytest.raises(ValueError, match="cannot be read"):
        cli._read_params(str(tmp_path))


def test_signal_helpers_return_none_outside_the_main_thread():
    """No signal handlers outside the main thread: the helpers say None."""
    seen: dict[str, object] = {}

    def worker():
        seen["graceful"] = cli._graceful_sigint(threading.Event(), threading.Event())
        seen["stop"] = cli._stop_on_sigint(threading.Event(), "stopping")

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    assert seen["graceful"] is None and seen["stop"] is None


def test_configure_logging_configures_an_empty_root(monkeypatch):
    configured: dict[str, object] = {}
    monkeypatch.setattr(logging, "basicConfig",
                        lambda **kwargs: configured.update(kwargs))
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    cli._configure_logging(argparse.Namespace(quiet=False, log_level="INFO"))
    assert configured["level"] == "INFO"


def test_progress_printer_survives_a_stream_without_isatty():
    assert cli._ProgressPrinter(stream=object()).interactive is False

    class Angry:
        def isatty(self):
            raise ValueError("closed")

    assert cli._ProgressPrinter(stream=Angry()).interactive is False


def test_progress_printer_ends_an_inline_line():
    out = io.StringIO()
    printer = cli._ProgressPrinter(stream=out)
    printer.width = 12
    printer._end_inline()
    assert printer.width == 0 and out.getvalue() == "\n"


def test_progress_printer_stage_takes_bad_counters_as_zero():
    out = io.StringIO()
    printer = cli._ProgressPrinter(stream=out, interval=0.0)
    printer.stage({"stage": "tokenize", "stage_done": "many", "stage_total": None})
    assert printer.width >= 0                     # the line went out, not a traceback


def test_progress_printer_gan_augmentation_lines():
    out = io.StringIO()
    printer = cli._ProgressPrinter(stream=out, interval=0.0)
    # a live GAN batch reports the augmentation share (line 343)
    printer(1, 2, 0.5, None, {"phase": "train", "batch": 1, "batches": 4,
                              "d_loss": 0.4, "aug_p": 0.3})
    assert "aug p=0.30" in out.getvalue()
    # a stopped phase is one final line (lines 359-360)
    printer(1, 2, 0.5, None, {"phase": "stopped", "message": "halted by the user"})
    assert "halted by the user" in out.getvalue()
    # the end-of-epoch GAN line carries the augmentation too (line 374)
    printer(1, 2, 0.5, None, {"is_epoch_end": True, "d_loss": 0.4, "aug_p": 0.3})
    assert "aug p=0.30" in out.getvalue()


def test_progress_function_still_prints(capsys):
    cli._progress(1, 2, 1.0, None, {})
    assert "epoch 1/2" in capsys.readouterr().out


# ----------------------------------------------------------------------#
#  _describe_data: every kind of training data, skipped records included
# ----------------------------------------------------------------------#
def test_describe_data_names_shards_sources_and_skips():
    from auralite.engine import DialogSet, PreferenceSet, TextSources
    from auralite.engine.corpus import TextCorpus

    sources = TextSources(sources=["big.txt"], total_bytes=2048, files=1)
    assert "raw data" in cli._describe_data(sources)

    pairs = PreferenceSet([], sources=["pairs.jsonl"], skipped=3,
                          first_skipped="pairs.jsonl:4")
    assert "3 records skipped" in cli._describe_data(pairs)

    dialogs = DialogSet([], sources=["chat.jsonl"], skipped=2,
                        first_skipped="chat.jsonl:9")
    assert "2 records skipped" in cli._describe_data(dialogs)

    corpus = TextCorpus(["a document"], skipped=["latin1.txt"])
    assert "1 files skipped" in cli._describe_data(corpus)


# ----------------------------------------------------------------------#
#  train: flags merged into params before the engine starts
# ----------------------------------------------------------------------#
def test_train_stream_shards_autosave_lora_and_hf_tokenizer(home, files, capsys,
                                                            monkeypatch):
    """One run covers the big-data flags: TextSources fields (421-423),
    --shards-dir (453), --autosave's default cadence (457), --rslora (492),
    an hf: tokenizer (526) and the "big" data kind of the record (682)."""
    _fake_engine_train(monkeypatch)
    code = main(["train", "--data", "t.txt", "--params", "p.json", "--model", "m.pt",
                 "--stream", "always", "--shards-dir", "sd", "--autosave", "auto.pt",
                 "--lora", "4", "--rslora", "--tokenizer", "hf:org/tokenizer"])
    assert code == 0
    run = runlib.find_run("last")
    assert run.data["kind"] == "big"
    assert run.params["autosave_every_minutes"] == 30.0
    assert os.path.isabs(run.params["shards_dir"])
    assert run.params["lora_rslora"] is True
    assert run.params["tokenizer_path"] == "hf:org/tokenizer"
    assert "saved: m.pt" in capsys.readouterr().out


def test_train_quantize_without_a_resume_model_is_refused(home, files, capsys):
    code = main(["train", "--data", "t.txt", "--params", "p.json", "--model", "m.pt",
                 "--quantize", "nf4", "--lora", "4"])
    assert code == 2
    assert "needs a model to fine-tune" in capsys.readouterr().err


def test_train_dialogs_refuse_cluster_workers(home, files, tmp_path, capsys):
    dialogs = tmp_path / "d.jsonl"
    dialogs.write_text(json.dumps({"messages": [
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}) + "\n",
                       encoding="utf-8")
    code = main(["train", "--data", str(dialogs), "--model", "m.pt",
                 "--cluster-workers", "2"])
    assert code == 2
    assert "one computer" in capsys.readouterr().err


def test_train_cluster_flags_reach_the_params(home, files, monkeypatch):
    _fake_engine_train(monkeypatch)
    code = main(["train", "--data", "t.txt", "--params", "p.json", "--model", "m.pt",
                 "--cluster-workers", "2", "--cluster-host", "127.0.0.1",
                 "--cluster-token", "sekret", "--cluster-timeout", "5",
                 "--cluster-port", "29501"])
    assert code == 0
    params = runlib.find_run("last").params
    assert params["cluster_workers"] == 2 and params["cluster_port"] == 29501
    assert params["cluster_host"] == "127.0.0.1" and params["cluster_token"] == "sekret"
    assert params["cluster_timeout_s"] == 5.0


def test_train_resume_hf_reports_an_import_error(home, files, capsys, monkeypatch):
    from auralite.engine import AuraLiteEngine
    from auralite.engine.hf_models import HFModelError

    def boom(self, spec, **kwargs):
        raise HFModelError("this model is not on the hub")

    monkeypatch.setattr(AuraLiteEngine, "import_hf_model", boom)
    code = main(["train", "--data", "t.txt", "--params", "p.json", "--model", "m.pt",
                 "--resume", "hf:org/model"])
    assert code == 2
    assert "this model is not on the hub" in capsys.readouterr().err


def test_train_resume_hf_prints_what_was_imported(home, files, capsys, monkeypatch,
                                                  trained_ckpt_path):
    from auralite.engine import AuraLiteEngine

    def fake_import(self, spec, **kwargs):
        self.load_model(trained_ckpt_path)
        return {"architecture": "Tiny", "params": 1_000_000, "dtype": "float32",
                "context": 16, "chat_template": None, "memory_bytes": 4e6,
                "seconds": 0.1}

    monkeypatch.setattr(AuraLiteEngine, "import_hf_model", fake_import)
    _fake_engine_train(monkeypatch)
    code = main(["train", "--data", "t.txt", "--params", "p.json", "--model", "m.pt",
                 "--resume", "hf:org/model"])
    assert code == 0
    assert "imported: Tiny 1M params" in capsys.readouterr().out


def test_train_resume_of_an_unfinished_run_notes_the_continue_flag(home, files, capsys,
                                                                   monkeypatch,
                                                                   trained_ckpt_path):
    auto = _unfinished_checkpoint(trained_ckpt_path, files)
    _fake_engine_train(monkeypatch)
    code = main(["train", "--data", "t.txt", "--params", "p.json", "--model", "m.pt",
                 "--resume", auto])
    assert code == 0
    out = capsys.readouterr().out
    assert "holds an unfinished run" in out and "--continue-run" in out


def test_train_continue_run_merges_the_runs_own_params(home, files, monkeypatch,
                                                       trained_ckpt_path):
    auto = _unfinished_checkpoint(trained_ckpt_path, files)
    _fake_engine_train(monkeypatch)
    code = main(["train", "--data", "t.txt", "--params", "p.json", "--model", "m.pt",
                 "--resume", auto, "--continue-run"])
    assert code == 0
    run = runlib.find_run("last")
    assert run.params["epochs"] == 5 and run.params["lr"] == 0.01   # of the run state
    assert run.params["continue_run"] is True


def test_train_records_run_errors_without_a_model(home, files, capsys, monkeypatch):
    _fake_engine_train(monkeypatch, train_exc=FileNotFoundError("the data is gone"))
    code = main(["train", "--data", "t.txt", "--params", "p.json", "--model", "m.pt"])
    assert code == 2
    assert "the data is gone" in capsys.readouterr().err
    assert runlib.find_run("last").status == "failed"


def test_train_reraises_a_keyboard_interrupt(home, files, monkeypatch):
    _fake_engine_train(monkeypatch, train_exc=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        main(["train", "--data", "t.txt", "--params", "p.json", "--model", "m.pt"])
    assert runlib.find_run("last").status == "failed"


def test_train_stopped_before_the_first_step_saves_nothing(home, files, capsys,
                                                           monkeypatch):
    _fake_engine_train(monkeypatch, summary={"stopped_during": "tokenizer"})
    code = main(["train", "--data", "t.txt", "--params", "p.json", "--model", "m.pt"])
    assert code == 130
    assert "stopped before training began" in capsys.readouterr().out
    assert not (files / "m.pt").exists()


def test_train_reports_a_failing_save(home, files, monkeypatch):
    _fake_engine_train(monkeypatch, save_exc=OSError("the disk is full"))
    with pytest.raises(OSError, match="the disk is full"):
        main(["train", "--data", "t.txt", "--params", "p.json", "--model", "m.pt"])
    assert runlib.find_run("last").status == "failed"


def test_train_stopped_prints_how_to_continue_it(home, files, capsys, monkeypatch):
    _fake_engine_train(monkeypatch, summary={"stop_reason": "stopped"})
    code = main(["train", "--data", "t.txt", "--params", "p.json", "--model", "m.pt"])
    assert code == 0
    out = capsys.readouterr().out
    assert "continue this run later: auralite train" in out
    assert "auralite runs continue" in out


def test_train_whose_run_library_cannot_write_still_trains(home, files, capsys,
                                                           monkeypatch):
    """An OSError of the run library is a note, never a failed training (737-739)."""
    from auralite import runs as runlib_module

    class BrokenRecorder:
        def __init__(self, **kwargs):
            self.record: dict = {}
            self.id = "broken"

        def _write(self):
            raise OSError("read-only file system")

    monkeypatch.setattr(runlib_module, "RunRecorder", BrokenRecorder)
    _fake_engine_train(monkeypatch)
    code = main(["train", "--data", "t.txt", "--params", "p.json", "--model", "m.pt",
                 "--autosave", "auto.pt"])
    assert code == 0
    assert "the run is not recorded" in capsys.readouterr().err
    assert (files / "m.pt").exists()             # the training itself went fine


# ----------------------------------------------------------------------#
#  data prepare / data info / plan
# ----------------------------------------------------------------------#
def test_data_prepare_refuses_a_missing_tokenizer(home, files, capsys):
    code = main(["data", "prepare", "t.txt", "--out", "ds",
                 "--tokenizer", str(files / "nope.json")])
    assert code == 2
    assert "tokenizer file not found" in capsys.readouterr().err


def test_data_prepare_reports_a_missing_source(home, files, capsys):
    code = main(["data", "prepare", "no-such-file.txt", "--out", "ds"])
    assert code == 2
    assert "error:" in capsys.readouterr().err


def test_data_prepare_ready_message(home, files, capsys):
    code = main(["data", "prepare", "t.txt", "--out", "ds", "--kind", "char",
                 "--vocab-size", "64"])
    assert code == 0
    out = capsys.readouterr().out
    assert "ready:" in out and "train on it" in out


def test_data_prepare_stopped_reports_how_to_resume(home, files, capsys, monkeypatch):
    from auralite import engine as engine_module

    class Stopped:
        stopped = True
        folder = "ds"

        def describe(self):
            return "half of the documents"

    monkeypatch.setattr(engine_module, "prepare_dataset",
                        lambda *args, **kwargs: Stopped())
    code = main(["data", "prepare", "t.txt", "--out", "ds"])
    assert code == 130
    out = capsys.readouterr().out
    assert "stopped:" in out and "run the same command again" in out


def test_data_info_of_a_missing_dataset(home, files, capsys):
    assert main(["data", "info", str(files / "no-such-dataset")]) == 2
    assert "error:" in capsys.readouterr().err


def test_data_info_of_a_dataset_that_did_not_finish(home, files, capsys, monkeypatch):
    from auralite.engine import TokenShards

    class Half:
        manifest: dict = {}
        folder = "ds"
        dtype = "uint32"
        complete = False

        def describe(self):
            return "a prepared dataset"

    monkeypatch.setattr(TokenShards, "open", classmethod(lambda cls, path: Half()))
    code = main(["data", "info", "ds"])
    assert code == 0
    assert "the preparation did not finish" in capsys.readouterr().out


def test_plan_refuses_an_unknown_preset(home, capsys):
    assert main(["plan", "--preset", "nope"]) == 2
    assert "error:" in capsys.readouterr().err


def test_plan_refuses_an_unparsable_memory(home, capsys):
    assert main(["plan", "--memory", "banana"]) == 2
    assert "expected a size" in capsys.readouterr().err


def test_plan_without_free_memory_says_so(home, capsys, monkeypatch):
    from auralite import engine as engine_module
    monkeypatch.setattr(engine_module, "available_memory", lambda device="cpu": None)
    assert main(["plan"]) == 0
    assert "free memory unknown" in capsys.readouterr().out


def test_plan_that_needs_gradient_checkpointing_advises_it(home, capsys):
    """Between the plain and the checkpointed minimum (7 GB for 350m): the
    batch plan only fits with checkpointing, and the advice says so (898)."""
    assert main(["plan", "--preset", "350m", "--memory", "7GB"]) == 0
    out = capsys.readouterr().out
    assert "fits as:" in out and "use_gradient_checkpointing true" in out


# ----------------------------------------------------------------------#
#  _StagePrinter (direct: data prepare's updating line)
# ----------------------------------------------------------------------#
class _FakeTTY(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_stage_printer_updates_a_terminal_and_throttles(monkeypatch):
    tty = _FakeTTY()
    monkeypatch.setattr(sys, "stdout", tty)
    printer = cli._StagePrinter(interval=0.5)
    printer({"stage": "tokenize", "message": "100 of 1000 documents"})
    printer({"stage": "tokenize", "message": "throttled within the interval"})
    printer({"stage": "tokenize", "message": "done", "stage_percent": 100.0})
    printer.end()
    out = tty.getvalue()
    assert "100 of 1000" in out and "throttled" not in out and "done" in out


def test_stage_printer_writes_plain_lines_off_a_terminal(monkeypatch):
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    printer = cli._StagePrinter(interval=0.0)
    printer({"stage": "tokenize", "message": "plain line"})
    printer.end()
    assert "plain line" in out.getvalue()


# ----------------------------------------------------------------------#
#  chat-eval / lora / distill / cluster-worker
# ----------------------------------------------------------------------#
def test_chat_eval_without_a_checkpoint(home, files, capsys):
    assert main(["chat-eval", "--model", str(files / "nope.pt"),
                 "--data", "t.txt"]) == 2
    assert "checkpoint not found" in capsys.readouterr().err


def test_chat_eval_with_data_that_cannot_be_read(home, files, capsys, trained_ckpt_path):
    assert main(["chat-eval", "--model", trained_ckpt_path,
                 "--data", str(files / "missing.jsonl")]) == 2
    assert "error:" in capsys.readouterr().err


def test_chat_eval_prefers_a_refusing_ranker(home, files, tmp_path, capsys,
                                             trained_ckpt_path, monkeypatch):
    from auralite import engine as engine_module

    def refuse(engine, data, **kwargs):
        raise ValueError("no held-out pairs here")

    monkeypatch.setattr(engine_module, "evaluate_preferences", refuse)
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text("\n".join(json.dumps({"prompt": f"q{i}", "chosen": "yes",
                                           "rejected": "no"}) for i in range(3)),
                     encoding="utf-8")
    assert main(["chat-eval", "--model", trained_ckpt_path, "--data", str(pairs)]) == 2
    assert "no held-out pairs" in capsys.readouterr().err


def test_chat_eval_with_a_refusing_chat_model(home, files, tmp_path, capsys,
                                              trained_ckpt_path, monkeypatch):
    from auralite.engine import AuraLiteEngine

    def refuse(self, dialogs, **kwargs):
        raise ValueError("this model has no chat template")

    monkeypatch.setattr(AuraLiteEngine, "evaluate_chat", refuse)
    dialogs = tmp_path / "d.jsonl"
    dialogs.write_text(json.dumps({"messages": [
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}) + "\n",
                       encoding="utf-8")
    assert main(["chat-eval", "--model", trained_ckpt_path, "--data", str(dialogs)]) == 2
    assert "no chat template" in capsys.readouterr().err


def test_lora_apply_without_a_base(home, files, capsys):
    assert main(["lora", "apply", "--base", str(files / "nope.pt"),
                 "--adapter", "a.pt", "--out", "o.pt"]) == 2
    assert "checkpoint not found" in capsys.readouterr().err


def test_lora_apply_without_an_adapter(home, files, capsys, trained_ckpt_path):
    assert main(["lora", "apply", "--base", trained_ckpt_path,
                 "--adapter", str(files / "nope.adapter"), "--out", "o.pt"]) == 2
    assert "adapter not found" in capsys.readouterr().err


def test_lora_apply_whose_adapter_is_refused(home, files, capsys, trained_ckpt_path,
                                             monkeypatch):
    from auralite.engine import AuraLiteEngine

    def refuse(self, path, **kwargs):
        raise ValueError("the adapter belongs to another base")

    adapter = files / "adapter.pt"
    adapter.write_bytes(b"not really an adapter")
    monkeypatch.setattr(AuraLiteEngine, "load_adapter", refuse)
    assert main(["lora", "apply", "--base", trained_ckpt_path, "--adapter", str(adapter),
                 "--out", "o.pt"]) == 2
    assert "another base" in capsys.readouterr().err


def test_lora_merge_without_a_model(home, files, capsys):
    assert main(["lora", "merge", "--model", str(files / "nope.pt"),
                 "--out", "o.pt"]) == 2
    assert "checkpoint not found" in capsys.readouterr().err


def test_distill_refuses_a_folder_of_prompts(home, files, tmp_path, capsys):
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    assert main(["distill", "--teacher", "teacher.gguf", "--prompts", str(prompts),
                 "--out", "dialogs.jsonl"]) == 2
    assert "error:" in capsys.readouterr().err


def test_distill_counts_and_a_stop_finish_the_report(home, files, tmp_path, capsys,
                                                     monkeypatch):
    from auralite.engine import distill as distill_module

    class Teacher:
        name = "teacher.gguf"
        kind = "GGUF"
        license = "MIT"

    def fake_distill(teacher, prompts, out_path, **kwargs):
        return {"counts": {"truncated": 5, "rejected": 2, "no_reference": 3},
                "speed": {"prompts_per_hour": 120, "tokens_per_second": 55.0},
                "files": {"dialogs": {"records": 10}, "pairs": {"records": 4}},
                "stopped": True, "progress": {"done": 3, "total": 9}}

    monkeypatch.setattr(distill_module, "load_teacher",
                        lambda *args, **kwargs: Teacher())
    monkeypatch.setattr(distill_module, "distill_dialogs", fake_distill)
    prompts = files / "prompts.txt"
    prompts.write_text("say one\nsay two\nsay three\n", encoding="utf-8")
    code = main(["distill", "--teacher", "teacher.gguf", "--prompts", str(prompts),
                 "--out", "dialogs.jsonl", "--limit", "2"])
    assert code == 130
    out = capsys.readouterr().out
    assert "5 replies cut" in out and "2 rejected by the judge" in out
    assert "3 prompts without a reference" in out and "stopped at 3 of 9" in out


def test_cluster_worker_reports_its_runs(home, capsys, monkeypatch):
    from auralite.engine import cluster as cluster_module

    def serve(main_arg, **kwargs):
        kwargs["on_status"]("joined the main computer")
        return 5

    monkeypatch.setattr(cluster_module, "run_worker", serve)
    assert main(["cluster-worker", "127.0.0.1:29500"]) == 0
    out = capsys.readouterr().out
    assert "[cluster] joined" in out and "served 5 run(s)" in out


def test_cluster_worker_interrupted_stops_with_130(home, capsys, monkeypatch):
    from auralite.engine import cluster as cluster_module

    def serve(main_arg, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cluster_module, "run_worker", serve)
    assert main(["cluster-worker", "127.0.0.1"]) == 130
    assert "[cluster] stopped" in capsys.readouterr().out


def test_cluster_worker_refused_by_the_cluster(home, capsys, monkeypatch):
    from auralite.engine import cluster as cluster_module

    def serve(main_arg, **kwargs):
        raise cluster_module.ClusterError("the token does not match")

    monkeypatch.setattr(cluster_module, "run_worker", serve)
    assert main(["cluster-worker", "127.0.0.1"]) == 2
    assert "the token does not match" in capsys.readouterr().err


# ----------------------------------------------------------------------#
#  generate / chat
# ----------------------------------------------------------------------#
def test_generate_when_compile_is_unavailable(home, files, capsys, monkeypatch,
                                              trained_ckpt_path):
    from auralite.engine import AuraLiteEngine
    monkeypatch.setattr(AuraLiteEngine, "enable_inference_compile",
                        lambda self, *args, **kwargs: 0)
    monkeypatch.setattr(AuraLiteEngine, "generate",
                        lambda self, *args, **kwargs: "hello")
    assert main(["generate", "--model", trained_ckpt_path, "--prompt", "hi",
                 "--length", "4", "--compile"]) == 0
    assert "torch.compile unavailable" in capsys.readouterr().err


def test_chat_with_a_missing_schema_is_an_error(home, files, capsys, trained_ckpt_path):
    assert main(["chat", "--model", trained_ckpt_path, "--prompt", "hi",
                 "--json-schema", str(files / "schema.json")]) == 2
    assert "--json-schema" in capsys.readouterr().err


def test_chat_json_builds_the_object_grammar():
    grammar = cli._chat_grammar(argparse.Namespace(json=True, json_schema=None))
    assert grammar is not None


def test_chat_compile_flag_reaches_the_engine(home, files, capsys, monkeypatch,
                                              trained_ckpt_path):
    from auralite.engine import AuraLiteEngine
    monkeypatch.setattr(AuraLiteEngine, "enable_inference_compile",
                        lambda self, *args, **kwargs: None)
    monkeypatch.setattr(AuraLiteEngine, "generate_chat",
                        lambda self, *args, **kwargs: "hi")
    assert main(["chat", "--model", trained_ckpt_path, "--prompt", "hello",
                 "--compile"]) == 0
    assert "assistant: hi" in capsys.readouterr().out


def test_chat_interactive_reads_until_end_of_input(home, files, capsys, monkeypatch,
                                                   trained_ckpt_path):
    from auralite.engine import AuraLiteEngine
    monkeypatch.setattr(AuraLiteEngine, "generate_chat",
                        lambda self, *args, **kwargs: "fine")
    answers = iter(["hello"])

    def fake_input(prompt):
        try:
            return next(answers)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", fake_input)
    assert main(["chat", "--model", trained_ckpt_path]) == 0
    out = capsys.readouterr().out
    assert "AuraLite chat" in out and "assistant: fine" in out


def test_chat_interactive_quits_on_exit(home, files, capsys, monkeypatch,
                                        trained_ckpt_path):
    from auralite.engine import AuraLiteEngine
    monkeypatch.setattr(AuraLiteEngine, "generate_chat",
                        lambda self, *args, **kwargs: "never said")
    monkeypatch.setattr("builtins.input", lambda prompt: "exit")
    assert main(["chat", "--model", trained_ckpt_path]) == 0
    assert "never said" not in capsys.readouterr().out


# ----------------------------------------------------------------------#
#  _TransferPrinter / import / export
# ----------------------------------------------------------------------#
def test_transfer_printer_shows_download_progress(capsys):
    printer = cli._TransferPrinter(quiet=False)
    printer({"stage": "download", "file": "model.safetensors", "bytes": 5_000_000,
             "total": 10_000_000})
    out = capsys.readouterr().out
    assert "downloading model.safetensors" in out and "50 %" in out


def test_import_appends_the_revision_and_reports_the_failure(home, files, capsys,
                                                             monkeypatch):
    from auralite.engine import AuraLiteEngine
    from auralite.engine.hf_models import HFModelError
    seen: dict[str, str] = {}

    def boom(self, source, **kwargs):
        seen["source"] = source
        raise HFModelError("the revision does not exist")

    monkeypatch.setattr(AuraLiteEngine, "import_hf_model", boom)
    assert main(["import", "hf:org/model", "--revision", "v2",
                 "--out", "m.pt"]) == 2
    assert seen["source"] == "hf:org/model@v2"
    assert "the revision does not exist" in capsys.readouterr().err


def test_export_refuses_a_gguf_model(home, files, capsys, monkeypatch,
                                     trained_ckpt_path):
    from auralite.engine import AuraLiteEngine
    monkeypatch.setattr(AuraLiteEngine, "is_gguf_model", lambda self: True)
    assert main(["export", "--model", trained_ckpt_path, "--format", "pt2"]) == 2
    assert "only native AuraLite checkpoints" in capsys.readouterr().err


def test_export_gguf_reports_a_failed_conversion(home, files, capsys, monkeypatch,
                                                 trained_ckpt_path):
    from auralite.engine import AuraLiteEngine
    from auralite.engine.hf_models import HFModelError

    def boom(self, out, **kwargs):
        raise HFModelError("llama.cpp is not installed")

    monkeypatch.setattr(AuraLiteEngine, "export_gguf_model", boom)
    assert main(["export", "--model", trained_ckpt_path, "--format", "gguf"]) == 2
    assert "llama.cpp is not installed" in capsys.readouterr().err


# ----------------------------------------------------------------------#
#  image-train / image-eval
# ----------------------------------------------------------------------#
def test_image_train_refuses_impossible_parameters(home, tmp_path, capsys):
    images = tmp_path / "images"
    images.mkdir()
    assert main(["image-train", "--images", str(images), "--model", "im.pt",
                 "--params", '{"img_size": 17}']) == 2
    assert "invalid image training parameters" in capsys.readouterr().err


def test_image_train_without_a_single_image(home, tmp_path, capsys):
    images = tmp_path / "empty"
    images.mkdir()
    assert main(["image-train", "--images", str(images), "--model", "im.pt"]) == 2
    assert "no supported images" in capsys.readouterr().err


def test_image_train_resume_summarises_the_augmentation(home, tmp_path, capsys,
                                                        monkeypatch):
    from auralite.image_engine import ImageGenEngine
    images = _png_folder(tmp_path / "images")
    monkeypatch.setattr(ImageGenEngine, "load_model", lambda self, path, **kw: None)
    monkeypatch.setattr(ImageGenEngine, "parameter_summary", lambda self: "1.0k")
    monkeypatch.setattr(ImageGenEngine, "save_model",
                        lambda self, path, **kw: Path(path).write_bytes(b"image model"))
    for augment, expected in (("ada", "augmentation p 0.30"),
                              ("diffaug", "DiffAugment")):
        summary = {"steps": 3, "seconds": 1.5, "augment": augment, "augment_p": 0.3}

        def train(self, data, params, summary=summary, **kwargs):
            self.last_train_summary = dict(summary)
            return dict(summary)

        monkeypatch.setattr(ImageGenEngine, "train", train)
        capsys.readouterr()
        assert main(["image-train", "--images", str(images), "--model", "im.pt",
                     "--resume", str(tmp_path / "old.pt")]) == 0
        assert expected in capsys.readouterr().out


def test_image_eval_reports_a_refusing_evaluation(home, tmp_path, capsys, monkeypatch):
    from auralite.image_engine import ImageGenEngine
    images = _png_folder(tmp_path / "images")
    model = tmp_path / "im.pt"
    model.write_bytes(b"image model")
    monkeypatch.setattr(ImageGenEngine, "load_model", lambda self, path, **kw: None)

    def refuse(self, *args, **kwargs):
        raise ValueError("the folder holds too few images")

    monkeypatch.setattr(ImageGenEngine, "evaluate", refuse)
    assert main(["image-eval", "--model", str(model), "--images", str(images),
                 "-n", "4"]) == 2
    assert "too few images" in capsys.readouterr().err


# ----------------------------------------------------------------------#
#  audio-train / audio-generate / audio-info / audio-eval
# ----------------------------------------------------------------------#
def test_audio_train_keeps_a_valid_preset_and_rejects_bad_json(home, tmp_path, capsys):
    audio = _wav_folder(tmp_path / "clips")
    assert main(["audio-train", "--audio", str(audio), "--preset", "tiny",
                 "--params", "{not json"]) == 2
    assert "is not JSON" in capsys.readouterr().err


def test_audio_train_reports_a_refusing_training(home, tmp_path, capsys, monkeypatch):
    from auralite.audio_engine import AudioTTSEngine
    audio = _wav_folder(tmp_path / "clips")

    def refuse(self, *args, **kwargs):
        raise ValueError("a clip is shorter than the window")

    monkeypatch.setattr(AudioTTSEngine, "train", refuse)
    assert main(["audio-train", "--audio", str(audio), "--preset", "tiny",
                 "--model", "a.pt"]) == 2
    assert "shorter than the window" in capsys.readouterr().err


def test_audio_train_stopped_while_decoding(home, tmp_path, capsys, monkeypatch):
    from auralite.audio_engine import AudioTTSEngine
    audio = _wav_folder(tmp_path / "clips")

    def stop(self, *args, **kwargs):
        self.last_train_summary = {"stopped_during": "decode"}
        return dict(self.last_train_summary)

    monkeypatch.setattr(AudioTTSEngine, "train", stop)
    assert main(["audio-train", "--audio", str(audio), "--preset", "tiny",
                 "--model", "a.pt"]) == 130
    assert "nothing saved" in capsys.readouterr().out


def test_audio_generate_with_a_checkpoint_it_cannot_read(home, tmp_path, capsys,
                                                         monkeypatch):
    from auralite.audio_engine import AudioTTSEngine
    model = tmp_path / "a.pt"
    model.write_bytes(b"not a model")

    def refuse(self, path, **kwargs):
        raise ValueError("not an AuraLite audio checkpoint")

    monkeypatch.setattr(AudioTTSEngine, "load_model", refuse)
    assert main(["audio-generate", "--model", str(model), "--text", "hi"]) == 2
    assert "not an AuraLite audio checkpoint" in capsys.readouterr().err


def test_audio_generate_whose_text_list_cannot_be_read(home, tmp_path, capsys,
                                                       monkeypatch):
    from auralite.audio_engine import AudioTTSEngine
    model = tmp_path / "a.pt"
    model.write_bytes(b"not a model")
    monkeypatch.setattr(AudioTTSEngine, "load_model", lambda self, path, **kw: None)
    assert main(["audio-generate", "--model", str(model),
                 "--texts", str(tmp_path / "missing.txt")]) == 2
    assert "error:" in capsys.readouterr().err


def test_audio_generate_reports_a_refusing_speaker(home, tmp_path, capsys, monkeypatch):
    from auralite.audio_engine import AudioTTSEngine
    model = tmp_path / "a.pt"
    model.write_bytes(b"not a model")
    monkeypatch.setattr(AudioTTSEngine, "load_model", lambda self, path, **kw: None)

    def refuse(self, *args, **kwargs):
        raise ValueError("the text is only punctuation")

    monkeypatch.setattr(AudioTTSEngine, "generate", refuse)
    assert main(["audio-generate", "--model", str(model), "--text", "hi",
                 "--out", str(tmp_path / "s.wav")]) == 2
    assert "only punctuation" in capsys.readouterr().err


def test_audio_info_with_a_checkpoint_it_cannot_read(home, tmp_path, capsys,
                                                     monkeypatch):
    from auralite.audio_engine import AudioTTSEngine
    model = tmp_path / "a.pt"
    model.write_bytes(b"not a model")

    def refuse(self, path, **kwargs):
        raise RuntimeError("the format is from another version")

    monkeypatch.setattr(AudioTTSEngine, "load_model", refuse)
    assert main(["audio-info", "--model", str(model)]) == 2
    assert "another version" in capsys.readouterr().err


def test_audio_eval_with_a_checkpoint_it_cannot_read(home, tmp_path, capsys,
                                                     monkeypatch):
    from auralite.audio_engine import AudioTTSEngine
    audio = _wav_folder(tmp_path / "clips")
    model = tmp_path / "a.pt"
    model.write_bytes(b"not a model")

    def refuse(self, path, **kwargs):
        raise ValueError("not a checkpoint")

    monkeypatch.setattr(AudioTTSEngine, "load_model", refuse)
    assert main(["audio-eval", "--model", str(model), "--audio", str(audio)]) == 2
    assert "not a checkpoint" in capsys.readouterr().err


def test_audio_eval_reports_a_refusing_measurement(home, tmp_path, capsys, monkeypatch):
    from auralite.audio_engine import AudioTTSEngine
    audio = _wav_folder(tmp_path / "clips")
    model = tmp_path / "a.pt"
    model.write_bytes(b"not a model")
    monkeypatch.setattr(AudioTTSEngine, "load_model", lambda self, path, **kw: None)

    def refuse(self, *args, **kwargs):
        raise ValueError("no clips left to measure")

    monkeypatch.setattr(AudioTTSEngine, "evaluate", refuse)
    assert main(["audio-eval", "--model", str(model), "--audio", str(audio)]) == 2
    assert "no clips left" in capsys.readouterr().err


# ----------------------------------------------------------------------#
#  serve / info / perplexity
# ----------------------------------------------------------------------#
def test_serve_without_uvicorn_says_what_to_install(home, files, capsys, monkeypatch,
                                                    trained_ckpt_path):
    monkeypatch.setitem(sys.modules, "uvicorn", None)
    assert main(["serve", "--model", trained_ckpt_path]) == 2
    assert "install serving dependencies" in capsys.readouterr().err


def test_info_bench_on_an_external_backend_and_a_failing_compile(home, files, capsys,
                                                                 monkeypatch,
                                                                 trained_ckpt_path):
    from auralite.engine import AuraLiteEngine
    monkeypatch.setattr(AuraLiteEngine, "load_model",
                        lambda self, path, **kw: setattr(self, "model", object()))
    monkeypatch.setattr(AuraLiteEngine, "generate",
                        lambda self, *args, **kwargs: "hi")

    def no_compile(self, *args, **kwargs):
        raise RuntimeError("torch.compile is not available here")

    monkeypatch.setattr(AuraLiteEngine, "bench_prefill", no_compile)
    code = main(["info", "--model", trained_ckpt_path, "--bench", "8",
                 "--bench-compile"])
    assert code == 1
    captured = capsys.readouterr()
    assert "weights_mb: n/a (external backend)" in captured.out
    assert "bench-compile: n/a" in captured.err


def test_perplexity_with_an_unreadable_text(home, tmp_path, capsys):
    code = main(["info", "--perplexity", "--model", "m.gguf", "--text", str(tmp_path)])
    assert code == 2
    assert "cannot read" in capsys.readouterr().err


def test_perplexity_with_an_empty_text(home, files, capsys):
    code = main(["info", "--perplexity", "--model", "m.gguf", "--text", "empty.txt"])
    assert code == 2
    assert "empty" in capsys.readouterr().err


def test_perplexity_without_llama_cpp(home, files, capsys, monkeypatch):
    from auralite.engine import gguf_proxy

    def refuse(*args, **kwargs):
        raise gguf_proxy.GGUFNotAvailableError(
            "install llama-cpp-python to score a .gguf")

    monkeypatch.setattr(gguf_proxy, "bench_gguf_perplexity", refuse)
    code = main(["info", "--perplexity", "--model", "m.gguf", "--text", "t.txt"])
    assert code == 3
    assert "llama-cpp-python" in capsys.readouterr().err


def test_info_of_a_file_that_is_not_a_checkpoint(home, tmp_path, capsys):
    import torch
    path = tmp_path / "list.pt"
    torch.save([1, 2, 3], path)
    assert main(["info", "--model", str(path)]) == 2
    assert "not an AuraLite checkpoint" in capsys.readouterr().err


def test_info_names_where_a_model_came_from_and_how_it_was_quantized(home, tmp_path,
                                                                    capsys):
    import torch
    path = tmp_path / "imported.pt"
    torch.save({"hf_source": {"repo": "org/model", "architecture": "Llama"},
                "quantization": {"method": "nf4", "modules": [1, 2],
                                 "block_size": 64, "double_quant": True}}, path)
    assert main(["info", "--model", str(path)]) == 0
    out = capsys.readouterr().out
    assert "imported_from: org/model (Llama)" in out
    assert "quantization: nf4 on 2 layers" in out


def test_info_survives_a_damaged_tokenizer_dict(home, tmp_path, capsys):
    import torch
    path = tmp_path / "damaged.pt"
    torch.save({"tokenizer": {"kind": "char"}}, path)   # no vocab: refused
    assert main(["info", "--model", str(path)]) == 0
    assert "tokenizer: char (vocab=0)" in capsys.readouterr().out


# ----------------------------------------------------------------------#
#  tokenizer train / info / encode / convert
# ----------------------------------------------------------------------#
def test_tokenizer_train_on_an_empty_file(home, files, capsys):
    assert main(["tokenizer", "train", "--text", "empty.txt",
                 "--out", "tok.json"]) == 2
    assert "training text is empty" in capsys.readouterr().err


def test_tokenizer_train_keeps_merges_when_the_first_ctrl_c_stops_it(home, files,
                                                                    capsys,
                                                                    monkeypatch):
    from auralite.engine import tokenizer_io
    calls: dict = {"handler": None}

    def fake_train(text, **kwargs):
        handler = signal.getsignal(signal.SIGINT)
        calls["handler"] = handler
        assert callable(handler)
        handler(signal.SIGINT, None)              # the first ^C: keep the merges
        handler(signal.SIGINT, None)              # the second: abort

    monkeypatch.setattr(tokenizer_io, "train_tokenizer", fake_train)
    with pytest.raises(KeyboardInterrupt):
        main(["tokenizer", "train", "--text", "t.txt", "--out", "tok.json"])
    assert calls["handler"] is not None
    assert "stopping" in capsys.readouterr().err


def test_tokenizer_train_outside_the_main_thread_installs_no_handler(home, files,
                                                                     monkeypatch):
    result: dict[str, int] = {}

    def worker():
        result["code"] = main(["tokenizer", "train", "--text", "t.txt",
                               "--out", "thread.json", "--kind", "char", "--quiet"])

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    assert result["code"] == 0 and (files / "thread.json").exists()


def test_tokenizer_train_reports_a_refusing_trainer(home, files, capsys, monkeypatch):
    from auralite.engine import tokenizer_io

    def refuse(text, **kwargs):
        raise ValueError("the vocabulary must be at least 2 tokens")

    monkeypatch.setattr(tokenizer_io, "train_tokenizer", refuse)
    assert main(["tokenizer", "train", "--text", "t.txt", "--out", "tok.json",
                 "--vocab-size", "1"]) == 2
    assert "vocabulary must be at least" in capsys.readouterr().err


def test_tokenizer_train_stopped_early_keeps_what_it_learned(home, files, capsys,
                                                             monkeypatch):
    from auralite.engine import tokenizer_io
    from auralite.engine import CharTokenizer

    def stopped(text, **kwargs):
        return CharTokenizer(), {"stopped": True, "merges": 7,
                                 "requested_vocab_size": 512}

    monkeypatch.setattr(tokenizer_io, "train_tokenizer", stopped)
    assert main(["tokenizer", "train", "--text", "t.txt", "--out", "tok.json",
                 "--kind", "char"]) == 0
    out = capsys.readouterr().out
    assert "stopped early: 7 of 512" in out


def test_tokenizer_train_exhausted_pairs_are_reported(home, files, capsys, monkeypatch):
    from auralite.engine import tokenizer_io
    from auralite.engine import CharTokenizer

    def exhausted(text, **kwargs):
        return CharTokenizer(), {"exhausted": True, "vocab_size": 40,
                                 "requested_vocab_size": 512}

    monkeypatch.setattr(tokenizer_io, "train_tokenizer", exhausted)
    assert main(["tokenizer", "train", "--text", "t.txt", "--out", "tok.json",
                 "--kind", "char"]) == 0
    assert "no pair occurs twice" in capsys.readouterr().out


def _tokenizer_with_specials(path: Path) -> str:
    from auralite.engine import CharTokenizer
    from auralite.engine.tokenizer_io import save_tokenizer
    tokenizer = CharTokenizer()
    tokenizer.train(TEXT)
    tokenizer.add_special_tokens(["<bos>", "<eos>", "<pad>"])
    save_tokenizer(tokenizer, str(path), training={"kind": "char"})
    return str(path)


def test_tokenizer_info_names_special_tokens_and_bad_text_files(home, files, capsys):
    tok = _tokenizer_with_specials(files / "tok.json")
    assert main(["tokenizer", "info", tok]) == 0
    assert "special_tokens: <bos>, <eos>, <pad>" in capsys.readouterr().out

    assert main(["tokenizer", "info", tok, "--text", str(files / "missing.txt")]) == 2
    assert "text file not found" in capsys.readouterr().err

    assert main(["tokenizer", "info", tok, "--text", "empty.txt"]) == 2
    assert "text file is empty" in capsys.readouterr().err


def test_tokenizer_encode_and_convert_without_a_file(home, files, capsys):
    assert main(["tokenizer", "encode", str(files / "missing.json"), "hello"]) == 2
    assert "error:" in capsys.readouterr().err
    assert main(["tokenizer", "convert", str(files / "missing.json"),
                 "--out", "out.json"]) == 2
    assert "error:" in capsys.readouterr().err


# ----------------------------------------------------------------------#
#  doctor
# ----------------------------------------------------------------------#
class _FakeRecommendation:
    """The doctor's recommendation, shaped exactly as the advisor makes it."""

    def __init__(self, method: str = "full", goal: str = "finetune"):
        self.goal = goal
        self.budget = 8
        self.warnings = ["only the test's own memory is free"]
        self.preset = None
        self.options = []
        self.settings = {"epochs": 1, "seq_length": 16, "batch_size": 2,
                         "val_split": 0.1, "lr": 1e-3, "lora_lr": 1e-4,
                         "optimizer": "adamw", "pack_dialogs": False,
                         "lora_rank": 16, "preset": "25m", "time_limit_min": 480}
        self.choice = types.SimpleNamespace(
            method=method,
            model=types.SimpleNamespace(spec="hf:org/model", repo="org/model"))

    def lines(self):
        return ["Recommended: a test model (full fine-tune)"]


def test_doctor_measures_the_speed_when_asked(home, capsys, monkeypatch):
    from auralite import studio
    monkeypatch.setattr(studio, "measure_gflops", lambda *args, **kwargs: 42.0)
    assert main(["doctor"]) == 0
    assert "AuraLite" in capsys.readouterr().out


def test_doctor_full_finetune_writes_its_settings(home, files, capsys, monkeypatch):
    from auralite import studio
    monkeypatch.setattr(studio, "recommend_finetune",
                        lambda *args, **kwargs: _FakeRecommendation(method="full"))
    plan = files / "plan.json"
    assert main(["doctor", "--no-speed", "--write-params", str(plan)]) == 0
    out = capsys.readouterr().out
    assert f"Settings written to {plan}" in out
    assert json.loads(plan.read_text(encoding="utf-8"))["lr"] == 1e-3


def test_doctor_pretrain_json_names_its_preset(home, capsys):
    assert main(["doctor", "--json", "--goal", "pretrain", "--no-speed"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["goal"] == "pretrain" and "choice" in report


def test_doctor_without_pyside6_names_the_install(home, files, capsys, monkeypatch):
    from auralite import cli as cli_module
    from auralite import studio
    monkeypatch.setattr(cli_module, "_optional_packages",
                        lambda: {"transformers": "1", "PySide6": ""})
    monkeypatch.setattr(studio, "recommend_finetune",
                        lambda *args, **kwargs: _FakeRecommendation())
    assert main(["doctor", "--no-speed"]) == 0
    assert "Studio: needs PySide6" in capsys.readouterr().out


def test_doctor_prints_what_it_learned_from_the_data(home, files, capsys):
    assert main(["doctor", "--no-speed", "--data", "t.txt"]) == 0
    out = capsys.readouterr().out
    assert "Data:" in out and "about" in out      # report.summary_lines()


def test_optional_packages_continue_past_a_missing_dist(monkeypatch):
    from importlib import metadata
    real = metadata.version

    def version(name):
        if name == "peft":
            raise metadata.PackageNotFoundError(name)
        return real(name)

    monkeypatch.setattr(metadata, "version", version)
    assert cli._optional_packages()["peft"] == ""


def test_studio_check_survives_an_impossible_launch(monkeypatch):
    import subprocess
    monkeypatch.setattr(subprocess, "run",
                        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("no exec")))
    assert cli._studio_check() == (None, "no exec")


def test_studio_check_reads_the_result_of_a_fresh_process(monkeypatch):
    import subprocess
    monkeypatch.setattr(subprocess, "run",
                        lambda *args, **kwargs: types.SimpleNamespace(
                            returncode=0, stdout=b"the window starts"))
    assert cli._studio_check() == (0, "the window starts")


def test_doctor_command_without_a_choice_is_empty():
    rec = types.SimpleNamespace(goal="finetune", choice=None, settings={})
    assert cli._doctor_command(rec, [], "") == []


def test_tee_flushes_every_stream():
    first, second = io.StringIO(), io.StringIO()
    tee = cli._Tee(first, second)
    tee.write("hello")
    tee.flush()
    assert first.getvalue() == second.getvalue() == "hello"


# ----------------------------------------------------------------------#
#  bench
# ----------------------------------------------------------------------#
def test_bench_interrupted_says_there_is_no_report(home, files, capsys, monkeypatch):
    from auralite import bench as bench_module

    def interrupt(**kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(bench_module, "run_bench", interrupt)
    assert main(["bench", "--quick", "--sizes", "tiny", "--seconds", "1",
                 "--out", str(files / "bench")]) == 130
    assert "stopped: no report" in capsys.readouterr().err


# ----------------------------------------------------------------------#
#  runs: list / show / compare / continue / delete
# ----------------------------------------------------------------------#
def test_runs_list_of_an_empty_library(home, capsys):
    assert main(["runs"]) == 0
    assert "no runs yet" in capsys.readouterr().out


def test_runs_list_marks_the_runs_it_hides(home, capsys, monkeypatch):
    fake = [types.SimpleNamespace(
        id=f"{i:028d}", name=f"run {i}", status="finished", kind_label="train",
        best_val=0.5 if i % 2 else None, seconds=60.0 + i,
        disk_bytes=lambda: 1024) for i in range(31)]
    monkeypatch.setattr(runlib, "list_runs", lambda: fake)
    assert main(["runs"]) == 0
    out = capsys.readouterr().out
    assert "... and 1 older (--all)" in out and "31 runs" in out


def test_runs_show_as_json_and_with_notes_and_a_way_to_continue(home, files, capsys,
                                                                trained_ckpt_path):
    rec = _make_run(files, trained_ckpt_path, notes="remember the milk")
    assert main(["runs", "show", rec.id, "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["id"] == rec.id and shown["can_continue"] is True

    assert main(["runs", "show", rec.id]) == 0
    out = capsys.readouterr().out
    assert "remember the milk" in out
    assert f"auralite runs continue {rec.id}" in out


def test_runs_compare_as_json(home, files, capsys, trained_ckpt_path):
    first = _make_run(files, trained_ckpt_path, checkpoint=False)
    second = _make_run(files, trained_ckpt_path, checkpoint=False)
    assert main(["runs", "compare", first.id, second.id, "--json"]) == 0
    table = json.loads(capsys.readouterr().out)
    assert "rows" in table


def test_runs_continue_from_a_folder_saves_the_model_at_home(home, files, capsys,
                                                             monkeypatch,
                                                             trained_ckpt_path):
    _fake_engine_train(monkeypatch)
    rec = _make_run(files, trained_ckpt_path, folder=True)
    assert main(["runs", "continue", rec.id]) == 0
    out = capsys.readouterr().out
    assert f"continuing {rec.record['name']} from" in out
    assert f"run {rec.id}: finished" in out
    assert (Path(rec.folder) / runlib.MODEL_FILE).exists()


def test_runs_continue_reports_the_trains_own_errors(home, files, capsys, monkeypatch,
                                                     trained_ckpt_path):
    mode = {"which": "valueerror"}

    def train(self, data, params, **kwargs):
        if mode["which"] == "valueerror":
            raise ValueError("the parameters changed under us")
        raise KeyboardInterrupt

    from auralite.engine import AuraLiteEngine
    monkeypatch.setattr(AuraLiteEngine, "train", train)
    rec = _make_run(files, trained_ckpt_path, folder=True)

    assert main(["runs", "continue", rec.id]) == 2
    assert "the parameters changed under us" in capsys.readouterr().err
    assert runlib.find_run(rec.id).status == "failed"

    mode["which"] = "keyboard"
    with pytest.raises(KeyboardInterrupt):
        main(["runs", "continue", rec.id])
    assert runlib.find_run(rec.id).status == "failed"


def test_runs_continue_keeps_a_path_output_when_the_run_named_none(home, files,
                                                                   capsys, monkeypatch,
                                                                   trained_ckpt_path):
    _fake_engine_train(monkeypatch)
    rec = _make_run(files, trained_ckpt_path)         # no output, no result
    assert main(["runs", "continue", rec.id]) == 0
    run = runlib.find_run(rec.id)
    assert run.record["output"] == rec.record["checkpoint"]
    assert "finished" in capsys.readouterr().out


def test_runs_continue_of_a_stopped_run_offers_itself_again(home, files, capsys,
                                                            monkeypatch,
                                                            trained_ckpt_path):
    _fake_engine_train(monkeypatch, summary={"stop_reason": "stopped"})
    rec = _make_run(files, trained_ckpt_path, output=str(files / "out.pt"))
    assert main(["runs", "continue", rec.id]) == 0
    out = capsys.readouterr().out
    assert f"continue it later: auralite runs continue {rec.id}" in out
    assert runlib.find_run(rec.id).status == "stopped"


def test_runs_delete_refuses_a_running_run(home, files, capsys, trained_ckpt_path):
    rec = _make_run(files, trained_ckpt_path, discard=False)
    try:
        assert main(["runs", "delete", rec.id, "--yes"]) == 2
        assert "is training now" in capsys.readouterr().err
    finally:
        runlib._ACTIVE.discard(rec.id)


def test_runs_delete_asks_and_accepts_a_no(home, files, capsys, trained_ckpt_path,
                                           monkeypatch):
    rec = _make_run(files, trained_ckpt_path)

    class TTY:
        def isatty(self):
            return True

    monkeypatch.setattr(sys, "stdin", TTY())
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert main(["runs", "delete", rec.id]) == 1
    assert "nothing deleted" in capsys.readouterr().out
    assert runlib.find_run(rec.id) is not None
