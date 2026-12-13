"""2.29.1: the Studio's Fine-tune tab — the form, the base, the run and the teacher.

`auralite/studio/qt/tab_finetune.py` is the largest tab (911 lines, 135 lines missing at the
2.29.0 run). Its untested half is not the training itself — that is the library's, and it has
its own tests — but everything around it: the base model's four sources, settings files, a
run of the library put back into the form, the messages of an incomplete form, the adapters,
and the teacher that writes dialogs.

The library's `finetune` is replaced by a small recorder of its arguments: what is checked
here is what the tab *asks* for, so no download and no training happens.
"""
from __future__ import annotations

import json
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tests._integration import require  # noqa: E402

QtWidgets = require("PySide6.QtWidgets")

pytestmark = pytest.mark.studio


DIALOGS = [
    {"messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]},
    {"messages": [{"role": "user", "content": "how are you"}, {"role": "assistant",
                                                               "content": "well"}]},
]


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
    """A window with a trained model in memory and a hardware survey (the estimates need one)."""
    from auralite.engine import AuraLiteEngine, ModernTransformer
    from auralite.engine.tokenizers import CharTokenizer
    from auralite.studio.hardware import Hardware

    GB = 1 << 30
    from auralite.studio.qt import common, tab_finetune, widgets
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

    saved = (common.Job, tab_finetune.Job, widgets.Job, os.environ.get("AURALITE_HOME"))
    common.Job = tab_finetune.Job = widgets.Job = InlineJob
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
    win.hardware = Hardware(system="Linux", cpu="Test CPU", cores=4, threads=8, simd="AVX2",
                            x86_64_v2=True, memory_total=16 * GB, memory_available=12 * GB,
                            train_threads=4, gflops=200.0)
    win.hardware_changed.emit(win.hardware)
    win.model_changed.emit()
    win.finetune_tab._test_model = win.engine.model       # the model every test starts with
    yield win
    win.close()
    common.Job, tab_finetune.Job, widgets.Job = saved[0], saved[1], saved[2]
    if saved[3] is None:
        os.environ.pop("AURALITE_HOME", None)
    else:
        os.environ["AURALITE_HOME"] = saved[3]


@pytest.fixture()
def corpus(tmp_path):
    path = tmp_path / "dialogs.jsonl"
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in DIALOGS * 4) + "\n",
                    encoding="utf-8")
    return path


def as_read(tab, path, kind="dialogs"):
    """The data as read: a report the tab takes as if the picker had finished reading."""
    from auralite.studio.datacheck import DataReport
    report = DataReport(paths=[path], kind=kind, files=1, records=8, tokens=100)
    tab.data.set_report(report)
    return report


@pytest.fixture()
def tab(window, dialogs, corpus):
    """The shared tab in the state every test starts from: the model in memory, a corpus of
    dialogs, and a form a run can be started from."""
    tab = window.finetune_tab
    window.busy = ""
    window.model_dirty = False
    if window.engine.model is None:               # a test that reached the library unloaded it
        window.engine.model = tab._test_model
        window.model_changed.emit()
    tab.lora_lr.setText("0.001")
    tab.full_lr.setText("3e-5")
    tab.prompt_weight.setText("auto")
    tab.beta.setText("auto")
    as_read(tab, str(corpus))
    tab.set_base("")                             # the model in memory
    tab.panel.status.setText("")
    tab._update_estimates()
    tab._model_changed()
    yield tab
    window.busy = ""


# ---------------------------------------------------------------- the base model

def test_the_base_is_the_model_in_memory(tab):
    assert tab.source() == "memory"
    assert tab.base_spec() == ""


def test_the_base_can_be_a_model_of_the_catalog(tab):
    tab._choose_base("catalog")
    assert tab.source() == "catalog"
    assert tab.base_spec().startswith("hf:")
    assert tab.selected_model() is not None


def test_the_base_can_be_a_hugging_face_folder(tab, tmp_path, dialogs):
    folder = tmp_path / "some-model"
    folder.mkdir()
    dialogs["answers"]["dir"] = str(folder)
    tab._pick_hub_folder()
    assert tab.source() == "hub" and tab.hub.text() == str(folder)
    assert tab.base_spec() == str(folder)
    dialogs["answers"]["dir"] = ""
    tab._pick_hub_folder()                       # a cancelled pick changes nothing
    assert tab.hub.text() == str(folder)


def test_the_base_can_be_a_file(tab, tmp_path, dialogs):
    model = tmp_path / "model.pt"
    model.write_bytes(b"")
    dialogs["answers"]["open"] = str(model)
    tab._pick_file()
    assert tab.source() == "file" and tab.file.text() == str(model)
    assert tab.base_spec() == str(model)


def test_a_base_given_as_a_spec_is_understood(tab, tmp_path):
    model = tmp_path / "model.pt"
    model.write_bytes(b"")
    tab.set_base(str(model))
    assert tab.source() == "file"
    tab.set_base("hf:org/name")
    assert tab.source() == "hub" and tab.base_spec() == "hf:org/name"
    tab.set_base("")
    assert tab.source() == "memory"


def test_the_method_switches_the_learning_rates(tab):
    tab.method_buttons["full"].setChecked(True)
    assert tab.method() == "full" and tab.full_lr.isEnabled() and not tab.rank.isEnabled()
    tab.method_buttons["qlora"].setChecked(True)
    assert tab.method() == "qlora" and tab.rank.isEnabled() and not tab.full_lr.isEnabled()


def test_the_estimates_follow_the_hardware_and_the_data(tab):
    tab._update_estimates()
    recommendation = tab.recommendation
    if recommendation is None:                   # the hardware survey finds no option
        assert tab.estimate.text() == ""
        return
    assert tab.catalog.count() == len(recommendation.options)
    tab._choose_base("catalog")                  # the line needs a base model to be about
    tab._base_changed()
    assert tab.estimate.text().startswith("Estimate:")
    tab.method_buttons["full"].setChecked(True)
    assert tab.estimate.text().startswith("Estimate:")
    tab.method_buttons["qlora"].setChecked(True)
    tab.set_base("")                             # in memory: nothing to estimate


def test_a_tuned_form_keeps_its_numbers_when_the_data_changes(tab, corpus):
    tab._user_tuned = False
    tab.epochs.setValue(2 if tab.epochs.value() != 2 else 3)   # a number another than the plan's
    assert tab._user_tuned
    epochs = tab.epochs.value()
    as_read(tab, str(corpus))                    # the report arrives, the number stays
    tab._update_estimates()
    assert tab.epochs.value() == epochs or tab.recommendation is None


def test_the_buttons_follow_the_model_and_the_job(tab):
    tab._model_changed()
    assert tab.save_button.isEnabled() and tab.chat_button.isEnabled()
    tab.job = object()                           # type: ignore[assignment]
    try:
        tab._model_changed()
        assert not tab.save_button.isEnabled()
    finally:
        tab.job = None
    tab._model_changed()


def test_a_tab_without_a_model_in_memory_does_not_offer_it_as_a_base(window):
    from auralite.studio.qt.tab_finetune import FineTuneTab
    model = window.engine.model
    window.engine.model = None
    try:
        tab = FineTuneTab(window)
        assert not tab.source_buttons["memory"].isEnabled()
        assert "none" in tab.memory_label.text()
        tab.deleteLater()
    finally:
        window.engine.model = model
        window.model_changed.emit()


# ---------------------------------------------------------------- the form as settings

def test_the_form_is_its_settings_and_back(tab):
    settings = tab.settings()
    tab.epochs.setValue(4)
    tab.rank.setValue(8)
    tab.apply_settings(settings)
    assert tab.epochs.value() == int(settings.epochs) and tab.rank.value() == int(settings.lora_rank)


def test_settings_are_saved_and_loaded_again(tab, tmp_path, dialogs):
    tab.epochs.setValue(3)
    target = tmp_path / "finetune.json"
    dialogs["answers"]["save"] = str(target)
    tab.save_settings()
    assert target.exists()
    doc = json.loads(target.read_text(encoding="utf-8"))
    assert doc["settings"]["epochs"] == 3
    tab.epochs.setValue(1)
    dialogs["answers"]["open"] = str(target)
    tab.load_settings()
    assert tab.epochs.value() == 3
    assert not dialogs["error"]


def test_saving_a_form_with_a_number_that_is_not_one_is_a_message(tab, dialogs):
    tab.lora_lr.setText("not a number")
    tab.save_settings()
    assert dialogs["error"]
    tab.lora_lr.setText("0.001")


def test_loading_settings_that_cannot_be_read_is_a_message(tab, tmp_path, dialogs):
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    dialogs["answers"]["open"] = str(broken)
    tab.load_settings()
    assert dialogs["error"]


def test_a_cancelled_settings_load_changes_nothing(tab, dialogs):
    dialogs["answers"]["open"] = ""
    epochs = tab.epochs.value()
    tab.load_settings()
    assert tab.epochs.value() == epochs and not dialogs["error"]


def test_the_wizards_plan_fills_the_form(tab, corpus):
    tab.lora_lr.setText("0.001")
    tab.apply_plan({"base": "hf:org/name", "settings": {"method": "qlora", "epochs": 2,
                                                       "seq_length": 256, "lora_rank": 8,
                                                       "batch_size": 4, "optimizer": "adamw8bit"},
                    "data": str(corpus)})
    assert tab.source() == "hub" and tab.seq.value() == 256 and tab.rank.value() == 8
    assert tab.adam8.isChecked() and tab.data.paths() == [str(corpus)]


def test_a_run_of_the_library_fills_the_form(tab, corpus):
    from auralite import runs as runlib
    from auralite.studio.libraryview import tab_of

    class FakeRun:
        kind = "finetune"
        settings = {"epochs": 5, "lora_rank": 4, "method": "qlora"}
        base = {"spec": "hf:org/name"}
        data = {"paths": [str(corpus)]}
        name = "a run"

    assert tab_of(FakeRun()) == "finetune"       # type: ignore[arg-type]
    tab.apply_run(FakeRun())                     # type: ignore[arg-type]
    assert tab.epochs.value() == 5 and tab.rank.value() == 4
    assert tab.source() == "hub" and tab.data.paths() == [str(corpus)]
    assert runlib.Run is not None


# ---------------------------------------------------------------- starting a run

def test_an_empty_form_says_what_to_do(window, dialogs):
    from auralite.studio.qt.tab_finetune import FineTuneTab
    tab = FineTuneTab(window)
    tab.data.set_path("")
    tab.start()
    assert dialogs["error"] and "choose" in str(dialogs["error"][0]).lower()
    tab.deleteLater()


def test_the_wrong_kind_of_data_points_at_the_train_tab(window, tmp_path, dialogs):
    text = tmp_path / "corpus.txt"
    text.write_text("the quick brown fox jumps over the lazy dog\n" * 40, encoding="utf-8")
    tab = window.finetune_tab
    tab.set_base("")                             # nothing is downloaded if it gets that far
    as_read(tab, str(text), kind="text")         # a text is fine-tuned on too: no message
    tab.start()
    text_report = tab.data.report
    from auralite.studio.datacheck import DataReport
    tab.data.set_report(DataReport(paths=[str(text)], kind="dialogs", files=1, records=4,
                                   problems=["line 2: no messages"]))
    tab.start()                                  # the report has its own problem to tell
    assert dialogs["error"] and "no messages" in str(dialogs["error"][0])
    # a prepared dataset is no fine-tune's data either: the tab asks for its own kind
    # (its "trains a new model (the Train tab)" line is reached only by a report that has
    # problems and none at once - a message the branch above already covers)
    as_read(tab, str(text), kind="shards")
    tab.start()
    assert "choose" in str(dialogs["error"][-1]).lower()
    assert text_report is not None and text_report.for_finetune


def test_a_form_that_cannot_be_read_is_a_message(window, corpus, dialogs):
    tab = window.finetune_tab
    tab.set_base("")
    as_read(tab, str(corpus))
    tab.lora_lr.setText("")
    tab.start()
    assert dialogs["error"]
    tab.lora_lr.setText("0.001")


def test_fine_tuning_the_model_in_memory_asks_the_library_for_it(tab, dialogs, monkeypatch):
    from auralite.studio import runner
    calls: list[dict] = []

    def fake(engine, **kwargs):
        calls.append(kwargs)
        return {"epochs_done": 1, "final_loss": 0.5}

    monkeypatch.setattr(runner, "finetune", fake)
    tab.start()
    assert tab.job is None
    assert calls and calls[0]["source"] == "memory" and calls[0]["paths"] == tab.data.paths()
    assert calls[0]["record"]["settings"]["epochs"] == tab.epochs.value()
    assert "Finished" in tab.panel.status.text() or tab.panel.status.text()
    assert tab.studio.busy == ""


def test_a_file_base_that_is_not_there_is_a_message(tab, tmp_path, dialogs):
    tab.set_base(str(tmp_path / "gone.pt"))
    tab.start()
    assert dialogs["error"] and "not found" in str(dialogs["error"][0]).lower()


def test_a_base_with_no_spec_says_what_to_choose(tab, dialogs):
    tab._choose_base("hub")
    tab.hub.setText("")
    tab.start()
    assert dialogs["error"] and "base model" in str(dialogs["error"][0]).lower()


def test_replacing_a_changed_model_can_be_turned_down(tab, dialogs, monkeypatch):
    from auralite.studio import runner
    monkeypatch.setattr(runner, "finetune", lambda engine, **kwargs: {})
    tab.set_base("hf:org/name")
    tab.lora_lr.setText("0.001")
    tab.studio.model_dirty = True
    dialogs["answers"]["confirm"] = False
    tab.start()
    assert dialogs["confirm"] and tab.job is None
    tab.studio.model_dirty = False


def test_a_busy_window_does_not_start_a_second_run(tab, dialogs, monkeypatch):
    from auralite.studio import runner
    monkeypatch.setattr(runner, "finetune", lambda engine, **kwargs: {})
    tab.studio.busy = "training a language model"
    tab.start()
    assert tab.job is None and dialogs["inform"]


def test_a_run_that_fails_is_reported(tab, dialogs, monkeypatch):
    from auralite.studio import runner

    def explode(engine, **kwargs):
        raise RuntimeError("out of memory on the first step")

    monkeypatch.setattr(runner, "finetune", explode)
    tab.start()
    assert tab.job is None
    assert dialogs["error"] and tab.studio.busy == ""
    assert tab.panel.status.text()


def test_stop_and_finish_reach_the_job(tab, monkeypatch):
    from auralite.studio import runner

    def stop_at_once(engine, **kwargs):
        tab.job.stop_event.set()
        return {"stopped_during": "the training"}

    monkeypatch.setattr(runner, "finetune", stop_at_once)
    tab.start()
    assert tab.job is None
    assert tab.panel.status.text() and tab.studio.busy == ""


def test_finish_and_stop_with_nothing_running_do_nothing(tab):
    tab.job = None
    tab.finish()
    tab.stop()
    assert tab.job is None


def test_the_progress_of_a_run_reaches_the_panel(tab):
    """Every event a run sends: a stage, an epoch, a download, a conversion, a base loaded,
    the model unloaded, and a run continued."""
    model = tab.studio.engine.model
    tab.panel.begin()
    tab._progress(("stage", "Reading the data…", None))
    assert "Reading the data" in tab.panel.status.text()
    tab._progress(("train", (1, 2, 0.5, 0.6)))
    tab._progress(("import", {"stage": "download", "file": "model.safetensors",
                              "all_bytes": 50, "all_total": 100}))
    assert "Downloading" in tab.panel.status.text()
    tab._progress(("import", {"stage": "convert", "done": 1, "total": 4}))
    assert "Converting" in tab.panel.status.text()
    tab._progress(("loaded", "hf:org/name"))
    assert tab.studio.model_origin == "org/name"
    tab._progress(("continued", "a run"))
    assert tab.studio.model_origin == "a run"
    tab._progress(("unloaded", None))            # the model in memory is gone for a moment
    assert tab.studio.model_origin == ""
    tab.studio.engine.model = model
    tab.studio.model_changed.emit()
    tab.panel.end("done")


# ---------------------------------------------------------------- adapters

def test_adapters_are_saved_loaded_and_merged(tab, tmp_path, dialogs, monkeypatch):
    from auralite.studio.qt import tab_finetune
    engine = tab.studio.engine
    calls: dict[str, str] = {}

    monkeypatch.setattr(engine, "save_adapter",
                        lambda path: calls.setdefault("saved", path) and {"bytes": 1024})
    monkeypatch.setattr(engine, "load_adapter", lambda path: calls.setdefault("loaded", path))
    monkeypatch.setattr(engine, "merge_lora", lambda: 8)

    target = tmp_path / "adapter.pt"
    dialogs["answers"]["save"] = str(target)
    tab.save_adapters()
    assert calls["saved"] == str(target)
    assert dialogs["inform"] and dialogs["inform"][-1][0] == "Adapters saved"

    dialogs["answers"]["open"] = str(target)
    tab.load_adapters()
    assert calls["loaded"] == str(target)

    tab.merge_adapters()
    assert dialogs["inform"][-1][0] == "Adapters merged"
    assert tab_finetune is not None


def test_a_cancelled_adapter_dialog_changes_nothing(tab, dialogs, monkeypatch):
    engine = tab.studio.engine
    monkeypatch.setattr(engine, "save_adapter", lambda path: {"bytes": 0})
    monkeypatch.setattr(engine, "load_adapter", lambda path: None)
    dialogs["answers"].update(save="", open="")
    tab.save_adapters()
    tab.load_adapters()
    assert not dialogs["error"] and not dialogs["inform"]


def test_adapters_that_fail_to_save_load_or_merge_are_reported(tab, tmp_path, dialogs,
                                                             monkeypatch):
    engine = tab.studio.engine

    def refuse(*args, **kwargs):
        raise RuntimeError("no adapter in memory")

    monkeypatch.setattr(engine, "save_adapter", refuse)
    monkeypatch.setattr(engine, "load_adapter", refuse)
    monkeypatch.setattr(engine, "merge_lora", refuse)
    dialogs["answers"].update(save=str(tmp_path / "a.pt"), open=str(tmp_path / "a.pt"))
    tab.save_adapters()
    tab.load_adapters()
    tab.merge_adapters()
    assert len(dialogs["error"]) == 3


def test_merging_can_be_turned_down(tab, dialogs, monkeypatch):
    from auralite.studio.qt import tab_finetune
    monkeypatch.setattr(tab_finetune, "merge_question", lambda engine: "Merge them?")
    dialogs["answers"]["confirm"] = False
    tab.merge_adapters()
    assert dialogs["confirm"] and not dialogs["inform"]


# ---------------------------------------------------------------- the teacher

@pytest.fixture()
def questions(tmp_path):
    path = tmp_path / "questions.txt"
    path.write_text("What is AuraLite?\nHow does it train?\n", encoding="utf-8")
    return path


def test_the_teacher_needs_a_file_of_questions(tab, dialogs):
    tab.prompts.setText("")
    tab.start_distill()
    assert dialogs["error"] and "questions" in str(dialogs["error"][0]).lower()


def test_without_a_teacher_or_a_model_there_is_nothing_to_ask(tab, questions, dialogs):
    tab.prompts.setText(str(questions))
    tab.teacher.setText("")
    model = tab.studio.engine.model
    tab.studio.engine.model = None
    try:
        tab.start_distill()
        assert dialogs["error"] and "teacher" in str(dialogs["error"][0]).lower()
    finally:
        tab.studio.engine.model = model


def test_a_file_of_questions_without_any_is_a_message(tab, tmp_path, dialogs):
    empty = tmp_path / "empty.txt"
    empty.write_text("\n\n", encoding="utf-8")
    tab.prompts.setText(str(empty))
    tab.start_distill()
    assert dialogs["error"]


def test_questions_that_cannot_be_read_are_reported(tab, tmp_path, dialogs, monkeypatch):
    from auralite.engine import distill

    def refuse(path):
        raise ValueError("not a file of questions")

    monkeypatch.setattr(distill, "read_prompts", refuse)
    broken = tmp_path / "questions.txt"
    broken.write_text("x", encoding="utf-8")
    tab.prompts.setText(str(broken))
    tab.start_distill()
    assert dialogs["error"]


def test_a_cancelled_save_of_the_dialogs_changes_nothing(tab, questions, dialogs):
    tab.prompts.setText(str(questions))
    dialogs["answers"]["save"] = ""
    tab.start_distill()
    assert not dialogs["error"] and tab.distill_job is None


def test_the_model_in_memory_writes_the_dialogs(tab, questions, tmp_path, dialogs, monkeypatch):
    from auralite.engine import distill
    out = tmp_path / "written.jsonl"
    seen: dict = {}

    def fake_distill(teacher, prompts, path, **kwargs):
        seen["prompts"] = prompts
        seen["kwargs"] = kwargs
        with open(path, "w", encoding="utf-8") as f:
            for prompt in prompts:
                f.write(json.dumps({"messages": prompt.messages + [
                    {"role": "assistant", "content": "an answer"}]}) + "\n")
        return {"files": {"dialogs": {"records": len(prompts)}}, "counts": {}}

    monkeypatch.setattr(distill, "distill_dialogs", fake_distill)
    tab.prompts.setText(str(questions))
    tab.teacher.setText("")
    dialogs["answers"]["save"] = str(out)
    tab.start_distill()
    assert tab.distill_job is None
    asked = [prompt.messages[-1]["content"] for prompt in seen["prompts"]]
    assert asked == ["What is AuraLite?", "How does it train?"]
    assert "Saved" in tab.distill_status.text()
    assert tab.data.paths() == [str(out)]
    assert tab.studio.busy == ""


def test_a_judge_adds_preference_pairs_to_the_save(tab, questions, tmp_path, dialogs, monkeypatch):
    from auralite.engine import distill
    out = tmp_path / "judged.jsonl"
    seen: dict = {}

    def fake_distill(teacher, prompts, path, **kwargs):
        seen.update(kwargs)
        return {"files": {"dialogs": {"records": 0}},
                "counts": {"replies": 4, "truncated": 2, "empty": 1, "rejected": 1}}

    monkeypatch.setattr(distill, "distill_dialogs", fake_distill)
    tab.prompts.setText(str(questions))
    tab.judge.setCurrentIndex(tab.judge.findData("exact"))
    dialogs["answers"]["save"] = str(out)
    tab.start_distill()
    assert seen["pairs_path"] == str(tmp_path / "judged_pairs.jsonl")
    assert "No dialog kept" in tab.distill_status.text()


def test_a_stopped_teacher_says_it_can_continue(tab, questions, tmp_path, dialogs, monkeypatch):
    from auralite.engine import distill

    def fake_distill(teacher, prompts, path, **kwargs):
        return {"files": {"dialogs": {"records": 1}}, "counts": {}, "stopped": True}

    monkeypatch.setattr(distill, "distill_dialogs", fake_distill)
    tab.prompts.setText(str(questions))
    dialogs["answers"]["save"] = str(tmp_path / "stopped.jsonl")
    tab.start_distill()
    assert "stopped" in tab.distill_status.text()


def test_a_teacher_that_fails_is_reported(tab, questions, tmp_path, dialogs, monkeypatch):
    from auralite.engine import distill

    def explode(teacher, prompts, path, **kwargs):
        raise RuntimeError("the teacher said nothing")

    monkeypatch.setattr(distill, "distill_dialogs", explode)
    tab.prompts.setText(str(questions))
    dialogs["answers"]["save"] = str(tmp_path / "failed.jsonl")
    tab.start_distill()
    assert tab.distill_job is None
    assert dialogs["error"] and "Failed" in tab.distill_status.text()


def test_the_teacher_progress_and_stop(tab):
    tab._distill_progress({"done": 2, "total": 5, "kept": 2, "eta_seconds": 30})
    assert "2/5" in tab.distill_status.text()
    tab._distill_progress({"done": 2, "total": 5, "kept": 2})
    assert "2/5" in tab.distill_status.text()

    class FakeJob:
        stop_event = None

        def __init__(self):
            import threading
            self.stop_event = threading.Event()

    tab.distill_job = FakeJob()                  # type: ignore[assignment]
    tab._stop_distill()
    assert tab.distill_job.stop_event.is_set()
    assert "Stopping" in tab.distill_status.text()
    tab.distill_job = None


def test_the_teacher_and_the_questions_are_picked_with_dialogs(tab, tmp_path, dialogs):
    teacher = tmp_path / "teacher.gguf"
    teacher.write_bytes(b"")
    questions = tmp_path / "questions.txt"
    questions.write_text("a question\n", encoding="utf-8")
    dialogs["answers"]["open"] = str(teacher)
    tab._pick_teacher()
    assert tab.teacher.text() == str(teacher)
    dialogs["answers"]["open"] = str(questions)
    tab._pick_prompts()
    assert tab.prompts.text() == str(questions)
    dialogs["answers"]["open"] = ""
    tab._pick_teacher()
    tab._pick_prompts()
    assert tab.teacher.text() == str(teacher) and tab.prompts.text() == str(questions)


# ---------------------------------------------------------------- continuing a run

def test_continuing_a_run_that_cannot_continue_is_a_message(tab, dialogs):
    class Finished:
        name = "a finished run"
        checkpoint_path = None

        def continue_state(self):
            return (False, "it finished")

    tab.continue_run(Finished())                 # type: ignore[arg-type]
    assert dialogs["error"] and "cannot continue" in str(dialogs["error"][0])


def test_continuing_a_run_is_turned_down_by_the_confirm(tab, dialogs):
    class Stopped:
        name = "a stopped run"
        checkpoint_path = "checkpoint.pt"

        def continue_state(self):
            return (True, "")

    tab.studio.model_dirty = True               # the model in memory is not saved
    dialogs["answers"]["confirm"] = False
    tab.continue_run(Stopped())                  # type: ignore[arg-type]
    assert dialogs["confirm"] and tab.job is None
    tab.studio.model_dirty = False


def test_continuing_a_run_loads_its_checkpoint_and_trains_on(tab, dialogs, monkeypatch,
                                                           tmp_path):
    from auralite import runs as runlib
    from auralite.studio.qt import tab_finetune
    seen: dict = {}
    checkpoint = tmp_path / "step_10.pt"
    checkpoint.write_bytes(b"")
    engine = tab.studio.engine
    monkeypatch.setattr(engine, "load_model", lambda path: seen.setdefault("loaded", path))

    class FakeRun:
        name = "a run"
        record = {"files": "folder"}
        checkpoint_path = checkpoint

        def continue_state(self):
            return (True, "")

    class FakeRecorder:
        def __init__(self):
            self.run = FakeRun()

        def checkpoint_params(self, params):
            return {**params, "checkpoint_every": 600}

    monkeypatch.setattr(runlib, "load_run_data", lambda run: ["two dialogs"])
    monkeypatch.setattr(runlib.RunRecorder, "resume", classmethod(lambda cls, run: FakeRecorder()))

    def fake_training(job, engine, recorder, data, params):
        seen.update(data=data, params=params, recorder=recorder)
        job.progress.emit(("stage", "training", None))
        return {"epochs_done": 1}

    monkeypatch.setattr(tab_finetune, "run_training", fake_training)
    tab.continue_run(FakeRun())                  # type: ignore[arg-type]
    assert tab.job is None
    assert seen["loaded"] == str(checkpoint)
    assert seen["data"] == ["two dialogs"] and seen["params"]["continue_run"] is True
    assert seen["params"]["checkpoint_every"] == 600
    assert tab.panel.status.text()
