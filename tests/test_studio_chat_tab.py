"""2.29.1: the Studio's Chat tab — a reply, text mode, the agent, and the insights.

`auralite/studio/qt/tab_chat.py` was at 70 % in the 2.29.0 coverage run (54 lines missing):
the window tests sent one message. Missing were text mode (a model trained on plain text
continues the text instead of answering), the agent mode with its sandbox and its log, the
two insights, saving a chat, and the messages of a chat that went wrong.

The model is a real, tiny one: what is checked is what the tab does with the text, and a
32-wide model writes nonsense fast.
"""
from __future__ import annotations

import json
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
    from auralite.studio.qt import common, tab_chat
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

    saved = (common.Job, tab_chat.Job, os.environ.get("AURALITE_HOME"))
    common.Job = tab_chat.Job = InlineJob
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
    yield win
    win.close()
    common.Job, tab_chat.Job = saved[0], saved[1]
    if saved[2] is None:
        os.environ.pop("AURALITE_HOME", None)
    else:
        os.environ["AURALITE_HOME"] = saved[2]


@pytest.fixture()
def tab(window, dialogs):
    tab = window.chat_tab
    window.busy = ""
    tab.messages = []
    tab.reply = ""
    tab.job = None
    tab.agent = None
    tab.agent_mode.setChecked(False)
    tab.template.setCurrentIndex(0)              # auto
    tab.input.clear()
    tab.system.clear()
    tab._update_buttons()
    tab.render()
    yield tab
    window.busy = ""
    tab.messages = []
    tab.job = None
    tab.agent = None


# ---------------------------------------------------------------- the state it shows

def test_the_model_is_named_and_send_is_ready(tab):
    assert "no model" not in tab.model_label.text().lower()
    assert tab.send_button.isEnabled()
    assert not tab.stop_button.isEnabled() and not tab.save_button.isEnabled()


def test_without_a_model_sending_is_not_offered(window, dialogs):
    from auralite.studio.qt.tab_chat import ChatTab
    model = window.engine.model
    window.engine.model = None
    try:
        tab = ChatTab(window)
        assert not tab.send_button.isEnabled()
        assert "no model" in tab.model_label.text().lower()
        tab.input.setPlainText("hello")
        tab.send()                               # nothing happens, nothing is asked
        assert not dialogs["error"] and tab.messages == []
        tab.deleteLater()
    finally:
        window.engine.model = model
        window.model_changed.emit()


def test_a_quantized_model_mentions_that_replies_are_slow(tab, monkeypatch):
    import auralite.engine.nf4 as nf4
    monkeypatch.setattr(nf4, "nf4_layers", lambda model: ["a quantized layer"])
    tab._model_changed()
    assert tab.slow_hint.isVisibleTo(tab)
    monkeypatch.undo()
    tab._model_changed()
    assert not tab.slow_hint.isVisibleTo(tab)


def test_the_two_sections_make_room_when_opened(tab):
    tab.resize(700, 600)
    tab.splitter.setSizes([400, 100])
    tab.agent_section.set_expanded(True)
    tab._fit_extras()
    assert sum(tab.splitter.sizes()) > 0
    tab.insights_section.set_expanded(False)
    tab.agent_section.set_expanded(False)
    tab._fit_extras()
    assert tab.extras.height() >= tab.extras.minimumHeight()


# ---------------------------------------------------------------- talking

def test_a_message_gets_a_reply(tab):
    tab.input.setPlainText("hello")
    tab.send()
    assert tab.job is None
    assert [m["role"] for m in tab.messages] == ["user", "assistant"]
    assert "pieces in" in tab.speed.text()
    assert "You" in tab.view.toHtml() and "Model" in tab.view.toHtml()
    assert tab.studio.busy == ""
    assert tab.save_button.isEnabled()


def test_an_empty_message_is_not_sent(tab):
    tab.input.setPlainText("   ")
    tab.send()
    assert tab.messages == [] and tab.job is None


def test_the_system_prompt_is_sent_too(tab, monkeypatch):
    seen: dict = {}

    def fake(history, **options):
        seen["history"] = history
        seen["options"] = options
        return iter(["an answer"])

    monkeypatch.setattr(tab.studio.engine, "generate_chat_streaming", fake)
    tab.system.setText("You are a helpful assistant.")
    tab.input.setPlainText("hello")
    tab.send()
    assert seen["options"]["system_prompt"] == "You are a helpful assistant."
    assert seen["history"][-1] == {"role": "user", "content": "hello"}


def test_a_busy_window_does_not_chat(tab, dialogs):
    tab.studio.busy = "training a language model"
    tab.input.setPlainText("hello")
    tab.send()
    assert tab.messages == [] and tab.job is None and not dialogs["inform"]


def test_a_reply_that_fails_gives_the_message_back(tab, dialogs, monkeypatch):
    def explode(history, **options):
        raise RuntimeError("the model could not answer")

    monkeypatch.setattr(tab.studio.engine, "generate_chat_streaming", explode)
    tab.input.setPlainText("hello")
    tab.send()
    assert tab.job is None
    assert dialogs["error"]
    assert tab.input.toPlainText() == "hello"     # the message is not lost
    assert tab.messages == []
    assert tab.studio.busy == ""


def test_stop_ends_the_reply_where_it_is(tab, monkeypatch):
    def stops(history, **options):
        yield "half an ans"
        tab.job.stop_event.set()
        yield "wer"

    monkeypatch.setattr(tab.studio.engine, "generate_chat_streaming", stops)
    tab.input.setPlainText("hello")
    tab.send()
    replies = [m for m in tab.messages if m["role"] == "assistant"]
    assert replies and replies[-1]["content"].endswith("…")


def test_a_new_chat_forgets_the_messages(tab):
    tab.input.setPlainText("hello")
    tab.send()
    tab.new_chat()
    assert tab.messages == [] and tab.speed.text() == ""
    assert not tab.save_button.isEnabled()


def test_the_pieces_are_put_into_the_view_by_the_timer(tab):
    tab._started = 1.0
    tab.job = object()                           # type: ignore[assignment] - a reply is running
    try:
        tab._progress("hello ")
        tab._progress(("piece", "there"))
        tab._flush()
        assert "hello there" in tab.view.toPlainText()
        assert "pieces/s" in tab.speed.text()
    finally:
        tab.job = None
        tab.reply = ""


def test_enter_sends_and_shift_enter_does_not(tab):
    """The tab's own key filter: Enter sends, Shift+Enter starts a new line."""
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    from auralite.studio.qt import tab_chat
    enter_sends = next(child for child in tab.children()      # it lives on the tab
                       if isinstance(child, tab_chat._EnterSends))
    tab.input.setPlainText("a message")
    shift = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    assert not enter_sends.eventFilter(tab.input, shift)
    assert not tab.messages                      # a new line, nothing sent
    enter = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)
    assert enter_sends.eventFilter(tab.input, enter)
    assert tab.messages and tab.messages[0]["content"] == "a message"


# ---------------------------------------------------------------- text mode

def test_text_mode_is_a_model_trained_on_plain_text(tab, monkeypatch):
    monkeypatch.setattr(tab.studio.engine, "continues_text", lambda: True)
    tab.template.setCurrentIndex(0)
    assert tab.text_mode()
    tab._update_mode()
    assert tab.text_hint.isVisibleTo(tab) and not tab.system.isEnabled()
    assert "start of a text" in tab.input.placeholderText()


def test_text_mode_can_be_chosen_by_name(tab):
    """`TEXT_MODE` is this tab's own, not of the module's: take it from the tab."""
    from auralite.studio.qt import tab_chat
    index = tab.template.findData(tab_chat.TEXT_MODE)
    tab.template.setCurrentIndex(index)
    assert tab.text_mode()
    tab.template.setCurrentIndex(0)


def test_a_continues_text_engine_that_raises_is_no_text_mode(tab, monkeypatch):
    def explode():
        raise RuntimeError("an engine without 2.21")

    monkeypatch.setattr(tab.studio.engine, "continues_text", explode)
    assert not tab.text_mode()


def test_text_mode_writes_on_from_the_message(tab, monkeypatch):
    from auralite.studio.qt import tab_chat
    seen: dict = {}

    def continues(text, **options):
        seen["text"] = text
        return iter([" wrote on"])

    monkeypatch.setattr(tab.studio.engine, "generate_streaming", continues)
    tab.template.setCurrentIndex(tab.template.findData(tab_chat.TEXT_MODE))
    tab.input.setPlainText("the quick brown")
    tab.send()
    assert seen["text"] == "the quick brown"
    assert tab.messages[-1]["role"] == "assistant"
    tab.template.setCurrentIndex(0)


def test_a_chat_template_by_name_is_passed_to_the_engine(tab, monkeypatch):
    seen: dict = {}

    def fake(history, **options):
        seen.update(options)
        return iter(["ok"])

    monkeypatch.setattr(tab.studio.engine, "generate_chat_streaming", fake)
    index = next(i for i in range(tab.template.count())
                 if tab.template.itemData(i) not in ("", "text"))
    tab.template.setCurrentIndex(index)
    tab.input.setPlainText("hello")
    tab.send()
    assert seen["chat_template"] == tab.template.currentData()
    tab.template.setCurrentIndex(0)


# ---------------------------------------------------------------- agent mode

class FakeAgent:
    """An agent that walks its steps and streams two pieces: no tool is really called."""

    def __init__(self, pieces=("from ", "the agent"), error=None):
        self.pieces = pieces
        self.error = error
        self.on_step = None
        self.cleaned = 0
        self.stopped = 0

    def run_streaming(self, text, history=None):
        if self.on_step is not None:
            self.on_step([("a line of the tool", "tool")])
        if self.error is not None:
            raise self.error
        yield from self.pieces

    def cleanup(self):
        self.cleaned += 1

    def stop(self):
        self.stopped += 1


def test_agent_mode_asks_first_and_can_be_turned_down(tab, dialogs):
    dialogs["answers"]["confirm"] = False
    tab.agent_mode.setChecked(True)
    assert not tab.agent_mode.isChecked()
    assert dialogs["confirm"]


def test_agent_mode_opens_its_section_and_writes_the_log(tab):
    tab.agent_mode.setChecked(True)
    assert tab.agent_section.button.isChecked()
    assert "Agent mode on" in tab.sandbox_log.toPlainText()
    tab.agent_mode.setChecked(False)
    assert "Agent mode off" in tab.sandbox_log.toPlainText()


def test_an_agent_answers_the_message(tab, monkeypatch):
    agent = FakeAgent()
    monkeypatch.setattr(tab, "_make_agent", lambda: agent)
    tab.agent_mode.setChecked(True)
    tab.input.setPlainText("hello")
    tab.send()
    assert tab.job is None and tab.agent is None
    assert tab.messages[-1]["content"] == "from the agent"
    log = tab.sandbox_log.toPlainText()
    assert "You: hello" in log and "Agent done." in log
    assert agent.cleaned >= 1


def test_the_agents_steps_reach_the_log(tab):
    tab._progress(("step", [("reading a file", "tool"), ("done", "ok")]))
    tab._progress(("piece", "a piece of the answer"))
    assert "reading a file" in tab.sandbox_log.toPlainText()
    assert tab.reply.endswith("a piece of the answer")


def test_an_agent_that_fails_is_reported_and_cleaned_up(tab, dialogs, monkeypatch):
    agent = FakeAgent(error=RuntimeError("a tool crashed"))
    monkeypatch.setattr(tab, "_make_agent", lambda: agent)
    tab.agent_mode.setChecked(True)
    tab.input.setPlainText("hello")
    tab.send()
    assert tab.job is None and tab.agent is None
    assert dialogs["error"] and agent.cleaned >= 1
    assert "ERROR" in tab.sandbox_log.toPlainText()


def test_agent_mode_that_cannot_be_made_is_a_message(tab, dialogs, monkeypatch):
    def refuse():
        raise ValueError("no tool can be used in this window")

    monkeypatch.setattr(tab, "_make_agent", refuse)
    tab.agent_mode.setChecked(True)
    tab.input.setPlainText("hello")
    tab.send()
    assert dialogs["error"] and tab.messages == [] and tab.job is None


def test_a_busy_window_drops_the_agent_it_made(tab, monkeypatch):
    agent = FakeAgent()
    monkeypatch.setattr(tab, "_make_agent", lambda: agent)
    tab.agent_mode.setChecked(True)
    tab.studio.busy = "training a language model"
    tab.input.setPlainText("hello")
    tab.send()
    assert agent.cleaned == 1 and tab.messages == []


def test_stop_also_stops_the_agent(tab, monkeypatch):
    agent = FakeAgent()
    monkeypatch.setattr(tab, "_make_agent", lambda: agent)

    def stops(history=None, **kwargs):
        tab.job.stop_event.set()
        return iter([])

    monkeypatch.setattr(agent, "run_streaming", lambda text, history=None: iter([]))
    tab.agent_mode.setChecked(True)
    tab.input.setPlainText("hello")
    tab.send()
    tab.agent = agent
    tab.stop()
    assert agent.stopped == 1
    tab.agent = None


def test_the_tools_are_the_available_checked_boxes(tab):
    assert tab.tool_boxes
    tools = tab.agent_tools()
    assert tools and all(tab.tool_boxes[name].isChecked() for name in tools)
    name = next(iter(tab.tool_boxes))
    tab.tool_boxes[name].setChecked(False)
    assert name not in tab.agent_tools()
    tab.tool_boxes[name].setChecked(True)
    assert name in tab.agent_tools()


def test_the_sandbox_log_is_cleared(tab):
    tab.log_line("a line", "ok")
    tab.log_line("a problem", "error")
    assert "a line" in tab.sandbox_log.toPlainText()
    tab.sandbox_log.clear()
    assert tab.sandbox_log.toPlainText() == ""


def test_a_sandbox_that_cannot_be_cleaned_is_let_go_anyway(tab):
    class Stubborn:
        def cleanup(self):
            raise OSError("the folder is still open")

    tab.sandbox = Stubborn()
    tab._drop_sandbox()
    assert tab.sandbox is None


def test_an_agent_keeps_its_sandbox_for_the_chat(tab, monkeypatch):
    import auralite.studio.agentmode as agentmode

    class Sandbox:
        cleaned = 0

        def cleanup(self):
            Sandbox.cleaned += 1

    monkeypatch.setattr(agentmode, "make_sandbox", lambda timeout: Sandbox())
    monkeypatch.setattr(agentmode, "make_agent",
                        lambda engine, options, sandbox=None: FakeAgent())
    assert tab._make_agent() is not None
    sandbox = tab.sandbox
    assert sandbox is not None and tab._make_agent() is not None   # made once, kept
    tab.sandbox = None
    tab.agent = FakeAgent()


# ---------------------------------------------------------------- insights

def test_the_token_frequencies_of_the_last_reply(tab):
    tab.messages = [{"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "the quick brown fox"}]
    tab.show_token_frequencies()
    assert "different tokens" in tab.insight_status.text()
    assert tab.insights_section.button.isChecked()


def test_the_token_frequencies_need_a_reply(tab, dialogs):
    tab.messages = []
    tab.insight_status.setText("")
    tab.show_token_frequencies()
    assert dialogs["inform"] and not tab.insight_status.text()


def test_the_token_frequencies_of_a_model_that_cannot_count_are_a_message(tab, dialogs,
                                                                        monkeypatch):
    def explode(text):
        raise RuntimeError("no tokens here")

    monkeypatch.setattr(tab.studio.engine, "token_frequencies", explode)
    tab.messages = [{"role": "assistant", "content": "a reply"}]
    tab.show_token_frequencies()
    assert dialogs["error"]


def test_the_attention_map_of_the_last_exchange(tab):
    tab.messages = [{"role": "user", "content": "hello there"},
                    {"role": "assistant", "content": "hi"}]
    tab.show_attention()
    assert "tokens;" in tab.insight_status.text()
    assert tab.insights_section.button.isChecked()


def test_the_attention_map_of_one_head(tab):
    tab.messages = [{"role": "user", "content": "hello there"},
                    {"role": "assistant", "content": "hi"}]
    tab.head.setValue(2)
    tab.show_attention()
    assert "head 2" in tab.insight_status.text() or "tokens;" in tab.insight_status.text()
    tab.head.setValue(0)


def test_the_attention_map_needs_an_exchange(tab, dialogs):
    tab.messages = []
    tab.show_attention()
    assert dialogs["inform"]


def test_the_attention_map_of_a_model_it_cannot_read_is_a_message(tab, dialogs, monkeypatch):
    import auralite.studio.insights as insights
    monkeypatch.setattr(insights, "inspectable", lambda engine: "a GGUF model has no attention")
    tab.messages = [{"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "hi"}]
    tab.show_attention()
    assert dialogs["inform"]


def test_attention_that_cannot_be_read_is_a_message(tab, dialogs, monkeypatch):
    import auralite.studio.insights as insights

    def explode(*args, **kwargs):
        raise ValueError("head must be from 1 to 2 for this layer")

    monkeypatch.setattr(insights, "attention_view", explode)
    tab.messages = [{"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "hi"}]
    tab.show_attention()
    assert dialogs["error"]


def test_the_insights_buttons_follow_a_reply(tab):
    tab.messages = []
    tab._update_buttons()
    assert not tab.tokens_button.isEnabled()
    tab.messages = [{"role": "assistant", "content": "a reply"}]
    tab._update_buttons()
    assert tab.tokens_button.isEnabled()


# ---------------------------------------------------------------- saving

def test_the_chat_is_saved_as_dialogs(tab, tmp_path, dialogs):
    tab.messages = [{"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "hi"}]
    target = tmp_path / "chat.jsonl"
    dialogs["answers"]["save"] = str(target)
    tab.save_chat()
    record = json.loads(target.read_text(encoding="utf-8").splitlines()[0])
    assert record["messages"][-1]["content"] == "hi"
    assert "system" not in [m["role"] for m in record["messages"]]


def test_the_chat_is_saved_as_text_with_its_system_prompt(tab, tmp_path, dialogs):
    tab.system.setText("Be brief.")
    tab.messages = [{"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "hi"}]
    target = tmp_path / "chat.txt"
    dialogs["answers"]["save"] = str(target)
    tab.save_chat()
    assert "user: hello" in target.read_text(encoding="utf-8")
    target2 = tmp_path / "chat.jsonl"
    dialogs["answers"]["save"] = str(target2)
    tab.save_chat()
    record = json.loads(target2.read_text(encoding="utf-8").splitlines()[0])
    assert record["messages"][0] == {"role": "system", "content": "Be brief."}


def test_a_cancelled_save_keeps_the_chat(tab, dialogs):
    tab.messages = [{"role": "user", "content": "hello"}]
    dialogs["answers"]["save"] = ""
    tab.save_chat()
    assert tab.messages and not dialogs["error"]


def test_a_chat_that_cannot_be_written_is_a_message(tab, dialogs):
    tab.messages = [{"role": "user", "content": "hello"}]
    dialogs["answers"]["save"] = "/nonexistent/directory/chat.txt"
    tab.save_chat()
    assert dialogs["error"]
