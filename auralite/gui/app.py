"""gui/app.py — the AuraLite tkinter application (v2.6.5).

The GUI class is assembled from tab mixins (see `gui/tabs/`); the historical
entry point `python gui_app.py` re-exports `AIApp`/`main` from here.
"""
import multiprocessing
import subprocess

from .tabs.start import StartTabMixin
from .tabs.training import TrainTabMixin
from .tabs.finetune import FineTuneTabMixin
from .tabs.image import ImageTabMixin
from .tabs.audio import AudioTabMixin
from .tabs.generation import GenerationTabMixin
from .tabs.model import ModelTabMixin
from .tabs.quantization import QuantizationTabMixin
from .tabs.evaluation import EvaluationTabMixin
from .tabs.export import ExportTabMixin
from .tabs.library import LibraryTabMixin
from .tabs.console import ConsoleTabMixin
from .tabs.chat import ChatTabMixin
from .tabs.result_view import ResultViewMixin
from .menu import MenuMixin
from .wizard import WizardMixin
from . import common as gui_common
from . import session as gui_session
from .async_ops import TkAsyncBridge
from .config import load_config
from .i18n import (LANGUAGES, available_languages, language_name, resolve_language,
                   set_language, tr)
from .common import (CHAT_TEMPLATES, AuraLiteEngine, ConsoleRedirector, ImageGenEngine,
                     messagebox, sys, threading, tk, ttk)


def _sanitize_geometry(geometry: str, avail_w: int, avail_h: int) -> str:
    """Return ``"WxH"`` if the stored geometry is usable, else an empty string."""
    if not geometry or not isinstance(geometry, str):
        return ""
    width, _, height = geometry.partition("x")
    try:
        win_w, win_h = int(width), int(height.split("+")[0])
    except (TypeError, ValueError):
        return ""
    if win_w < 400 or win_h < 300:
        return ""
    if avail_w and win_w > avail_w:      # saved on a bigger monitor
        return ""
    if avail_h and win_h > avail_h:
        return ""
    return f"{win_w}x{win_h}"


def _tab_padding_for(excess: int, tabs: int, padding: int = 14, least: int = 4) -> int:
    """2.28: the room on each side of a tab title that takes ``excess`` pixels out of a row
    of ``tabs`` titles - never under ``least``."""
    if excess <= 0 or tabs <= 0:
        return padding
    return max(least, padding - -(-excess // (2 * tabs)))


class AIApp(StartTabMixin, TrainTabMixin, FineTuneTabMixin, ImageTabMixin, AudioTabMixin,
            GenerationTabMixin, ModelTabMixin, QuantizationTabMixin, EvaluationTabMixin, ExportTabMixin,
            LibraryTabMixin, ConsoleTabMixin, ChatTabMixin, ResultViewMixin, MenuMixin,
            WizardMixin):
    """AuraLite desktop app: tabs live in `gui/tabs/*`, shared state here."""

    #: Notebook tab names, in build order — used for titles and for the
    #: session snapshot (`gui/session.py` stores the active tab by name).
    _TAB_NAMES = ("start", "train", "finetune", "image", "audio", "gen", "chat", "model", "quant",
                  "eval", "export", "library", "console")  # 2.26: Start, Fine-tune; 2.27: Library
    #: 2.28: the room on each side of a tab title (closer on a screen too narrow for the row)
    _tab_padding = 14

    def __init__(self, root):
        self.root = root

        # ---- persisted settings (v2.6.5) --------------------------------
        self.gui_config = load_config()
        self.language = set_language(self.gui_config.language
                                     if self.gui_config.language_chosen else None)
        self.last_prompt = ""
        self._tab_names = list(self._TAB_NAMES)

        from auralite import __version__     # 2.14.1: the one version source
        self.root.title(tr("AuraLite AI v{version} — Modern Transformer Edition",
                           version=__version__))
        # Default 800x600, clamped to the physical screen so the window (and its
        # content) never exceeds what the monitor can show. The scrollable tabs
        # handle the rest, so nothing is clipped on 1280x720 / 1280x800 / 1280x1024.
        win_w, win_h = 800, 600
        # Guard the screen-probe calls: tests pass a DummyTk mock without them.
        try:
            avail_w = self.root.winfo_screenwidth()
            avail_h = self.root.winfo_screenheight()
        except AttributeError:
            avail_w = avail_h = 0
        if avail_h and avail_h < win_h + 40:      # taskbar / scale margin
            win_h = max(400, avail_h - 72)
        if avail_w and avail_w < win_w + 40:
            win_w = max(560, avail_w - 72)
        # A geometry saved by a previous run wins, as long as it is a plausible
        # WxH string and fits the current screen.
        saved_geometry = _sanitize_geometry(self.gui_config.geometry, avail_w, avail_h)
        self.root.geometry(saved_geometry or f"{win_w}x{win_h}")
        self._window_size = tuple(int(n) for n in (saved_geometry or f"{win_w}x{win_h}")
                                  .split("x"))
        self.root.minsize(min(560, win_w), min(420, win_h))
        self.root.configure(bg="#f5f6f7")

        # Dark theme toggle (NEW v2.5); 2.25: remembered (View -> Dark theme as well)
        self.dark_mode = tk.BooleanVar(value=self.gui_config.theme == "dark")

        self.engine = AuraLiteEngine()
        self.is_trained = False
        self.selected_file_path = None
        self.stop_event = threading.Event()
        self.finish_event = threading.Event()   # 2.12: Stop = finish with a cooldown
        self.loss_history = []  # [(epoch, train_loss, val_loss), ...]

        # ---- Image generator (from-scratch diffusion) state ----
        self.image_engine = ImageGenEngine() if gui_common.HAS_IMAGEGEN else None
        self.image_dir = None
        self.image_is_trained = False
        self.image_stop_event = threading.Event()
        self.image_loss_history: list[float] = []
        self.image_val_history: list[float] = []
        self._img_progress_ui_last_ts: float = 0.0
        self._last_generated_images: list = []

        # ---- Audio (from-scratch text-to-speech) state ----
        self.audio_engine = gui_common.AudioTTSEngine() if gui_common.HAS_AUDIO else None
        self.audio_dir = None
        self.audio_is_trained = False
        self.audio_stop_event = threading.Event()
        self.audio_loss_history: list[float] = []
        self.audio_val_history: list[float] = []
        self._aud_progress_ui_last_ts: float = 0.0
        self._last_audio_wav = ""

        # ETA tracking
        self.train_start_time: float | None = None
        self.epoch_times: list[float] = []   # seconds per completed epoch
        self._progress_ui_last_ts: float = 0.0  # throttle Tk updates from train thread
        self._progress_ui_pending = None        # latest skipped payload
        self._last_epoch_ts: float | None = None

        # ---- Styles ----------------------------------------------------
        self._apply_theme(light=True)

        # ---- Main container ---------------------------------------------
        main_frame = ttk.Frame(root, padding="12")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # The old big top banner was removed; its info now lives in a footer
        # at the bottom of the window. Packed FIRST with side=BOTTOM so it
        # stays pinned below the (expanding) notebook.
        if self.engine.device.type == "cuda":
            dev = "GPU: CUDA 🟢"
        else:
            dev = tr("CPU: {n} threads", n=self.engine.num_threads)
        info_row = ttk.Frame(main_frame)
        info_row.pack(side=tk.BOTTOM, fill=tk.X, pady=(6, 0))
        ttk.Label(info_row, text=tr("🌟 AuraLite AI — Modern Edition"),
                  style="Sub.TLabel").pack(side=tk.LEFT, padx=8)
        self.device_label = ttk.Label(info_row, text=tr("Hardware: {device}", device=dev),
                                      style="Sub.TLabel")
        self.device_label.pack(side=tk.LEFT, padx=8)
        self.param_label = ttk.Label(info_row, text=tr("Parameters: —"),
                                     style="Sub.TLabel")
        self.param_label.pack(side=tk.LEFT, padx=8)
        self._build_footer_tools(info_row)      # 2.25: RAM and the speed test, as the Studio
        # Dark theme toggle (moved down together with the rest of the header).
        theme_btn = ttk.Checkbutton(info_row, text=tr("🌙 Dark"), variable=self.dark_mode,
                                    command=self._toggle_dark_mode)
        theme_btn.pack(side=tk.RIGHT, padx=8)

        # ==================================================================
        #  Notebook — tabs
        # ==================================================================
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        # Each tab is wrapped in a scrollable canvas so its content is never
        # clipped on small screens. self.tab_* stays the inner frame, so the
        # existing _build_*_tab() methods keep working unchanged.
        self._scroll_canvases = []  # keep refs so we can theme their background
        self._scroll_syncs: list = []           # 2.28.1: each tab's _sync_scroll, in order
        self._scroll_sizes: dict = {}
        self._tab_widgets: dict[str, object] = {}
        for _name in self._tab_names:
            container, canvas, inner = self._make_scrollable_tab()
            setattr(self, f"tab_{_name}", inner)
            self._scroll_canvases.append((container, canvas, inner))
            self.notebook.add(container, text=tr(f"tab.{_name}"))
            self._tab_widgets[_name] = container
        self._active_tab_name = self._tab_names[0]
        try:                                    # 2.26: the session keeps the tab shown last
            self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        except Exception:                       # pragma: no cover - an exotic Tk
            pass

        self._build_training_tab()
        self._build_finetune_tab()              # 2.26
        self._build_image_tab()
        self._build_audio_tab()
        self._build_generation_tab()
        self._build_chat_tab()
        self._build_model_tab()
        self._build_quantization_tab()
        self._build_evaluation_tab()
        self._build_export_tab()
        self._build_library_tab()               # 2.27: runs, models and datasets, as the Studio
        self._build_console_tab()
        self._build_start_tab()                 # 2.26: last - it shows what the others hold
        self._build_menu()                      # 2.25: File, View, Tools, Help (gui/menu.py)
        if self.dark_mode.get():
            self._apply_theme(light=False)

        # Language selector (v2.6.5; 2.28: also View -> Language): the choice is remembered
        # in gui_config.json and spoken from the next start. Shown only when the catalogue has
        # more than one language.
        try:
            names = [tr("Automatic"), *[language_name(code) for code in available_languages()]]
            current = (language_name(self.gui_config.language)
                       if self.gui_config.language_chosen and self.gui_config.language
                       else names[0])
            self.language_var = tk.StringVar(value=current)
            if len(available_languages()) < 2:
                raise LookupError("single-language catalogue")
            lang_menu = ttk.OptionMenu(info_row, self.language_var, current, *names,
                                       command=self._on_language_change)
            lang_menu.pack(side=tk.RIGHT, padx=8)
            ttk.Label(info_row, text=tr("btn.language"), style="Sub.TLabel").pack(side=tk.RIGHT)
        except Exception as exc:      # one language, or an exotic Tk build
            gui_common.logger.debug("language selector not shown: %s", exc)
        self._fit_window_to_tabs()
        self._watch_tab_content()               # 2.28.1: content that grows, scrolls

        # Hook stdout/stderr into the console tab. Do it AFTER the widget
        # exists. Keep references so we can restore them on shutdown.
        self._orig_stdout = sys.stdout
        self._orig_stderr = sys.stderr
        sys.stdout = ConsoleRedirector(self.console_text, self.root, self._orig_stdout)
        sys.stderr = ConsoleRedirector(self.console_text, self.root, self._orig_stderr)
        print(f"[AuraLite] Console attached. Device: {self.engine.device}, "
              f"threads: {self.engine.num_threads}")

        # Background-work bridge (training/generation callbacks on the Tk thread).
        try:
            self.bridge = TkAsyncBridge(self.root)
        except Exception as exc:      # pragma: no cover - defensive
            gui_common.logger.debug("async bridge unavailable: %s", exc)
            self.bridge = None

        # Restore the previous session (last corpus, active tab, …).
        self._restore_session()

        # Restore original streams on window close.
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        # 2.27: an error of a button or a key is explained (and logged), not only printed
        self.root.report_callback_exception = self._tk_callback_error


    def _make_scrollable_tab(self):
        """Build a (container, canvas, inner) triple.

        The container is what the notebook holds; the canvas + vertical
        scrollbar provide scrolling so tall content is never clipped on
        720p-style screens; the inner frame is where the tab's widgets live
        (exposed as self.tab_<name> for the existing _build_*_tab methods).
        """
        container = ttk.Frame(self.notebook)
        canvas = tk.Canvas(container, highlightthickness=0, bd=0, bg="#f5f6f7")
        vsb = ttk.Scrollbar(container, orient=tk.VERTICAL, command=canvas.yview)

        inner = ttk.Frame(canvas, padding="12")
        inner_id = canvas.create_window((0, 0), window=inner, anchor="nw")

        canvas.configure(yscrollcommand=vsb.set)

        def _sync(_event=None):
            self._sync_scroll(canvas, inner, inner_id)

        # 2.28.1: one rule (_sync_scroll) for the canvas resized and the content changed.
        # The inner frame used to get the canvas's height, fixed, whenever its content was
        # shorter - and content that grew afterwards (a result shown, a section opened) lay
        # below the scroll region, until the window was resized.
        canvas.bind("<Configure>", _sync)
        inner.bind("<Configure>", _sync)
        self._scroll_syncs.append(_sync)

        def _on_mousewheel(event):
            if event.num == 4:            # Linux/Windows wheel up
                canvas.yview_scroll(-1, "units")
            elif event.num == 5:          # Linux/Windows wheel down
                canvas.yview_scroll(1, "units")
            else:                          # Windows <MouseWheel>
                canvas.yview_scroll(-1 * int(event.delta / 120), "units")

        canvas.bind("<MouseWheel>", _on_mousewheel)
        canvas.bind("<Button-4>", _on_mousewheel)
        canvas.bind("<Button-5>", _on_mousewheel)

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        return container, canvas, inner

    def _sync_scroll(self, canvas, inner, inner_id) -> None:
        """2.28.1: a tab's inner frame as wide as its canvas and as tall as its content or
        the canvas, whichever is more (its stretchy parts fill a tall window); the scroll
        region the same - so the end of the content can always be scrolled to."""
        try:
            width = int(canvas.winfo_width())
            height = max(int(inner.winfo_reqheight()), int(canvas.winfo_height()))
        except Exception:                       # a test double, a window closing
            return
        if width <= 1 or self._scroll_sizes.get(str(canvas)) == (width, height):
            return
        self._scroll_sizes[str(canvas)] = (width, height)
        canvas.itemconfigure(inner_id, width=width, height=height)
        canvas.configure(scrollregion=(0, 0, width, height))

    def _sync_visible_tab(self) -> None:
        try:
            self._scroll_syncs[int(self.notebook.index("current"))]()
        except Exception:                       # a test double, a window closing
            pass

    def _watch_tab_content(self) -> None:
        """2.28.1: Tk tells nobody when a frame inside a canvas asks for more room - a result
        shown, a section opened, a block added where no room was left - so the tab shown is
        measured again every 0.4 s (a few winfo calls; nothing happens when it is the same)."""
        if not isinstance(self.root, tk.Misc):  # a test double: no timer loop
            return

        def tick():
            self._sync_visible_tab()
            try:
                self._scroll_timer = self.root.after(400, tick)
            except Exception:                   # the window is closing
                self._scroll_timer = None

        tick()

    def _stop_scroll_ticks(self) -> None:
        timer, self._scroll_timer = getattr(self, "_scroll_timer", None), None
        if timer is not None:
            try:
                self.root.after_cancel(timer)
            except Exception:                   # already run, or the window gone
                pass


    def _apply_theme(self, light: bool = True):
        """Apply light or dark theme to the entire application."""
        style = ttk.Style()

        if light:
            # Light theme (original)
            bg = "#f5f6f7"
            fg = "#000000"
            entry_bg = "#ffffff"
            text_bg = "#ffffff"
            console_bg = "#1e1e1e"
            console_fg = "#dcdcdc"
        else:
            # Dark theme
            bg = "#2b2b2b"
            fg = "#eeeeee"
            entry_bg = "#3c3f41"
            text_bg = "#2b2b2b"
            console_bg = "#1e1e1e"
            console_fg = "#dcdcdc"

        self.root.configure(bg=bg)

        # Scrollable tab canvases follow the theme background.
        for _container, _canvas, _inner in getattr(self, "_scroll_canvases", []):
            try:
                _canvas.configure(bg=bg)
            except tk.TclError:
                pass

        # ttk styles
        style.configure("TFrame", background=bg)
        style.configure("TLabel", font=("Segoe UI", 10), background=bg, foreground=fg)
        style.configure("Header.TLabel", font=("Segoe UI", 16, "bold"), background=bg, foreground=fg)
        style.configure("Sub.TLabel", font=("Segoe UI", 9, "italic"), background=bg, foreground=fg)
        style.configure("TLabelframe", background=bg)
        style.configure("TLabelframe.Label", font=("Segoe UI", 10, "bold"), background=bg, foreground=fg)
        style.configure("TNotebook", background=bg)
        style.configure("TNotebook.Tab", font=("Segoe UI", 10, "bold"),
                        padding=(self._tab_padding, 6))
        style.configure("TButton", font=("Segoe UI", 10))
        style.configure("TEntry", fieldbackground=entry_bg, foreground=fg)
        style.configure("TCombobox", fieldbackground=entry_bg, foreground=fg)

        # Text widgets that need manual styling
        for widget_name in ["result_text", "model_info", "q_result_text", "console_text", "chat_text", "loss_text", "exp_log_text", "eval_result_text"]:
            if hasattr(self, widget_name):
                w = getattr(self, widget_name)
                try:
                    if "console" in widget_name:
                        w.configure(bg=console_bg, fg=console_fg, insertbackground=console_fg)
                    else:
                        w.configure(bg=text_bg, fg=fg, insertbackground=fg)
                except tk.TclError:
                    pass


    def _toggle_dark_mode(self):
        """Toggle between light and dark theme (2.25: remembered for the next start)."""
        is_dark = bool(self.dark_mode.get())
        self._apply_theme(light=not is_dark)
        self.gui_config = self.gui_config.update(theme="dark" if is_dark else "light")


    def _on_tab_changed(self, _event=None):
        """2.26: remember the tab shown (the session restores it; it stayed the first)."""
        try:
            index = self.notebook.index("current")
            self._active_tab_name = self._tab_names[int(index)]
        except Exception:                       # a test double, a closing window
            return
        if self._active_tab_name == "library":  # 2.27: what is on the disk now
            self._lib_refresh()
        self._sync_visible_tab()                # 2.28.1

    def _fit_window_to_tabs(self) -> None:
        """2.28: a window at least as wide as the row of tab titles, when the screen has
        room - Russian titles are longer than the English ones the 800 x 600 default was
        made for. On a narrower screen the titles first move closer together, so that ttk
        squeezes (and clips) them less, or not at all."""
        try:
            self.root.update_idletasks()
            need = int(self.notebook.winfo_reqwidth()) + 32       # the frame's padding
            screen = int(self.root.winfo_screenwidth())
            width, height = self._window_size
        except Exception:             # a test double, or no window yet
            return
        room = screen - 72
        padding = _tab_padding_for(need - room, len(self._TAB_NAMES), self._tab_padding)
        if padding < self._tab_padding:
            self._tab_padding = padding
            ttk.Style().configure("TNotebook.Tab", padding=(padding, 6))
            try:
                self.root.update_idletasks()
                need = int(self.notebook.winfo_reqwidth()) + 32
            except Exception:         # pragma: no cover - a window closing
                return
        wanted = min(need, room)
        if wanted > width > 0:
            self.root.geometry(f"{wanted}x{height}")
            self._window_size = (wanted, height)

    # ---- language / session (v2.6.5) ---------------------------------
    def _on_language_change(self, choice):
        """2.28: a language picked (a code, its name, or "" / "Automatic" for the computer's):
        saved, and spoken from the next start - the whole window then. Offers to restart
        now; the window keeps its language until then."""
        code = choice if choice in LANGUAGES else next(
            (c for c, name in LANGUAGES.items() if name == choice), "")
        self.gui_config = self.gui_config.update(language=code, language_chosen=True)
        try:
            self.gui_config.save()
        except Exception as exc:      # pragma: no cover - read-only home
            gui_common.logger.warning("could not save GUI config: %s", exc)
        for var, value in ((getattr(self, "language_var", None),
                            language_name(code) if code else tr("Automatic")),
                           (getattr(self, "language_choice", None), code)):
            try:
                if var is not None and var.get() != value:
                    var.set(value)
            except Exception:         # a test double
                pass
        if resolve_language(code or None) == self.language:
            return
        busy = self._busy_with()                               # type: ignore[attr-defined]
        if busy:
            messagebox.showinfo(tr("Language"),
                                tr("The new language is used from the next start (AuraLite is "
                                   "busy with {busy} now).", busy=busy))
            return
        if messagebox.askyesno(tr("Language"),
                               tr("The classic interface speaks the new language after a "
                                  "restart. The model in memory is not kept - save it first.")
                               + "\n\n" + tr("Restart now?")):
            self.restart()

    def restart(self) -> bool:
        """Start the classic interface again and close this window (2.28: a new language)."""
        try:
            subprocess.Popen([sys.executable, "-m", "auralite.gui"], close_fds=True,
                             start_new_session=sys.platform != "win32")
        except OSError as err:
            self.report_error(err, tr("starting the classic interface"))  # type: ignore[attr-defined]
            return False
        self._on_close()
        return True

    def _restore_session(self):
        """Apply the last session snapshot, if the user left one behind."""
        if not getattr(self.gui_config, "restore_session", True):
            return []
        try:
            restored = gui_session.restore_to_app(self)
        except Exception as exc:      # pragma: no cover - defensive
            gui_common.logger.warning("session restore failed: %s", exc)
            return []
        if restored:
            print(tr("msg.session_restored", what=", ".join(restored)))
        return restored

    def _save_session(self, quiet: bool = False):
        """Persist paths/choices so the next start feels continuous."""
        if not getattr(self.gui_config, "autosave_session", True):
            return None
        try:
            state = gui_session.snapshot_from_app(self)
            path = gui_session.save_session(state)
        except Exception as exc:
            gui_common.logger.warning("session save failed: %s", exc)
            return None
        if not quiet:
            print(tr("msg.session_saved", path=path))
        return path

    def _on_close(self):
        """Persist the session, restore stdout/stderr and close the window."""
        # Remember the window size for the next run before Tk goes away.
        try:
            geometry = self.root.geometry()
            if isinstance(geometry, str) and "x" in geometry:
                self.gui_config = self.gui_config.update(geometry=geometry.split("+")[0])
        except Exception:
            pass
        self._save_session()
        self._stop_memory_ticks()
        self._stop_library_ticks()
        self._stop_scroll_ticks()               # 2.28.1
        try:
            self.gui_config.save()
        except Exception as exc:      # pragma: no cover - read-only home
            gui_common.logger.warning("could not save GUI config: %s", exc)
        bridge = getattr(self, "bridge", None)
        if bridge is not None:
            try:
                bridge.shutdown()
            except Exception:         # pragma: no cover - defensive
                pass
        try:
            sys.stdout = self._orig_stdout
            sys.stderr = self._orig_stderr
        except Exception:
            pass
        try:
            self.stop_event.set()
        except Exception:
            pass
        self.root.destroy()


    def _refresh_model_info(self):
        # 2.25: the text is shared with the Studio's Model tab (studio/modelinfo.py)
        from auralite.studio.modelinfo import model_info_lines
        lines = model_info_lines(self.engine)
        m = self.engine.model
        if m is not None and not self.engine.is_gguf_model() and not self.engine.is_hf_model():
            # 2.15: the template a chat model was fine-tuned with; the Chat tab follows it
            template = getattr(self.engine, "default_chat_template", None) or "chatml"
            chat_var = getattr(self, "chat_template_var", None)
            if chat_var is not None and template in CHAT_TEMPLATES:
                chat_var.set(template)
        self.model_info.config(state=tk.NORMAL)
        self.model_info.delete("1.0", tk.END)
        self.model_info.insert(tk.END, "\n".join(lines))
        self.model_info.config(state=tk.DISABLED)
        update_hint = getattr(self, "_update_context_hint", None)
        if update_hint is not None and hasattr(self, "context_hint"):
            update_hint()

    # 2.27: the Train tab's settings files (save_config / load_config) live in its mixin
    # (gui/tabs/training.py): the Studio's format, older files still load.


def main():
    """Launch the tkinter application (python gui_app.py)."""
    multiprocessing.freeze_support()
    root = tk.Tk()
    app = AIApp(root)
    # 2.27: the log file (~/.auralite/logs/classic.log) and the errors of worker threads
    from .errors import attach_logging
    try:
        attach_logging(app)
    except OSError as exc:                      # a read-only home: no log file, the app runs
        gui_common.logger.warning("no log file: %s", exc)
    # Bind batch mode checkbox
    app.batch_var.trace_add("write", app._toggle_batch_entry)
    root.mainloop()


if __name__ == "__main__":
    main()
