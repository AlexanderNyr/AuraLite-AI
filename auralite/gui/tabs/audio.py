"""gui/tabs/audio.py - AudioTabMixin for the AuraLite GUI: a text-to-speech model of one's own,
trained from scratch on a folder of WAV clips with transcripts. The settings and the texts are
the Studio Audio tab's (:mod:`auralite.studio.audiogen`).
"""
from auralite.studio import audiogen

from .. import common as gui_common
from ..common import Figure, FigureCanvasTkAgg, tk, ttk
from ..i18n import N_, tr

#: Checkpoint and audio file types for the dialogs.
_CKPT_TYPES = [(N_("PyTorch checkpoint"), "*.pt"),
               (N_("safetensors (no pickle)"), "*.safetensors"), (N_("All files"), "*.*")]
_WAV_TYPES = [(N_("WAV audio"), "*.wav"), (N_("All files"), "*.*")]


class AudioTabMixin:
    def _build_audio_tab(self):
        tab = self.tab_audio
        if not gui_common.HAS_AUDIO:
            ttk.Label(tab, text=tr("🔊  Audio (unavailable)"),
                      style="Header.TLabel").pack(anchor=tk.W, padx=10, pady=(12, 4))
            ttk.Label(tab, text=tr("The text-to-speech trainer could not be loaded."),
                      style="Sub.TLabel").pack(anchor=tk.W, padx=10)
            return

        ttk.Label(
            tab,
            text=tr("Train your OWN text-to-speech model from scratch on a folder of WAV clips "
                    "with their transcripts - no pretrained weights and no extra packages. "
                    "Small sizes train even on CPU."),
            style="Sub.TLabel", wraplength=780, justify=tk.LEFT,
        ).pack(anchor=tk.W, padx=10, pady=(10, 6))

        # ---- Presets ----
        pf = ttk.LabelFrame(tab, text=tr("  📋  Configuration Presets  "), padding="8")
        pf.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(pf, text=tr("Choose a preset:")).pack(side=tk.LEFT, padx=4)
        names = list(gui_common.AUDIO_PRESETS)
        self.aud_preset_var = tk.StringVar(value="small" if "small" in names else names[0])
        ttk.Combobox(pf, textvariable=self.aud_preset_var, values=names, state="readonly",
                     width=18).pack(side=tk.LEFT, padx=4)
        ttk.Button(pf, text=tr("📥 Apply Preset"),
                   command=self._apply_audio_preset).pack(side=tk.LEFT, padx=4)

        # ---- the settings, section by section ----
        self.aud_vars = {}
        for section, title in audiogen.SECTIONS:
            box = ttk.LabelFrame(tab, text="  " + tr(title) + "  ", padding="10")
            box.pack(fill=tk.X, pady=(0, 8))
            grid = ttk.Frame(box)
            grid.pack(fill=tk.X)
            own = [f for f in audiogen.FIELDS if f.section == section]
            for i, field in enumerate([f for f in own if f.kind != "bool"]):
                row, col = divmod(i, 2)
                ttk.Label(grid, text=tr(field.label)).grid(row=row, column=col * 2,
                                                           sticky=tk.W, padx=6, pady=3)
                var = self.aud_vars[field.key] = tk.StringVar(value=str(field.default))
                if field.kind == "choice":
                    widget = ttk.Combobox(grid, textvariable=var, values=list(field.choices),
                                          state="readonly", width=10)
                else:
                    widget = ttk.Entry(grid, textvariable=var, width=10)
                widget.grid(row=row, column=col * 2 + 1, sticky=tk.W, padx=6, pady=3)
            checks = [f for f in own if f.kind == "bool"]
            if checks:
                crow = ttk.Frame(box)
                crow.pack(fill=tk.X, pady=(6, 0))
                for field in checks:
                    var = self.aud_vars[field.key] = tk.BooleanVar(value=bool(field.default))
                    ttk.Checkbutton(crow, text=tr(field.label),
                                    variable=var).pack(side=tk.LEFT, padx=4)

        # ---- Run ----
        run = ttk.LabelFrame(tab, text=tr("  🚀  Train  "), padding="10")
        run.pack(fill=tk.X, pady=(0, 8))
        rr = ttk.Frame(run)
        rr.pack(fill=tk.X, pady=2)
        self.aud_folder_btn = ttk.Button(rr, text=tr("📂 Select Audio Folder"),
                                         command=self.select_audio_folder)
        self.aud_folder_btn.pack(side=tk.LEFT, padx=4)
        self.aud_train_btn = ttk.Button(rr, text=tr("🚀 Start Training"),
                                        command=self.start_audio_training, state=tk.DISABLED)
        self.aud_train_btn.pack(side=tk.LEFT, padx=4)
        self.aud_stop_btn = ttk.Button(rr, text=tr("🛑 Stop"),
                                       command=self.stop_audio_training, state=tk.DISABLED)
        self.aud_stop_btn.pack(side=tk.LEFT, padx=4)
        self.aud_folder_label = ttk.Label(run, text=tr("No folder selected"), foreground="gray")
        self.aud_folder_label.pack(pady=2, anchor=tk.W)
        self.aud_progress_var = tk.DoubleVar()
        self.aud_progress_bar = ttk.Progressbar(run, variable=self.aud_progress_var, maximum=100)
        self.aud_progress_bar.pack(fill=tk.X, pady=4)
        self._aud_bar_busy = False
        self.aud_progress_detail = tk.StringVar(value="")
        ttk.Label(run, textvariable=self.aud_progress_detail,
                  style="Sub.TLabel").pack(fill=tk.X, anchor=tk.W)
        self.aud_status_label = ttk.Label(run, text=tr("Status: waiting for a folder…"))
        self.aud_status_label.pack(pady=(0, 2), anchor=tk.W)
        if gui_common.HAS_MATPLOTLIB:
            self.aud_fig = Figure(figsize=(6, 2.2), dpi=80)
            self.aud_ax = self.aud_fig.add_subplot(111)
            self.aud_ax.set_xlabel(tr("Epoch"))
            self.aud_ax.set_ylabel(tr("Loss"))
            self.aud_ax.set_title(tr(audiogen.PLOT_TITLE))
            self.aud_canvas = FigureCanvasTkAgg(self.aud_fig, master=run)
            self.aud_canvas.get_tk_widget().pack(fill=tk.X, pady=(6, 0))

        # ---- Speak ----
        gen = ttk.LabelFrame(tab, text=tr("  🗣️  Speak  "), padding="10")
        gen.pack(fill=tk.X, pady=(0, 8))
        grow = ttk.Frame(gen)
        grow.pack(fill=tk.X, pady=2)
        ttk.Label(grow, text=tr("Text")).pack(side=tk.LEFT, padx=(4, 2))
        self.aud_text_var = tk.StringVar(value=tr("Hello world."))
        ttk.Entry(grow, textvariable=self.aud_text_var, width=40).pack(side=tk.LEFT, padx=2)
        ttk.Label(grow, text=tr("Speed")).pack(side=tk.LEFT, padx=(10, 2))
        self.aud_speed_var = tk.StringVar(value="1.0")
        ttk.Entry(grow, textvariable=self.aud_speed_var, width=5).pack(side=tk.LEFT, padx=2)
        ttk.Label(grow, text=tr("Griffin-Lim iterations")).pack(side=tk.LEFT, padx=(10, 2))
        self.aud_iters_var = tk.StringVar(value="")
        ttk.Entry(grow, textvariable=self.aud_iters_var, width=5).pack(side=tk.LEFT, padx=2)
        brow = ttk.Frame(gen)
        brow.pack(fill=tk.X, pady=4)
        self.aud_gen_btn = ttk.Button(brow, text=tr("🗣️ Speak"), state=tk.DISABLED,
                                      command=self.speak_audio)
        self.aud_gen_btn.pack(side=tk.LEFT, padx=4)
        self.aud_play_btn = ttk.Button(brow, text=tr("▶ Play"), state=tk.DISABLED,
                                       command=self.play_audio)
        self.aud_play_btn.pack(side=tk.LEFT, padx=4)
        self.aud_save_wav_btn = ttk.Button(brow, text=tr("💾 Save Audio"), state=tk.DISABLED,
                                           command=self.save_audio_clip)
        self.aud_save_wav_btn.pack(side=tk.LEFT, padx=4)
        self.aud_save_model_btn = ttk.Button(brow, text=tr("💾 Save Model"), state=tk.DISABLED,
                                             command=self.save_audio_model)
        self.aud_save_model_btn.pack(side=tk.LEFT, padx=4)
        ttk.Button(brow, text=tr("📂 Load Model"),
                   command=self.load_audio_model).pack(side=tk.LEFT, padx=4)
        self.aud_quality_btn = ttk.Button(brow, text=tr("📏 Measure Quality"), state=tk.DISABLED,
                                          command=self.measure_audio_quality)
        self.aud_quality_btn.pack(side=tk.LEFT, padx=4)
        self.aud_param_label = ttk.Label(gen, text=tr("Parameters: —"), style="Sub.TLabel")
        self.aud_param_label.pack(anchor=tk.W, pady=(0, 4))

    # ---- handlers (the rest is filled in the next edits) -------------------------------
    def _apply_audio_preset(self):
        name = self.aud_preset_var.get()
        for key, value in audiogen.preset_values(name).items():
            var = self.aud_vars.get(key)
            if var is not None:
                var.set(value)
        self.aud_status_label.config(text=tr("Preset «{name}» applied.", name=name))

    def select_audio_folder(self):
        folder = gui_common.filedialog.askdirectory(title=tr("Choose a folder of WAV clips"))
        if not folder:
            return
        from auralite.audio_engine import scan_audio_folder
        try:
            count = len(scan_audio_folder(folder))
        except OSError:
            count = 0
        if not count:
            gui_common.messagebox.showerror(tr("Error"), tr(
                "there are no WAV clips with transcripts in {folder}", folder=folder))
            return
        self.audio_dir = folder
        name = gui_common.os.path.basename(folder.rstrip("/\\")) or folder
        self.aud_folder_label.config(text=tr("{n} clips · {name}", n=f"{count:,}", name=name),
                                     foreground="")
        self.aud_status_label.config(text=tr("Ready: {n} clips found.", n=f"{count:,}"))
        self.aud_train_btn.config(state=tk.NORMAL)

    def start_audio_training(self):
        from auralite.studio.recipes import SettingsError
        if not self.audio_dir:
            return
        values = {key: var.get() for key, var in self.aud_vars.items()}
        try:
            params = audiogen.train_params(values)
        except SettingsError as exc:
            gui_common.messagebox.showerror(tr("Error"), str(exc))
            return
        engine, folder = self.audio_engine, self.audio_dir
        self.audio_stop_event.clear()
        self.audio_loss_history, self.audio_val_history = [], []
        self.aud_train_btn.config(state=tk.DISABLED)
        self.aud_folder_btn.config(state=tk.DISABLED)
        self.aud_stop_btn.config(state=tk.NORMAL)
        self.aud_progress_var.set(0)
        self.aud_progress_detail.set("")
        self.aud_status_label.config(text=tr("Starting…"))

        def callback(epoch, total, loss, val=None, info=None):
            info = dict(info or {})
            now = gui_common.time.monotonic()
            important = bool(info.get("is_epoch_end")) or info.get("phase") == "setup"
            if not important and now - self._aud_progress_ui_last_ts < 0.12:
                return
            self._aud_progress_ui_last_ts = now
            self.root.after(0, self._audio_progress, epoch, total, loss, val, info)

        def work():
            try:
                engine.train(folder, params, progress_callback=callback,
                             stop_event=self.audio_stop_event)
                summary = dict(getattr(engine, "last_train_summary", None) or {})
            except Exception as exc:
                self.root.after(0, self._audio_failed, exc)
                return
            self.root.after(0, self._audio_trained, summary)

        gui_common.threading.Thread(target=work, daemon=True).start()

    def stop_audio_training(self):
        self.audio_stop_event.set()
        self.aud_status_label.config(text=tr("Stopping…"))

    def _audio_progress(self, epoch, total, loss, val, info):
        view = audiogen.describe_progress(epoch, total, loss, info, val=val)
        if view.get("percent") is not None:
            self.aud_progress_var.set(float(view["percent"]))
        if view.get("detail"):
            self.aud_progress_detail.set(view["detail"])
        if view.get("status"):
            self.aud_status_label.config(text=view["status"])
        if view["phase"] == "setup" or "loss" not in view:
            return
        self.audio_loss_history.append(float(view["loss"]))
        if view.get("val") is not None:
            self.audio_val_history.append(float(view["val"]))
        if gui_common.HAS_MATPLOTLIB:
            self.aud_ax.clear()
            self.aud_ax.set_xlabel(tr("Epoch"))
            self.aud_ax.set_ylabel(tr("Loss"))
            self.aud_ax.set_title(tr(audiogen.PLOT_TITLE))
            self.aud_ax.plot(range(1, len(self.audio_loss_history) + 1),
                             self.audio_loss_history, label=tr("training"))
            if self.audio_val_history:
                self.aud_ax.plot(range(1, len(self.audio_val_history) + 1),
                                 self.audio_val_history, label=tr("validation"))
            self.aud_ax.legend()
            self.aud_canvas.draw_idle()

    def _audio_buttons(self):
        ready = self.audio_engine is not None and getattr(self.audio_engine, "model", None) is not None
        state = tk.NORMAL if ready else tk.DISABLED
        self.aud_gen_btn.config(state=state)
        self.aud_save_model_btn.config(state=state)
        self.aud_quality_btn.config(state=tk.NORMAL if ready and self.audio_dir else tk.DISABLED)
        has_wav = bool(self._last_audio_wav) and gui_common.os.path.exists(self._last_audio_wav)
        self.aud_play_btn.config(state=tk.NORMAL if has_wav else tk.DISABLED)
        self.aud_save_wav_btn.config(state=tk.NORMAL if has_wav else tk.DISABLED)
        if ready:
            self.aud_param_label.config(text=audiogen.parameters_text(self.audio_engine))

    def _audio_trained(self, summary):
        stopped = self.audio_stop_event.is_set()
        summary = summary if isinstance(summary, dict) else {}
        if summary.get("stopped_during"):
            text = tr("Stopped while reading the clips: the model in memory is unchanged.")
        elif stopped:
            text = tr("Stopped: the weights so far are kept - speak or save them.")
            self.audio_is_trained = True
        else:
            text = tr("Training complete.")
            line = audiogen.summary_text(summary)
            if line:
                text += " " + line
            self.audio_is_trained = True
            self.aud_progress_var.set(100)
        self.aud_status_label.config(text=text)
        self.aud_stop_btn.config(state=tk.DISABLED)
        self.aud_folder_btn.config(state=tk.NORMAL)
        self.aud_train_btn.config(state=tk.NORMAL if self.audio_dir else tk.DISABLED)
        self._audio_buttons()

    def _audio_failed(self, exc):
        self.aud_status_label.config(text=tr("The training failed - see the message."))
        self.aud_stop_btn.config(state=tk.DISABLED)
        self.aud_folder_btn.config(state=tk.NORMAL)
        self.aud_train_btn.config(state=tk.NORMAL if self.audio_dir else tk.DISABLED)
        gui_common.messagebox.showerror(tr("Error"), str(exc))

    def speak_audio(self):
        engine = self.audio_engine
        if engine is None or getattr(engine, "model", None) is None:
            return
        text = self.aud_text_var.get().strip()
        if not text:
            gui_common.messagebox.showerror(tr("Error"), tr("type the text to speak"))
            return
        try:
            speed = float(self.aud_speed_var.get().strip() or "1.0")
            kwargs = audiogen.generation_kwargs(speed=speed, iterations=self.aud_iters_var.get())
        except ValueError:
            gui_common.messagebox.showerror(tr("Error"), tr(
                "the Griffin-Lim iterations are a whole number, or empty for the model's own"))
            return
        import tempfile
        path = gui_common.os.path.join(tempfile.gettempdir(),
                                       f"auralite_speech_{gui_common.os.getpid()}.wav")
        self.aud_gen_btn.config(state=tk.DISABLED)
        self.aud_status_label.config(text=tr("Speaking…"))
        started = gui_common.time.time()

        def work():
            try:
                wav = engine.generate(text, path, **kwargs)
                info = (path, int(wav.numel()), int(engine.config["sample_rate"]))
            except Exception as exc:
                self.root.after(0, self._audio_op_failed, exc)
                return
            self.root.after(0, self._audio_spoken, info, started)

        gui_common.threading.Thread(target=work, daemon=True).start()

    def _audio_spoken(self, info, started):
        path, samples, rate = info
        self._last_audio_wav = str(path)
        self.aud_status_label.config(text=tr(
            "Spoke {sec:.2f} s of audio at {rate} Hz in {s:.1f} s.",
            sec=samples / max(1, rate), rate=rate, s=gui_common.time.time() - started))
        self._audio_buttons()

    def _audio_op_failed(self, exc):
        self.aud_status_label.config(text=tr("The training failed - see the message."))
        self._audio_buttons()
        gui_common.messagebox.showerror(tr("Error"), str(exc))

    def play_audio(self):
        path = self._last_audio_wav
        if not path or not gui_common.os.path.exists(path):
            return
        import sys
        try:
            if sys.platform == "win32":
                gui_common.os.startfile(path)
            elif sys.platform == "darwin":
                import subprocess
                subprocess.Popen(["open", path])
            else:
                import subprocess
                subprocess.Popen(["xdg-open", path])
        except Exception:
            gui_common.messagebox.showerror(tr("Error"), tr(
                "could not open {path} in a player", path=path))

    def save_audio_clip(self):
        src = self._last_audio_wav
        if not src or not gui_common.os.path.exists(src):
            return
        path = gui_common.filedialog.asksaveasfilename(
            title=tr("Save the audio"), defaultextension=".wav", initialfile="speech.wav",
            filetypes=[(tr(n), p) for n, p in _WAV_TYPES])
        if not path:
            return
        import shutil
        try:
            shutil.copyfile(src, path)
        except OSError as exc:
            gui_common.messagebox.showerror(tr("Error"), str(exc))
            return
        self.aud_status_label.config(text=tr("Saved the audio in {path}.", path=path))

    def save_audio_model(self):
        engine = self.audio_engine
        if engine is None or getattr(engine, "model", None) is None:
            return
        path = gui_common.filedialog.asksaveasfilename(
            title=tr("Save the text-to-speech model"), defaultextension=".pt",
            initialfile="audio_model.pt", filetypes=[(tr(n), p) for n, p in _CKPT_TYPES])
        if not path:
            return
        try:
            engine.save_model(path)
        except Exception as exc:
            gui_common.messagebox.showerror(tr("Error"), str(exc))
            return
        self.aud_status_label.config(text=tr("Saved the text-to-speech model in {path}.",
                                             path=path))

    def load_audio_model(self):
        if self.audio_engine is None:
            return
        path = gui_common.filedialog.askopenfilename(
            title=tr("Open a text-to-speech model"),
            filetypes=[(tr(n), p) for n, p in _CKPT_TYPES])
        if not path:
            return
        try:
            cfg = self.audio_engine.load_model(path)
        except Exception as exc:
            gui_common.messagebox.showerror(tr("Error"), str(exc))
            return
        self.audio_is_trained = True
        self._audio_buttons()
        self.aud_status_label.config(text=audiogen.loaded_text(
            dict(cfg or self.audio_engine.config), self.audio_engine))

    def measure_audio_quality(self):
        engine, folder = self.audio_engine, self.audio_dir
        if engine is None or getattr(engine, "model", None) is None:
            return
        if not folder:
            gui_common.messagebox.showerror(tr("Error"), tr(
                "choose the folder of WAV clips to compare with (Choose the audio folder…)"))
            return
        self.aud_quality_btn.config(state=tk.DISABLED)
        self.aud_status_label.config(text=tr("Measuring the quality…"))

        def work():
            try:
                # 2.29: spoken clips compared with the recordings, not only the spectrograms
                result = engine.evaluate(folder, max_clips=64, audio=True)
            except Exception as exc:
                self.root.after(0, self._audio_op_failed, exc)
                return
            self.root.after(0, self._audio_measured, result)

        gui_common.threading.Thread(target=work, daemon=True).start()

    def _audio_measured(self, result):
        self.aud_status_label.config(text=audiogen.quality_text(dict(result or {})))
        self._audio_buttons()
