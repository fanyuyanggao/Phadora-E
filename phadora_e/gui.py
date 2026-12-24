"""Small desktop interface (tkinter): predict with a saved model, or train a new one."""
from __future__ import annotations

import importlib.util
import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
import tkinter.font as fonts
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import __version__
from .hub import REPOSITORY, SERVER, default_folder, download_model

SETTINGS = Path.home() / ".phadora_e.json"
LEVEL_COLORS = ("#9aa5b1", "#5b8db8", "#2f6690", "#16425b")


def _child_command(*arguments):
    """Start the command line in a separate process, without a console window on Windows."""
    environment = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    python = Path(sys.executable)
    if getattr(sys, "frozen", False):   # the packaged program has the command line next to it
        command = [str(python.with_name("phadora-e-cli" + python.suffix))]
    else:
        if python.name.lower() == "pythonw.exe":
            python = python.with_name("python.exe")
        command = [str(python), "-m", "phadora_e"]
        root = str(Path(__file__).resolve().parent.parent)
        environment["PYTHONPATH"] = os.pathsep.join(p for p in (root, environment.get("PYTHONPATH")) if p)
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    return subprocess.Popen([*command, *arguments], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", env=environment, **flags)


class App(tk.Tk):
    def __init__(self, model=None, data=None):
        super().__init__()
        self.settings = self._read_settings()
        self.title(f"Phadora-E {__version__}")
        self.minsize(1080, 680)
        self.geometry("1200x780")
        self._style()
        self.events = queue.Queue()
        self.model, self.records, self.results, self.process, self.finished_model = None, [], [], None, None
        saved = self.settings.get
        self.v_model = tk.StringVar(self, model or saved("model", "") or str(default_folder()))
        self.v_phase, self.v_method, self.v_level = tk.StringVar(self, "FCC"), tk.StringVar(self, "CPA"), tk.StringVar(self, "all")
        self.v_data, self.v_output = tk.StringVar(self, data or saved("data", "")), tk.StringVar(self, saved("output", ""))
        self.v_preset, self.v_order = tk.StringVar(self, "full"), tk.StringVar(self, "4")
        self.v_bcc, self.v_fcc = tk.BooleanVar(self, True), tk.BooleanVar(self, True)
        self.v_device, self.v_cores = tk.StringVar(self, "auto"), tk.StringVar(self, str(os.cpu_count() or 1))
        self.v_status, self.v_train_status = tk.StringVar(self), tk.StringVar(self)
        self.log_text = ""
        self._build()
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(100, self._poll)
        if self.v_model.get() and (Path(self.v_model.get()) / "config.json").is_file():
            self.load_model()

    # ------------------------------------------------------------------ helpers
    def _style(self):
        style = ttk.Style(self)
        native = "vista" if "vista" in style.theme_names() else "aqua" if "aqua" in style.theme_names() else None
        style.theme_use(native or "clam")
        if not native:   # a lighter variant of the plain Linux theme
            self.configure(background="#f4f5f6")
            style.configure(".", background="#f4f5f6", bordercolor="#c5cad0", lightcolor="#f4f5f6", darkcolor="#c5cad0")
            style.configure("TButton", background="#e6e9ec")
            style.configure("TProgressbar", background="#2f6690", troughcolor="#dfe3e7")
            style.map("TNotebook.Tab", background=[("selected", "#f4f5f6"), ("!selected", "#dfe3e7")])
            style.map("TCombobox", fieldbackground=[("readonly", "white")])
        families = set(fonts.families())
        family = next((f for f in ("Segoe UI", "Helvetica Neue", "Noto Sans") if f in families), None)
        for name in ("TkDefaultFont", "TkTextFont", "TkHeadingFont", "TkMenuFont"):
            fonts.nametofont(name).configure(size=10, **({"family": family} if family else {}))
        self.base_font = fonts.nametofont("TkDefaultFont")
        style.configure("Treeview", rowheight=int(self.base_font.metrics("linespace") * 1.5))
        style.configure("TNotebook.Tab", padding=(18, 6))
        style.configure("Hint.TLabel", foreground="#66707a")
        style.configure("Main.TButton", padding=(14, 6))

    @staticmethod
    def _read_settings():
        try:
            return json.loads(SETTINGS.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _save_settings(self):
        self.settings = dict(model=self.v_model.get(), data=self.v_data.get(), output=self.v_output.get())
        try:
            SETTINGS.write_text(json.dumps(self.settings, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    def _error(self, error):
        messagebox.showerror("Error", str(error), parent=self)

    def _path_row(self, parent, row, label, variable, command, extra=None):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", pady=3)
        ttk.Button(parent, text="Browse…", command=command).grid(row=row, column=2, padx=(6, 0), pady=3)
        if extra:
            extra.grid(row=row, column=3, padx=(6, 0), pady=3, sticky="w")

    def _pick_file(self, variable):
        name = filedialog.askopenfilename(parent=self, filetypes=[("Table", "*.csv *.xlsx *.json"), ("*", "*.*")])
        if name:
            variable.set(name)
        return name

    def _pick_folder(self, variable):
        name = filedialog.askdirectory(parent=self, initialdir=variable.get() or None)
        if name:
            variable.set(name)
        return name

    # ------------------------------------------------------------------ layout
    def _build(self):
        frame = ttk.Frame(self, padding=(12, 10))
        frame.pack(fill="both", expand=True)
        self.book = ttk.Notebook(frame)
        self.book.pack(fill="both", expand=True)
        for title, fill in (("Predict", self._predict_page), ("Train", self._train_page)):
            page = ttk.Frame(self.book, padding=12)
            self.book.add(page, text=title)
            fill(page)
        self._show_model_status()
        self._fill_results()

    def _predict_page(self, page):
        page.columnconfigure(1, weight=1)
        page.rowconfigure(1, weight=1)
        top = ttk.Frame(page)
        top.grid(row=0, column=0, columnspan=2, sticky="ew")
        top.columnconfigure(1, weight=1)
        model_buttons = ttk.Frame(top)
        self.load_button = ttk.Button(model_buttons, text="Load model", command=self.load_model)
        self.load_button.pack(side="left")
        self.download_button = ttk.Button(model_buttons, text="Download model…", command=self.download)
        self.download_button.pack(side="left", padx=(6, 0))
        self._path_row(top, 0, "Model folder", self.v_model, lambda: self._pick_folder(self.v_model) and self.load_model(), model_buttons)
        self.model_label = ttk.Label(top, style="Hint.TLabel")
        self.model_label.grid(row=1, column=0, columnspan=4, sticky="w", pady=(2, 8))

        left = ttk.Frame(page)
        left.grid(row=1, column=0, sticky="ns", padx=(0, 14))
        left.rowconfigure(1, weight=1)
        ttk.Label(left, text="Alloys (one per line)").grid(row=0, column=0, columnspan=2, sticky="w")
        self.alloys = tk.Text(left, width=34, height=10, undo=True, relief="flat", highlightthickness=1,
                              highlightbackground="#c5cad0", highlightcolor="#2f6690", font=self.base_font, padx=6, pady=6)
        self.alloys.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(3, 4))
        hint = "Examples: CoCrFeMnNi, Al0.3CoCrFeNi, Cu 70 Zn 30.\nEnd a line with BCC or FCC to override the phase below."
        ttk.Label(left, text=hint, style="Hint.TLabel", wraplength=290, justify="left").grid(row=2, column=0, columnspan=2, sticky="w")
        ttk.Label(left, text="Phase").grid(row=3, column=0, sticky="w", pady=(10, 2))
        phases = ttk.Frame(left)
        phases.grid(row=3, column=1, sticky="w", pady=(10, 2))
        for value, text in (("BCC", "BCC"), ("FCC", "FCC"), ("both", "Both")):
            ttk.Radiobutton(phases, text=text, value=value, variable=self.v_phase).pack(side="left", padx=(0, 8))
        for row, label, variable, values in ((4, "Method", self.v_method, ("CPA", "PAW", "OTHER")),
                                             (5, "Highest level", self.v_level, ("all", "2", "3", "4"))):
            ttk.Label(left, text=label).grid(row=row, column=0, sticky="w", pady=2, padx=(0, 10))
            ttk.Combobox(left, textvariable=variable, values=values, state="readonly", width=8).grid(row=row, column=1, sticky="w", pady=2)
        buttons = ttk.Frame(left)
        buttons.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(12, 0))
        self.run_button = ttk.Button(buttons, text="Predict", style="Main.TButton", command=self.predict)
        self.run_button.pack(side="left")
        ttk.Button(buttons, text="Import table…", command=self.import_table).pack(side="left", padx=8)
        self.clear_button = ttk.Button(buttons, text="Clear import", command=self.clear_import)

        right = ttk.Frame(page)
        right.grid(row=1, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)
        columns = (("id", "ID", 100, "w"), ("phase", "Phase", 50, "center"), ("composition", "Composition", 230, "w"),
                   ("C11", "C11", 56, "e"), ("C12", "C12", 56, "e"), ("C44", "C44", 56, "e"), ("C0", "C0", 62, "e"),
                   ("range", "Edge–screw range", 145, "center"), ("flag", "", 22, "center"))
        self.table = ttk.Treeview(right, columns=[c[0] for c in columns], show="headings", selectmode="browse")
        for name, text, width, anchor in columns:
            self.table.heading(name, text=text)
            self.table.column(name, width=width, minwidth=40, anchor=anchor, stretch=name == "composition")
        scroll, across = ttk.Scrollbar(right, command=self.table.yview), ttk.Scrollbar(right, orient="horizontal", command=self.table.xview)
        self.table.configure(yscrollcommand=scroll.set, xscrollcommand=across.set)
        self.table.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        across.grid(row=1, column=0, sticky="ew")
        self.table.bind("<<TreeviewSelect>>", lambda _: self._show_details())
        self.details = tk.Canvas(right, height=106, highlightthickness=0, background=ttk.Style(self).lookup("TFrame", "background") or "#f0f0f0")
        self.details.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        self.details.bind("<Configure>", lambda _: self._show_details())
        bottom = ttk.Frame(right)
        bottom.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        bottom.columnconfigure(1, weight=1)
        self.export_button = ttk.Button(bottom, text="Export results…", command=self.export)
        self.export_button.grid(row=0, column=0)
        ttk.Label(bottom, textvariable=self.v_status, style="Hint.TLabel").grid(row=0, column=1, sticky="w", padx=10)
        self.predict_bar = ttk.Progressbar(bottom, maximum=1.0, length=160)
        self.predict_bar.grid(row=0, column=2)

    def _train_page(self, page):
        page.columnconfigure(0, weight=1)
        page.rowconfigure(4, weight=1)
        files = ttk.Frame(page)
        files.grid(row=0, column=0, sticky="ew")
        files.columnconfigure(1, weight=1)
        self._path_row(files, 0, "Training table", self.v_data, lambda: self._pick_file(self.v_data) and self.check_data(),
                       ttk.Button(files, text="Check data", command=self.check_data))
        self._path_row(files, 1, "Output folder", self.v_output, lambda: self._pick_folder(self.v_output))
        ttk.Label(files, text="Columns: phase, composition, C11_GPa, C12_GPa, C44_GPa, …", style="Hint.TLabel").grid(row=2, column=1, sticky="w")
        box = ttk.LabelFrame(page, text="Settings", padding=10)
        box.grid(row=1, column=0, sticky="ew", pady=10)
        presets = ttk.Frame(box)
        presets.grid(row=0, column=1, columnspan=7, sticky="w", pady=3)
        ttk.Label(box, text="Preset").grid(row=0, column=0, sticky="w", padx=(0, 10))
        for value, text in (("full", "Full (3 seeds)"), ("quick", "Quick (1 seed)"),
                            ("test", "Test run")):
            ttk.Radiobutton(presets, text=text, value=value, variable=self.v_preset).pack(side="left", padx=(0, 16))
        ttk.Label(box, text="Phases").grid(row=1, column=0, sticky="w", padx=(0, 10), pady=3)
        phases = ttk.Frame(box)
        phases.grid(row=1, column=1, sticky="w", padx=(0, 24))
        ttk.Checkbutton(phases, text="BCC", variable=self.v_bcc).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(phases, text="FCC", variable=self.v_fcc).pack(side="left")
        for i, (label, variable, values) in enumerate((("Largest number of elements", self.v_order, ("2", "3", "4")),
                                                       ("Device", self.v_device, ("auto", "cpu", "cuda")),
                                                       ("CPU cores", self.v_cores, [str(n) for n in range(1, (os.cpu_count() or 1) + 1)]))):
            ttk.Label(box, text=label).grid(row=1, column=2 + 2 * i, sticky="e", padx=(0, 6))
            ttk.Combobox(box, textvariable=variable, values=values, state="readonly", width=6).grid(row=1, column=3 + 2 * i, sticky="w", padx=(0, 24))
        run = ttk.Frame(page)
        run.grid(row=2, column=0, sticky="ew")
        run.columnconfigure(2, weight=1)
        self.start_button = ttk.Button(run, text="Start training", style="Main.TButton", command=self.start_training)
        self.stop_button = ttk.Button(run, text="Stop", command=self.stop_training)
        self.train_bar = ttk.Progressbar(run, maximum=1.0)
        self.use_button = ttk.Button(run, text="Use this model for prediction", command=self._use_trained)
        self.start_button.grid(row=0, column=0)
        self.stop_button.grid(row=0, column=1, padx=8)
        self.train_bar.grid(row=0, column=2, sticky="ew", padx=8)
        if self.finished_model:
            self.use_button.grid(row=0, column=3)
        ttk.Label(page, textvariable=self.v_train_status, style="Hint.TLabel").grid(row=3, column=0, sticky="w", pady=(6, 6))
        log = ttk.LabelFrame(page, text="Log", padding=6)
        log.grid(row=4, column=0, sticky="nsew")
        log.columnconfigure(0, weight=1)
        log.rowconfigure(0, weight=1)
        self.log = tk.Text(log, height=12, state="disabled", relief="flat", font=self.base_font, wrap="word", padx=6, pady=4)
        scroll = ttk.Scrollbar(log, command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        self.log.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        text, self.log_text = self.log_text, ""
        self._write_log(text)
        self._training_buttons()

    # ------------------------------------------------------------------ prediction
    def _background(self, kind, work):
        """Run `work` in a thread; its result or error arrives in _poll."""
        def target():
            try:
                self.events.put((kind, work()))
            except Exception as error:   # shown to the user
                self.events.put(("error", error))
        for button in (self.run_button, self.load_button, self.download_button):
            button.state(["disabled"])
        threading.Thread(target=target, daemon=True).start()

    def load_model(self):
        folder = self.v_model.get().strip()

        def work():
            from .model import Predictor
            return Predictor(folder)
        self._background("model", work)

    def download(self):
        folder = default_folder()
        question = f"Download the published model (94 MB) from\n{SERVER}/{REPOSITORY}\nto {folder}?"
        if not messagebox.askokcancel("Phadora-E", question, parent=self):
            return
        self.v_status.set("Downloading the model…")
        self.predict_bar["value"] = 0
        self._background("downloaded", lambda: download_model(folder, progress=lambda f, name: self.events.put(("fraction", f))))

    def _show_model_status(self):
        if self.model is None:
            self.model_label.configure(text="No model loaded. Choose a folder that contains config.json, or press Download model.")
        else:
            c = self.model.config
            training = c["training"]
            self.model_label.configure(text=f"{c['name']} loaded: {', '.join(self.model.phases)}, {self.model.expert_count} experts, "
                                            f"{training['records']} training records (1 to {training['max_elements']} elements)")

    def _typed_records(self):
        from .chemistry import make_record
        records = []
        for number, line in enumerate(self.alloys.get("1.0", "end").splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            phases = ("BCC", "FCC") if self.v_phase.get() == "both" else (self.v_phase.get(),)
            for ending in ("BCC", "FCC"):
                if line.upper().endswith(ending) and line[:-3].strip(" ,;\t"):
                    phases, line = (ending,), line[:-3].strip(" ,;\t")
            try:
                found = [make_record(p, line, self.v_method.get(), record_id=line) for p in phases]
                for record in found:
                    self.model.check(record)
                records += found
            except ValueError as error:
                raise ValueError(f"{number}: {error}") from None
        return records

    def predict(self):
        if self.model is None:
            return self._error("No model loaded. Choose a folder that contains config.json, or press Download model.")
        try:
            records = self.records + self._typed_records()
        except ValueError as error:
            return self._error(error)
        if not records:
            return self._error("Enter alloys or import a table first.")
        cap = int(self.v_level.get()) if self.v_level.get().isdigit() else None
        self.v_status.set("Predicting…")
        self.predict_bar["value"] = 0
        model = self.model
        self._background("results", lambda: model.predict(records, cap=cap, progress=lambda f: self.events.put(("fraction", f))))

    def import_table(self):
        name = filedialog.askopenfilename(parent=self, filetypes=[("Table", "*.csv *.xlsx *.json"), ("*", "*.*")])
        if name:
            from .dataset import load_records
            try:
                phase = self.v_phase.get()
                self.records = load_records(name, default_phase=None if phase == "both" else phase, default_method=self.v_method.get())
            except ValueError as error:
                return self._error(error)
            self.v_status.set(f"{len(self.records)} alloys imported from {Path(name).name}")
            self.clear_button.pack(side="left")

    def clear_import(self):
        self.records = []
        self.v_status.set("")
        self.clear_button.pack_forget()

    def _fill_results(self):
        if self.records:
            self.clear_button.pack(side="left")
        self.export_button.state(["!disabled" if self.results else "disabled"])
        self.table.delete(*self.table.get_children())
        for i, r in enumerate(self.results):
            defined = r["C0"] is not None
            comp = " ".join(f"{e}{100 * x:.4g}" for e, x in r["composition"].items())
            self.table.insert("", "end", iid=str(i), values=(
                r["id"], r["phase"], comp, f"{r['C11']:.1f}", f"{r['C12']:.1f}", f"{r['C44']:.1f}",
                f"{r['C0']:.4f}" if defined else "undefined",
                f"{r['C0_low']:.4f} – {r['C0_high']:.4f}" if defined else "", "!" if r["flags"] else ""))
        if self.results:
            self.table.selection_set("0")
        self._show_details()

    def _show_details(self):
        canvas, chosen = self.details, self.table.selection()
        canvas.delete("all")
        width = max(canvas.winfo_width(), 300)
        if not chosen:
            canvas.create_text(2, 14, text="Select a row to see level weights and derived moduli", anchor="w", fill="#66707a", font=self.base_font)
            return
        r = self.results[int(chosen[0])]
        line = f"B {r['B']:.1f} GPa    C′ {r['Cprime']:.1f} GPa    A {'–' if r['zener'] is None else format(r['zener'], '.2f')}"
        if r["C0"] is not None:
            line += f"    C0 edge {r['C0_edge']:.4f}    C0 screw {r['C0_screw']:.4f}"
        canvas.create_text(2, 12, text=line, anchor="w", font=self.base_font)
        canvas.create_text(2, 36, text="Level weights", anchor="w", fill="#66707a", font=self.base_font)
        x, space, legend = 2.0, width - 6, 2
        for (level, w), color in zip(r["weights"].items(), LEVEL_COLORS):
            canvas.create_rectangle(x, 48, x + w * space, 60, fill=color, width=0)
            x += w * space
            canvas.create_rectangle(legend, 69, legend + 10, 79, fill=color, width=0)
            item = canvas.create_text(legend + 15, 74, text=f"{level} {100 * w:.1f}%", anchor="w", font=self.base_font)
            legend = canvas.bbox(item)[2] + 18
        canvas.create_text(2, 96, text=r["notes"], anchor="w", fill="#a15c00", font=self.base_font)

    def export(self):
        kinds = [("Excel", "*.xlsx"), ("CSV", "*.csv")]
        if importlib.util.find_spec("openpyxl") is None:
            kinds = kinds[1:]
        kind = kinds[0][1][1:]
        name = filedialog.asksaveasfilename(parent=self, defaultextension=kind, initialfile="phadora_e_results" + kind, filetypes=kinds)
        if name:
            from .dataset import write_table
            from .model import result_rows
            try:
                write_table(name, result_rows(self.results))
            except (OSError, ImportError) as error:
                return self._error(error)
            self.v_status.set(f"Saved: {name}")

    # ------------------------------------------------------------------ training
    def check_data(self):
        from .dataset import summary_text, training_set
        try:
            self._write_log(summary_text(training_set(self.v_data.get(), int(self.v_order.get()))[1]) + "\n")
        except ValueError as error:
            self._error(error)

    def start_training(self):
        if self.process:
            return
        phases = [p for p, v in (("BCC", self.v_bcc), ("FCC", self.v_fcc)) if v.get()]
        for missing, text in ((not self.v_data.get().strip(), "Choose a training table."),
                              (not self.v_output.get().strip(), "Choose an output folder."),
                              (not phases, "Choose at least one phase.")):
            if missing:
                return self._error(text)
        self._save_settings()
        self.finished_model, self.stop_requested, self.train_error = None, False, None
        self.use_button.grid_remove()
        self.train_bar["value"] = 0
        self.started, self.first_progress = time.time(), None
        self.process = _child_command("train", "--data", self.v_data.get(), "--out", self.v_output.get(), "--preset", self.v_preset.get(),
                                      "--phases", *phases, "--max-elements", self.v_order.get(), "--device", self.v_device.get(),
                                      "--jobs", self.v_cores.get(), "--json-progress")
        threading.Thread(target=self._read_child, args=(self.process,), daemon=True).start()
        self._training_buttons()

    def _read_child(self, process):
        for line in process.stdout:
            self.events.put(("train", line.rstrip()))
        self.events.put(("train_end", process.wait()))

    def _training_buttons(self):
        running = self.process is not None
        self.start_button.state(["disabled" if running else "!disabled"])
        self.stop_button.state(["!disabled" if running else "disabled"])

    def stop_training(self):
        if not self.process:
            return
        if self.stop_requested:
            self.process.kill()
        else:
            self.stop_requested = True
            (Path(self.v_output.get()) / "STOP").touch()
            self.v_train_status.set("Stopping after the current step… (press again to end now)")

    def _write_log(self, text):
        self.log_text += text
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _training_line(self, line):
        try:
            event = json.loads(line)
            assert isinstance(event, dict)
        except (ValueError, AssertionError):
            return self._write_log(line + "\n")
        if "done" in event:
            self.finished_model = event["done"]
        elif "error" in event:
            self.train_error = event["error"]
        elif "progress" in event:
            fraction, message = event["progress"], event["message"]
            self.train_bar["value"] = fraction
            head = message.split(", epoch")[0]
            if head != getattr(self, "last_head", None):
                self.last_head = head
                self._write_log(f"{100 * fraction:5.1f}%  {head}\n")
            now = time.time()
            if self.first_progress is None and fraction > 0:
                self.first_progress = (now, fraction)
            remaining = ""
            if self.first_progress and fraction > self.first_progress[1] + 0.005 and fraction < 1:
                rate = (fraction - self.first_progress[1]) / (now - self.first_progress[0])
                remaining = f"    about {max(1, round((1 - fraction) / rate / 60))} min left"
            if not self.stop_requested:
                self.v_train_status.set(f"{100 * fraction:.1f}%  {message.splitlines()[-1] if message else ''}{remaining}")

    def _training_finished(self):
        self.process = None
        self._training_buttons()
        if self.finished_model:
            self.train_bar["value"] = 1.0
            self.v_train_status.set(f"Training finished. Model folder: {self.finished_model}")
            self.use_button.grid(row=0, column=3)
            table = Path(self.v_output.get()) / "report" / "cv_accuracy.csv"
            if table.is_file():
                from .dataset import read_table
                rows = [r for r in read_table(table) if r["K"] == max(q["K"] for q in read_table(table))]
                self._write_log("\n" + "Cross-validated accuracy (5 folds over chemical systems, training alloys only)" + "\n" + "\n".join(
                    f"{r['phase']}  {r['elements']:>3} el.  n={r['compositions']}  MAE C11/C12/C44 {r['MAE_C11']}/{r['MAE_C12']}/{r['MAE_C44']} GPa  "
                    f"MAE C0 {r['MAE_C0']}  coverage {r['C0_range_coverage_percent']}%  hit {r['C0_hit_rate_percent']}%" for r in rows) + "\n")
        elif self.stop_requested:
            self.v_train_status.set("Stopped. Start again with the same data and folder to continue.")
        else:
            self.v_train_status.set("Error")
            self._error(self.train_error or self.log_text[-1500:])

    def _use_trained(self):
        self.v_model.set(self.finished_model)
        self.book.select(0)
        self.load_model()

    # ------------------------------------------------------------------ event loop
    def _poll(self):
        try:
            for _ in range(200):
                kind, value = self.events.get_nowait()
                if kind == "fraction":
                    self.predict_bar["value"] = value
                elif kind == "train":
                    self._training_line(value)
                elif kind == "train_end":
                    self._training_finished()
                else:
                    for button in (self.run_button, self.load_button, self.download_button):
                        button.state(["!disabled"])
                    if kind == "downloaded":
                        self.v_status.set(f"Model saved in {value}")
                        self.v_model.set(str(value))
                        self.load_model()
                    elif kind == "model":
                        self.model = value
                        self._save_settings()
                        self._show_model_status()
                    elif kind == "results":
                        self.results = value
                        self._fill_results()
                        self.v_status.set(f"{len(value)} results")
                    elif kind == "error":
                        self.v_status.set("")
                        self._error(value)
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _close(self):
        if self.process:
            if not messagebox.askokcancel("Phadora-E", "Training is running. Closing stops it; finished parts are kept. Close?", parent=self):
                return
            self.process.kill()
        self._save_settings()
        self.destroy()


def run(model=None, data=None):
    if os.name == "nt":   # sharp text on high-resolution screens
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    App(model, data).mainloop()
