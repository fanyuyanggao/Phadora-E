"""Drives the real window.  Skipped where no display is available."""
import gc
import time

import pytest

tk = pytest.importorskip("tkinter")
from phadora_e import gui


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "SETTINGS", tmp_path / "settings.json")
    monkeypatch.chdir(tmp_path)
    errors = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda title, text, **_: errors.append(text))
    try:
        window = gui.App()
    except tk.TclError as error:
        pytest.skip(f"no display: {error}")
    window.errors = errors
    yield window
    if window.process:
        window.process.kill()
        window.process = None
    window.destroy()
    del window
    gc.collect()   # delete the Tk variables in this thread


def wait(app, condition, seconds=180):
    end = time.time() + seconds
    while not condition():
        assert time.time() < end and not app.errors, app.errors or "timeout"
        app.update()
        time.sleep(0.02)
    app.update()


def test_predict(app, trained, tmp_path, monkeypatch):
    app.predict()
    assert app.errors == ["No model loaded. Choose a folder that contains config.json, or press Download model."]
    app.errors.clear()
    app.v_model.set(str(trained[1]))
    app.load_model()
    wait(app, lambda: app.model is not None)
    app.alloys.insert("1.0", "CoCuFeNiPd\nCo 30 Ni 70 FCC\n")
    app.predict()
    wait(app, lambda: len(app.results) == 2)
    assert len(app.table.get_children()) == 2
    monkeypatch.setattr(gui.filedialog, "asksaveasfilename", lambda **_: str(tmp_path / "results.csv"))
    app.export()
    assert (tmp_path / "results.csv").read_text(encoding="utf-8-sig").count("\n") == 3
    app.alloys.insert("1.0", "(CoNi)3Fe\n")
    app.predict()
    assert len(app.errors) == 1 and app.errors[0].startswith("1: Brackets")


def test_download(app, trained, tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "default_folder", lambda: tmp_path / "models")
    monkeypatch.setattr(gui.messagebox, "askokcancel", lambda *_, **__: True)
    monkeypatch.setattr(gui, "download_model", lambda folder, progress: progress(1.0, "x") or trained[1])
    app.download()
    wait(app, lambda: app.model is not None)
    assert app.v_model.get() == str(trained[1])


def test_train(app, trained, tmp_path):
    app.v_data.set(str(trained[0] / "toy.csv"))
    app.v_output.set(str(tmp_path / "run"))
    app.v_preset.set("test")
    app.v_bcc.set(False)
    app.v_order.set("2")
    app.v_device.set("cpu")
    app.start_training()
    wait(app, lambda: app.process is None)
    assert app.finished_model and "Cross-validated accuracy" in app.log_text
    app._use_trained()
    wait(app, lambda: app.model is not None and app.model.max_level("FCC") == 2)
