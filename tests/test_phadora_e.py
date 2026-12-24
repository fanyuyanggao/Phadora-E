"""Run with: python -m pytest tests"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import toy
from phadora_e.chemistry import make_record, parse_composition
from phadora_e.dataset import DataError, load_records, read_table, training_set, write_table
from phadora_e.elastic import apply_floor, contrast_factor, from_moduli, to_moduli
from phadora_e.model import Predictor, result_rows
from phadora_e.training import Stopped, Trainer, TrainingConfig


@pytest.mark.parametrize("text", ["CoCrFeMnNi", "Co1Cr1Fe1Mn1Ni1", "Co 20, Cr 20, Fe 20, Mn 20, Ni 20", "Co:0.2 Cr:0.2 Fe:0.2 Mn:0.2 Ni:0.2",
                                  "Co=20% Cr=20% Fe=20% Mn=20% Ni=20%"])
def test_composition_formats(text):
    assert parse_composition(text) == pytest.approx(dict.fromkeys(["Co", "Cr", "Fe", "Mn", "Ni"], 0.2))


@pytest.mark.parametrize("text", ["", "xy", "(CoCr)3Ni", "Co-20", "Co0"])
def test_bad_compositions(text):
    with pytest.raises(ValueError):
        parse_composition(text)


def test_moduli_round_trip_and_floor():
    y = np.array([[200.0, 120.0, 80.0], [100.0, 110.0, 0.2]])
    assert from_moduli(to_moduli(y)) == pytest.approx(y)
    q = to_moduli(apply_floor(y))
    assert q[1] == pytest.approx([320 / 3, 1.0, 1.0])
    assert q[0] == pytest.approx(to_moduli(y)[0])


def test_contrast_factor_depends_on_ratios_only():
    a, b = contrast_factor((200, 120, 80), "FCC"), contrast_factor((400, 240, 160), "FCC")
    assert a.midpoint == pytest.approx(b.midpoint) and a.low <= a.midpoint <= a.high
    assert contrast_factor((100, 120, 50), "BCC") is None


def test_compact_forest_equals_sklearn():
    from sklearn.ensemble import ExtraTreesRegressor
    from phadora_e.forests import CompactForest
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(300, 6)), rng.normal(size=(300, 3))
    forest = ExtraTreesRegressor(20, random_state=1).fit(x, y)
    q = rng.normal(size=(700, 6))
    assert CompactForest.from_sklearn(forest).predict(q) == pytest.approx(forest.predict(q), abs=1e-12)


def test_train_save_predict(trained):
    folder, model = trained
    predictor = Predictor(model)
    result = predictor.predict_one("CoCuFeNiPd", "FCC", method="PAW")
    assert sum(result["weights"].values()) == pytest.approx(1)
    assert 100 < result["C11"] < 400 and result["C0_low"] <= result["C0"] <= result["C0_high"]
    # element order and scaling of the input do not matter
    again = predictor.predict_one("Pd 30 Ni 30 Fe 30 Cu 30 Co 30", "FCC", method="PAW")
    assert again["C11"] == pytest.approx(result["C11"], abs=1e-3)
    # one alloy at a time equals a batch
    records = [make_record("FCC", c) for c in ("Ni", "CoNi", "CoFeNi", "CoCuFeNi", "CoCuFeNiPd")]
    batch = predictor.predict(records)
    assert [r["C44"] for r in batch] == pytest.approx([predictor.predict([r])[0]["C44"] for r in records], abs=1e-3)
    with_data = Predictor(model, training_data=folder / "toy.csv").predict(records)
    assert len(with_data) == 5
    with pytest.raises(ValueError):
        predictor.predict_one("NbTi", "BCC")


def test_model_files(trained):
    folder, model = trained
    config = (model / "config.json").read_text(encoding="utf-8")
    assert "toy" not in config and "FCC-Co-Ni" not in config and str(folder) not in config
    assert {p.suffix for p in model.rglob("*") if p.is_file()} == {".json", ".npz"}
    for file in model.rglob("*.npz"):
        with np.load(file, allow_pickle=False) as archive:
            assert all(archive[k].dtype != object for k in archive.files)


def test_finished_run_is_reused(trained):
    folder, model = trained
    messages = []
    Trainer(folder / "toy.csv", folder / "out", TrainingConfig.preset("test"), "cpu", 1, lambda f, m: messages.append(m)).run()
    assert any("already finished" in m for m in messages) and not any("epoch" in m for m in messages)
    changed = TrainingConfig.preset("test")
    changed.change_trees = 9
    with pytest.raises(ValueError, match="other data or settings"):
        Trainer(folder / "toy.csv", folder / "out", changed, "cpu", 1).run()


def test_stop(tmp_path):
    toy.write(tmp_path / "toy.csv", ("BCC",))
    with pytest.raises(Stopped):
        Trainer(tmp_path / "toy.csv", tmp_path / "out", TrainingConfig.preset("test"), "cpu", 1, should_stop=lambda: True).run()


def test_tables(tmp_path):
    toy.write(tmp_path / "toy.csv")
    records, summary = training_set(tmp_path / "toy.csv", 3)
    assert summary["ignored_higher_order"] == 10 and all(r.order <= 3 for r in records)
    write_table(tmp_path / "copy.xlsx", read_table(tmp_path / "toy.csv"))
    assert load_records(tmp_path / "copy.xlsx", labels=True)[3].composition == pytest.approx(load_records(tmp_path / "toy.csv", labels=True)[3].composition)
    (tmp_path / "bad.csv").write_text("phase,composition,C11,C12,C44\nFCC,NiXy,1,2,3\nHCP,Ti,1,2,3\nFCC,Ni,1,2,\n")
    with pytest.raises(DataError, match="3 row"):
        load_records(tmp_path / "bad.csv", labels=True)


def test_download(trained, tmp_path):
    """Downloads the toy model from a local server; an interrupted download continues."""
    import functools
    import http.server
    import shutil
    import threading
    from phadora_e.hub import download_model
    shutil.copytree(trained[1], tmp_path / "www" / "me" / "toy" / "resolve" / "main")
    requested = []

    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *_):
            requested.append(self.path)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(tmp_path / "www")))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    options = dict(repository="me/toy", server=f"http://127.0.0.1:{server.server_port}")

    def interrupt(fraction, name):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        download_model(tmp_path / "m", progress=interrupt, **options)
    assert not (tmp_path / "m" / "config.json").exists()
    download_model(tmp_path / "m", **options)
    files = [p for p in requested if p.endswith(".npz")]
    assert len(files) == len(set(files)) == 3
    assert Predictor(tmp_path / "m").predict_one("CoNi", "FCC")["C11"] == pytest.approx(Predictor(trained[1]).predict_one("CoNi", "FCC")["C11"])
    with pytest.raises(RuntimeError, match="HTTP 404"):
        download_model(tmp_path / "n", repository="me/none", server=options["server"])
    server.shutdown()


def test_command_line(trained, tmp_path):
    folder, model = trained

    def call(*arguments):
        return subprocess.run([sys.executable, str(Path(__file__).parent.parent / "main.py"), *map(str, arguments)],
                              capture_output=True, text=True, cwd=tmp_path)
    done = call("predict", "--model", model, "--composition", "CoFeNi", "--phase", "FCC")
    assert done.returncode == 0 and "C0" in done.stdout, done.stderr
    done = call("evaluate", "--model", model, "--input", folder / "toy.csv", "--output", tmp_path / "e")
    assert done.returncode == 0 and (tmp_path / "e" / "accuracy.csv").is_file(), done.stderr
    done = call("predict", "--model", tmp_path, "--composition", "CoFeNi", "--phase", "FCC")
    assert done.returncode == 1 and "config.json" in done.stderr
    done = call("predict", "--composition", "CoFeNi", "--phase", "FCC")
    assert done.returncode == 1 and "download" in done.stderr
    rows = list(result_rows(Predictor(model).predict([make_record("FCC", "CoNi")])))
    assert json.dumps(rows)
