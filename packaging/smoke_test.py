"""Check a packaged program: python packaging/smoke_test.py dist/Phadora-E

Trains a tiny model on a synthetic table, predicts with it and opens the window.
"""
import csv
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "tests"))
import toy

program = Path(sys.argv[1]).resolve()
suffix = ".exe" if sys.platform == "win32" else ""
command_line, window = program / f"phadora-e-cli{suffix}", program / f"Phadora-E{suffix}"


def call(*arguments):
    print(">", *arguments, flush=True)
    subprocess.run([str(command_line), *map(str, arguments)], check=True, timeout=1200)


with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
    folder = Path(folder)
    # more than 300 different alloys, so that C0 is computed in worker processes
    table = toy.write(folder / "toy.csv", ("FCC",), repeats=15)
    call("train", "--data", folder / "toy.csv", "--out", folder / "run", "--preset", "test", "--device", "cpu", "--jobs", "2")
    call("predict", "--model", folder / "run" / "model", "--composition", "CoCuFeNiPd", "--phase", "FCC")
    call("predict", "--model", folder / "run" / "model", "--input", folder / "toy.csv", "--output", folder / "results.xlsx")
    call("predict", "--model", folder / "run" / "model", "--input", folder / "toy.csv", "--output", folder / "results.csv")
    with open(folder / "results.csv", encoding="utf-8-sig") as stream:
        assert len(list(csv.DictReader(stream))) == len(table)
    assert (folder / "results.xlsx").stat().st_size > 5000

print("> window", flush=True)
process = subprocess.Popen([str(window)])
time.sleep(20)
assert process.poll() is None, f"the window closed with code {process.returncode}"
process.kill()
print("The packaged program works")
