"""Start Phadora-E from the source folder.

    python main.py                  open the window
    python main.py download         download the published model to models/Phadora-E
    python main.py predict --composition CoCrFeMnNi --phase FCC
    python main.py --help           all commands
"""
import importlib.util
import sys

PACKAGES = {"numpy": "numpy", "torch": "torch", "sklearn": "scikit-learn", "joblib": "joblib", "openpyxl": "openpyxl"}


def main():
    if sys.version_info < (3, 10):
        sys.exit("Phadora-E needs Python 3.10 or newer; this is Python " + sys.version.split()[0])
    missing = [name for module, name in PACKAGES.items() if importlib.util.find_spec(module) is None]
    if missing:
        sys.exit("Missing packages: " + ", ".join(missing) + "\nInstall them with:  python -m pip install -r requirements.txt")
    arguments = sys.argv[1:] or ["gui"]
    if arguments[0] == "gui" and importlib.util.find_spec("tkinter") is None:
        sys.exit("The window needs tkinter.  On Debian or Ubuntu:  sudo apt install python3-tk")
    from phadora_e.cli import main as run
    return run(arguments)


if __name__ == "__main__":
    sys.exit(main())
