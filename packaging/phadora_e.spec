# PyInstaller recipe, run from the repository root:  pyinstaller packaging/phadora_e.spec
# Result: dist/Phadora-E with Phadora-E (window) and phadora-e-cli (command line).
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules, copy_metadata

ROOT = Path(SPECPATH).parent
PACKAGE = ROOT / "phadora_e"

datas = [
    (str(PACKAGE / "resources" / "element_properties.json"), "phadora_e/resources"),
    (str(PACKAGE / "third_party" / "disco" / "LICENSE"), "phadora_e/third_party/disco"),
]
for name in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl", "torch", "openpyxl"):
    datas += copy_metadata(name)   # includes the licence texts of the bundled libraries

a = Analysis(
    [str(ROOT / "packaging" / "app.py")],
    pathex=[str(ROOT)],
    datas=datas,
    hiddenimports=collect_submodules("phadora_e"),
    excludes=["IPython", "matplotlib", "pandas", "PIL", "pytest", "tensorboard", "torchvision", "torchaudio"],
)
unused = ("torch/include/", "torch/share/", "torch/test/")
a.datas = [d for d in a.datas if not d[0].replace("\\", "/").startswith(unused) and not d[0].endswith(".lib")]

pyz = PYZ(a.pure)
window = EXE(pyz, a.scripts, exclude_binaries=True, name="Phadora-E", console=False)
command_line = EXE(pyz, a.scripts, exclude_binaries=True, name="phadora-e-cli", console=True)
COLLECT(window, command_line, a.binaries, a.datas, name="Phadora-E")
