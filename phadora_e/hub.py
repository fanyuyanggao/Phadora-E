"""Download of the published model from Hugging Face (standard library only)."""
from __future__ import annotations

import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPOSITORY = "FanyuyangGao/Phadora-E"
SERVER = "https://huggingface.co"


def default_folder() -> Path:
    """models/Phadora-E beside the packaged program, or in the current folder."""
    base = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path.cwd()
    return base / "models" / "Phadora-E"


def _fetch(address, target):
    """Download one file; it appears under its final name only when complete."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")
    try:
        with urllib.request.urlopen(address, timeout=60) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream, 1 << 20)
            expected = response.headers.get("Content-Length")
        if expected and temporary.stat().st_size != int(expected):
            raise RuntimeError(f"The download of {address} is incomplete; try again")
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"{address} is not available (HTTP {error.code})") from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise RuntimeError(f"No connection to {address}: {error}") from error
    os.replace(temporary, target)


def download_model(folder=None, repository=REPOSITORY, server=SERVER, progress=None) -> Path:
    """Download a model folder and return its path.  An interrupted download continues.

    progress: called with a fraction between 0 and 1 and the name of the finished file.
    """
    folder = Path(folder) if folder else default_folder()
    address = f"{server}/{repository}/resolve/main/"
    new = folder / "config.json.new"
    _fetch(address + "config.json", new)
    config = json.loads(new.read_text(encoding="utf-8"))
    names = [e["file"] for phase in config["phases"].values() for e in phase["experts"]]
    # Finished files are kept only if they belong to the same version of the model.
    marker = folder / "config.json"
    pending = folder / "config.json.pending"
    known = next((p for p in (marker, pending) if p.is_file()), None)
    same = known is not None and known.read_bytes() == new.read_bytes()
    marker.unlink(missing_ok=True)
    os.replace(new, pending)
    for i, name in enumerate(names):
        if not (same and (folder / name).is_file()):
            _fetch(address + name, folder / name)
        if progress:
            progress((i + 1) / len(names), name)
    os.replace(pending, marker)   # config.json last: a folder with it is complete
    return folder
