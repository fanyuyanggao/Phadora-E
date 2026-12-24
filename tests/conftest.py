import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """A tiny model trained on the synthetic table: (folder with toy.csv, model folder)."""
    import toy
    from phadora_e.training import Trainer, TrainingConfig
    folder = tmp_path_factory.mktemp("run")
    toy.write(folder / "toy.csv", ("FCC",))
    model = Trainer(folder / "toy.csv", folder / "out", TrainingConfig.preset("test"), "cpu", 1).run()
    return folder, model
