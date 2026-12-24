"""Phadora-E: elastic constants and dislocation contrast factors of high-order alloys,
learned from alloys with one to four elements."""

__version__ = "1.0.0"
__all__ = ["Predictor", "TrainingConfig", "Trainer", "contrast_factor", "make_record", "__version__"]


def __getattr__(name):   # keeps `import phadora_e` fast; PyTorch loads on first use
    if name == "Predictor":
        from .model import Predictor
        return Predictor
    if name in ("Trainer", "TrainingConfig"):
        from . import training
        return getattr(training, name)
    if name == "contrast_factor":
        from .elastic import contrast_factor
        return contrast_factor
    if name == "make_record":
        from .chemistry import make_record
        return make_record
    raise AttributeError(name)
