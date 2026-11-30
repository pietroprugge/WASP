"""Exoplanet detection and transit modelling."""

from .data_process import *
from .classifiers import RandomForestClassifier, TreemodelClassifier
from .classifiers import CnnClassifier

def __getattr__(name):
    """Load transit models only when explicitly requested."""

    if name == "Transit":
        from .transit import Transit
        return Transit

    if name == "TransitModel":
        from .transit_model import TransitModel
        return TransitModel

    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}"
    )

