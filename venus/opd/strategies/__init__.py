"""Registered OPD objectives; recipes are added one integration block at a time."""

from .gopd import GOPDStrategy
from .many_faces import ManyFacesStrategy
from .power import PowerStrategy
from .tropd import TrOPDStrategy
from .uni import UniStrategy
from .vanilla import VanillaStrategy

__all__ = [
    "GOPDStrategy",
    "ManyFacesStrategy",
    "PowerStrategy",
    "TrOPDStrategy",
    "UniStrategy",
    "VanillaStrategy",
]
