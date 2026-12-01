__version__ = '1.0.6'

from .exception import *
from .types import *


def __getattr__(name):
  if name == "Azurpaint":
    from .main import Azurpaint
    return Azurpaint
  raise AttributeError(name)
