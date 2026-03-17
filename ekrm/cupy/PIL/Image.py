from PIL.Image import *

_fromarr = fromarray
from cupy import ndarray as _arr, asnumpy as _


def fromarray(obj, mode=None):
    return _fromarr(_(obj), mode)
