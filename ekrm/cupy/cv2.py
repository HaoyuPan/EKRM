from cupy import asnumpy as _, ndarray as _Arr, array as _arr
from cv2 import (
    findContours as _find,
    fillPoly as _fill,
    RETR_TREE,
    CHAIN_APPROX_SIMPLE
)

__keep = (RETR_TREE, CHAIN_APPROX_SIMPLE)


def findContours(img, mode, meth, *args, **kwargs):
    conts, hier = _find(_(img), mode, meth, *args, **kwargs)
    return [_arr(i) for i in conts], _arr(hier)


def fillPoly(img, pts, col, *args, **kwargs):
    return _arr(_fill(
        _(img), [_(i) for i in pts], col, *args, **kwargs
    ))
