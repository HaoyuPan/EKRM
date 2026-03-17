import cupy as cp
import numpy as np


def c2i(img):
    n_ch = img.shape[-1]
    conv = 256 ** cp.arange(n_ch - 1, -1, -1)
    return cp.sum(img * conv, axis=-1)


def i2c(ints, n_ch=3):
    fwd = 256 ** cp.arange(n_ch - 1, -1, -1)
    bwd = 1 / cp.atleast_2d(fwd)
    ints_2d = cp.atleast_2d(ints).T
    return (ints_2d * bwd).astype(cp.uint8)


def get_uniq(img):
    ints = c2i(img).reshape(-1)
    ints, cnt = cp.unique(ints, return_counts=True)
    cols = i2c(ints, n_ch=img.shape[-1])
    return cols, cnt


def to_np(arr):
    if isinstance(arr, cp.ndarray):
        arr = arr.get()
    return arr
