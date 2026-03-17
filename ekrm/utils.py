import cupy as cp
import numpy as np


def color_to_int(img):
    channel_count = img.shape[-1]
    color_int_converter = 256 ** cp.arange(
        channel_count - 1, -1, -1)
    colors_int = cp.sum(img * color_int_converter, axis=-1)
    return colors_int


def int_to_color(colors_int, channel_count=3):
    forward = 256 ** cp.arange(
        channel_count - 1, -1, -1)
    backward = 1 / cp.atleast_2d(forward)
    colors_int_2d = cp.atleast_2d(colors_int).T
    colors = (colors_int_2d * backward).astype(cp.uint8)
    return colors


def get_unique_colors(img):
    colors_int = color_to_int(img).reshape(-1)
    colors_int, count = cp.unique(
        colors_int, return_counts=True)
    colors = int_to_color(
        colors_int, channel_count=img.shape[-1])
    return colors, count


def ensure_numpy(array):
    if isinstance(array, cp.ndarray):
        array = array.get()
    return array
