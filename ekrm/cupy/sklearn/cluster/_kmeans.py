import functools
from collections import namedtuple
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import sklearn.cluster._kmeans
from cupy import asnumpy as _, array as _arr
from sklearn.cluster._kmeans import KMeans as _KM


@dataclass
class KMHistory:
    labels: np.ndarray
    inertia: float
    centers: np.ndarray
    max_iter: int


class KMeans(_KM):
    history = None

    @contextmanager
    def log_hist(self):
        def wrapper(func):
            @functools.wraps(func)
            def inner(*args, **kwargs):
                res = func(*args, **kwargs)
                labels, inertia, centers, max_iter = res
                hist = KMHistory(
                    labels=labels, inertia=inertia,
                    centers=centers, max_iter=max_iter
                )
                self.history.append(hist)
                return res
            return inner

        self.history = []
        prev = (
            sklearn.cluster._kmeans._kmeans_single_elkan,
            sklearn.cluster._kmeans._kmeans_single_lloyd
        )
        new = wrapper(prev[0]), wrapper(prev[1])
        (
            sklearn.cluster._kmeans._kmeans_single_elkan,
            sklearn.cluster._kmeans._kmeans_single_lloyd
        ) = new
        yield
        (
            sklearn.cluster._kmeans._kmeans_single_elkan,
            sklearn.cluster._kmeans._kmeans_single_lloyd
        ) = prev

    def fit(self, X, y=None, sample_weight=None):
        X = _(X)
        y = y if y is None else _(y)
        sample_weight = (
            sample_weight if sample_weight is None else _(sample_weight)
        )
        with self.log_hist():
            return super().fit(X, y, sample_weight)

    def predict(self, X, sample_weight=None):
        X = _(X)
        sample_weight = (
            sample_weight if sample_weight is None else _(sample_weight)
        )
        return _arr(super().predict(X, sample_weight))
