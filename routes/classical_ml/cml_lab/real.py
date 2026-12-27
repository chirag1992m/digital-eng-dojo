"""Real public datasets shipped with this route (UCI, CC BY 4.0; see THIRD_PARTY.md). Rebuild with tools/build_real_data.py."""
import functools
import pathlib

import numpy as np

_FILE = pathlib.Path(__file__).resolve().parent.parent / "data" / "real.npz"


@functools.lru_cache(maxsize=None)
def _raw(key):
    with np.load(_FILE, allow_pickle=False) as z:
        return z[key]


def _f(key):
    return _raw(key).astype(np.float64)


def _i(key):
    return _raw(key).astype(np.int64)


def _take(n, size, seed):
    order = np.random.default_rng(seed).permutation(size)
    return order if n is None else order[:n]


def load_breast_cancer(seed=0):
    """Wisconsin diagnostic breast cancer: 569 tumours x 30 nucleus measurements, y = 1 malignant (37%). Rows shuffled."""
    i = _take(None, 569, seed)
    return _f("wdbc_X")[i], _i("wdbc_y")[i]


def load_wine(n=None, color=None, seed=0):
    """Vinho Verde wines: X (n, 11) lab chemistry, quality score 3..9, is_white 0/1. color in {None, 'red', 'white'}."""
    X, q, w = _f("wine_X"), _i("wine_quality"), _i("wine_white")
    if color is not None:
        m = w == (color == "white")
        X, q, w = X[m], q[m], w[m]
    i = _take(n, len(X), seed)
    return X[i], q[i], w[i]


def wine_feature_names():
    return [str(s) for s in _raw("wine_names")]


def load_digits(n=None, classes=None, seed=0):
    """Handwritten digits: X (n, 64) of 8x8 ink counts scaled to 0..1, y digit label."""
    X, y = _f("digits_X") / 16.0, _i("digits_y")
    if classes is not None:
        m = np.isin(y, classes)
        X, y = X[m], y[m]
    i = _take(n, len(X), seed)
    return X[i], y[i]


def load_parkinsons():
    """Voice recordings: X (195, 22), y = 1 Parkinson's, groups = speaker id (32 people, about 6 recordings each)."""
    return _f("park_X"), _i("park_y"), _i("park_groups")


def load_bike():
    """Washington DC bike rentals, hourly in time order, 2011-2012: dict of column name -> array of length 17379.
    'cnt' is the target. temp, atemp, hum and windspeed are scaled to 0..1."""
    A = _f("bike")
    return {str(n): A[:, j] for j, n in enumerate(_raw("bike_names"))}


def load_bankruptcy(n=None, seed=0):
    """Taiwanese companies 1999-2009: X (6819, 70) financial ratios scaled to 0..1, y = 1 went bankrupt (3.2%)."""
    i = _take(n, 6819, seed)
    return _f("bank_X")[i], _i("bank_y")[i]


def bankruptcy_feature_names():
    return [str(s) for s in _raw("bank_names")]


def load_restaurant_ratings():
    """1161 ratings by 138 diners of 130 Mexican restaurants: (user, item, rating in 0..2) integer arrays."""
    r = _i("rest_ratings")
    return r[:, 0], r[:, 1], r[:, 2]
