"""Rebuild routes/classical_ml/data/real.npz from the original UCI archives (all CC BY 4.0, see THIRD_PARTY.md).

uv run python tools/build_real_data.py [download_dir]
"""
import csv
import io
import pathlib
import sys
import urllib.request
import zipfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "routes" / "classical_ml" / "data" / "real.npz"
BASE = "https://archive.ics.uci.edu/static/public/"
SOURCES = {
    "wdbc": "17/breast+cancer+wisconsin+diagnostic.zip",
    "wine": "186/wine+quality.zip",
    "digits": "80/optical+recognition+of+handwritten+digits.zip",
    "parkinsons": "174/parkinsons.zip",
    "bike": "275/bike+sharing+dataset.zip",
    "bankruptcy": "572/taiwanese+bankruptcy+prediction.zip",
    "restaurant": "232/restaurant+consumer+data.zip",
}
BIKE = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed", "cnt"]


def fetch(name, cache):
    f = cache / f"{name}.zip"
    if not f.exists():
        with urllib.request.urlopen(BASE + SOURCES[name], timeout=120) as r:
            f.write_bytes(r.read())
    return zipfile.ZipFile(f)


def rows(z, member, delimiter=","):
    return list(csv.reader(io.StringIO(z.read(member).decode("utf-8", "replace")), delimiter=delimiter))


def build(cache):
    out = {}
    r = [x for x in rows(fetch("wdbc", cache), "wdbc.data") if x]
    out["wdbc_X"] = np.array([x[2:] for x in r], np.float32)
    out["wdbc_y"] = np.array([x[1] == "M" for x in r], np.int8)

    z = fetch("wine", cache)
    red, white = (rows(z, f"winequality-{c}.csv", ";") for c in ("red", "white"))
    both = np.array([x for x in red[1:] + white[1:] if x], np.float32)
    out["wine_X"], out["wine_quality"] = both[:, :-1], both[:, -1].astype(np.int8)
    out["wine_white"] = np.r_[np.zeros(len(red) - 1, np.int8), np.ones(len(white) - 1, np.int8)]
    out["wine_names"] = np.array(red[0][:-1])

    d = np.array([x for x in rows(fetch("digits", cache), "optdigits.tes") if x], np.int8)
    out["digits_X"], out["digits_y"] = d[:, :-1], d[:, -1]

    r = [x for x in rows(fetch("parkinsons", cache), "parkinsons.data") if x]
    head, r = r[0], r[1:]
    s = head.index("status")
    out["park_X"] = np.array([[v for i, v in enumerate(x) if i not in (0, s)] for x in r], np.float32)
    out["park_y"] = np.array([x[s] for x in r], np.int8)
    subj = [x[0].rsplit("_", 1)[0] for x in r]
    out["park_groups"] = np.unique(subj, return_inverse=True)[1].astype(np.int16)

    r = rows(fetch("bike", cache), "hour.csv")
    idx = [r[0].index(c) for c in BIKE]
    out["bike"] = np.array([[x[i] for i in idx] for x in r[1:] if x], np.float32)
    out["bike_names"] = np.array(BIKE)

    r = [x for x in rows(fetch("bankruptcy", cache), "data.csv") if x]
    A = np.array(r[1:], np.float64)
    keep = [j for j in range(1, A.shape[1]) if A[:, j].min() >= 0 and A[:, j].max() <= 1 and A[:, j].std() > 1e-4]
    out["bank_X"], out["bank_y"] = A[:, keep].astype(np.float32), A[:, 0].astype(np.int8)
    out["bank_names"] = np.array([r[0][j].strip() for j in keep])

    r = rows(fetch("restaurant", cache), "rating_final.csv")[1:]
    u = np.unique([x[0] for x in r], return_inverse=True)[1]
    p = np.unique([x[1] for x in r], return_inverse=True)[1]
    out["rest_ratings"] = np.column_stack([u, p, [int(x[2]) for x in r]]).astype(np.int16)
    return out


if __name__ == "__main__":
    cache = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "workspace" / "cache" / "uci"
    cache.mkdir(parents=True, exist_ok=True)
    data = build(cache)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **data)
    for k, v in data.items():
        print(f"{k:14s} {v.dtype} {v.shape}")
    print(OUT, OUT.stat().st_size)
