"""Rebuild routes/statistics/data/real.npz from the original public sources (licences in THIRD_PARTY.md).

uv run python tools/build_real_data_statistics.py [download_dir]

Small published tables (Berkeley admissions, Nile flow, Snow's cholera table) live in stat_lab/real.py.
The CO2 and FRED series are revised upstream from time to time, so a rebuild can differ in the last digits.
"""
import csv
import io
import pathlib
import re
import sys
import urllib.request
import zipfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "routes" / "statistics" / "data" / "real.npz"
UCI = "https://archive.ics.uci.edu/static/public/"
SOURCES = {
    "sms.zip": UCI + "228/sms+spam+collection.zip",
    "heart.zip": UCI + "519/heart+failure+clinical+records.zip",
    "student.zip": UCI + "320/student+performance.zip",
    "bank.zip": UCI + "222/bank+marketing.zip",
    "mushroom.zip": UCI + "73/mushroom.zip",
    "seeds.zip": UCI + "236/seeds.zip",
    "wine.zip": UCI + "186/wine+quality.zip",
    "wdbc.zip": UCI + "17/breast+cancer+wisconsin+diagnostic.zip",
    "parkinsons.zip": UCI + "174/parkinsons.zip",
    "bike.zip": UCI + "275/bike+sharing+dataset.zip",
    "quakes.csv": "https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&starttime=2023-01-01&endtime=2024-01-01&minmagnitude=5",
    "co2.txt": "https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.txt",
    "fred.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE,INDPRO",
}
WORDS = ["free", "txt", "call", "claim", "prize", "won", "urgent", "mobile", "stop", "reply", "www", "cash",
         "win", "service", "you", "i", "my", "me", "ok", "love", "later", "home", "sorry", "lor"]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
BIKE = ["season", "yr", "mnth", "hr", "workingday", "weathersit", "temp", "hum", "windspeed", "cnt"]


def fetch(name, cache):
    f = cache / name
    if not f.exists():
        with urllib.request.urlopen(SOURCES[name], timeout=120) as r:
            f.write_bytes(r.read())
    return f


def member(z, name, inner=None):
    if inner:
        z = zipfile.ZipFile(io.BytesIO(z.read(inner)))
    return z.read(name).decode("utf-8", "replace")


def table(text, delimiter=","):
    return [r for r in csv.reader(io.StringIO(text), delimiter=delimiter) if r]


def build(cache):
    out = {}
    z = lambda n: zipfile.ZipFile(fetch(n, cache))

    rows = [ln.split("\t", 1) for ln in member(z("sms.zip"), "SMSSpamCollection").split("\n") if "\t" in ln]
    tokens = [set(re.findall(r"[a-z]+", t.lower())) for _, t in rows]
    out["sms_spam"] = np.array([r[0] == "spam" for r in rows], np.int8)
    out["sms_has"] = np.packbits(np.array([[w in t for w in WORDS] for t in tokens], bool), axis=1)
    out["sms_words"] = np.array(WORDS)

    r = table(member(z("heart.zip"), "heart_failure_clinical_records_dataset.csv"))
    out["heart"], out["heart_names"] = np.array(r[1:], np.float32), np.array(r[0])

    for tag in ("mat", "por"):
        r = table(member(z("student.zip"), f"student-{tag}.csv", "student.zip"), ";")
        i = [r[0].index(c) for c in ("G1", "G2", "G3")]
        out[f"grades_{tag}"] = np.array([[x[j] for j in i] for x in r[1:]], np.int8)

    r = table(member(z("bank.zip"), "bank-full.csv", "bank.zip"), ";")
    h = r[0]
    out["bank_y"] = np.packbits(np.array([x[h.index("y")] == "yes" for x in r[1:]], bool))
    out["bank_month"] = np.array([MONTHS.index(x[h.index("month")]) for x in r[1:]], np.int8)

    m = np.array(table(member(z("mushroom.zip"), "agaricus-lepiota.data")))
    out["mushroom"] = np.column_stack([np.unique(c, return_inverse=True)[1] for c in m.T]).astype(np.int8)
    out["mushroom_names"] = np.array(["poisonous", "cap shape", "cap surface", "cap color", "bruises", "odor", "gill attachment",
                                      "gill spacing", "gill size", "gill color", "stalk shape", "stalk root", "stalk surface above ring",
                                      "stalk surface below ring", "stalk color above ring", "stalk color below ring", "veil type",
                                      "veil color", "ring number", "ring type", "spore print color", "population", "habitat"])

    out["seeds"] = np.array([ln.split() for ln in member(z("seeds.zip"), "seeds_dataset.txt").split("\n") if ln.strip()], np.float32)

    w = z("wine.zip")
    red, white = (table(w.read(f"winequality-{c}.csv").decode(), ";") for c in ("red", "white"))
    out["wine"] = np.array(red[1:] + white[1:], np.float32)
    out["wine_is_white"] = np.r_[np.zeros(len(red) - 1, np.int8), np.ones(len(white) - 1, np.int8)]
    out["wine_names"] = np.array(red[0])

    r = table(member(z("wdbc.zip"), "wdbc.data"))
    out["wdbc_size"] = np.array([[x[2], x[5]] for x in r], np.float32)  # mean radius, mean area

    r = table(member(z("parkinsons.zip"), "parkinsons.data"))
    s = r[0].index("status")
    keep = [i for i in range(1, len(r[0])) if i != s]
    out["park_X"] = np.array([[x[i] for i in keep] for x in r[1:]], np.float32)
    out["park_y"] = np.array([x[s] for x in r[1:]], np.int8)
    out["park_groups"] = np.unique([x[0].rsplit("_", 1)[0] for x in r[1:]], return_inverse=True)[1].astype(np.int16)
    out["park_names"] = np.array([r[0][i] for i in keep])

    r = table(member(z("bike.zip"), "hour.csv"))
    i = [r[0].index(c) for c in BIKE]
    out["bike"], out["bike_names"] = np.array([[x[j] for j in i] for x in r[1:]], np.float32), np.array(BIKE)

    r = table(fetch("quakes.csv", cache).read_text())
    h = r[0]
    q = sorted((np.datetime64(x[0].rstrip("Z")), float(x[h.index("mag")])) for x in r[1:] if x[h.index("type")] == "earthquake")
    out["quake_day"] = np.array([(t - np.datetime64("2023-01-01T00:00:00.000")) / np.timedelta64(1, "D") for t, _ in q], np.float32)
    out["quake_mag"] = np.array([v for _, v in q], np.float32)

    r = [ln.split() for ln in fetch("co2.txt", cache).read_text().split("\n") if ln.strip() and not ln.startswith("#")]
    co2 = {(int(x[0]), int(x[1])): float(x[3]) for x in r}
    r = table(fetch("fred.csv", cache).read_text())
    fred = {(int(x[0][:4]), int(x[0][5:7])): (float(x[1]), float(x[2])) for x in r[1:] if x[1] and x[2]}
    months = [(y, k) for y in range(1959, 2025) for k in range(1, 13)]
    out["monthly"] = np.array([[co2[k], *fred[k]] for k in months], np.float32)
    return out


if __name__ == "__main__":
    cache = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "workspace" / "cache" / "statistics"
    cache.mkdir(parents=True, exist_ok=True)
    data = build(cache)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **data)
    for k, v in data.items():
        print(f"{k:16s} {v.dtype} {v.shape}")
    print(OUT, OUT.stat().st_size)
