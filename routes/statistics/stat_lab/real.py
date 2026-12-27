"""Real public datasets shipped with this route (sources and licences in THIRD_PARTY.md).

data/real.npz is rebuilt by tools/build_real_data_statistics.py. Three short published tables are typed in below.
"""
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


def _columns(key):
    A = _f(key)
    return {str(n): A[:, j] for j, n in enumerate(_raw(key + "_names"))}


def load_sms():
    """5574 text messages: has (n, 24) bool flags for whether each word occurs, spam 0/1 labels (13.4%), and the 24 words."""
    words = [str(w) for w in _raw("sms_words")]
    has = np.unpackbits(_raw("sms_has"), axis=1)[:, : len(words)].astype(bool)
    return has, _i("sms_spam"), words


def load_heart():
    """299 heart-failure patients (Faisalabad, 2015) as a dict of columns. 'time' = follow-up days, 'DEATH_EVENT' = 1 if died."""
    return _columns("heart")


def load_grades(subject="por"):
    """Portuguese secondary school grades 0..20 for each student: (first period, second period, final)."""
    g = _f(f"grades_{subject}")
    return g[:, 0], g[:, 1], g[:, 2]


def load_bank():
    """45211 calls selling a bank deposit (2008-2010): converted 0/1 (11.7%) and calendar month 0..11."""
    month = _i("bank_month")
    return np.unpackbits(_raw("bank_y"))[: len(month)].astype(np.int64), month


def load_mushrooms():
    """8124 mushrooms described by integer-coded categories: dict of name -> codes. 'poisonous' is 0/1."""
    A = _i("mushroom")
    return {str(n): A[:, j] for j, n in enumerate(_raw("mushroom_names"))}


def load_seeds():
    """210 wheat kernels: X (n, 7) shape measurements, variety 0..2 (70 of each)."""
    A = _f("seeds")
    return A[:, :7], A[:, 7].astype(np.int64) - 1


def load_wine():
    """6497 Vinho Verde wines: dict of lab measurements plus 'quality', and is_white 0/1."""
    return _columns("wine"), _i("wine_is_white")


def load_tumour_size():
    """569 breast tumours: mean nucleus radius and mean nucleus area."""
    A = _f("wdbc_size")
    return A[:, 0], A[:, 1]


def load_parkinsons():
    """195 voice recordings of 32 speakers: X (195, 22), y = 1 Parkinson's, speaker ids, feature names."""
    return _f("park_X"), _i("park_y"), _i("park_groups"), [str(n) for n in _raw("park_names")]


def load_bike():
    """17379 consecutive hours of Washington DC bike rentals (2011-2012) as a dict of columns; 'cnt' is the hourly count."""
    return _columns("bike")


def load_quakes():
    """Every magnitude 5+ earthquake of 2023: time in days since 1 January, and magnitude."""
    return _f("quake_day"), _f("quake_mag")


def load_monthly():
    """792 months from January 1959 to December 2024: CO2 at Mauna Loa (ppm), US unemployment (%), US industrial production."""
    A = _f("monthly")
    return A[:, 0], A[:, 1], A[:, 2]


def load_berkeley():
    """Graduate admissions, Berkeley, autumn 1973, six largest departments (Bickel, Hammel & O'Connell 1975).
    Returns (department 0..5, is_female 0/1, admitted 0/1), one entry per applicant (4526)."""
    cells = [  # male admitted, male rejected, female admitted, female rejected
        (512, 313, 89, 19), (353, 207, 17, 8), (120, 205, 202, 391), (138, 279, 131, 244), (53, 138, 94, 299), (22, 351, 24, 317)]
    rows = [(d, f, a, n) for d, c in enumerate(cells) for (f, a), n in zip(((0, 1), (0, 0), (1, 1), (1, 0)), c)]
    A = np.repeat(np.array([r[:3] for r in rows]), [r[3] for r in rows], axis=0)
    return A[:, 0], A[:, 1], A[:, 2]


def load_nile():
    """Annual flow of the Nile at Aswan, 1871-1970, in 10^8 cubic metres (Cobb 1978). Returns (years, flow)."""
    flow = [
        1120, 1160, 963, 1210, 1160, 1160, 813, 1230, 1370, 1140, 995, 935, 1110, 994, 1020, 960, 1180, 799, 958, 1140,
        1100, 1210, 1150, 1250, 1260, 1220, 1030, 1100, 774, 840, 874, 694, 940, 833, 701, 916, 692, 1020, 1050, 969,
        831, 726, 456, 824, 702, 1120, 1100, 832, 764, 821, 768, 845, 864, 862, 698, 845, 744, 796, 1040, 759,
        781, 865, 845, 944, 984, 897, 822, 1010, 771, 676, 649, 846, 812, 742, 801, 1040, 860, 874, 848, 890,
        744, 749, 838, 1050, 918, 986, 797, 923, 975, 815, 1020, 906, 901, 1170, 912, 746, 919, 718, 714, 740,
    ]
    return np.arange(1871, 1971), np.array(flow, dtype=np.float64)


def load_snow_cholera():
    """Cholera deaths by London sub-district in 1849 and 1854 (Snow 1855, Table XII).
    Between the epidemics the Lambeth company moved its intake to cleaner water; Southwark & Vauxhall did not.
    Returns (deaths_1849, deaths_1854, partly_lambeth): 12 districts supplied by Southwark & Vauxhall only (0),
    16 supplied by both companies (1)."""
    a = [283, 157, 192, 249, 259, 226, 352, 111, 97, 8, 235, 92,
         256, 267, 312, 257, 318, 446, 143, 193, 243, 215, 544, 187, 153, 81, 114, 176]
    b = [371, 161, 148, 362, 244, 237, 282, 171, 59, 9, 240, 174,
         113, 174, 270, 93, 210, 388, 92, 58, 117, 49, 193, 303, 142, 48, 165, 132]
    return np.array(a, dtype=np.float64), np.array(b, dtype=np.float64), np.repeat([0, 1], [12, 16])
