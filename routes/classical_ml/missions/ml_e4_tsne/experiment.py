import numpy as np
from cml_lab.real import load_digits
from cml_lab.utils import pairwise_sq_dists

SHOWN = [0, 1, 4, 6, 7]


def _knn(D, k):
    D = D.copy()
    np.fill_diagonal(D, np.inf)
    return np.argsort(D, axis=1, kind="stable")[:, :k]


def _preserved(D_hi, Y, k=10):
    a, b = _knn(D_hi, k), _knn(pairwise_sq_dists(Y), k)
    return 100.0 * float(np.mean([len(np.intersect1d(p, q)) / k for p, q in zip(a, b)]))


def _center_dists(X, y):
    C = np.array([X[y == c].mean(axis=0) for c in SHOWN])
    return np.sqrt(pairwise_sq_dists(C)[np.triu_indices(len(SHOWN), 1)])


def _label_acc(Y, y):
    return 100.0 * float(np.mean(y[_knn(pairwise_sq_dists(Y), 1)[:, 0]] == y))


def run(m, lab, perplexity=15):
    perplexity = int(perplexity)
    X, y = load_digits(150, classes=SHOWN)
    D = pairwise_sq_dists(X)

    lab.status("Projecting 150 digits with classical MDS", 0.1)
    mds = m.classical_mds(D, 2)
    lab.chart("mds", "Real data: 150 handwritten digits, classical MDS (labels only used for colour)", "axis 1", "axis 2", kind="scatter")
    for p, c in zip(mds, y):
        lab.point("mds", f"digit {c}", float(p[0]), float(p[1]))

    maps = {}
    for i, q in enumerate((5, 15, 40)):
        lab.status(f"Running t-SNE at perplexity {q}", 0.2 + 0.2 * i)
        maps[q] = m.tsne_fit(X, perplexity=q, steps=300, lr=80.0, seed=0)[0]
    Y = maps[perplexity]
    lab.chart("tsne", f"Real data: the same 150 digits, t-SNE at perplexity {perplexity}", "axis 1", "axis 2", kind="scatter")
    for p, c in zip(Y, y):
        lab.point("tsne", f"digit {c}", float(p[0]), float(p[1]))

    lab.status("Scoring neighbourhoods", 0.85)
    lab.chart("keep", "Real data: share of each image's 10 nearest neighbours that stay neighbours in 2D", "method", "neighbours kept (%)", kind="bar",
              ref={"y": 100.0 * 10 / 149, "label": "random layout"})
    keep = {"MDS": _preserved(D, mds)}
    for q, v in maps.items():
        keep[q] = _preserved(D, v)
    for name, v in keep.items():
        lab.bar("keep", name if name == "MDS" else f"t-SNE, perplexity {name}", v, "neighbours kept")

    real = _center_dists(X, y)
    lab.chart("dist", "Real data: distance between digit groups, 64 pixels vs 2D map (each scaled to mean 1)", "distance between group centres in 64 pixels", "distance in the map", kind="scatter")
    r = {}
    for name, v in (("MDS", mds), (f"t-SNE, perplexity {perplexity}", Y)):
        dv = _center_dists(v, y)
        r[name] = float(np.corrcoef(real, dv)[0, 1])
        for a, b in zip(real / real.mean(), dv / dv.mean()):
            lab.point("dist", name, float(a), float(b))
    cors = {q: float(np.corrcoef(real, _center_dists(v, y))[0, 1]) for q, v in maps.items()}
    seeds = [m.tsne_fit(X, perplexity=15, steps=300, lr=80.0, seed=s)[0] for s in (1, 2)] + [maps[15]]
    sd = np.array([_center_dists(v, y) / _center_dists(v, y).mean() for v in seeds])
    wobble = float(np.max(sd.max(axis=0) / sd.min(axis=0)))

    lab.metric(f"Neighbours kept (perplexity {perplexity})", keep[perplexity], "%", f"MDS keeps {keep['MDS']:.1f}%")
    lab.metric("Nearest map point has the same digit", _label_acc(Y, y), "%", f"MDS {_label_acc(mds, y):.1f}%")
    lab.metric("Group-distance correlation, t-SNE", cors[perplexity], "", f"MDS {r['MDS']:.2f}; perplexity 5/15/40: " + " / ".join(f"{cors[q]:.2f}" for q in (5, 15, 40)))
    lab.metric("Same gap, three random seeds", wobble, "x", "largest / smallest relative distance for one pair of groups")

    lab.answer("mds_keep", keep["MDS"])
    lab.answer("tsne_keep", keep[15])
    ok = keep[15] > 1.3 * keep["MDS"] and _label_acc(maps[15], y) > _label_acc(mds, y)
    lab.goal(ok, f"t-SNE keeps {keep[15]:.1f}% of 10-nearest neighbours vs {keep['MDS']:.1f}% for MDS; nearest map point shares the digit {_label_acc(maps[15], y):.1f}% vs {_label_acc(mds, y):.1f}%.")
