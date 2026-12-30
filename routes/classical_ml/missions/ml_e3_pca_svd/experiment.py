import numpy as np
from cml_lab.real import load_digits


def _mean_abs_neighbor_corr(X):
    """Average |correlation| between horizontally adjacent pixels that carry ink."""
    out = []
    for r in range(8):
        for c in range(7):
            a, b = X[:, 8 * r + c], X[:, 8 * r + c + 1]
            if a.std() > 1e-3 and b.std() > 1e-3:
                out.append(abs(np.corrcoef(a, b)[0, 1]))
    return float(np.mean(out))


def _alignment(X, Y):
    """Average correlation of every whitened column with the pixel it came from."""
    keep = (X.std(axis=0) > 0.05)
    return float(np.mean([abs(np.corrcoef(X[:, j], Y[:, j])[0, 1]) for j in np.where(keep)[0]]))


def _nn_acc(A, ya, B, yb):
    D = np.sum(A**2, axis=1)[None, :] + np.sum(B**2, axis=1)[:, None] - 2.0 * B @ A.T
    return 100.0 * float(np.mean(ya[np.argmin(D, axis=1)] == yb))


def run(m, lab, n_components=8):
    k = int(n_components)
    X, y = load_digits()
    A, B, ya, yb = X[:1000], X[1000:], y[:1000], y[1000:]

    lab.status("Finding the principal components of 1000 handwritten digits", 0.2)
    mean, C, var, ratio = m.pca_fit(A, 64)
    cum = 100.0 * np.cumsum(ratio)
    lab.chart("scree", "Real data: variance of 1000 handwritten digits kept by the first k components", "components k", "variance kept (%)",
              ref={"y": 90.0, "label": "90%"})
    for j in range(64):
        lab.point("scree", "cumulative", j + 1, float(cum[j]))
    k90 = 1 + int(np.argmax(cum >= 90.0))

    lab.status("Checking the Eckart-Young identity and 1-NN accuracy", 0.45)
    lab.chart("recon", "Real data: squared reconstruction error per image", "components k", "error", logx=True)
    lab.chart("acc", "Real data: 1-NN digit accuracy after compressing 64 pixels to k numbers", "components k", "accuracy on 797 test images (%)", logx=True,
              ref={"y": _nn_acc(A, ya, B, yb), "label": "all 64 pixels"})
    tail_gap, acc = 0.0, {}
    for q in (1, 2, 4, 8, 12, 16, 24, 32, 48, 64):
        Z = m.pca_transform(A, mean, C[:q])
        err = float(np.sum((A - m.pca_inverse_transform(Z, mean, C[:q])) ** 2) / (len(A) - 1))
        tail = float(np.sum(var[q:]))
        tail_gap = max(tail_gap, abs(err - tail))
        lab.point("recon", "measured error", q, err)
        lab.point("recon", "sum of discarded eigenvalues", q, tail)
        acc[q] = _nn_acc(Z, ya, m.pca_transform(B, mean, C[:q]), yb)
        lab.point("acc", "1-NN on PCA coordinates", q, acc[q])

    lab.status("Drawing one digit from k numbers", 0.65)
    img = B[:1]
    rec = m.pca_inverse_transform(m.pca_transform(img, mean, C[:k]), mean, C[:k])
    lab.heat("orig", f"Real data: a test image of the digit {yb[0]}", np.round(img.reshape(8, 8), 3).tolist(), "column", "row")
    lab.heat("rebuilt", f"The same image rebuilt from {k} numbers", np.round(rec.reshape(8, 8), 3).tolist(), "column", "row")

    lab.status("Whitening pixels", 0.85)
    eps = 1e-2
    zca = m.zca_whiten(A, eps=eps)
    pw = m.pca_transform(A, mean, C) / np.sqrt(var + eps)
    corr_before, corr_after = _mean_abs_neighbor_corr(A), _mean_abs_neighbor_corr(zca)
    align_z, align_p = _alignment(A, zca), _alignment(A, pw)
    lab.chart("white", "Real data: whitening digit pixels (ε = 0.01)", "measure", "average |correlation|", kind="bar")
    lab.bar("white", "neighbouring pixels, raw", corr_before, "correlation")
    lab.bar("white", "neighbouring pixels, ZCA", corr_after, "correlation")
    lab.bar("white", "output vs own pixel, ZCA", align_z, "correlation")
    lab.bar("white", "output vs own pixel, PCA whitening", align_p, "correlation")

    lab.metric(f"Variance kept by {k} components", float(cum[k - 1]), "%", f"90% needs {k90} of 64")
    lab.metric(f"1-NN accuracy with {k} numbers", acc[k], "%", f"all 64 pixels: {acc[64]:.1f}%")
    lab.metric("Error minus discarded eigenvalues", tail_gap, "", "Eckart-Young: should be 0 up to rounding")
    lab.metric("Neighbouring-pixel correlation", corr_after, "", f"{corr_before:.2f} before ZCA")

    lab.answer("k90", k90)
    lab.answer("acc8", acc[8])
    ok = tail_gap < 1e-8 and k90 < 32 and corr_after < 0.5 * corr_before and align_z > 2.0 * align_p
    lab.goal(ok, f"Reconstruction error matches the discarded eigenvalues to {tail_gap:.0e}; 90% of variance in {k90} components; neighbour correlation {corr_before:.2f} -> {corr_after:.2f}; own-pixel alignment ZCA {align_z:.2f} vs PCA {align_p:.2f}.")
