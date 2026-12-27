import numpy as np
from cml_lab.real import load_wine


def _flights(n_flights, size, seed):
    """Deal shuffled white wines into flights of `size`. Grade 0: quality <= 5, 1: 6, 2: 7, 3: 8 or 9."""
    X, q, _ = load_wine(n_flights * size, color="white", seed=seed)
    rel = np.clip(q - 5, 0, 3)
    return X.reshape(n_flights, size, -1), rel.reshape(n_flights, size), q.reshape(n_flights, size)


def run(m, lab, k=5):
    k = int(k)
    n_tr, size = 60, 12
    names = ["pointwise regression", "RankNet (all pairs equal)", "LambdaRank (|ΔNDCG|)"]
    scores = {n: {c: [] for c in (3, 5, 10)} for n in names + ["random order"]}
    mrr = {n: [] for n in names + ["random order"]}
    weights = {}
    for rep in range(4):
        lab.status(f"Training three rankers on tasting flights, split {rep + 1} of 4", 0.1 + 0.2 * rep)
        X, rel, q = _flights(400, size, seed=rep)
        mu, sd = X[:n_tr].mean(axis=(0, 1)), X[:n_tr].std(axis=(0, 1))
        X = (X - mu) / sd
        train = [(X[i], rel[i]) for i in range(n_tr)]
        A, y = X[:n_tr].reshape(-1, X.shape[-1]), rel[:n_tr].ravel().astype(np.float64)
        w_mse = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ (y - y.mean()))
        ws = dict(zip(names, [w_mse, m.lambdarank_fit(train, lr=0.5, steps=60, use_delta_ndcg=False, k=k),
                              m.lambdarank_fit(train, lr=0.5, steps=60, use_delta_ndcg=True, k=k)]))
        weights = ws
        rng = np.random.default_rng(100 + rep)
        for i in range(n_tr, len(X)):
            for name in scores:
                s = rng.random(size) if name == "random order" else X[i] @ ws[name]
                for c in scores[name]:
                    scores[name][c].append(m.ndcg_at_k(rel[i], s, c))
                mrr[name].append(m.mrr_at_k((rel[i] >= 2).astype(int), s, k))

    mean = {n: {c: 100.0 * float(np.mean(v)) for c, v in d.items()} for n, d in scores.items()}
    lab.chart("ndcg", "Real data: ranking white wines within flights of 12, held-out NDCG (1360 flights over 4 splits)", "cutoff", "NDCG (%)", kind="bar")
    lab.chart("mrr", f"Real data: how high is the first wine rated 7 or better? MRR@{k}", "ranker", "MRR (%)", kind="bar")
    for name in scores:
        for c in (3, 5, 10):
            lab.bar("ndcg", f"NDCG@{c}", mean[name][c], name)
        lab.bar("mrr", name, 100.0 * float(np.mean(mrr[name])), "MRR")

    lab.status("Measuring what a swap costs at each rank", 0.9)
    lab.chart("swap", f"NDCG@{k} lost when the best wine of a perfectly ranked flight swaps with rank r", "rank r", "NDCG lost (points)")
    lost = {r: [] for r in range(2, size + 1)}
    for i in range(n_tr, 200):
        ideal = np.sort(rel[i])[::-1]
        for r in lost:
            s = -np.arange(size, dtype=np.float64)
            s[[0, r - 1]] = s[[r - 1, 0]]
            lost[r].append(100.0 * (1.0 - m.ndcg_at_k(ideal, s, k)))
    for r, v in lost.items():
        lab.point("swap", "average cost", r, float(np.mean(v)))

    a, b, c = (mean[n][k] for n in names)
    diff = 100.0 * (np.array(scores[names[2]][k]) - np.array(scores[names[1]][k]))
    se = float(np.std(diff) / np.sqrt(len(diff)))
    lab.metric(f"LambdaRank NDCG@{k}", c, "%", f"RankNet {b:.1f}%, regression {a:.1f}%, random {mean['random order'][k]:.1f}%")
    lab.metric("LambdaRank minus RankNet", float(np.mean(diff)), "points", f"standard error {se:.2f}")
    lab.metric(f"LambdaRank MRR@{k}", 100.0 * float(np.mean(mrr[names[2]])), "%", f"random {100 * np.mean(mrr['random order']):.1f}%")
    lab.metric("Swap 1 with 2 vs 11 with 12", float(np.mean(lost[2])), "points", "the second swap costs nothing: both ranks are below the cutoff")

    lab.answer("random_ndcg", mean["random order"][5])
    lab.answer("lambda_ndcg", mean[names[2]][5])
    ok = min(mean[n][5] for n in names) > mean["random order"][5] + 10.0
    lab.goal(ok, f"NDCG@5: LambdaRank {mean[names[2]][5]:.1f}%, RankNet {mean[names[1]][5]:.1f}%, regression {mean[names[0]][5]:.1f}%, random {mean['random order'][5]:.1f}%.")
