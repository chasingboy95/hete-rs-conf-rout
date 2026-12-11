"""Measure loss and warm and cold cost of actually omitting a relation."""
import json
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.io import loadmat
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE = Path("..")
YELP = BASE / "yelpchi-local-conflict"
DATA = {
    "yelp": (YELP / "YelpChi.mat", ("rur", "rtr", "rsr")),
    "amazon": (BASE / "role-nonneighbor-pilot/Amazon.mat", ("upu", "usu", "uvu")),
}
SEEDS = (11, 23, 47)


def build(dataset, mode):
    begin = perf_counter()
    path, relations = DATA[dataset]
    selected = [r for r in relations if r != mode]
    raw = loadmat(path, variable_names=["features", *["net_" + r for r in selected]])
    x = raw.pop("features").toarray().astype(np.float64)
    operators = {}
    for rel in selected:
        a = raw.pop("net_" + rel).tocsr()
        a.setdiag(0)
        a.eliminate_zeros()
        a = a.astype(bool)
        degree = np.diff(a.indptr)
        operators[rel] = (a, np.maximum(degree, 1), degree > 0)
    return x, operators, 1e3 * (perf_counter() - begin)


def relation_means(x, operator):
    a, denominator, present = operator
    return (a @ x) / denominator[:, None], present


def predict(x, operators, relations, weights):
    mean, scale, coef, intercept = weights
    full = intercept + (((x - mean[0]) / scale[0]) * coef[0]).sum(axis=1)
    for key, op in operators.items():
        r = relations.index(key) + 1
        block, present = relation_means(x, op)
        contribution = (((block - mean[r]) / scale[r]) * coef[r]).sum(axis=1)
        full += np.where(present, contribution, 0.)
    return full


def freeze_fit(x, ops, train, labels):
    blocks = [(x, np.ones(len(x), dtype=bool)), *(relation_means(x, op) for op in ops.values())]
    scalers = [StandardScaler().fit(block[train[present[train]]]) for block, present in blocks]
    designs = [np.where(present[train, None], scale.transform(block[train]), 0)
               for (block, present), scale in zip(blocks, scalers)]
    model = LogisticRegression(C=1., solver="lbfgs", max_iter=5000, tol=1e-8)
    model.fit(np.concatenate(designs, axis=1), labels[train])
    return np.stack([s.mean_ for s in scalers]), np.stack([s.scale_ for s in scalers]), model.coef_.reshape(len(blocks), -1), float(model.intercept_[0])


def weights_file(dataset):
    return Path(f"weights_{dataset}.npz")


def child(dataset, mode):
    relations = DATA[dataset][1]
    with np.load(weights_file(dataset)) as f:
        weights = tuple(f[k] for k in ("mean", "scale", "coef", "intercept"))
    x, ops, build_ms = build(dataset, mode)
    build_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for _ in range(8):
        predict(x, ops, relations, weights)
    print(json.dumps({"cold_ms": build_ms, "build_peak_mib": build_rss / 1024}), flush=True)
    for command in sys.stdin:
        if command.strip() == "done":
            break
        start = perf_counter()
        predict(x, ops, relations, weights)
        elapsed = (perf_counter() - start) * 1e3
        print(json.dumps((elapsed, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)), flush=True)


def benchmark(dataset, modes):
    workers, metrics, timings = {}, {}, {}
    try:
        for mode in modes:
            p = subprocess.Popen([sys.executable, "-B", __file__, "worker", dataset, mode],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            workers[mode] = p
            metrics[mode] = json.loads(p.stdout.readline())
            timings[mode] = []
        for trial in range(60):
            offset = trial % len(modes)
            order = modes[offset:] + modes[:offset]
            for mode in order:
                p = workers[mode]
                p.stdin.write("run\n")
                p.stdin.flush()
                timings[mode].append(json.loads(p.stdout.readline()))
    finally:
        for p in workers.values():
            p.stdin.close()
            assert p.wait() == 0
    for mode, values in timings.items():
        latency, rss = np.array(values).T
        metrics[mode].update(p50_ms=float(np.quantile(latency, .5)),
                             p95_ms=float(np.quantile(latency, .95)), peak_mib=float(max(rss)),
                             timed_runs=len(values))
    return metrics


def evaluate(dataset):
    path, relations = DATA[dataset]
    labels = loadmat(path, variable_names=["label"])["label"].ravel()
    x, ops, _ = build(dataset, "full")
    edges = {r: int(op[0].nnz // 2) for r, op in ops.items()}
    biggest = max(edges, key=edges.get)
    rows, chosen = {}, {}
    frozen = {}
    for seed in SEEDS:
        if dataset == "yelp":
            with np.load(YELP / f"prepared/split_{seed}.npz") as split:
                train, val, test = (split[k] for k in ("train", "validation", "test"))
            with np.load(YELP / f"frozen_predictions/backbone_{seed}.npz") as f:
                parameters = tuple(f[k] for k in ("mean", "scale", "weights", "intercept"))
        else:
            ids = np.arange(3305, len(x))
            train, rest = train_test_split(ids, train_size=.6, random_state=seed, stratify=labels[ids])
            val, test = train_test_split(rest, test_size=.5, random_state=seed, stratify=labels[rest])
            parameters = freeze_fit(x, ops, train, labels)
        if seed == SEEDS[0]:
            np.savez(weights_file(dataset), **dict(zip(("mean", "scale", "coef", "intercept"), parameters)))
        full = predict(x, ops, relations, parameters)
        mean, scale, coef, _ = parameters
        scores = {"full": full}
        for j, (rel, op) in enumerate(ops.items(), start=1):
            features, present = relation_means(x, op)
            c = (((features - mean[j]) / scale[j]) * coef[j]).sum(axis=1)
            scores[rel] = full - np.where(present, c, 0)
        if dataset == "yelp":
            with np.load(YELP / f"frozen_predictions/{seed}_original_test.npz") as f:
                np.testing.assert_allclose(full[test], f["full"], atol=1e-10, rtol=0)
        val_scores = {m: average_precision_score(labels[val], p[val]) for m, p in scores.items()}
        chosen[seed] = max(val_scores, key=val_scores.get)
        rows[seed] = dict(validation=val_scores, selected=chosen[seed], test_n=len(test))
        frozen[seed] = (test, {m: scores[m][test] for m in dict.fromkeys(("full", chosen[seed], biggest))})
    del ops, x
    timing = benchmark(dataset, list(dict.fromkeys(("full", *chosen.values(), biggest))))
    for seed, (test, predictions) in frozen.items():
        rows[seed]["test"] = test_ap = {m: average_precision_score(labels[test], v) for m, v in predictions.items()}
        gain = {}
        for m in predictions:
            p95_gain = 1 - timing[m]["p95_ms"] / timing["full"]["p95_ms"]
            ap_gain = test_ap[m] - test_ap["full"]
            gain[m] = dict(ap_delta=ap_gain, p95_reduction=p95_gain, passes=ap_gain >= -.005 and p95_gain >= .15)
        rows[seed]["comparisons"] = gain
    return dict(splits=rows, edges=edges, largest=biggest, benchmark=timing,
                passes=all(r["comparisons"][r["selected"]]["passes"] for r in rows.values()),
                simple_passes=all(r["comparisons"][biggest]["passes"] for r in rows.values()))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        child(*sys.argv[2:])
    else:
        out = {dataset: evaluate(dataset) for dataset in DATA}
        out["practical_pass"] = all(out[d]["passes"] for d in DATA)
        out["simple_pass"] = all(out[d]["simple_passes"] for d in DATA)
        with Path("01-pruning-results.json").open("x") as stream:
            json.dump(out, stream, indent=2, allow_nan=False)
            stream.write("\n")
