"""Run the locked, exploratory CARE-GNN Amazon role/non-neighbor pilot."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import igraph as ig
import numpy as np
import scipy
from scipy import sparse
from scipy.io import loadmat
import sklearn
from sklearn.metrics import average_precision_score

METHODS = ("local", "global", "role", "random")
SEEDS = (11, 23, 47)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def new_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def inputs(path):
    keys = ("net_upu", "net_usu", "net_uvu")
    raw = loadmat(path, variable_names=("features", "label", *keys))
    x = raw["features"].toarray().astype(np.float64)
    labels = raw["label"].ravel()
    assert x.shape == (11944, 25) and labels.shape == (len(x),)
    assert np.isfinite(x).all() and set(np.unique(labels[3305:])) == {0, 1}
    adjacency = sparse.csr_matrix((len(x), len(x)), dtype=bool)
    relations = {}
    for key in keys:
        a = raw[key].tocsr()
        a.eliminate_zeros()
        a = a.astype(bool)
        a = a.maximum(a.T)
        a.setdiag(False)
        a.eliminate_zeros()
        relations[key] = a.nnz // 2
        adjacency = adjacency.maximum(a)
    adjacency.sort_indices()
    degree = adjacency.getnnz(axis=1)
    edges = sparse.triu(adjacency, k=1, format="coo")
    graph = ig.Graph(n=len(x), edges=np.column_stack((edges.row, edges.col)), directed=False)
    np.testing.assert_array_equal(graph.degree(), degree)
    roles = np.column_stack((degree / (len(x) - 1),
                             graph.transitivity_local_undirected(mode="zero"), graph.coreness()))
    assert np.isfinite(roles).all()
    return x, labels, adjacency, degree, roles, relations


def standardize(x, train):
    mean = x[train].mean(axis=0)
    scale = x[train].std(axis=0)
    z = (x - mean) / np.where(scale > 0, scale, 1)
    z[:, scale == 0] = 0
    return z


def raw_scores(x, adjacency, degree, roles, train, normals, targets, seed):
    z = standardize(x, train)
    role = standardize(roles, train)
    normal_center = z[normals].mean(axis=0)
    local_center = (adjacency @ z)[targets] / np.maximum(1, degree[targets, None])
    local = np.linalg.norm(z[targets] - local_center, axis=1)
    local[degree[targets] == 0] = 0
    global_dist = np.linalg.norm(z[targets] - normal_center, axis=1)
    role_dist = global_dist.copy()
    random_dist = global_dist.copy()
    capacity = []
    for j, node in enumerate(targets):
        neighbors = adjacency.indices[adjacency.indptr[node]:adjacency.indptr[node + 1]]
        candidates = normals[(normals != node) & ~np.isin(normals, neighbors)]
        k = min(len(candidates), 16)
        capacity.append(k)
        if k == 0:
            continue
        distance = np.square(role[candidates] - role[node]).sum(axis=1)
        role_ids = candidates[np.lexsort((candidates, distance))[:k]]
        random_ids = np.random.default_rng([seed, int(node)]).choice(candidates, k, replace=False)
        role_dist[j] = np.linalg.norm(z[node] - z[role_ids].mean(axis=0))
        random_dist[j] = np.linalg.norm(z[node] - z[random_ids].mean(axis=0))
    return np.column_stack((local, global_dist, role_dist, random_dist)), np.asarray(capacity)


def require_both(labels):
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("A partition lacks one label class")


def freeze(path, graph, seed):
    x, labels, adjacency, degree, roles, _ = graph
    ids = np.random.default_rng(seed).permutation(np.arange(3305, len(x)))
    train, val, test = np.split(ids, [len(ids)*6//10, len(ids)*8//10])
    train_labels, val_labels = labels[train], labels[val]
    require_both(train_labels)
    require_both(val_labels)
    normals = np.sort(train[train_labels == 0])
    scored = np.r_[val, test]
    raw, capacity = raw_scores(x, adjacency, degree, roles, train, normals, scored, seed)
    cutoff = np.quantile(raw[:len(val), 0], 0.8, method="linear")
    low = raw[:, 0] <= cutoff
    ranks = np.column_stack([np.searchsorted(np.sort(col[:len(val)]), col, side="right")
                             for col in raw.T]) / len(val)
    scores = np.broadcast_to(ranks[:, :1], ranks.shape).copy()
    scores[low, 1:] += 0.5 * ranks[low, 1:]
    val_normals = scores[:len(val)][val_labels == 0]
    val_budget = len(val_normals) // 20
    thresholds = np.sort(val_normals, axis=0)[-(val_budget + 1)]
    assert ((val_normals > thresholds).sum(axis=0) <= val_budget).all()
    np.savez(path, train=train, validation=val, test=test, sorted_validation_raw=np.sort(raw[:len(val)], axis=0),
             scores=scores[len(val):], low=low[len(val):], thresholds=thresholds, cutoff=cutoff,
             capacity=capacity[len(val):], validation_budget=val_budget)


def evaluate(path, labels):
    with np.load(path) as frozen:
        ids = frozen["test"]
        y = labels[ids]
        require_both(y)
        is_normal = y == 0
        low_positive = (~is_normal) & frozen["low"]
        budget = int(is_normal.sum()) // 20
        deployed_local = frozen["scores"][:, 0] > frozen["thresholds"][0]
        results = {}
        for j, name in enumerate(METHODS):
            score = frozen["scores"][:, j]
            deployed = score > frozen["thresholds"][j]
            ranked = np.lexsort((ids, -score))
            budget_prefix = np.cumsum(is_normal[ranked]) <= budget
            results[name] = dict(ap=average_precision_score(y, score),
                                 threshold=float(frozen["thresholds"][j]),
                                 fp=int(np.count_nonzero(is_normal & deployed)),
                                 low_found=int(np.count_nonzero(low_positive & deployed)),
                                 new_low=int(np.count_nonzero(low_positive & deployed & ~deployed_local)),
                                 lost_low=int(np.count_nonzero(low_positive & ~deployed & deployed_local)),
                                 budget_low=int(np.count_nonzero(low_positive[ranked][budget_prefix])))
        role = results["role"]
        paired = {key: {metric: role[metric] - results[key][metric]
                        for metric in ("ap", "fp", "low_found", "budget_low")}
                  for key in ("local", "global", "random")}
        passes = all(paired[key]["budget_low"] > 0 and paired[key]["low_found"] > 0 and paired[key]["fp"] <= 0
                     for key in ("global", "random"))
        return dict(methods=results, role_minus=paired, split_pass=passes,
                    test_size=len(ids), test_normals=int(is_normal.sum()), test_low_positives=int(low_positive.sum()),
                    test_fp_budget=budget, validation_fp_budget=int(frozen["validation_budget"]),
                    cutoff=float(frozen["cutoff"]), reference_min=int(frozen["capacity"].min()),
                    fallback_count=int(np.count_nonzero(frozen["capacity"] == 0)),
                    positive_support={key: int(np.count_nonzero(labels[frozen[key]] == 1))
                                      for key in ("train", "validation", "test")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mat", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--execution-lock", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.output.mkdir()
    graph = inputs(args.mat)
    files = {seed: args.output / f"freeze_{seed}.npz" for seed in SEEDS}
    for seed, path in files.items():
        freeze(path, graph, seed)
    manifest = dict(data_sha256=sha(args.mat), script_sha256=sha(Path(__file__)),
                    execution_lock=args.execution_lock, frozen={p.name: sha(p) for p in files.values()},
                    versions=dict(numpy=np.__version__, scipy=scipy.__version__,
                                  igraph=ig.__version__, sklearn=sklearn.__version__),
                    nodes=len(graph[0]), feature_count=graph[0].shape[1], relation_edges=graph[-1],
                    union_edges=graph[2].nnz // 2, isolated=int(np.count_nonzero(graph[3] == 0)))
    lock = args.output / "manifest.json"
    new_json(lock, manifest)
    for path in files.values():
        assert sha(path) == manifest["frozen"][path.name]
    rows = {seed: evaluate(path, graph[1]) for seed, path in files.items()}
    stable = sum(row["split_pass"] for row in rows.values()) >= 2
    no_ap_loss = all(d["ap"] >= 0 for r in rows.values() for d in r["role_minus"].values())
    report = dict(exploratory=True, data_and_freeze=manifest, manifest_sha256=sha(lock), splits=rows,
                  meets_descriptive_gate=stable and no_ap_loss,
                  next_dataset=False,
                  decision="requires independent holdout" if stable and no_ap_loss else "stop")
    new_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
