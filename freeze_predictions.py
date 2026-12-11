"""Fit on original graph only and freeze ordinary predictions without test labels."""
import hashlib
import json
import os
import warnings
from pathlib import Path

import numpy as np
import scipy
import sklearn
import yaml
from scipy.io import loadmat
from scipy.sparse import load_npz
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

PREP = Path("prepared")
RELATIONS = ("rur", "rtr", "rsr")
CONDITIONS = ("original", "concentrated", "dispersed")
RANDOM_SEEDS = np.arange(100)
HALF_WEIGHT = 0.5


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def verify_inputs():
    manifest = json.loads((PREP / "manifest.json").read_text())
    verified = {}
    for path, expected in manifest.items():
        if "sealed" in Path(path).parts:
            continue
        if sha256(Path(path)) != expected:
            raise ValueError(f"Input checksum mismatch: {path}")
        verified[path] = expected
    return verified


def neighbor_means(adjacency, features):
    adjacency = adjacency.tocsr()
    adjacency.eliminate_zeros()
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    adjacency = adjacency.astype(bool)
    degree = np.diff(adjacency.indptr)
    return (adjacency @ features) / np.maximum(degree[:, None], 1), degree > 0


def input_blocks():
    raw = loadmat("YelpChi.mat", variable_names=["features", *("net_" + r for r in RELATIONS)])
    features = raw["features"].toarray().astype(np.float64)
    relations, present = zip(*(neighbor_means(raw["net_" + r], features) for r in RELATIONS))
    blocks = {"original": np.stack((features, *relations), axis=1)}
    masks = np.stack((np.ones(len(features), dtype=bool), *present), axis=1)
    for condition in CONDITIONS[1:]:
        rtr_means, rtr_present = neighbor_means(load_npz(PREP / f"{condition}_rtr.npz"), features)
        assert np.array_equal(rtr_present, present[1])
        blocks[condition] = np.stack((features, relations[0], rtr_means, relations[2]), axis=1)
    return blocks, masks


def transform(blocks, present, mean, scale):
    standardized = (blocks - mean) / scale
    standardized[~present] = 0.0
    return standardized


def ordinary(ids, contributions, present, intercept):
    self_logit = intercept + contributions[:, 0]
    c = contributions[:, 1:]
    full = self_logit + c.sum(axis=1)
    drop = full[:, None] - c
    discrepancy = np.abs(c - (c.sum(axis=1, keepdims=True) - c) / 2)
    relation = discrepancy.argmax(axis=1)
    row = np.arange(len(ids))
    diagnostic = discrepancy[row, relation]
    eligible = present[:, 1:].all(axis=1) & (diagnostic > 0)
    candidates = np.flatnonzero(eligible)
    order = np.lexsort((ids[candidates], -diagnostic[candidates]))
    selected = np.zeros(len(ids), dtype=bool)
    selected[candidates[order[:len(ids)//10]]] = True

    chosen = c[row, relation]
    weighted = full - HALF_WEIGHT * chosen
    can_change = weighted != full
    local = np.where(selected, weighted, full)
    random = np.broadcast_to(full, (len(RANDOM_SEEDS), len(ids))).copy()
    random_selected = np.zeros(random.shape, dtype=bool)
    for j, name in enumerate(RELATIONS):
        # Exact matches include both zero-contribution and floating-point no-op cases.
        for contribution_is_zero in (False, True):
            for changes_logit in (False, True):
                group = eligible & (relation == j)
                group &= (chosen == 0) == contribution_is_zero
                group &= can_change == changes_logit
                pool = np.flatnonzero(group)
                count = np.count_nonzero(selected & group)
                for i, seed in enumerate(RANDOM_SEEDS):
                    rng = np.random.default_rng([int(seed), j, int(contribution_is_zero), int(changes_logit)])
                    draw = rng.choice(pool, size=count, replace=False)
                    random[i, draw] = weighted[draw]
                    random_selected[i, draw] = True
        in_relation = relation == j
        assert np.all(random_selected[:, in_relation].sum(axis=1) == np.count_nonzero(selected & in_relation))
        assert np.all((random[:, in_relation] != full[in_relation]).sum(axis=1)
                      == np.count_nonzero((local != full) & in_relation)), name
    return dict(ids=ids, full=full, global_candidates=drop, local=local,
                random=random, relation=relation, diagnostic=diagnostic, eligible=eligible,
                selected=selected, random_selected=random_selected, relation_contributions=c)


def switches(predictions):
    full = predictions["full"]
    random_counts = np.count_nonzero(predictions["random"] != full, axis=1)
    change = predictions["local"] != full
    count = int(change.sum())
    assert np.all(random_counts == count)
    return dict(n=len(full), selected=int(predictions["selected"].sum()),
                eligible=int(predictions["eligible"].sum()), changed=count,
                rate=count / len(full), random_min=int(random_counts.min()),
                random_max=int(random_counts.max()),
                changed_by_relation={name: int((change & (predictions["relation"] == j)).sum())
                                     for j, name in enumerate(RELATIONS)})


def freeze_split(stage, seed, blocks, present):
    with np.load(PREP / f"split_{seed}.npz") as split:
        train, validation, test = (split[key] for key in ("train", "validation", "test"))
    with np.load(PREP / f"seed_{seed}" / "development.npz") as dev:
        train_labels, validation_labels = dev["train"], dev["validation"]

    train_raw = blocks["original"][train]
    # Each block is scaled on its available training rows. Empty relation blocks
    # give zero logit contribution even after centering.
    scalers = [StandardScaler().fit(train_raw[present[train, j], j])
               for j in range(train_raw.shape[1])]
    mean = np.stack([scaler.mean_ for scaler in scalers])
    scale = np.stack([scaler.scale_ for scaler in scalers])
    train_design = transform(train_raw, present[train], mean, scale).reshape(len(train), -1)
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=5000, tol=1e-8)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(train_design, train_labels)
    weights = model.coef_.reshape(mean.shape)
    intercept = float(model.intercept_[0])
    np.savez(stage / f"backbone_{seed}.npz", mean=mean, scale=scale, weights=weights,
             intercept=intercept, iterations=model.n_iter_)
    summaries = {}
    for condition in CONDITIONS:
        data = blocks[condition]
        val = ordinary(validation, (transform(data[validation], present[validation], mean, scale)
                       * weights).sum(axis=2), present[validation], intercept)
        global_ap = [average_precision_score(validation_labels, v) for v in val["global_candidates"].T]
        choice = int(np.argmax(global_ap))
        test_pred = ordinary(test, (transform(data[test], present[test], mean, scale)
                             * weights).sum(axis=2), present[test], intercept)
        for subset, predictions in (("validation", val), ("test", test_pred)):
            predictions["global"] = predictions.pop("global_candidates")[:, choice]
            np.savez_compressed(stage / f"{seed}_{condition}_{subset}.npz",
                                **predictions, random_seeds=RANDOM_SEEDS, global_relation=RELATIONS[choice])
        random_ap = [average_precision_score(validation_labels, row) for row in val["random"]]
        summaries[condition] = dict(
            global_relation=RELATIONS[choice], global_candidates_ap=dict(zip(RELATIONS, global_ap)),
            validation_ap=dict(full=average_precision_score(validation_labels, val["full"]),
                               local=average_precision_score(validation_labels, val["local"]),
                               global_drop=global_ap[choice], random_mean=float(np.mean(random_ap)),
                               random_min=min(random_ap), random_max=max(random_ap)),
            validation_switches=switches(val), test_switches=switches(test_pred))
    return summaries


def main():
    verified = verify_inputs()
    protocol = yaml.safe_load(Path("protocol.yaml").read_text())
    assert tuple(protocol["ties"]) == RELATIONS
    os.umask(0o077)
    final = Path("frozen_predictions")
    if final.exists():
        raise FileExistsError(final)
    stage = Path(".freezing_predictions")
    stage.mkdir()
    blocks, present = input_blocks()
    runs = {seed: freeze_split(stage, seed, blocks, present) for seed in protocol["split_seeds"]}
    write_json(stage / "validation_report.json", runs)
    write_json(stage / "manifest.json", dict(
        versions=dict(numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
        input_manifest=sha256(PREP / "manifest.json"), verified_inputs=verified,
        script=sha256(Path(__file__)), outputs={p.name: sha256(p) for p in sorted(stage.iterdir())}))
    stage.rename(final)
    print("Frozen prediction manifest SHA-256:", sha256(final / "manifest.json"))


if __name__ == "__main__":
    main()
