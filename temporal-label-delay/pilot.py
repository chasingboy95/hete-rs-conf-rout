"""Locked Elliptic++ evaluation. Writes aggregate metrics only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from audit import FEATURES, WINDOWS, history, nodes, sha

LABELS = "txs_classes.csv"
DELAYS = (0, 2, 4)
TABULAR = ["size", "fees", "input_address_count", "output_address_count"]
GRAPH = TABULAR + ["input_address_prior", "output_address_prior"]


def data():
    frame = nodes()
    table, outside, missing = history(frame)
    assert not any(outside.values()) and not any(missing.values())
    base = pd.read_csv(FEATURES, usecols=["txId", "size", "fees"]).set_index("txId")
    table = table.join(base, validate="one_to_one")
    absent = (table.input_address_count + table.output_address_count) == 0
    table.loc[absent, ["size", "fees"]] = np.nan
    labels = pd.read_csv(LABELS, dtype={"class": str}).set_index("txId")["class"]
    assert labels.index.is_unique and table.index.difference(labels.index).empty
    assert set(labels) <= {"1", "2", "3", "unknown"}
    table["label"] = labels.map({"1": 1, "2": 0})
    return table


def fit(train, test, columns):
    model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, learning_rate=0.08,
                                          min_samples_leaf=30, l2_regularization=1,
                                          early_stopping=False, random_state=11)
    model.fit(train[columns], train.label)
    return model.predict_proba(test[columns])[:, 1]


def summarize(train, test, validation):
    assert train.label.nunique() == 2
    assert not train.index.intersection(test.index).size
    known = test.label.notna().to_numpy()
    positive = test.label.eq(1).to_numpy()
    covered = ((test.input_address_prior > 0) | (test.output_address_prior > 0)).to_numpy()
    ids = test.index.to_numpy()
    steps = test.step.to_numpy()
    masks = {}
    summary = {}
    budgets = {}
    for name, columns in (("tabular", TABULAR), ("graph", GRAPH)):
        score = fit(train, test, columns)
        selected = np.zeros(len(test), dtype=bool)
        for step in np.unique(steps):
            rows = np.flatnonzero(steps == step)
            k = len(rows) // 100
            if k < 20:
                raise ValueError(f"Insufficient budget at step {step}")
            selected[rows[np.lexsort((ids[rows], -score[rows]))[:k]]] = True
            budgets[int(step)] = k
        summary[name] = dict(ap=average_precision_score(positive[known], score[known]),
                             hits=int((selected & positive).sum()), unknown_reviewed=int((selected & ~known).sum()),
                             known_licit_reviewed=int((selected & known & ~positive).sum()))
        masks[name] = selected
    added = masks["graph"] & ~masks["tabular"] & positive
    lost = masks["tabular"] & ~masks["graph"] & positive
    by_step = {}
    for step, k in budgets.items():
        subset = steps == step
        by_step[step] = dict(n=int(subset.sum()), budget=k, known_positive=int((positive & subset).sum()),
                             wallet_covered=int((covered & subset).sum()),
                             graph_hits=int((masks["graph"] & positive & subset).sum()),
                             tabular_hits=int((masks["tabular"] & positive & subset).sum()),
                             added=int((added & subset).sum()), lost=int((lost & subset).sum()),
                             graph_unknown=int((masks["graph"] & ~known & subset).sum()),
                             tabular_unknown=int((masks["tabular"] & ~known & subset).sum()))
    return dict(n=len(test), known=int(known.sum()), known_positive=int(positive.sum()),
                covered=int(covered.sum()), known_covered=int((covered & known).sum()),
                wallet_covered_positive=int((covered & positive).sum()),
                budget=sum(budgets.values()), train_n=len(train), train_positive=int(train.label.sum()),
                validation_n=len(validation), validation_positive=int(validation.label.sum()),
                models=summary, added=int(added.sum()), lost=int(lost.sum()),
                net=int(added.sum() - lost.sum()), steps=by_step)


def splits(table, start, end, delay):
    cutoff = start - 1 - delay
    labeled = table[table.label.notna()]
    train = labeled[labeled.step <= cutoff - 2]
    validation = labeled[labeled.step.between(cutoff - 1, cutoff)]
    test = table[table.step.between(start, end)]
    return train, test, validation


def matched_newer(old, newer):
    rng = np.random.default_rng(20261211)
    ids = []
    for label in (0, 1):
        lower = newer.index[newer.label == label].to_numpy()
        count = int((old.label == label).sum())
        ids.extend(rng.choice(lower, count, replace=False))
    return newer.loc[sorted(ids)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lock", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    table = data()
    windows = {}
    for start, end in WINDOWS:
        name = f"{start}-{end}"
        windows[name] = {d: summarize(*splits(table, start, end, d)) for d in DELAYS}
    triggered = []
    for d in DELAYS:
        net = [w[d]["net"] for w in windows.values()]
        if min(net) >= 0 and sum(n > 0 for n in net) >= 2 and sum(net) >= 5:
            triggered.append(d)
    diagnostic = {}
    if triggered:
        for start, end in WINDOWS:
            old, test, _ = splits(table, start, end, 4)
            newer, _, val = splits(table, start, end, 0)
            diagnostic[f"{start}-{end}"] = summarize(matched_newer(old, newer), test, val)
    output = dict(lock=args.lock, source_labels_sha256=sha(LABELS), code_sha256=sha(__file__),
                  numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
                  class_counts={"illicit": int(table.label.eq(1).sum()), "licit": int(table.label.eq(0).sum()),
                                "unknown": int(table.label.isna().sum())},
                  windows=windows, trigger_delays=triggered, matched_count_newer=diagnostic,
                  decision="independent_replication" if triggered else "archive")
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
