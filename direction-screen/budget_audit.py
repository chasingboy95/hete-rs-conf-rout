"""Two-window review-budget audit on the publicly released ULB scores task."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def data():
    if Path("ulb.pq").is_file():
        path = Path("ulb.pq")
        frame = pd.read_parquet(path)
    else:
        path = Path("ulb.arff")
        frame = pd.DataFrame(arff.loadarff(path)[0])
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    frame.columns = frame.columns.str.lower()
    y = frame["class"].astype(int).to_numpy()
    x = frame.drop(columns=["class", "time"]).astype(float)
    t = frame["time"].to_numpy()
    assert x.shape == (284807, 29) and y.sum() == 492 and np.isfinite(x).all().all()
    assert np.isfinite(t).all() and t.min() == 0 and t.max() < 48*3600
    return x, y, t, sha


def choices(score, budget, ids):
    return np.lexsort((ids, -score))[:budget]


def main():
    x, y, time, source_sha = data()
    partitions = {}
    for a, b in ((0, 24), (24, 32), (32, 40), (40, 48)):
        rows = np.flatnonzero((time >= a*3600) & (time < b*3600))
        partitions[a] = rows
    fit, val, *tests = partitions.values()
    if any(len(rows)//100 < 100 or y[rows].sum() < 20 for rows in tests):
        out = {"status": "insufficient", "windows": [(len(r), int(y[r].sum())) for r in tests]}
    else:
        models = {
            "gbdt": HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, learning_rate=.08,
                                                   min_samples_leaf=30, l2_regularization=1,
                                                   early_stopping=False, random_state=11),
            "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000)),
        }
        results = {a: dict(n=len(r), positives=int(y[r].sum()), budget=len(r)//100, models={})
                   for a, r in partitions.items() if a in (32, 40)}
        calibration = {}
        for name, model in models.items():
            model.fit(x.iloc[fit], y[fit])
            val_score = model.predict_proba(x.iloc[val])[:, 1]
            cutoff = float(np.sort(val_score)[-(len(val)//100+1)])
            calibration[name] = dict(threshold=cutoff, reviewed=int((val_score > cutoff).sum()))
            for a in (32, 40):
                r = partitions[a]
                score = model.predict_proba(x.iloc[r])[:, 1]
                selected = choices(score, results[a]["budget"], r)
                results[a]["models"][name] = dict(ap=average_precision_score(y[r], score),
                                                   top_hits=int(y[r[selected]].sum()),
                                                   deployed=int((score > cutoff).sum()),
                                                   deployed_hits=int(y[r[score > cutoff]].sum()))
        ranking_change, deployment_change = [], []
        for method, other in (("gbdt", "logistic"), ("logistic", "gbdt")):
            changes = [(row["models"][method], row["models"][other], row["budget"]) for row in results.values()]
            if all(a["ap"] - b["ap"] >= .01 and b["top_hits"] - a["top_hits"] >= 5 for a,b,k in changes):
                ranking_change.append(method)
            if all(a["top_hits"] - b["top_hits"] >= 5 and a["deployed"] > 1.25*k and b["deployed"] <= k
                   for a,b,k in changes):
                deployment_change.append(method)
        out = dict(status="pass" if ranking_change or deployment_change else "stop",
                   ranking_change=ranking_change, deployment_change=deployment_change, windows=results,
                   train_n=len(fit), validation_n=len(val), validation_budget=len(val)//100,
                   calibration=calibration)
    out["source_sha256"] = source_sha
    with Path("02-audit-results.json").open("x") as stream:
        json.dump(out, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
