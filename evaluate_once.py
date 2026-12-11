"""Evaluate the frozen YelpChi predictions and save aggregate results."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from freeze_predictions import CONDITIONS, PREP, sha256


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def score(path, ids, labels, touched):
    with np.load(path) as pred:
        np.testing.assert_array_equal(pred["ids"], ids)
        full = pred["full"]
        local = pred["local"]
        random_scores = pred["random"]
        changed = int(np.count_nonzero(local != full))
        np.testing.assert_array_equal((random_scores != full).sum(axis=1), changed)
        random_ap = [average_precision_score(labels, scores) for scores in random_scores]
        # Label-aware, relaxed-budget bound over Full and the three half-weight actions.
        alternatives = np.column_stack((full, full[:, None] - 0.5 * pred["relation_contributions"]))
        oracle = np.where(labels == 1, alternatives.max(axis=1), alternatives.min(axis=1))
        ap = {
            "full": average_precision_score(labels, full),
            "local": average_precision_score(labels, local),
            "global": average_precision_score(labels, pred["global"]),
            "random_mean": float(np.mean(random_ap)),
            "random_min": min(random_ap),
            "random_max": max(random_ap),
            "oracle": average_precision_score(labels, oracle),
        }
        result = {
            "ap": ap,
            "paired_gain": {name: ap["local"] - ap[name] for name in ("full", "global", "random_mean")},
            "oracle_gain": ap["oracle"] - ap["full"],
            "global_relation": str(pred["global_relation"]),
            "switches": changed,
            "scored": len(ids),
            "switch_rate": changed / len(ids),
        }
        if touched is not None:
            affected = np.isin(ids, touched)
            selected = pred["selected"]
            eligible = pred["eligible"]
            selected_rate = float(affected[selected].mean()) if selected.any() else 0.0
            eligible_rate = float(affected[eligible].mean()) if eligible.any() else 0.0
            result["enrichment"] = dict(
                selected_touched=int(np.count_nonzero(selected & affected)),
                selected=int(selected.sum()), eligible_touched=int(np.count_nonzero(eligible & affected)),
                eligible=int(eligible.sum()), ratio=selected_rate / eligible_rate if eligible_rate else None)
        return result


def evaluate(frozen, expected_digest):
    manifest_path = frozen / "manifest.json"
    verify(manifest_path, expected_digest)
    manifest = json.loads(manifest_path.read_text())
    source_manifest = PREP / "manifest.json"
    verify(source_manifest, manifest["input_manifest"])
    prepared = json.loads(source_manifest.read_text())
    for name, digest in manifest["outputs"].items():
        verify(frozen / name, digest)
    verify(Path("protocol.yaml"), prepared["protocol.yaml"])

    touched = {"original": None}
    for condition in CONDITIONS[1:]:
        edits = PREP / f"{condition}_edits.npz"
        verify(edits, prepared[str(edits)])
        with np.load(edits) as changes:
            touched[condition] = np.unique(np.concatenate((changes["drop"].ravel(), changes["add"].ravel())))

    seeds = (11, 23, 47)
    for seed in seeds:
        for path in (PREP / f"split_{seed}.npz", PREP / f"seed_{seed}/sealed/test.npy"):
            verify(path, prepared[str(path)])

    runs = {}
    for seed in seeds:
        with np.load(PREP / f"split_{seed}.npz") as split:
            ids = split["test"]
        labels = np.load(PREP / f"seed_{seed}/sealed/test.npy")
        assert labels.shape == ids.shape and set(np.unique(labels)) == {0, 1}
        runs[seed] = {condition: score(frozen / f"{seed}_{condition}_test.npz", ids, labels, touched[condition])
                      for condition in CONDITIONS}

    original = [run["original"] for run in runs.values()]
    gains = [row["paired_gain"]["full"] for row in original]
    average_gain = float(np.mean(gains))
    proceed = (min(gains) > 0 and average_gain >= 0.005
               and all(row["paired_gain"][baseline] > 0
                       for row in original for baseline in ("global", "random_mean")))
    contrasts = {seed: run["concentrated"]["paired_gain"]["full"] - run["dispersed"]["paired_gain"]["full"]
                 for seed, run in runs.items()}
    mechanism = all(contrasts[seed] > 0 and (run["concentrated"]["enrichment"]["ratio"] or 0) > 1
                    for seed, run in runs.items())
    return dict(frozen_manifest_sha256=expected_digest, evaluator_sha256=sha256(Path(__file__)),
                runs=runs, original_mean_gain=average_gain, original_min_gain=min(gains),
                concentrate_minus_disperse_gain=contrasts, independent_replication=proceed,
                close_backbone_action_route=all(row["oracle_gain"] < 0.005 for row in original),
                concentration_hypothesis_supported=mechanism)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-sha256", required=True)
    args = parser.parse_args()
    output = Path("test_report.json")
    if output.exists():
        raise FileExistsError(output)
    results = evaluate(Path("frozen_predictions"), args.frozen_sha256)
    with output.open("x") as stream:
        json.dump(results, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(sha256(output))


if __name__ == "__main__":
    main()
