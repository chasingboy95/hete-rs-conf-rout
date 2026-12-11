"""Audit Elliptic++ feature and graph availability without reading labels."""
import hashlib
import json
from pathlib import Path

import pandas as pd

WINDOWS = ((35, 39), (40, 44), (45, 49))
FEATURES = "txs_features.csv"
EDGES = "txs_edgelist.csv"
INCIDENCE = {"input_address": "AddrTx_edgelist.csv", "output_address": "TxAddr_edgelist.csv"}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def nodes():
    frame = pd.read_csv(FEATURES, usecols=["txId", "Time step"]).rename(columns={"Time step": "step"})
    assert len(frame) == 203769 and not frame.isna().any().any()
    assert frame.txId.is_unique and set(frame.step) == set(range(1, 50))
    return frame.set_index("txId").sort_index()


def history(frame):
    parts = {}
    outside = {}
    missing_address = {}
    for role, path in INCIDENCE.items():
        rows = pd.read_csv(path, dtype={role: "string"}).rename(columns={role: "address"})
        outside[role] = int((~rows.txId.isin(frame.index)).sum())
        missing_address[role] = int(rows.address.isna().sum())
        parts[role] = rows.dropna(subset=["address"]).join(frame, on="txId", how="inner").drop_duplicates()
    both = pd.concat(parts.values(), ignore_index=True).drop_duplicates()
    step_counts = both.groupby(["address", "step"], sort=True).size().rename("step_count").reset_index()
    step_counts["past"] = step_counts.groupby("address", sort=False)["step_count"].cumsum() - step_counts["step_count"]
    result = frame.copy()
    for role, rows in parts.items():
        counts = rows.merge(step_counts[["address", "step", "past"]], on=["address", "step"],
                            how="left", validate="many_to_one")
        grouped = counts.groupby("txId")["past"]
        result[role + "_count"] = grouped.size()
        result[role + "_prior"] = grouped.max()
    return result.fillna(0), outside, missing_address


def main():
    frame = nodes()
    edges = pd.read_csv(EDGES)
    start = edges.txId1.map(frame.step)
    end = edges.txId2.map(frame.step)
    valid = start.notna() & end.notna()
    past_targets = set(edges.loc[valid & (start < end), "txId2"])
    table, outside, missing_address = history(frame)
    assert len(table) == len(frame)
    report = dict(hashes={p: sha(p) for p in [FEATURES, EDGES, *INCIDENCE.values()]},
                  edges=dict(total=len(edges), missing_time=int((~valid).sum()),
                             within_step=int((valid & (start == end)).sum()),
                             forward=int((valid & (start < end)).sum()),
                             backward=int((valid & (start > end)).sum())),
                  incidence_rows_outside_graph=outside, incidence_rows_missing_address=missing_address,
                  windows={})
    for lo, hi in WINDOWS:
        sub = table[table.step.between(lo, hi)]
        wallet_history = (sub.input_address_prior > 0) | (sub.output_address_prior > 0)
        report["windows"][f"{lo}-{hi}"] = dict(
            transactions=len(sub), tx_past_covered=int(sub.index.isin(past_targets).sum()),
            wallet_past_covered=int(wallet_history.sum()),
            with_input=int((sub.input_address_count > 0).sum()),
            with_output=int((sub.output_address_count > 0).sum()),
            min_step_n=int(sub.groupby("step").size().min()))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
