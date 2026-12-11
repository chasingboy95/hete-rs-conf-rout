"""Inspect pinned public text arrays without arbitrary pickle execution."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import pickle
import re
import zipfile

import numpy as np


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class ArrayTextUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "_reconstruct":
            return np._core.multiarray._reconstruct
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        raise pickle.UnpicklingError(f"Unexpected global: {module}.{name}")


def text_rows(path):
    with zipfile.ZipFile(path) as archive:
        encoded = archive.read("node_texts.npy")
    try:
        array = np.load(io.BytesIO(encoded), allow_pickle=False)
    except ValueError:
        stream = io.BytesIO(encoded)
        version = np.lib.format.read_magic(stream)
        shape, order, dtype = np.lib.format._read_array_header(stream, version)
        if not dtype.hasobject or order:
            raise ValueError("Unsupported text array layout")
        array = ArrayTextUnpickler(stream).load()
        assert array.shape == shape and array.dtype == dtype
    assert array.ndim == 1 and all(isinstance(s, str) for s in array)
    return array


def canonical(edge):
    edge = np.asarray(edge)
    if edge.shape[1] != 2:
        edge = edge.T
    assert edge.shape[1] == 2
    clean = edge[edge[:, 0] != edge[:, 1]]
    return np.unique(np.sort(clean, axis=1), axis=0)


RATING = re.compile(r"(?i)(?:average\s+(?:customer\s+)?rating|rating\s*[:=]|stars?\s*[:=]|[0-5](?:\.\d+)?\s*(?:out of\s*5|/\s*5|stars?\b))")
EXPLICIT_LABEL = re.compile(r"(?im)^\s*(?:label|class|category|page\s+type|ground\s+truth)\s*[:=]")
URL = re.compile(r"(?i)(?:https?://|www\.)\S+")


def inspect(path):
    with np.load(path) as f:
        n = len(f["node_labels"])
        edges = f["edges"]
        e = canonical(edges)
        masks = [f[k].astype(bool) for k in ("train_masks", "val_masks", "test_masks")]
    if masks[0].ndim == 1:
        masks = [mask[None, :] for mask in masks]
    elif masks[0].shape[0] == n:
        masks = [mask.T for mask in masks]
    assert all(mask.ndim == 2 and mask.shape == masks[0].shape for mask in masks)
    assert e.min() >= 0 and e.max() < n
    text = text_rows(path)
    assert len(text) == n
    b = dict(file_sha256=digest(path), nodes=n, raw_edge_shape=list(edges.shape), undirected_edges=len(e),
             masks_shape=list(masks[0].shape), nonempty=int(sum(bool(s.strip()) for s in text)),
             unique_texts=len(set(text)), rating_markers=sum(bool(RATING.search(s)) for s in text),
             explicit_class_markers=sum(bool(EXPLICIT_LABEL.search(s)) for s in text),
             url_rows=sum(bool(URL.search(s)) for s in text),
             split_counts=[[int(m[i].sum()) for m in masks] for i in range(min(3,len(masks[0])))])
    return b


def compare(a, b):
    with np.load(a) as aa, np.load(b) as bb:
        return {k: bool(np.array_equal(aa[k], bb[k])) for k in ("node_features", "node_labels", "edges",
                                                               "train_masks", "val_masks", "test_masks")} | {
            "canonical_edges": bool(np.array_equal(canonical(aa["edges"]), canonical(bb["edges"])))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--compare", nargs=2)
    args = parser.parse_args()
    value = compare(*args.compare) if args.compare else {p: inspect(p) for p in args.paths}
    print(json.dumps(value, indent=2))
