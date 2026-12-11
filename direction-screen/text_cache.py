"""Measure identical frozen text scoring on float32 and int8 CPU caches."""
import hashlib
import json
from pathlib import Path
import pickletools
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier

ASSETS = {
    "roman_empire": (22662, "94b78d2a1db240abdf1f4a12d6fff44ad910251b26858fe7659fd32c864ac410",
                    "a58ba741d123bf892fe5c872138d07463d75a2e9012360b8dd78ac2d4766d428"),
    "amazon_ratings": (24492, "b5cc9b5c89f8ad1bf0beaf2aae288dfad3520d7a74abde76e02bb8c34788533d",
                       "4c3a3e3b9d9f6cba0fede4625a00aad8c5721c1a36ed771367f446763241c7dd"),
}


def check(path, expected):
    with Path(path).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, path


def load_tensor(dataset, n, digest):
    name = f"{dataset}_qwen3_0.6b_task"
    path = name + ".pt"
    check(path, digest)
    # Read only this hash-pinned contiguous single FloatStorage without unpickling.
    with ZipFile(path) as z:
        assert z.read(name + "/byteorder") == b"little"
        meta = list(pickletools.genops(z.read(name + "/data.pkl")))
        assert [arg for op, arg, _ in meta if op.name == "GLOBAL"] == [
            "torch._utils _rebuild_tensor_v2", "torch FloatStorage", "collections OrderedDict"]
        integers = [arg for op, arg, _ in meta if op.name.startswith("BININT")]
        assert integers == [n*1024, 0, n, 1024, 1024, 1]
        x = np.frombuffer(z.read(name + "/data/0"), dtype="<f4").reshape(n, 1024)
    assert np.isfinite(x).all()
    return x


def logits(x, coef):
    w0, b0, w1, b1 = coef
    return np.maximum(x @ w0 + b0, 0) @ w1 + b1


def prepare():
    results = {}
    for dataset, (n, vector_hash, graph_hash) in ASSETS.items():
        x = load_tensor(dataset, n, vector_hash)
        graph = dataset + ".npz"
        check(graph, graph_hash)
        with np.load(graph, allow_pickle=False) as data:
            y = data["node_labels"]
            train, val, test = (data[name] for name in ("train_masks", "val_masks", "test_masks"))
        assert train.shape == val.shape == test.shape == (10, len(x))
        scale = np.maximum(np.max(np.abs(x), axis=1) / 127., np.finfo(np.float32).tiny).astype(np.float32)
        q = np.clip(np.rint(x / scale[:, None]), -127, 127).astype(np.int8)
        np.save(f"{dataset}_full.npy", x)
        np.save(f"{dataset}_int8.npy", q)
        np.save(f"{dataset}_scale.npy", scale)
        results[dataset] = dict(splits=[], vector_sha256=vector_hash, masks_sha256=graph_hash)
        for s in (0, 1):
            assert not (train[s] & test[s]).any() and not (val[s] & test[s]).any()
            clf = MLPClassifier(hidden_layer_sizes=(128,), activation="relu", solver="adam", alpha=.0001,
                                learning_rate_init=.001, batch_size=256, max_iter=40,
                                early_stopping=False, random_state=42)
            clf.fit(x[train[s]], y[train[s]])
            coef = (clf.coefs_[0], clf.intercepts_[0], clf.coefs_[1], clf.intercepts_[1])
            ids = np.flatnonzero(test[s])
            original = clf.classes_[logits(x[ids], coef).argmax(axis=1)]
            np.testing.assert_array_equal(original, clf.predict(x[ids]))
            compressed = clf.classes_[logits(q[ids].astype(np.float32) * scale[ids, None], coef).argmax(axis=1)]
            metrics = {k: dict(accuracy=accuracy_score(y[ids], v), macro_f1=f1_score(y[ids], v, average="macro"))
                       for k, v in (("full", original), ("int8", compressed))}
            results[dataset]["splits"].append(dict(split=s, n=len(ids), epochs=clf.n_iter_, metrics=metrics))
            if s == 0:
                np.savez(f"{dataset}_head.npz", w0=coef[0], b0=coef[1], w1=coef[2], b1=coef[3])
    with Path("03-quality.json").open("x") as stream:
        json.dump(results, stream, indent=2)
        stream.write("\n")


def hwm():
    value = next(line for line in Path("/proc/self/status").read_text().splitlines() if line.startswith("VmHWM:"))
    return int(value.split()[1]) / 1024


def worker(dataset, mode):
    start = perf_counter()
    with np.load(f"{dataset}_head.npz") as file:
        coef = tuple(file[k] for k in ("w0", "b0", "w1", "b1"))
    table = np.load(f"{dataset}_{mode}.npy")
    scale = np.load(f"{dataset}_scale.npy") if mode == "int8" else None
    cold = (perf_counter() - start) * 1e3
    rng = np.random.default_rng(55)

    def score(ids):
        x = table[ids]
        if scale is not None:
            x = x.astype(np.float32) * scale[ids, None]
        return logits(x, coef)

    for _ in range(8):
        score(rng.integers(0, len(table), 256))
    print(json.dumps(dict(cold_ms=cold, bytes=table.nbytes + (0 if scale is None else scale.nbytes))), flush=True)
    for _ in sys.stdin:
        ids = rng.integers(0, len(table), 256)
        start = perf_counter()
        score(ids)
        elapsed = (perf_counter() - start) * 1e3
        print(json.dumps([elapsed, hwm()]), flush=True)


def benchmark():
    results = json.loads(Path("03-quality.json").read_text())
    for dataset, result in results.items():
        processes, timing, samples = {}, {}, {}
        try:
            for mode in ("full", "int8"):
                p = subprocess.Popen([sys.executable, "-B", __file__, "worker", dataset, mode],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
                processes[mode] = p
                timing[mode] = json.loads(p.stdout.readline())
                samples[mode] = []
            for i in range(60):
                for mode in (("full", "int8") if i % 2 == 0 else ("int8", "full")):
                    p = processes[mode]
                    p.stdin.write("run\n")
                    p.stdin.flush()
                    samples[mode].append(json.loads(p.stdout.readline()))
        finally:
            for p in processes.values():
                p.stdin.close()
                assert p.wait() == 0
        for mode in samples:
            latency, peaks = np.array(samples[mode]).T
            timing[mode].update(p50_ms=float(np.quantile(latency,.5)), p95_ms=float(np.quantile(latency,.95)),
                                peak_mib=float(max(peaks)), timed_runs=len(latency))
        reduction = 1 - timing["int8"]["peak_mib"] / timing["full"]["peak_mib"]
        latency_growth = timing["int8"]["p95_ms"] / timing["full"]["p95_ms"] - 1
        quality = all(row["metrics"]["int8"][metric] - row["metrics"]["full"][metric] >= -.005
                      for row in result["splits"] for metric in ("accuracy", "macro_f1"))
        result.update(timing=timing, rss_reduction=reduction, p95_growth=latency_growth,
                      quality_gate=quality, passes=quality and reduction >= .25 and latency_growth <= .10)
    with Path("03-text-cache-results.json").open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "prepare":
        prepare()
    elif action == "benchmark":
        benchmark()
    else:
        worker(*sys.argv[2:])
