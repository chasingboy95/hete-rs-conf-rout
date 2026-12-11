"""Run the locked tag-topology protocol in validation and test phases."""
import argparse
import json
import os
from pathlib import Path
import re
import warnings

import numpy as np
import scipy
import sklearn
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from assets import canonical, digest, text_rows


LOCK = "7fd64b58cfc27adc346b1f0338401cc5f21170d4"
SOURCES = {
    "Amazon.npz": "86ad4b217818696793c4cd2cfe42570f0e58edbfb8ab13cfaa97017675633451",
    "Cornell.npz": "9cbf7497d5bfaf5e66b177c11f8cef40bc956013199de2543ea15657b720f089",
    "official_amazon_ratings.npz": "4c3a3e3b9d9f6cba0fede4625a00aad8c5721c1a36ed771367f446763241c7dd",
    "encoder.onnx": "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}
SEEDS = (1103, 2207, 3301)
RANDOM = tuple(f"random_{s}" for s in SEEDS)
MODES = ("text_single", "text_duplicate", "real", *RANDOM)
DATASETS = ("Amazon", "Cornell")
DEGREE_BINS = ((0, 0), (1, 2), (3, 5), (6, np.inf))
TITLE = re.compile(r"(?is)^\s*Name/title of the product:\s*(.*?);\s*Amazon Salesrank:")
EXPLICIT_RATING = re.compile(r"(?i)(?:(?:average\s+)?(?:rating|score|stars?)\s*[:=]\s*(?:\d+(?:\.\d+)?)?|[0-5](?:\.\d+)?\s*(?:out of\s*5|/\s*5|stars?\b))")
LABEL_LINE = re.compile(r"(?im)^\s*(?:label|class|category|page\s+type|ground\s+truth)\s*[:=].*$")
URL = re.compile(r"(?i)(?:https?://|www\.)\S+")


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def sanitize(dataset):
    raw = text_rows(dataset + ".npz")
    result = []
    if dataset == "Amazon":
        for row in raw:
            match = TITLE.match(row)
            if match is None:
                raise ValueError("Amazon title template not recognized")
            result.append(EXPLICIT_RATING.sub(" ", match[1]).strip() or "[empty]")
    else:
        result = [URL.sub(" ", LABEL_LINE.sub(" ", row)).strip() or "[empty]" for row in raw]
    return result


def encode(dataset):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    session = ort.InferenceSession("encoder.onnx", options, providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file("tokenizer.json")
    tokenizer.enable_truncation(max_length=128)
    tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
    text = sanitize(dataset)
    unique, inverse = np.unique(text, return_inverse=True)
    output = []
    for start in range(0, len(unique), 64):
        rows = tokenizer.encode_batch(unique[start:start + 64].tolist())
        mask = np.asarray([r.attention_mask for r in rows], dtype=np.int64)
        inputs = dict(input_ids=np.asarray([r.ids for r in rows], dtype=np.int64),
                      attention_mask=mask,
                      token_type_ids=np.asarray([r.type_ids for r in rows], dtype=np.int64))
        hidden = session.run(["last_hidden_state"], {v.name: inputs[v.name] for v in session.get_inputs()})[0]
        pooled = (hidden * mask[..., None].astype(np.float32)).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
        output.append(pooled.astype(np.float32))
    x = np.concatenate(output)[inverse]
    assert x.shape == (len(text), 384) and np.isfinite(x).all()
    cleaned_digest = __import__("hashlib").sha256(json.dumps(text, ensure_ascii=False).encode()).hexdigest()
    return x, dict(rows=len(text), unique=len(unique), normalized_text_sha256=cleaned_digest,
                   remaining_explicit_markers=sum(bool(EXPLICIT_RATING.search(t)) for t in text)
                       if dataset == "Amazon" else sum(bool(LABEL_LINE.search(t)) for t in text),
                   onnxruntime=ort.__version__)


def degree(edges, n):
    return np.bincount(edges.ravel(), minlength=n)


def rewire(edges, n, seed):
    rng = np.random.default_rng(seed)
    pairs = [tuple(e) for e in edges.tolist()]
    present = original = set(pairs)
    present = present.copy()
    m = len(pairs)
    target = 8 * m
    done = attempts = 0
    while done < target:
        samples = rng.integers(m, size=(4096, 2))
        directions = rng.integers(2, size=4096)
        for (i, j), flip in zip(samples.tolist(), directions.tolist()):
            attempts += 1
            if attempts > 80*m:
                raise RuntimeError("Rewiring attempts exhausted")
            a, b = pairs[i]
            c, d = pairs[j]
            if flip:
                c, d = d, c
            if len({a,b,c,d}) != 4:
                continue
            first, second = (min(a,d), max(a,d)), (min(c,b), max(c,b))
            if first in present or second in present:
                continue
            present.remove(pairs[i])
            present.remove(pairs[j])
            present.add(first)
            present.add(second)
            pairs[i], pairs[j] = first, second
            done += 1
            if done == target:
                break
    result = np.asarray(sorted(present), dtype=np.int64)
    assert len(result) == m and (result[:, 0] < result[:, 1]).all()
    np.testing.assert_array_equal(degree(result,n), degree(edges,n))
    return result, dict(seed=seed, accepted=done, attempts=attempts, edge_count=m,
                        degree_match=True, self_loops=0, duplicate_edges=0,
                        surviving_original_edges=len(present & original),
                        surviving_fraction=len(present & original)/m)


def neighbor_mean(x, edges):
    a, b = edges.T
    matrix = sparse.csr_matrix((np.ones(2*len(a),np.float32), (np.r_[a,b], np.r_[b,a])),
                               shape=(len(x),len(x)))
    counts = degree(edges,len(x))
    means = (matrix @ x) / np.maximum(counts[:,None],1).astype(np.float32)
    means[counts == 0] = x[counts == 0]
    return means


def graph(dataset):
    with np.load(dataset + ".npz") as data:
        y = data["node_labels"]
        edges = canonical(data["edges"])
        if dataset == "Cornell":
            masks = [data[k].astype(bool) for k in ("train_masks", "val_masks", "test_masks")]
    if dataset == "Amazon":
        with np.load("official_amazon_ratings.npz") as official:
            np.testing.assert_array_equal(y, official["node_labels"])
            np.testing.assert_array_equal(edges, canonical(official["edges"]))
            masks = [official[k].astype(bool) for k in ("train_masks", "val_masks", "test_masks")]
        splits = [tuple(np.flatnonzero(mask[i]) for mask in masks) for i in range(3)]
    else:
        splits = [tuple(np.flatnonzero(mask) for mask in masks)]
        ids = np.arange(len(y))
        n_train, n_val, _ = map(len, splits[0])
        for seed in (202611, 202612):
            train, rest = train_test_split(ids, train_size=n_train, stratify=y, random_state=seed)
            val, test = train_test_split(rest, train_size=n_val, stratify=y[rest], random_state=seed)
            splits.append((np.sort(train), np.sort(val), np.sort(test)))
    for train, val, test in splits:
        np.testing.assert_array_equal(np.sort(np.r_[train,val,test]), np.arange(len(y)))
    return y, edges, splits


def train_head(design, y, train, val):
    candidates, model = [], None
    for c in (1, 10):
        trial = LogisticRegression(C=c, solver="lbfgs", max_iter=1500, tol=1e-5)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                trial.fit(design[train], y[train])
        except ConvergenceWarning as warning:
            raise RuntimeError(f"Did not converge at C={c}") from warning
        acc = accuracy_score(y[val], trial.predict(design[val]))
        if not candidates or acc > max(r["accuracy"] for r in candidates):
            model = trial
        candidates.append(dict(c=c, accuracy=acc, iterations=int(trial.n_iter_.max())))
    return model, dict(c=int(model.C), accuracy=max(r["accuracy"] for r in candidates), candidates=candidates)


def validate(out):
    checked = {p: digest(p) for p in SOURCES}
    assert checked == SOURCES
    out.mkdir()
    validation = {}
    for dataset in DATASETS:
        y, edges, splits = graph(dataset)
        x, text = encode(dataset)
        np.save(out/f"{dataset}_ego.npy", x)
        print(dataset, "encoded", flush=True)
        neighbors = {"text_single": None, "text_duplicate": x, "real": neighbor_mean(x, edges)}
        controls = []
        for s in SEEDS:
            shuffled, audit = rewire(edges, len(x), s)
            controls.append(audit)
            neighbors[f"random_{s}"] = neighbor_mean(x, shuffled)
        scores = [{} for _ in splits]
        for mode, other in neighbors.items():
            if other is not None and mode != "text_duplicate":
                np.save(out/f"{dataset}_{mode}.npy", other)
            design = x if other is None else np.concatenate((x, other), axis=1)
            for k, (train, val, test) in enumerate(splits):
                model, scores[k][mode] = train_head(design, y, train, val)
                np.savez(out/f"{dataset}_{mode}_{k}.npz", coef=model.coef_, intercept=model.intercept_,
                         classes=model.classes_)
            print(dataset, mode, "validation complete", flush=True)
        primaries = [max(("text_single","text_duplicate"),key=lambda m: row[m]["accuracy"]) for row in scores]
        # A class label never enters an aggregate. Test indices are transparent and labels are not sealed here.
        for j, (train, val, test) in enumerate(splits):
            np.savez(out/f"{dataset}_split_{j}.npz", train=train, validation=val, test=test)
        degrees = degree(edges,len(x))
        validation[dataset] = dict(nodes=len(x), undirected_edges=len(edges),
                                   isolated=int((degrees==0).sum()), text=text, rewires=controls,
                                   splits=[dict(baseline=p, choices=s) for p,s in zip(primaries,scores)])
    manifest = dict(lock=LOCK, inputs=checked, code={p:digest(p) for p in ("assets.py","screen.py")},
                    versions=dict(numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
                    validation=validation, frozen={p.name:digest(p) for p in sorted(out.iterdir())})
    write(out/"validation.json",manifest)
    print("validation_sha256", digest(out/"validation.json"), flush=True)


def flips(correct_text, correct_real, match):
    was_wrong = int((match & ~correct_text).sum())
    was_right = int((match & correct_text).sum())
    fixed = int((match & ~correct_text & correct_real).sum())
    harmed = int((match & correct_text & ~correct_real).sum())
    return dict(n=was_wrong+was_right,text_wrong=was_wrong,text_right=was_right,
                wrong_to_right=fixed,right_to_wrong=harmed,
                fraction_text_errors_fixed=fixed/was_wrong if was_wrong else None,
                fraction_text_correct_lost=harmed/was_right if was_right else None)


def test(out, expected, receipt):
    lockfile = out/"validation.json"
    if digest(lockfile) != expected:
        raise ValueError("Validation manifest SHA-256 mismatch")
    locked = json.loads(lockfile.read_text())
    assert locked["lock"] == LOCK and locked["inputs"] == SOURCES
    for path, sha in SOURCES.items():
        assert digest(path) == sha
    for p, sha in locked["code"].items():
        assert digest(p) == sha
    for name, sha in locked["frozen"].items():
        assert digest(out/name) == sha
    report = dict(protocol_commit=LOCK, validation_commit=receipt, validation_sha256=expected, datasets={})
    for dataset in DATASETS:
        y, edges, splits = graph(dataset)
        degrees = degree(edges,len(y))
        x = np.load(out/f"{dataset}_ego.npy")
        per_split = [dict(metrics={}) for _ in splits]
        predictions = [{} for _ in splits]
        for mode in MODES:
            if mode == "text_single":
                design = x
            else:
                other = x if mode=="text_duplicate" else np.load(out/f"{dataset}_{mode}.npy")
                design = np.concatenate((x,other),axis=1)
            for j, (_,_,ids) in enumerate(splits):
                with np.load(out/f"{dataset}_split_{j}.npz") as frozen:
                    np.testing.assert_array_equal(ids,frozen["test"])
                with np.load(out/f"{dataset}_{mode}_{j}.npz") as model:
                    logits = design[ids] @ model["coef"].T + model["intercept"]
                    pred = model["classes"][logits.argmax(axis=1)]
                predictions[j][mode] = pred
                per_split[j]["metrics"][mode] = dict(accuracy=accuracy_score(y[ids],pred),
                    macro_f1=f1_score(y[ids],pred,average="macro",labels=np.unique(y),zero_division=0))
        for j, (_,_,ids) in enumerate(splits):
            row = per_split[j]
            baseline = locked["validation"][dataset]["splits"][j]["baseline"]
            row["baseline"] = baseline
            m = row["metrics"]
            row["random_mean"] = {k:float(np.mean([m[mode][k] for mode in RANDOM])) for k in m["real"]}
            row["delta_accuracy"] = {key:m["real"]["accuracy"]-comparison["accuracy"]
                for key,comparison in (("strong_text",m[baseline]),("capacity_text",m["text_duplicate"]),
                                       ("random_mean",row["random_mean"]))}
            correct_text = predictions[j][baseline] == y[ids]
            correct_real = predictions[j]["real"] == y[ids]
            row["flips"] = flips(correct_text,correct_real,np.ones(len(ids),bool))
            row["degree_flips"] = {f"{a}-{b}":flips(correct_text,correct_real,(degrees[ids]>=a)&(degrees[ids]<=b))
                                   for a,b in DEGREE_BINS}
            row["class_flips"] = {str(c):flips(correct_text,correct_real,y[ids]==c) for c in np.unique(y)}
        gains = {key:float(np.mean([r["delta_accuracy"][key] for r in per_split]))
                 for key in per_split[0]["delta_accuracy"]}
        fixed, harmed = [sum(r["flips"][key] for r in per_split) for key in ("wrong_to_right","right_to_wrong")]
        jointly_positive = sum(r["delta_accuracy"]["strong_text"]>0 and r["delta_accuracy"]["random_mean"]>0
                               for r in per_split)
        report["datasets"][dataset] = dict(splits=per_split, mean_delta_accuracy=gains,
            fixed=fixed,harmed=harmed,jointly_positive=jointly_positive,
            passes=jointly_positive>=2 and min(gains["strong_text"],gains["random_mean"])>=.005 and fixed>harmed)
    report["initial_screen_pass"]=all(r["passes"] for r in report["datasets"].values())
    write(out/"test-report.json",report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["validate","test"])
    parser.add_argument("--out",type=Path,default=Path("run"))
    parser.add_argument("--validation-sha256")
    parser.add_argument("--validation-commit")
    args = parser.parse_args()
    os.umask(0o077)
    if args.phase == "validate":
        validate(args.out)
    else:
        if not args.validation_sha256 or not args.validation_commit:
            parser.error("test requires the previously published validation manifest and its commit")
        if (args.out/"test-report.json").exists():
            raise FileExistsError(args.out/"test-report.json")
        test(args.out,args.validation_sha256,args.validation_commit)
