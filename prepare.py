"""Run from the independent project directory. Never prints node labels."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import scipy
import sklearn
import yaml
from scipy import sparse
from scipy.io import loadmat
from sklearn.model_selection import train_test_split

P = yaml.safe_load(Path('protocol.yaml').read_text())
N = 45954
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else 'prepared')
OUT.mkdir(exist_ok=False)
os.umask(0o077)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')


def split_labels():
    y = loadmat('YelpChi.mat', variable_names=['label'])['label'].ravel()
    assert len(y) == N and np.array_equal(np.bincount(y), [39277, 6677])
    for seed in P['split_seeds']:
        ids = np.arange(N)
        train, rest = train_test_split(ids, train_size=P['train_val_test'][0],
                                       stratify=y, random_state=seed)
        val, test = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=seed)
        assert np.array_equal(np.sort(np.r_[train, val, test]), ids)
        np.savez(OUT / f'split_{seed}.npz', train=train, validation=val, test=test)
        folder = OUT / f'seed_{seed}'
        folder.mkdir()
        np.savez(folder / 'development.npz', train=y[train], validation=y[val])
        sealed = folder / 'sealed'
        sealed.mkdir(mode=0o700)
        np.save(sealed / 'test.npy', y[test])


def read_graph():
    stats = {}
    for name in ('net_rur', 'net_rsr', 'net_rtr'):
        a = loadmat('YelpChi.mat', variable_names=[name])[name].tocsr()
        a.eliminate_zeros()
        assert a.shape == (N, N) and (a != a.T).nnz == 0
        loops = int(np.count_nonzero(a.diagonal()))
        a.setdiag(0)
        a.eliminate_zeros()
        a = a.astype(bool)
        stats[name] = dict(raw_self_loops=loops, edges=a.nnz // 2)
    x = loadmat('YelpChi.mat', variable_names=['features'])['features']
    assert x.shape == (N, 32) and np.isfinite(x.data).all()
    return a, stats


def rewire(a):
    cfg = P['rewire']
    rng = np.random.default_rng(cfg['seed'])
    degree = np.diff(a.indptr)
    bins = np.searchsorted(np.quantile(degree, np.arange(1, 10)/10), degree)
    pool = np.zeros(N, bool)
    for b in np.unique(bins):
        nodes = np.flatnonzero(bins == b)
        pool[rng.choice(nodes, int(len(nodes)*cfg['pool_fraction']), replace=False)] = True
    u, v = sparse.triu(a, 1).nonzero()
    inside = np.flatnonzero(pool[u] & pool[v])
    groups = {}
    incident = {}
    for i, (x, y) in enumerate(zip(u, v)):
        groups.setdefault((bins[x], bins[y]), []).append((x,y))
        groups.setdefault((bins[y], bins[x]), []).append((y,x))
        if pool[x] and pool[y]:
            for n in (x,y):
                incident.setdefault(n, []).append(i)
    budget = int(len(u)*cfg['fraction'])//2*2
    layers = [dict(drop=set(), add=set(), touched=set(), ordered=[]) for _ in range(2)]
    frontier = []
    def canonical(x,y):
        return (min(x,y), max(x,y))
    def candidate(points, state):
        x,y,z,w = points
        if len(set(points)) != 4:
            return
        drop = [canonical(x,y), canonical(z,w)]
        add = [canonical(x,w), canonical(z,y)]
        if any(e in state['drop'] for e in drop):
            return
        if any(a[i,j] or (i,j) in state['add'] for i,j in add):
            return
        return drop, add
    for attempt in range(1, cfg['proposal_limit']+1):
        source = frontier if frontier and rng.random() < 0.96 else inside
        i,j = rng.choice(len(source), size=2)
        i,j = source[i],source[j]
        c = (u[i],v[i],u[j],v[j])
        cc = candidate(c, layers[0])
        if cc is None:
            continue
        pairs = [groups[bins[c[k]],bins[c[k+1]]] for k in (0,2)]
        d = tuple(n for group in pairs for n in group[rng.integers(len(group))])
        if layers[1]['touched'].intersection(d):
            continue
        dd = candidate(d, layers[1])
        if dd is None:
            continue
        for state, points, (drop, add) in zip(layers, (c,d), (cc,dd)):
            if state is layers[0]:
                for n in points:
                    if n not in state['touched']:
                        frontier.extend(incident[n])
            state['drop'].update(drop)
            state['add'].update(add)
            state['touched'].update(points)
            state['ordered'].append(points)
        if len(layers[0]['drop']) == budget:
            break
    metrics = {}
    histograms = []
    for name,state in zip(('concentrated','dispersed'),layers):
        drop,add = [np.asarray(sorted(state[k]),dtype=np.int32) for k in ('drop','add')]
        assert len(drop)==len(add)==budget
        g = a.tolil()
        for edges, value in ((drop,False),(add,True)):
            x,y = edges.T
            g[x,y]=value
            g[y,x]=value
        g = g.tocsr()
        assert (g!=g.T).nnz==0 and not g.diagonal().any()
        assert np.array_equal(np.diff(g.indptr), degree) and (a!=g).nnz==4*budget
        ordered = np.asarray(state['ordered'])
        histograms.append(bins[ordered])
        sparse.save_npz(OUT / f'{name}_rtr.npz',g)
        np.savez(OUT / f'{name}_edits.npz',drop=drop,add=add,swaps=ordered)
        count=len(state['touched'])
        metrics[name]=dict(deleted=len(drop),added=len(add),covered=count,coverage=count/N,
                           endpoint_bins=np.bincount(bins[ordered.ravel()],minlength=10).tolist())
    assert np.array_equal(*histograms)
    assert metrics['concentrated']['covered']*2 <= metrics['dispersed']['covered']
    return dict(conditions=metrics, proposals=attempt,pool_size=int(pool.sum()))


graph, stats = read_graph()
split_labels()
report = dict(relations=stats, **rewire(graph))
report['versions']=dict(numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,python=sys.version)
write_json('audit.json',report)
files = [Path(n) for n in ('YelpChi.zip','YelpChi.mat','protocol.yaml','prepare.py')]
files += sorted(p for p in OUT.rglob('*') if p.is_file())
write_json('manifest.json',{str(p):digest(p) for p in files})
print(json.dumps(report))
