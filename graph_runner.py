"""ReplicaAI Phase 21. CPU full-batch PyG citation graph experiments."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import random
import statistics
import tarfile
import tempfile
import urllib.request

JOB = None
SHA = {'Cora': '0d4ed463d1627bb7f3e8420effe8f5545fd492ae8f88dab44ce86cee7b26d7e8',
       'CiteSeer': 'b02ee7b5d83130f8fd45b59017a76fdae3e998629a1904c2c5e07343a9664685'}
SPLIT = 2101


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate(c):
    choices = dict(model=('GCN','GAT','GraphSAGE'), dataset=tuple(SHA),
                   task=('Node classification','Link prediction'))
    limits = dict(epochs=(1,500), hidden=(4,128), heads=(1,8), dropout=(0,.9),
                  lr=(.00001,.1), decay=(0,.1), seed=(0,2147483640), runs=(1,5), target=(0,1))
    if not isinstance(c,dict) or set(c) != set(choices)|set(limits):
        raise ValueError('Invalid graph configuration fields')
    for k, options in choices.items():
        if c[k] not in options:
            raise ValueError('Unknown '+k)
    for k,(lo,hi) in limits.items():
        v = c[k]
        if k=='target' and v is None:
            continue
        if type(v) not in (int,float) or not lo <= v <= hi or (k in ('epochs','hidden','heads','seed','runs') and type(v) is not int):
            raise ValueError('Invalid '+k)
    if c['model']=='GAT' and c['hidden'] % c['heads']:
        raise ValueError('Hidden width must divide evenly across attention heads')
    if c['model']!='GAT' and c['heads']!=1:
        raise ValueError('Only GAT uses attention heads')
    return c


def load(name):
    import numpy as np
    stem = name.lower()
    cache = Path(os.getenv('REPLICA_GRAPH_CACHE',str(Path.home()/'.cache'/'replicaai'/'graphs')))
    cache.mkdir(parents=True, exist_ok=True)
    file = cache/(stem+'.tgz')
    if file.exists():
        raw = file.read_bytes()
    else:
        with urllib.request.urlopen('https://linqs-data.soe.ucsc.edu/public/lbc/'+file.name, timeout=90) as f:
            raw = f.read(16_000_000)
    if digest(raw)!=SHA[name]:
        raise ValueError('Dataset checksum mismatch: '+str(file))
    if not file.exists():
        file.write_bytes(raw)
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as archive:
        def lines(ext):
            return archive.extractfile(stem+'/'+stem+'.'+ext).read().decode().splitlines()
        content, cites = lines('content'), lines('cites')
    ids, labels, vectors = {}, [], []
    for row in content:
        key, *values, label = row.split()
        ids[key] = len(labels)
        labels.append(label)
        vectors.append(np.asarray(values,dtype=np.float32))
    x = np.stack(vectors)
    x /= np.maximum(1, x.sum(1,keepdims=True))
    names = sorted(set(labels))
    y = [names.index(v) for v in labels]
    edges = set()
    missing = 0
    for row in cites:
        a,b = row.split()
        if a not in ids or b not in ids:
            missing += 1
        elif a!=b:
            edges.add(tuple(sorted((ids[a],ids[b]))))
    info = dict(nodes=len(y), features=x.shape[1], classes=names, edges=len(edges),
                missingEndpoints=missing, sha256=SHA[name])
    return x, y, sorted(edges), info


def nodes(y):
    rng = random.Random(SPLIT)
    train, rest = [], []
    for label in sorted(set(y)):
        idx = [i for i,v in enumerate(y) if v==label]
        rng.shuffle(idx)
        train.extend(idx[:20])
        rest.extend(idx[20:])
    rng.shuffle(rest)
    if len(rest)<1500:
        raise ValueError('Not enough labeled nodes')
    return [train, rest[:500], rest[500:1500]]


def links(edges,n):
    rng = random.Random(SPLIT)
    pos = sorted({tuple(sorted((a,b))) for a,b in edges if a!=b})
    rng.shuffle(pos)
    if len(pos)<10 or 2*len(pos)>n*(n-1)//2:
        raise ValueError('Expected a sparse graph')
    used, neg = set(pos), []
    while len(neg)<len(pos):
        pair = tuple(sorted(rng.sample(range(n),2)))
        if pair not in used:
            used.add(pair)
            neg.append(pair)
    k = len(pos)//10
    def partition(data):
        return [data[2*k:], data[:k], data[k:2*k]]
    return partition(pos), partition(neg)


def run(config, folder, replay=None):
    c = validate(config)
    import torch
    import torch_geometric as pyg
    import torch.nn.functional as F
    from torch_geometric.nn import GATConv, GCNConv, SAGEConv
    from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
    from safetensors.torch import save_file, load_file
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    folder.mkdir(exist_ok=True,parents=True)
    if any(folder.iterdir()):
        raise ValueError('Use an empty output directory')
    x, labels, edges, graph = load(c['dataset'])
    x = torch.from_numpy(x)
    link = c['task']=='Link prediction'
    if link:
        pos,neg = links(edges,len(labels))
        message = pos[0]
        groups = [a+b for a,b in zip(pos,neg)]
        targets = [torch.tensor([1.]*len(a)+[0.]*len(a)) for a in pos]
        split = [pos,neg]
    else:
        groups = nodes(labels)
        targets = [torch.tensor([labels[i] for i in g]) for g in groups]
        message,split = edges,groups
    edge = torch.tensor(message,dtype=torch.long).T.contiguous()
    edge = torch.cat([edge,edge.flip(0)],dim=1)
    graph.update(splitSeed=SPLIT,splitSHA256=digest(json.dumps(split).encode()),
                 sizes=list(map(len,groups)),messageEdges=len(message))
    idx = [torch.tensor(g) for g in groups]
    if replay:
        old = json.loads((replay/'graph-result.json').read_bytes())
        if old['schema']!=21 or old['config']!=c or graph!=old['graph']:
            raise ValueError('Graph, split or job mismatch')
    h = c['hidden']
    out = h if link else len(graph['classes'])

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if c['model']=='GAT':
                self.first = GATConv(x.size(1),h//c['heads'],heads=c['heads'],dropout=c['dropout'])
                self.last = GATConv(h,out,heads=1,concat=False,dropout=c['dropout'])
            else:
                conv = GCNConv if c['model']=='GCN' else SAGEConv
                self.first,self.last = conv(x.size(1),h),conv(h,out)

        def forward(self, group):
            z = self.first(x,edge)
            z = F.elu(z) if c['model']=='GAT' else F.relu(z)
            z = self.last(F.dropout(z,p=c['dropout'],training=self.training),edge)
            if link:
                a,b = idx[group].T
                return (z[a]*z[b]).sum(-1)
            return z[idx[group]]

    def evaluate(group):
        net.eval()
        with torch.no_grad():
            preds = net(group)
            preds = preds.sigmoid() if link else preds.argmax(1)
        truth = targets[group].numpy()
        p = preds.numpy()
        if link:
            metrics = dict(auc=float(roc_auc_score(truth,p)), ap=float(average_precision_score(truth,p)))
        else:
            metrics = dict(accuracy=float(accuracy_score(truth,p)), macroF1=float(f1_score(truth,p,average='macro',zero_division=0)))
        return metrics,p.tolist()

    primary = 'auc' if link else 'accuracy'
    trials = []
    for i in range(c['runs']):
        seed = c['seed']+i
        torch.manual_seed(seed)
        net = Net()
        name = f'model-{seed}.safetensors'
        path = folder/name
        if replay:
            t = old['trials'][i]
            raw = (replay/name).read_bytes()
            if digest(raw)!=t['sha256']:
                raise ValueError('Model checksum mismatch')
            path.write_bytes(raw)
            history = t['validation']
        else:
            history = []
            opt = torch.optim.Adam(net.parameters(),lr=c['lr'],weight_decay=c['decay'])
            for epoch in range(c['epochs']):
                net.train()
                opt.zero_grad()
                logits = net(0)
                loss = (F.binary_cross_entropy_with_logits if link else F.cross_entropy)(logits,targets[0])
                loss.backward()
                opt.step()
                val = evaluate(1)[0][primary]
                if not history or val>max(history):
                    save_file({k:v.detach().contiguous().clone() for k,v in net.state_dict().items()},str(path))
                history.append(val)
        net.load_state_dict(load_file(str(path)))
        scores,predictions = evaluate(2)
        trials.append(dict(seed=seed,epoch=history.index(max(history))+1,validation=history,
                           metrics=scores,predictions=predictions,sha256=digest(path.read_bytes())))
        print(c['dataset'],c['task'],c['model'],seed,scores,flush=True)
    means = {k:statistics.mean(t['metrics'][k] for t in trials) for k in scores}
    sd = statistics.stdev(t['metrics'][primary] for t in trials) if len(trials)>1 else None
    result = dict(schema=21, config=c, graph=graph, trials=trials, means=means, std=sd,
                  gap=None if c['target'] is None else means[primary]-c['target'],
                  testIds=groups[2], truth=targets[2].tolist(), mode='replay' if replay else 'train',
                  versions=dict(torch=torch.__version__,pyg=pyg.__version__))
    (folder/'graph-result.json').write_text(json.dumps(result,allow_nan=False),encoding='utf8')
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('job',type=Path,nargs='?')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--replay',type=Path)
    args = parser.parse_args()
    if args.job and args.replay:
        parser.error('Replay reads its own job settings')
    job = json.loads(args.job.read_text(encoding='utf8')) if args.job else JOB
    if args.replay:
        job = json.loads((args.replay/'graph-result.json').read_bytes())['config']
    dest = args.output or Path(tempfile.mkdtemp(prefix='replica21-',dir='.'))
    print(dest,run(job,dest,args.replay)['means'])
