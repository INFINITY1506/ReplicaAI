"""CPU self-supervised representation learning and frozen linear evaluation."""
import copy
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import urllib.request

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

JOB = None
FILES = {
    'train-images-idx3-ubyte.gz':'440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609',
    'train-labels-idx1-ubyte.gz':'3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c',
    't10k-images-idx3-ubyte.gz':'8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6',
    't10k-labels-idx1-ubyte.gz':'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6'
}
FASHION = dict(zip(FILES, (
    "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5")))
SOURCES = {
    "MNIST": ("https://ossci-datasets.s3.amazonaws.com/mnist/", FILES),
    "Fashion-MNIST": ("https://storage.googleapis.com/tensorflow/tf-keras-datasets/", FASHION),
}

METHODS = ("SimCLR", "MoCo", "BYOL")
DEFAULT = dict(dataset="MNIST", method="Compare all", augmentation="Strong", epochs=8,
               batch=128, temperature=.2, momentum=.99, queue=1024, seed=42)
BUDGETS = (10, 100)
TRAIN_SIZE, TEST_PER_CLASS, GALLERY = 8192, 100, 12


def validate(c):
    if type(c) is not dict or set(c) != set(DEFAULT):
        raise ValueError("Invalid self-supervised job")
    choices = dict(dataset=tuple(SOURCES), method=(*METHODS, "Compare all"), augmentation=("Light", "Strong"),
                   epochs=(1, 4, 8, 16), batch=(64, 128, 256), temperature=(.07, .1, .2, .5),
                   momentum=(.9, .99, .999), queue=(256, 1024, 4096))
    for k, values in choices.items():
        if type(c[k]) is not type(DEFAULT[k]) or c[k] not in values:
            raise ValueError(f"Choose {k} from {values}")
    if type(c["seed"]) is not int or not 0 <= c["seed"] < 2**31:
        raise ValueError("Expected a nonnegative 31-bit seed")
    return c


def load_images(folder, dataset):
    base, files = SOURCES[dataset]
    directory = folder/dataset
    directory.mkdir(parents=True, exist_ok=True)
    result = []
    for name, digest in files.items():
        path = directory/name
        if path.is_file():
            data = path.read_bytes()
        else:
            with urllib.request.urlopen(base+name, timeout=90) as f:
                data = f.read(30000000)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Dataset integrity check failed for " + name)
        if not path.exists():
            path.write_bytes(data)
        image = "images" in name
        a = np.frombuffer(gzip.decompress(data), dtype=np.uint8, offset=16 if image else 8)
        result.append(a.reshape(-1, 28, 28) if image else a)
    return result


def split(y, yt, seed, size=TRAIN_SIZE):
    order = np.random.default_rng(seed).permutation(len(y))
    reserved = order[size:]
    probe = [reserved[y[reserved] == i][:max(BUDGETS)] for i in range(10)]
    test = [np.flatnonzero(yt == i)[:TEST_PER_CLASS] for i in range(10)]
    if len(order) < size or min(map(len, probe)) < max(BUDGETS) or min(map(len, test)) < TEST_PER_CLASS:
        raise ValueError("Insufficient images for the split")
    return order[:size], np.stack(probe), np.stack(test)


def prepare(data, seed, size=TRAIN_SIZE):
    x, y, xt, yt = data
    pre, probe, test = split(y, yt, seed, size)
    def images(raw, ids):
        a = raw[ids.flatten()].reshape(-1, 14, 2, 14, 2).mean((2, 4)).astype(np.uint8)
        return torch.from_numpy(a).float()/255
    return images(x, pre), images(x, probe), images(xt, test)


def augment(x, strength, gen):
    n = len(x)
    def rand():
        return torch.rand((n,1,1), generator=gen)
    axis = torch.arange(14)
    rows, cols = axis.view(1,14,1), axis.view(1,1,14)
    radius = 2 if strength == "Strong" else 1
    def offset():
        return torch.randint(-radius, radius+1, (n,1,1), generator=gen)
    a, b = rows+offset(), cols+offset()
    view = x[torch.arange(n)[:,None,None], a.clamp(0,13), b.clamp(0,13)]
    view = view * ((a>=0)&(a<14)&(b>=0)&(b<14))
    if strength == "Strong":
        erase = ((rows-(rand()*14).floor()).abs()<=1)&((cols-(rand()*14).floor()).abs()<=1)
        view = view.masked_fill(erase, 0)
    noise = torch.randn(x.shape, generator=gen)
    return (view*(.75+.5*rand())+noise*(.08 if strength=="Strong" else .03)).clamp(0,1)


def head():
    return nn.Sequential(nn.Linear(32,64, bias=False), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64,32))


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(196,128, bias=False), nn.BatchNorm1d(128),
                                     nn.ReLU(), nn.Linear(128,64, bias=False), nn.BatchNorm1d(64), nn.ReLU())
        self.projector = nn.Sequential(nn.Linear(64,64, bias=False), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64,32))

    def forward(self, x):
        return self.projector(self.encoder(x))


def ntxent(z, temperature):
    z = F.normalize(z, dim=1)
    i = torch.arange(len(z))
    scores = (z@z.T)/temperature
    return F.cross_entropy(scores.fill_diagonal_(-torch.inf), (i+len(z)//2)%len(z))


def contrast(q, k, queue, temperature):
    positive = (q*k.detach()).sum(1, keepdim=True)
    scores = torch.cat([positive, q@queue.detach().T], 1)/temperature
    return F.cross_entropy(scores, torch.zeros(len(q), dtype=torch.long))


def byol_loss(pred, target):
    a, b = pred.chunk(2)
    t, u = target.detach().chunk(2)
    return 2-F.cosine_similarity(a,u).mean()-F.cosine_similarity(b,t).mean()


@torch.no_grad()
def update_target(target, net, momentum):
    for dst, src in zip(target.parameters(), net.parameters()):
        dst.lerp_(src, 1-momentum)


def pretrain(method, images, c):
    """This interface has no labels. The batch and augmentation streams match across methods."""
    torch.manual_seed(c["seed"])
    net = Network()
    if method == "Random":
        return net.encoder.eval(), []
    if method not in METHODS:
        raise ValueError("Unknown method")
    params = list(net.parameters())
    if method in ("MoCo","BYOL"):
        target = copy.deepcopy(net).requires_grad_(False)
    if method == "BYOL":
        predictor = head()
        params += list(predictor.parameters())
    if method == "MoCo":
        queue = F.normalize(torch.randn(c["queue"],32), dim=1)
    gen = torch.Generator().manual_seed(c["seed"]+1)
    optimizer = torch.optim.Adam(params, lr=.001)
    losses = []
    for _ in range(c["epochs"]):
        total = 0.
        for idx in torch.randperm(len(images), generator=gen).split(c["batch"]):
            x = images[idx]
            a, b = (augment(x,c["augmentation"],gen) for _ in range(2))
            optimizer.zero_grad()
            if method == "SimCLR":
                loss = ntxent(net(torch.cat([a,b])), c["temperature"])
            elif method == "MoCo":
                q = F.normalize(net(a),dim=1)
                with torch.no_grad():
                    k = F.normalize(target(b),dim=1)
                loss = contrast(q,k,queue,c["temperature"])
            else:
                both = torch.cat([a,b])
                with torch.no_grad():
                    keys = target(both)
                loss = byol_loss(predictor(net(both)),keys)
            loss.backward()
            optimizer.step()
            if method in ("MoCo","BYOL"):
                update_target(target,net,c["momentum"])
            if method == "MoCo":
                queue = torch.cat([queue[len(k):],k])
            total += loss.item()*len(x)
        losses.append(total/len(images))
    return net.encoder.eval(), losses


def pack(t):
    a = t.detach().contiguous().numpy()
    return base64.b64encode(a.astype(a.dtype.newbyteorder("<"),copy=False).tobytes()).decode("ascii")


def unpack(s, shape):
    v = np.frombuffer(base64.b64decode(s,validate=True),"<f4").copy().reshape(shape)
    if not np.isfinite(v).all():
        raise ValueError("Invalid checkpoint")
    return torch.from_numpy(v)


@torch.no_grad()
def freeze(encoder):
    # Fold evaluation-mode BatchNorm into each affine layer for portable inference.
    encoder.eval().requires_grad_(False)
    weights = []
    for i in (1,4):
        layer, bn = encoder[i:i+2]
        scale = bn.weight / torch.sqrt(bn.running_var+bn.eps)
        weights.extend([layer.weight*scale[:,None], bn.bias-bn.running_mean*scale])
    return weights


def encode(x, weights):
    a,b,w,v = weights
    return F.relu(F.linear(F.relu(F.linear(x.flatten(1),a,b)),w,v))


def fit(features, budget):
    # Statistics and weights come exclusively from this labeled training subset.
    x = features.detach().reshape(10,-1,64)[:,:budget].reshape(-1,64)
    labels = torch.arange(10).repeat_interleave(budget)
    mean, sd = x.mean(0), x.std(0,unbiased=False).clamp_min(.01)
    z = (x-mean)/sd
    w = torch.zeros(10,64,requires_grad=True)
    b = torch.zeros(10,requires_grad=True)
    optim = torch.optim.Adam([w,b],lr=.05)
    for _ in range(120):
        optim.zero_grad()
        loss = F.cross_entropy(F.linear(z,w,b), labels)+.001*w.square().sum()
        loss.backward()
        optim.step()
    w = w.detach()/sd
    return w, b.detach()-w@mean


def evaluate(test, weights, probes):
    features = encode(test,weights)
    normalized = F.normalize(features,dim=1)
    centered = features-features.mean(0)
    spectrum = torch.linalg.eigvalsh(centered.T@centered).clamp_min(0)
    p = spectrum/spectrum.sum().clamp_min(1e-12)
    rank = torch.exp(-(p*p.clamp_min(1e-12).log()).sum()).item() if spectrum.sum() else 0.
    labels = torch.arange(10).repeat_interleave(TEST_PER_CLASS)
    views = augment(test,"Strong",torch.Generator().manual_seed(3400))
    alignment = (normalized*F.normalize(encode(views,weights),dim=1)).sum(1).mean().item()
    result = []
    for budget, (w,b) in zip(BUDGETS,probes):
        pred = F.linear(features,w,b).argmax(1)
        confusion = torch.bincount(10*labels+pred,minlength=100).reshape(10,10)
        result.append(dict(budget=budget, correct=int((pred==labels).sum()), confusion=confusion.tolist(),
                           gallery=pred.reshape(10,-1)[:,:GALLERY].flatten().tolist(), linear=[pack(w),pack(b)]))
    return dict(encoder=list(map(pack,weights)), rank=rank, alignment=alignment, probes=result)


def run(c, data, out=None, replay=None):
    validate(c)
    torch.set_num_threads(1)
    images, probe, test = data
    names = ("Random",)+ (METHODS if c["method"]=="Compare all" else (c["method"],))
    gallery = test.reshape(10,-1,14,14)[:,:GALLERY]
    report = dict(schema=34, config=c, gallery=pack((gallery*255).byte()), runs={})
    if replay:
        saved = json.loads((replay/"ssl-result.json").read_bytes())
        if saved["config"]!=c or set(saved["runs"])!=set(names):
            raise ValueError("Configuration mismatch")
    for name in names:
        if replay:
            item = saved["runs"][name]
            weights = [unpack(v,shape) for v,shape in zip(item["encoder"],[(128,196),(128,),(64,128),(64,)],strict=True)]
            history = item["loss"]
            if len(history)!=(0 if name=="Random" else c["epochs"]) or not np.isfinite(history).all():
                raise ValueError("Invalid loss history")
        else:
            encoder, history = pretrain(name, images, c)
            weights = freeze(encoder)
        features = encode(probe,weights)
        probes = [fit(features,k) for k in BUDGETS]
        report["runs"][name] = dict(loss=history, **evaluate(test,weights,probes))
    if replay:
        if saved!=report:
            raise ValueError("Frozen linear evaluation mismatch")
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out/"ssl-job.json").write_text(json.dumps(c,indent=2))
        (out/"ssl-result.json").write_text(json.dumps(report,allow_nan=False,separators=(",",":")))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if JOB is None:
        parser.add_argument("job",type=Path)
    parser.add_argument("--data",type=Path,default=Path(".ssl-data"))
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--output",type=Path)
    dest.add_argument("--replay",type=Path)
    args = parser.parse_args()
    c = validate(JOB if JOB is not None else json.loads(args.job.read_text(encoding="utf-8-sig")))
    out = args.output
    if not out and not args.replay:
        out = Path(tempfile.mkdtemp(prefix="replica34-",dir="."))/"results"
    data = prepare(load_images(args.data,c["dataset"]),c["seed"])
    report = run(c,data,out,args.replay)
    for name, row in report["runs"].items():
        print(name,*(f"{p['budget']} per class {p['correct']/1000:.2%}" for p in row["probes"]))
    print("Verified" if args.replay else "Saved",args.replay or out)


if __name__ == "__main__":
    main()
