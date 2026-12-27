"""Limited-label learning on two public image benchmarks. Run with Python 3.12 on CPU."""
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

METHODS = ("FixMatch", "Mean Teacher", "Pseudo-label", "Consistency")
HARD = ("FixMatch", "Pseudo-label")
THRESHOLDS = (.5, .7, .8, .9, .95, .99)
DEFAULT = dict(dataset="MNIST", method="Compare all", labels=10, epochs=8,
               threshold=.95, decay=.99, weight=1, seed=42)
POOL, LABELED_BATCH, UNLABELED_BATCH, GALLERY = 4096, 32, 64, 100


def validate(c):
    if type(c) is not dict or set(c) != set(DEFAULT):
        raise ValueError("Invalid semi-supervised job")
    choices = dict(dataset=tuple(SOURCES), method=(*METHODS, "Compare all", "Supervised"),
                   labels=(1,5,10,20,50,100), epochs=(1,4,8,16), threshold=THRESHOLDS,
                   decay=(.9,.99,.999), weight=(.25,.5,1,2))
    for k, values in choices.items():
        if type(c[k]) is bool or c[k] not in values or k in ("labels","epochs") and type(c[k]) is not int:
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


def split(y, yt, c):
    # Choose the unlabeled pool without consulting labels, then nest the labeled subsets.
    order = np.random.default_rng(c["seed"]).permutation(len(y))
    pool, rest = order[:POOL], order[POOL:]
    labeled = [rest[y[rest]==i][:c["labels"]] for i in range(10)]
    test = [np.flatnonzero(yt==i)[:100] for i in range(10)]
    if any(len(ids)!=c["labels"] for ids in labeled) or any(len(ids)!=100 for ids in test):
        raise ValueError("Insufficient images")
    return np.concatenate(labeled), pool, np.concatenate(test)


def prepare(data, c):
    x, y, xt, yt = data
    lab, pool, test = split(y, yt, c)
    def images(raw, ids):
        a = raw[ids].reshape(-1,14,2,14,2).mean((2,4)).astype(np.uint8)
        return torch.from_numpy(a).float()/255
    def targets(raw, ids):
        return torch.tensor(raw[ids],dtype=torch.long)
    training = images(x,lab), targets(y,lab), images(x,pool)
    audit = targets(y,pool), images(xt,test), targets(yt,test)
    return training, audit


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


def pack(t):
    a = t.detach().contiguous().numpy()
    return base64.b64encode(a.astype(a.dtype.newbyteorder("<"),copy=False).tobytes()).decode("ascii")


def network():
    return nn.Sequential(nn.Flatten(), nn.Linear(196,128), nn.ReLU(), nn.Linear(128,10))


@torch.no_grad()
def ema(teacher, student, decay):
    for t,s in zip(teacher.parameters(),student.parameters()):
        t.lerp_(s,1-decay)


def hard_loss(target, logits, threshold):
    conf, labels = target.detach().max(1)
    losses = F.cross_entropy(logits,labels,reduction="none")
    return (losses*(conf>=threshold)).mean()


def consistency(a,b):
    return (a-b).square().sum(1).mean()


def unlabeled_loss(method, student, teacher, x, gen, threshold):
    if method == "Pseudo-label":
        # A clean prediction teaches a lightly perturbed copy.
        with torch.no_grad():
            target = student(x).softmax(1)
        logits = student(augment(x,"Light",gen))
    else:
        first = augment(x,"Light",gen)
        second = augment(x,"Strong" if method=="FixMatch" else "Light",gen)
        logits = student(second)
        if method=="Consistency":
            first_probs = student(first).softmax(1)
            return consistency(first_probs,logits.softmax(1)), first_probs.detach()
        with torch.no_grad():
            target = (teacher if method=="Mean Teacher" else student)(first).softmax(1)
        if method=="Mean Teacher":
            return consistency(target,logits.softmax(1)), target
    return hard_loss(target,logits,threshold), target


def train(method, c, labeled, labels, pool):
    """Hidden pool labels and the entire test set are absent from this interface."""
    if method not in (*METHODS,"Supervised"):
        raise ValueError("Unknown method")
    torch.manual_seed(c["seed"])
    student = network()
    teacher = copy.deepcopy(student).eval().requires_grad_(False) if method=="Mean Teacher" else None
    optimizer = torch.optim.Adam(student.parameters(),lr=.003)
    # Independent streams keep labeled updates matched across methods.
    lab_gen, order_gen, view_gen = [torch.Generator().manual_seed(c["seed"]+i) for i in (1,2,3)]
    snapshots = []
    for _ in range(c["epochs"]):
        targets = None if method=="Supervised" else torch.empty(len(pool),10)
        sup_sum = unsup_sum = 0.
        for ids in torch.randperm(len(pool),generator=order_gen).split(UNLABELED_BATCH):
            idx = torch.randint(len(labels),(LABELED_BATCH,),generator=lab_gen)
            optimizer.zero_grad()
            supervised = F.cross_entropy(student(augment(labeled[idx],"Light",lab_gen)),labels[idx])
            loss = supervised
            if targets is not None:
                extra,probs = unlabeled_loss(method,student,teacher,pool[ids],view_gen,c["threshold"])
                targets[ids] = probs
                loss = supervised + c["weight"]*extra
                unsup_sum += extra.item()
            loss.backward()
            optimizer.step()
            if teacher is not None:
                ema(teacher,student,c["decay"])
            sup_sum += supervised.item()
        steps = len(pool)//UNLABELED_BATCH
        snapshot = copy.deepcopy(teacher if teacher is not None else student).eval().requires_grad_(False)
        snapshots.append((snapshot,targets,sup_sum/steps,unsup_sum/steps))
    return snapshots


def audit_targets(scores, hidden):
    confidence, predicted = scores.max(1)
    correct = predicted==hidden
    return [[int((confidence>=t).sum()),int(((confidence>=t)&correct).sum())] for t in THRESHOLDS]


@torch.no_grad()
def evaluate(snapshots, method, audit, gallery):
    hidden, test, truth = audit
    history = []
    for epoch, (model,scores,sup,extra) in enumerate(snapshots,1):
        prediction = model(test).argmax(1)
        cuts = audit_targets(scores,hidden) if method in HARD else []
        history.append(dict(epoch=epoch,correct=int((prediction==truth).sum()),
                            supervised=sup,unsupervised=extra,cuts=cuts))
    confusion = torch.bincount(10*truth+prediction,minlength=100).reshape(10,10)
    return dict(history=history, confusion=confusion.tolist(),
                weights=[pack(p) for p in model.parameters()],
                predictions=[model(x).argmax(1).tolist() for x in gallery])


def run(c, data, out=None, replay=None):
    validate(c)
    torch.set_num_threads(1)
    training,audit = data
    pool = training[2]
    gen = torch.Generator().manual_seed(c["seed"]+4)
    views = [pool[:GALLERY]]
    for strength in ("Light","Strong"):
        views.append((augment(views[0],strength,gen)*255).round()/255)
    report = dict(schema=35,config=c,images=[pack((x*255).round().byte()) for x in views],
                  truth=audit[0][:GALLERY].tolist(),runs={})
    names = METHODS if c["method"]=="Compare all" else (() if c["method"]=="Supervised" else (c["method"],))
    for method in ("Supervised",*names):
        snapshots = train(method,c,*training)
        report["runs"][method] = evaluate(snapshots,method,audit,views)
    if replay:
        saved = json.loads((replay/"semi-result.json").read_bytes())
        if report!=saved:
            raise ValueError("Retraining mismatch")
    else:
        out.mkdir(parents=True,exist_ok=False)
        (out/"semi-job.json").write_text(json.dumps(c,indent=2))
        (out/"semi-result.json").write_text(json.dumps(report,allow_nan=False,separators=(",",":")))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if JOB is None:
        parser.add_argument("job",type=Path)
    parser.add_argument("--data",type=Path,default=Path(".semi-data"))
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--output",type=Path)
    dest.add_argument("--replay",type=Path)
    args = parser.parse_args()
    c = validate(JOB if JOB is not None else json.loads(args.job.read_text(encoding="utf-8-sig")))
    out = args.output
    if not out and not args.replay:
        out = Path(tempfile.mkdtemp(prefix="replica35-",dir="."))/"results"
    data = prepare(load_images(args.data,c["dataset"]),c)
    report = run(c,data,out,args.replay)
    for name, row in report["runs"].items():
        last = row["history"][-1]
        print(name,f"{last['correct']/1000:.2%}",end=" ")
        if last["cuts"]:
            used,right = last["cuts"][THRESHOLDS.index(c["threshold"])]
            print(f"{used}/{POOL} accepted, {used-right} wrong")
        else:
            print()
    print("Verified" if args.replay else "Saved",args.replay or out)


if __name__ == "__main__":
    main()
