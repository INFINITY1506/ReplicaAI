"""Pool-based active learning with matched annotation budgets on CPU."""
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

METHODS = ("Entropy", "Margin", "Least confidence", "Committee", "Diversity", "Hybrid")
DEFAULT = dict(dataset="MNIST", method="Compare all", initial=50, batch=25,
               rounds=10, committee=3, seed=42)
POOL, WIDTH, STEPS = 2048, 96, 60


def validate(c):
    if type(c) is not dict or set(c) != set(DEFAULT):
        raise ValueError("Invalid active learning job")
    choices = dict(dataset=tuple(SOURCES), method=("Compare all","Random",*METHODS),
                   initial=(10,25,50,100), batch=(10,25,50), rounds=(2,5,10,15), committee=(3,5))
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


def pack(t):
    a = t.detach().contiguous().numpy()
    return base64.b64encode(a.astype(a.dtype.newbyteorder("<"),copy=False).tobytes()).decode("ascii")


def prepare(data, c):
    x, y, xt, yt = data
    # The first initial positions are labeled. Neither split nor order consults pool labels.
    ids = np.random.default_rng(c["seed"]).permutation(len(x))[:POOL]
    test = [np.flatnonzero(yt==i)[:100] for i in range(10)]
    if len(ids)!=POOL or any(len(row)!=100 for row in test):
        raise ValueError("Insufficient images")
    def pixels(images):
        a = images.reshape(-1,14,2,14,2).mean((2,4)).astype(np.uint8)
        return torch.from_numpy(a).flatten(1).float()/255
    def reveal(indices):
        return torch.tensor(y[ids[indices.numpy()]],dtype=torch.long)
    test_ids = np.concatenate(test)
    return pixels(x[ids]), reveal, pixels(xt[test_ids]), torch.tensor(yt[test_ids],dtype=torch.long)


class Oracle:
    """Charge one annotation per new item, including the initial seed set."""
    def __init__(self, reveal, budget):
        self.reveal = reveal
        self.budget = budget
        self.seen = set()

    def ask(self, ids):
        group = set(ids.tolist())
        if (not group or len(group)!=len(ids) or min(group)<0 or max(group)>=POOL or group & self.seen
                or len(group)+len(self.seen)>self.budget):
            raise ValueError("Invalid or repeated query, or budget exceeded")
        labels = self.reveal(ids)
        self.seen.update(group)
        return labels


def train(x, y, seed):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(196,WIDTH), nn.ReLU(), nn.Linear(WIDTH,10))
    optimizer = torch.optim.Adam(model.parameters(),lr=.01,weight_decay=.0001)
    for _ in range(STEPS):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x),y)
        loss.backward()
        optimizer.step()
    return model.eval().requires_grad_(False)


def entropy(p):
    return -(p*p.clamp_min(1e-12).log()).sum(-1)


def score(method, probs):
    p = probs[0]
    if method in ("Entropy","Hybrid"):
        return entropy(p)
    if method=="Least confidence":
        return 1-p.max(1).values
    if method=="Margin":
        top = p.topk(2,dim=1).values
        return 1-(top[:,0]-top[:,1])
    if method=="Committee":
        return (entropy(probs.mean(0))-entropy(probs).mean(0)).clamp_min(0)
    raise ValueError("Unknown uncertainty score")


def farthest(features, known, candidates, batch):
    """Greedy k-center, including each new choice as a center in the same batch."""
    z = F.normalize(features,dim=1)
    x = z[candidates]
    gaps = torch.cdist(x,z[known]).amin(1)
    order, distances = [], []
    for _ in range(batch):
        i = int(gaps.argmax())
        order.append(i)
        distances.append(float(gaps[i]))
        gaps = torch.minimum(gaps,(x-x[i]).norm(dim=1))
        gaps[i] = -1
    return candidates[order], distances


def acquire(method, known, available, probabilities, features, batch, priorities):
    # This function never receives the oracle, hidden labels or test set.
    if method=="Random":
        return available[priorities[available].argsort()[:batch]], [None]*batch
    if method=="Diversity":
        return farthest(features,known,available,batch)
    scores = score(method,probabilities[:,available])
    ranking = scores.argsort(descending=True,stable=True)
    if method=="Hybrid":
        return farthest(features,known,available[ranking[:4*batch]],batch)
    take = ranking[:batch]
    return available[take], scores[take].tolist()


def trajectory(method, c, pool, reveal):
    count = c["initial"]+c["rounds"]*c["batch"]
    oracle = Oracle(reveal,count)
    rng = torch.Generator().manual_seed(c["seed"]+8000)
    priorities = torch.randperm(len(pool),generator=rng)
    known = torch.arange(c["initial"])
    labels = oracle.ask(known)
    records, snapshots = [], []
    for step in range(c["rounds"]+1):
        # Match primary initialization at equal cost, including across batch sizes.
        seed = c["seed"]+len(known)*10
        model = train(pool[known], labels, seed)
        snapshots.append(model)
        rec = dict(labels=len(known),counts=torch.bincount(labels,minlength=10).tolist(),queries=[])
        records.append(rec)
        if step==c["rounds"]:
            break
        available = torch.ones(len(pool),dtype=torch.bool)
        available[known] = False
        available = torch.where(available)[0]
        members = [model]
        if method=="Committee":
            for j in range(1,c["committee"]):
                members.append(train(pool[known], labels, seed+j))
        probs = torch.stack([net(pool).softmax(1) for net in members])
        chosen,scores = acquire(method,known,available,probs,model[:2](pool),c["batch"],priorities)
        # A single reveal follows the complete batch selection.
        answers = oracle.ask(chosen)
        for idx,value,true in zip(chosen.tolist(),scores,answers.tolist()):
            pred = probs[:,idx]
            rec["queries"].append(dict(id=idx,score=value,truth=true,votes=pred.argmax(1).tolist(),
                                       confidence=float(pred[0].max()),entropy=float(entropy(pred[0]))))
        known = torch.cat([known,chosen])
        labels = torch.cat([labels,answers])
    return records,snapshots


def area(history):
    # Normalized trapezoidal area, fraction correct averaged over the annotation interval.
    total = sum((b["labels"]-a["labels"])*(a["correct"]+b["correct"]) for a,b in zip(history,history[1:]))
    return total/(2000*(history[-1]["labels"]-history[0]["labels"]))


def run(c, data, out=None, replay=None):
    validate(c)
    torch.set_num_threads(1)
    pool,reveal,test,truth = data
    names = METHODS if c["method"]=="Compare all" else (() if c["method"]=="Random" else (c["method"],))
    report = dict(schema=36,config=c,runs={},images={})
    for name in ("Random",*names):
        records,snapshots = trajectory(name,c,pool,reveal)
        # Score after collecting the complete trajectory, with no test-driven stopping.
        for h,net in zip(records,snapshots):
            predicted = net(test).argmax(1)
            h["correct"] = int((predicted==truth).sum())
            for q in h["queries"]:
                i = q["id"]
                if str(i) not in report["images"]:
                    report["images"][str(i)] = pack((pool[i]*255).round().byte())
        confusion = torch.bincount(10*truth+predicted,minlength=100).reshape(10,10)
        report["runs"][name] = dict(history=records,area=area(records),confusion=confusion.tolist(),
                                    weights=[pack(p) for p in snapshots[-1].parameters()])
    if replay:
        if report!=json.loads((replay/"active-result.json").read_bytes()):
            raise ValueError("Acquisition replay mismatch")
    else:
        out.mkdir(parents=True,exist_ok=False)
        (out/"active-job.json").write_text(json.dumps(c,indent=2))
        (out/"active-result.json").write_text(json.dumps(report,allow_nan=False,separators=(",",":")))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if JOB is None:
        parser.add_argument("job",type=Path)
    parser.add_argument("--data",type=Path,default=Path(".active-data"))
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--output",type=Path)
    dest.add_argument("--replay",type=Path)
    args = parser.parse_args()
    c = validate(JOB if JOB is not None else json.loads(args.job.read_text(encoding="utf-8-sig")))
    out = args.output
    if not out and not args.replay:
        out = Path(tempfile.mkdtemp(prefix="replica36-",dir="."))/"results"
    data = prepare(load_images(args.data,c["dataset"]),c)
    report = run(c,data,out,args.replay)
    for name, row in report["runs"].items():
        h = row["history"]
        print(name, "final",f"{h[-1]['correct']/1000:.2%}", "mean over budget",f"{row['area']:.2%}",
              "first cost at 75%",next((v["labels"] for v in h if v["correct"]>=750),"unreached"))
    print("Verified" if args.replay else "Saved",args.replay or out)


if __name__ == "__main__":
    main()
