"""ReplicaAI digit transfer experiments. Standalone CPU training and exact replay."""
import argparse
import base64
import bz2
import copy
import gzip
import hashlib
import http.client
import json
import math
from pathlib import Path
import subprocess
import tempfile
import urllib.request
import zipfile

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

USPS = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/"
SOURCES = {
    **{"MNIST/"+k: ("https://ossci-datasets.s3.amazonaws.com/mnist/"+k, v) for k,v in FILES.items()},
    "usps.bz2": (USPS+"usps.bz2","3771e9dd6ba685185f89867b6e249233dd74652389f263963b3b741e994b034f"),
    "usps.t.bz2": (USPS+"usps.t.bz2","a9c0164e797d60142a50604917f0baa604f326e9a689698763793fa5d12ffc4e"),
    "optdigits.zip": ("https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip",
                      "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"),
}
DOMAINS = ("MNIST", "USPS", "Optdigits")
UNLABELED = ("DANN", "CORAL")
TRANSFER = ("Target only", "Frozen", "Fine-tune")
DEFAULT = dict(source="MNIST", target="USPS", method="Compare all", labels=50, epochs=12, seed=42)
N, BATCH, WIDTH, PER_CLASS = 2048, 128, 64, 50


def validate(c):
    if type(c) is not dict or set(c)!=set(DEFAULT):
        raise ValueError("Expected a domain adaptation job")
    choices = dict(source=DOMAINS, target=DOMAINS, epochs=(6,12,24), labels=(0,20,50,100,200),
                   method=("Compare all","Source only",*UNLABELED,*TRANSFER))
    for key, options in choices.items():
        if type(c[key]) is not type(DEFAULT[key]) or c[key] not in options:
            raise ValueError(f"Choose {key} from {options}")
    if c["source"]==c["target"]:
        raise ValueError("Choose two different domains")
    if not c["labels"] and c["method"] in TRANSFER:
        raise ValueError("Supervised transfer needs labeled target examples")
    if type(c["seed"]) is not int or not 0<=c["seed"]<2**31:
        raise ValueError("Expected a nonnegative 31-bit seed")
    return c


def fetch(folder, name):
    url, digest = SOURCES[name]
    path = folder/name
    if path.is_file():
        data = path.read_bytes()
    else:
        print("Downloading",name,flush=True)
        try:
            with urllib.request.urlopen(url,timeout=30) as response:
                data = response.read(20000000)
        except (OSError,http.client.HTTPException):
            # Retry via the system HTTPS client, retaining certificate and digest checks.
            data = subprocess.check_output(["curl","-q","--fail","--silent","--show-error",
                                            "--retry","2","--max-time","90","--proto","=https",url])
    if hashlib.sha256(data).hexdigest()!=digest:
        raise ValueError("Integrity check failed for "+name)
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(data)
    return path


def resize(x, side):
    t = torch.as_tensor(x,dtype=torch.float32).reshape(-1,1,side,side)
    return F.interpolate(t,size=(16,16),mode="bilinear",align_corners=False).flatten(1).round().byte()


def load_data(folder):
    torch.set_num_threads(1)
    files = {name:fetch(folder,name) for name in SOURCES}
    data = {ds:[] for ds in DOMAINS}
    for split, prefix in enumerate(("train","t10k")):
        def idx(kind, offset):
            with gzip.open(files[f"MNIST/{prefix}-{kind}-idx{3 if kind=='images' else 1}-ubyte.gz"]) as f:
                return np.frombuffer(f.read(),dtype=np.uint8,offset=offset).copy()
        data["MNIST"].append((resize(idx("images",16),28),torch.tensor(idx("labels",8)).long()))
        with bz2.open(files[("usps.bz2","usps.t.bz2")[split]]) as f:
            # The pinned LIBSVM files store all 256 pixels in ascending index order.
            rows = np.loadtxt(f,dtype=np.float32,converters={i:lambda v:float(v.split(b":")[1])
                              for i in range(1,257)},encoding="bytes")
        data["USPS"].append((resize((rows[:,1:]+1)*127.5,16),torch.tensor(rows[:,0]).long()-1))
        with zipfile.ZipFile(files["optdigits.zip"]) as z:
            with z.open(("optdigits.tra","optdigits.tes")[split]) as f:
                rows = np.loadtxt(f,delimiter=",",dtype=np.float32)
        data["Optdigits"].append((resize(rows[:,:64]*(255/16),8),torch.tensor(rows[:,64]).long()))
    return data


def sample(x, seed):
    if len(x)<N:
        raise ValueError("Insufficient training images")
    ids = torch.randperm(len(x),generator=torch.Generator().manual_seed(seed))[:N]
    return x[ids].float()/255, ids


def test_set(pair):
    x, y = pair
    ids = torch.cat([torch.where(y==k)[0][:PER_CLASS] for k in range(10)])
    if len(ids)!=10*PER_CLASS:
        raise ValueError("Insufficient test images")
    return x[ids], y[ids]


class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.scale*grad, None


def covariance(z):
    centered = z-z.mean(0)
    return centered.T @ centered/(len(z)-1)


def coral(src, tgt):
    return (covariance(src)-covariance(tgt)).square().mean()/4


def network(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(256,WIDTH),nn.ReLU(),nn.Linear(WIDTH,10))


def adapt(method, sx, sy, tx, seed, epochs):
    """The source-only path never receives target pixels. Neither path sees target labels."""
    model = network(seed)
    params = list(model.parameters())
    if method=="DANN":
        discriminator = nn.Sequential(nn.Linear(WIDTH,32),nn.ReLU(),nn.Linear(32,2))
        params.extend(discriminator.parameters())
        domains = torch.arange(2).repeat_interleave(BATCH)
    opt = torch.optim.Adam(params,lr=.003)
    generator = torch.Generator().manual_seed(seed+1)
    steps = len(sx)//BATCH
    for epoch in range(epochs):
        s, t = [torch.randperm(len(sx),generator=generator).split(BATCH) for _ in range(2)]
        for step,(i,j) in enumerate(zip(s,t)):
            opt.zero_grad()
            a = model[:2](sx[i])
            loss = F.cross_entropy(model[2](a),sy[i])
            if method in UNLABELED:
                b = model[:2](tx[j])
                if method=="DANN":
                    progress = (epoch*steps+step)/max(1,epochs*steps-1)
                    scale = .3*math.tanh(5*progress)
                    z = Reverse.apply(torch.cat((a,b)),scale)
                    loss = loss+F.cross_entropy(discriminator(z),domains)
                else:
                    loss = loss+10*coral(a,b)
            loss.backward()
            opt.step()
    return model.eval()


def transfer(method, source, x, y, seed):
    model = network(seed) if method=="Target only" else copy.deepcopy(source)
    if method=="Frozen":
        model[0].requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(),lr=.003)
    for _ in range(60):
        opt.zero_grad()
        F.cross_entropy(model(x),y).backward()
        opt.step()
    return model.eval()


def pack(t):
    a = t.detach().contiguous().numpy()
    return base64.b64encode(a.astype(a.dtype.newbyteorder("<"),copy=False).tobytes()).decode("ascii")


@torch.no_grad()
def evaluate(model, tests):
    metrics, features = {}, {}
    for name,(x,y) in tests.items():
        z = model[:2](x.float()/255)
        features[name] = z
        predicted = model[2](z).argmax(1)
        metrics[name] = dict(correct=int((predicted==y).sum()),predictions=pack(predicted.byte()))
    a, b = features["source"],features["target"]
    return dict(metrics=metrics,weights=[pack(p) for p in model.parameters()],
                coral=float(coral(a,b)),mean_gap=float((a.mean(0)-b.mean(0)).norm()))


def run(c, data, out=None, replay=None):
    validate(c)
    torch.set_num_threads(1)
    src, tgt, seed, method = (c[k] for k in ("source","target","seed","method"))
    sx, ids = sample(data[src][0][0],seed)
    sy = data[src][0][1][ids]
    models = {"Source only":adapt("Source only",sx,sy,None,seed,c["epochs"])}
    if method!="Source only":
        tx, target_ids = sample(data[tgt][0][0],seed)
    for name in UNLABELED:
        if method in (name,"Compare all"):
            models[name] = adapt(name,sx,sy,tx,seed,c["epochs"])
    target_counts = [0]*10
    if c["labels"] and method in (*TRANSFER,"Compare all"):
        # Only the supervised controls request target labels.
        k = c["labels"]
        ty = data[tgt][0][1][target_ids[:k]]
        target_counts = torch.bincount(ty,minlength=10).tolist()
        for name in TRANSFER:
            if name in ("Target only",method) or method=="Compare all":
                models[name] = transfer(name,models["Source only"],tx[:k],ty,seed)
    held = next(ds for ds in DOMAINS if ds not in (src,tgt))
    tests = {role:test_set(data[ds][1]) for role,ds in
             (("source",src),("target",tgt),("unseen",held))}
    report = dict(schema=37,config=c,unseen=held,target_counts=target_counts,
                  images={role:pack(x) for role,(x,_) in tests.items()},
                  runs={name:evaluate(net,tests) for name,net in models.items()})
    if replay:
        if report!=json.loads((replay/"domain-result.json").read_bytes()):
            raise ValueError("Domain adaptation replay mismatch")
    elif out:
        out.mkdir(parents=True,exist_ok=False)
        (out/"domain-job.json").write_text(json.dumps(c,indent=2))
        (out/"domain-result.json").write_text(json.dumps(report,allow_nan=False,separators=(",",":")))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if JOB is None:
        parser.add_argument("job",type=Path)
    parser.add_argument("--data",type=Path,default=Path(".domain-data"))
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--output",type=Path)
    dest.add_argument("--replay",type=Path)
    args = parser.parse_args()
    c = validate(JOB if JOB is not None else json.loads(args.job.read_text(encoding="utf-8-sig")))
    out = args.output
    if not out and not args.replay:
        out = Path(tempfile.mkdtemp(prefix="replica37-",dir="."))/"results"
    report = run(c,load_data(args.data),out,args.replay)
    print(c["source"],"to",c["target"],"unseen",report["unseen"])
    for name,row in report["runs"].items():
        print(name,"target labels",c["labels"] if name in TRANSFER else 0,
              *(f"{key} {v['correct']/500:.1%}" for key,v in row["metrics"].items()),
              "CORAL",format(row["coral"],".5g"))
    print("Verified" if args.replay else "Saved",args.replay or out)


if __name__=="__main__":
    main()
