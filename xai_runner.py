"""Image explanations and exact deletion checks on CPU."""
import argparse
import base64
import gzip
import hashlib
import json
import math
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

METHODS = ("SHAP", "LIME", "Grad-CAM", "Integrated Gradients")
DEFAULT = dict(dataset="MNIST", method="Compare all", baseline="Black", epochs=6, steps=64, seed=42)
N, TEST_PER_CLASS, EXPLAIN_PER_CLASS = 4096, 100, 5
BITS = torch.arange(512)[:,None].bitwise_and(1 << torch.arange(9)).bool()
SIZE = BITS.sum(1)
REGION = torch.arange(9).view(3,3).repeat_interleave(6,0).repeat_interleave(6,1)


def validate(c):
    if type(c) is not dict or set(c)!=set(DEFAULT):
        raise ValueError("Invalid explanation job")
    options = dict(dataset=tuple(SOURCES), method=("Compare all",*METHODS), baseline=("Black","Mean"),
                   epochs=(3,6,12), steps=(16,32,64,128,256))
    for key,choices in options.items():
        if type(c[key]) is not type(DEFAULT[key]) or c[key] not in choices:
            raise ValueError(f"Choose {key} from {choices}")
    if type(c["seed"]) is not int or not 0<=c["seed"]<2**31:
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
            print("Downloading",name,flush=True)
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


def prepare(data,seed):
    x,y,xt,yt = data
    ids = np.random.default_rng(seed).permutation(len(x))[:N]
    test = [np.flatnonzero(yt==k)[:TEST_PER_CLASS] for k in range(10)]
    if len(ids)!=N or any(len(row)!=TEST_PER_CLASS for row in test):
        raise ValueError("Insufficient images")
    def resize(images):
        pixels = torch.from_numpy(images).unsqueeze(1).float()
        return F.interpolate(pixels,size=(18,18),mode="bilinear",align_corners=False).round().byte()
    test_ids = np.concatenate(test)
    return resize(x[ids]), torch.tensor(y[ids]).long(), resize(xt[test_ids]), test_ids


def network(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Conv2d(1,8,3,padding=1),nn.ReLU(),nn.AvgPool2d(2),
                         nn.Conv2d(8,16,3,padding=1),nn.ReLU(),nn.AvgPool2d(3),
                         nn.Flatten(),nn.Linear(16*3*3,10))


def train(images,labels,c):
    model = network(c["seed"])
    generator = torch.Generator().manual_seed(c["seed"]+1)
    opt = torch.optim.Adam(model.parameters(),lr=.003)
    for _ in range(c["epochs"]):
        for ids in torch.randperm(len(images),generator=generator).split(128):
            opt.zero_grad()
            loss = F.cross_entropy(model(images[ids].float()/255),labels[ids])
            loss.backward()
            opt.step()
    return model.eval().requires_grad_(False)


def shap(y):
    """Exact Shapley values for the nine-region game, bit 1 means visible."""
    values = []
    weights = torch.tensor([1/(9*math.comb(8,k)) for k in range(9)],dtype=torch.double)
    for j in range(9):
        absent = torch.where(~BITS[:,j])[0]
        delta = y[absent+(1<<j)]-y[absent]
        values.append(float((delta*weights[SIZE[absent]]).sum()))
    return values


def lime(y):
    """Exhaustive local ridge fit, cosine distance from the unmasked image."""
    design = torch.cat((torch.ones(512,1),BITS),1).double()
    w = torch.exp(-.5*((1-(SIZE.double()/9).sqrt())/.25)**2)
    lhs = design.T*w
    penalty = torch.diag(torch.tensor([0.]+[.1]*9,dtype=torch.double))
    beta = torch.linalg.solve(lhs@design+penalty,lhs@y.double())
    err = (w*(y-design@beta).square()).sum()
    total = (w*(y-(y*w).sum()/w.sum()).square()).sum()
    return dict(values=beta[1:].tolist(),intercept=float(beta[0]),
                r2=float(1-err/total) if total>1e-20 else None)


def integrated(model,x,base,target,steps):
    # Midpoint quadrature along a straight line in normalized input space.
    t = (torch.arange(steps,dtype=x.dtype)+.5)/steps
    path = (base+t[:,None,None,None]*(x-base)).requires_grad_(True)
    grad, = torch.autograd.grad(model(path)[:,target].sum(),path)
    return ((x-base)*grad.mean(0)).reshape(18,18)


def gradcam(model,x,target):
    # Last convolutional activations, after ReLU and before the final pooling.
    features = model[:5](x).detach().requires_grad_(True)
    grad, = torch.autograd.grad(model[5:](features)[0,target],features)
    return (features.detach()*grad.mean((2,3),keepdim=True)).sum(1)[0].relu()


def blocks(heat):
    side = heat.shape[0]//3
    return heat.reshape(3,side,3,side).sum((1,3)).flatten().tolist()


def deletion(y,values):
    # Every tied ordering is equally likely. A valid mask hides only regions
    # ranked at least as high as every visible region.
    scores = torch.tensor(values,dtype=torch.double).mul(1e9).round()
    highest = scores.expand(512,-1).masked_fill(~BITS,-torch.inf).amax(1)
    lowest = scores.expand(512,-1).masked_fill(BITS,torch.inf).amin(1)
    return [float(y[-1]-y[(highest<=lowest)&(SIZE==9-k)].mean()) for k in range(10)]


def explain(model,x,base,target,steps,methods):
    # Keep the original class fixed even when the perturbed prediction flips.
    masked = torch.where(BITS[:,REGION].unsqueeze(1),x,base)
    with torch.no_grad():
        y = torch.cat([model(batch)[:,target] for batch in masked.split(128)]).double()
    report = dict(reference=float(y[0]),randomDrops=[float(y[-1]-y[SIZE==9-k].mean()) for k in range(10)],
                  methods={})
    for name in methods:
        if name=="SHAP":
            result = dict(values=shap(y))
        elif name=="LIME":
            result = lime(y)
        elif name in ("Grad-CAM","Integrated Gradients"):
            heat = gradcam(model,x,target) if name=="Grad-CAM" else integrated(model,x,base,target,steps)
            result = dict(values=blocks(heat),map=heat.flatten().tolist())
        else:
            raise ValueError("Unknown method")
        if name in ("SHAP","Integrated Gradients"):
            result["residual"] = sum(result["values"])-float(y[-1]-y[0])
        result["drops"] = deletion(y,result["values"])
        report["methods"][name] = result
    return report


def run(c,data,out=None,replay=None):
    validate(c)
    torch.set_num_threads(1)
    train_x,labels,test,ids = prepare(data,c["seed"])
    model = train(train_x,labels,c)
    checkpoint = [pack(p) for p in model.parameters()]
    # Evaluate float32 weights in double precision to match the browser.
    model.double()
    mean = train_x.float().mean(0).round().byte()
    base = mean if c["baseline"]=="Mean" else torch.zeros_like(mean)
    methods = METHODS if c["method"]=="Compare all" else (c["method"],)
    logits = torch.cat([model(batch.double()/255) for batch in test.split(128)])
    pred = logits.argmax(1)
    truth = torch.arange(10).repeat_interleave(TEST_PER_CLASS)
    report = dict(schema=38,config=c,weights=checkpoint,baseline=pack(base),meanImage=pack(mean),
                  correct=int((pred==truth).sum()),predictions=pack(pred.byte()),cases=[])
    for i in range(len(test)):
        if i%TEST_PER_CLASS>=EXPLAIN_PER_CLASS:
            continue
        case = explain(model,test[i:i+1].double()/255,base.double()/255,int(pred[i]),c["steps"],methods)
        case.update(id=int(ids[i]),truth=int(truth[i]),image=pack(test[i]),logits=logits[i].tolist())
        report["cases"].append(case)
    if replay:
        if report!=json.loads((replay/"xai-result.json").read_bytes()):
            raise ValueError("Explanation replay mismatch")
    elif out:
        out.mkdir(parents=True,exist_ok=False)
        (out/"xai-job.json").write_text(json.dumps(c,indent=2))
        (out/"xai-result.json").write_text(json.dumps(report,allow_nan=False,separators=(",",":")))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if JOB is None:
        parser.add_argument("job",type=Path)
    parser.add_argument("--data",type=Path,default=Path(".xai-data"))
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--output",type=Path)
    dest.add_argument("--replay",type=Path)
    args = parser.parse_args()
    c = validate(JOB if JOB is not None else json.loads(args.job.read_text(encoding="utf-8-sig")))
    out = args.output
    if not out and not args.replay:
        out = Path(tempfile.mkdtemp(prefix="replica38-",dir="."))/"results"
    r = run(c,load_images(args.data,c["dataset"]),out,args.replay)
    print(c["dataset"],"test accuracy",f"{r['correct']/1000:.1%}","explanations on",len(r["cases"]),"images")
    print("Mean predicted-class logit drop after masking two regions")
    print("Random",round(float(np.mean([v["randomDrops"][2] for v in r["cases"]])),4))
    for name in r["cases"][0]["methods"]:
        print(name,round(float(np.mean([v["methods"][name]["drops"][2] for v in r["cases"]])),4))
    print("Verified" if args.replay else "Saved",args.replay or out)


if __name__=="__main__":
    main()
