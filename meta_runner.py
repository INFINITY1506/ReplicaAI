"""Few-shot classification across disjoint labels and domains on CPU."""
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

METHODS = ("MAML", "Reptile", "ProtoNet")
DEFAULT = dict(source="MNIST", method="Compare all", ways=5, shots=5, updates=400,
               steps=3, episodes=100, seed=42)
BATCH, QUERY, WIDTH, RATE = 4, 10, 48, .3
LABELS = (tuple(range(5)), tuple(range(5, 10)))


def validate(c):
    if type(c) is not dict or set(c) != set(DEFAULT):
        raise ValueError("Invalid meta-learning job")
    choices = dict(source=tuple(SOURCES), method=(*METHODS, "Compare all"), ways=(2, 3, 5),
                   shots=(1, 5), updates=(20, 100, 400, 1000), steps=(1, 3, 5), episodes=(20, 100, 200))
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


def pool(images, labels, split):
    # Keep a disjoint label vocabulary for evaluation, even within the source domain.
    ids = {k: np.flatnonzero(labels == k) for k in LABELS[split]}
    if any(len(v) < QUERY+5 for v in ids.values()):
        raise ValueError("Too few examples for disjoint support and queries")
    pixels = images.reshape(-1, 14, 2, 14, 2).mean((2, 4)).astype(np.uint8).reshape(-1, 196)
    return torch.from_numpy(pixels), ids


def sample(ids, rng, ways, shots, count):
    # Always draw the maximum support size. One-shot and five-shot share all queries.
    classes = np.stack([rng.choice(list(ids), ways, replace=False) for _ in range(count)])
    rows = np.array([[rng.choice(ids[k], 5+QUERY, replace=False) for k in task] for task in classes])
    return classes, rows[:, :, :shots], rows[:, :, 5:]


def tasks(data, c, rng, count):
    pixels, ids = data
    classes, s, q = sample(ids, rng, c["ways"], c["shots"], count)
    def fetch(indices):
        return pixels[indices.reshape(count, -1)].float()/255.
    return fetch(s), fetch(q), classes


def initialize(ways, seed):
    gen = torch.Generator().manual_seed(seed)
    def layer(n, m):
        return torch.randn(n, m, generator=gen) * (2/(n+m))**.5
    return [layer(196, WIDTH), torch.zeros(1, WIDTH), layer(WIDTH, ways), torch.zeros(1, ways)]


def expand(weights, n):
    return [p.expand(n, -1, -1) for p in weights]


def encode(x, w):
    return torch.tanh(x.bmm(w[0])+w[1])


def logits(x, w):
    return encode(x, w).bmm(w[2])+w[3]


def labels(scores):
    n, size, ways = scores.shape
    return torch.arange(ways).repeat_interleave(size//ways).expand(n, -1)


def loss(scores):
    return F.cross_entropy(scores.transpose(1, 2), labels(scores), reduction="none").mean(1)


def step(w, support, higher=False):
    # Sum task losses so each independent inner learning rate is batch-size invariant.
    grads = torch.autograd.grad(loss(logits(support, w)).sum(), w, create_graph=higher)
    updated = [p-RATE*g for p, g in zip(w, grads)]
    return updated if higher else [p.detach().requires_grad_() for p in updated]


def prototypes(w, support, query, ways):
    centers = encode(support, w).reshape(len(query), ways, -1, WIDTH).mean(2)
    return -(encode(query, w)[:, :, None] - centers[:, None]).square().sum(-1)/4


def train(method, c, data):
    rng = np.random.default_rng([c["seed"], 0])
    weights = [p.requires_grad_() for p in initialize(c["ways"], c["seed"])]
    if method == "ProtoNet":
        weights = weights[:2]
    if method != "Reptile":
        optimizer = torch.optim.Adam(weights, lr=.002)
    for _ in range(c["updates"]):
        support, query, _ = tasks(data, c, rng, BATCH)
        w = expand(weights, BATCH)
        if method == "ProtoNet":
            scores = prototypes(w, support, query, c["ways"])
        else:
            for _ in range(c["steps"]):
                w = step(w, support, higher=method == "MAML")
            if method == "Reptile":
                with torch.no_grad():
                    for p, target in zip(weights, w):
                        p.lerp_(target.mean(0), .25)
                continue
            scores = logits(query, w)
        optimizer.zero_grad()
        loss(scores).mean().backward()
        optimizer.step()
    return [p.detach() for p in weights]


def pack(t):
    arr = t.contiguous().numpy()
    return base64.b64encode(arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()).decode("ascii")


def measure(method, weights, support, query, ways):
    w = expand([p.detach().requires_grad_() for p in weights], len(query))
    rows = []
    proto = method.endswith("ProtoNet")
    for i in ([None] if proto else range(6)):
        if i:
            w = step(w, support)
        with torch.no_grad():
            scores = prototypes(w, support, query, ways) if proto else logits(query, w)
            preds = scores.argmax(-1)
            hits = (preds == labels(scores)).sum(1)
            rows.append(dict(step=i, hits=hits.tolist(), accuracy=hits.sum().item()/preds.numel(),
                             first=preds[0].tolist()))
    return rows


def evaluate(c, models, data):
    report = dict(schema=33, config=c, domains=[], weights={})
    for name, w in models.items():
        if not all(torch.isfinite(p).all() for p in w):
            raise ValueError("Invalid weights")
        report["weights"][name] = [pack(p) for p in w]
    for domain in SOURCES:
        support, query, classes = tasks(data[domain], c, np.random.default_rng([c["seed"], 1]), c["episodes"])
        runs = {m: measure(m, w, support, query, c["ways"]) for m, w in models.items()}
        report["domains"].append(dict(dataset=domain, runs=runs, classes=classes[0].tolist(),
                                      support=pack((support[0]*255).byte()), query=pack((query[0]*255).byte())))
    return report


def run(c, train_data, test_data, out=None, replay=None):
    validate(c)
    torch.set_num_threads(1)
    names = METHODS if c["method"] == "Compare all" else (c["method"],)
    models = {}
    for m in names:
        if m == "ProtoNet":
            models["Random ProtoNet"] = initialize(c["ways"], c["seed"])[:2]
        elif "Random SGD" not in models:
            models["Random SGD"] = initialize(c["ways"], c["seed"])
        if not replay:
            models[m] = train(m, c, train_data)
    if replay:
        saved = json.loads((replay/"meta-result.json").read_bytes())
        if saved.get("config") != c or set(saved["weights"]) != set(models).union(names):
            raise ValueError("Configuration or method mismatch")
        for name in names:
            expected = initialize(c["ways"], 0)[:2 if name == "ProtoNet" else 4]
            encoded = saved["weights"][name]
            if len(encoded) != len(expected):
                raise ValueError("Wrong parameter count")
            models[name] = [torch.from_numpy(np.frombuffer(base64.b64decode(s, validate=True), "<f4").copy()).reshape(p.shape)
                            for s, p in zip(encoded, expected)]
    report = evaluate(c, models, test_data)
    if replay:
        if saved != report:
            raise ValueError("Replay mismatch")
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out/"meta-job.json").write_text(json.dumps(c, indent=2))
        (out/"meta-result.json").write_text(json.dumps(report, allow_nan=False, separators=(",", ":")))
    return report


def datasets(folder, source):
    tests = {}
    training = None
    for domain in SOURCES:
        x, y, xt, yt = load_images(folder, domain)
        if domain == source:
            training = pool(x, y, 0)
        tests[domain] = pool(xt, yt, 1)
    return training, tests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if JOB is None:
        parser.add_argument("job", type=Path)
    parser.add_argument("--data", type=Path, default=Path(".meta-data"))
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--output", type=Path)
    destination.add_argument("--replay", type=Path)
    args = parser.parse_args()
    c = validate(JOB if JOB is not None else json.loads(args.job.read_text(encoding="utf-8-sig")))
    out = args.output
    if not out and not args.replay:
        out = Path(tempfile.mkdtemp(prefix="replica33-", dir="."))/"results"
    report = run(c, *datasets(args.data, c["source"]), out, args.replay)
    for d in report["domains"]:
        for name, rows in d["runs"].items():
            print(d["dataset"], name, " ".join(f"{r['accuracy']:.2%}" for r in rows))
    print("Verified" if args.replay else "Saved", args.replay or out)


if __name__ == "__main__":
    main()
