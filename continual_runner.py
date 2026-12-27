"""ReplicaAI Phase 31. Reproducible CPU continual learning on MNIST streams."""
import argparse
import gzip
import hashlib
from importlib.metadata import version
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
STREAMS = ("Split MNIST", "Permuted MNIST")
METHODS = ("Sequential", "Replay", "EWC", "Multi-head", "Progressive")
DEFAULT = dict(stream=STREAMS[0], method="Compare all", seed=42, epochs=3,
               samples=1000, memory=256, strength=1000, cycles=2, schedule="Weakest first")
TASKS, TEST, VAL, WIDTH = 5, 200, 100, 96


def validate(c):
    if type(c) is not dict or set(c) != set(DEFAULT):
        raise ValueError("Invalid continual learning job")
    if c["stream"] not in STREAMS or c["method"] not in (*METHODS, "Compare all"):
        raise ValueError("Unsupported stream or method")
    if c["schedule"] not in ("Weakest first", "Cyclic"):
        raise ValueError("Choose Weakest first or Cyclic")
    choices = dict(epochs=(1, 3, 5), samples=(200, 1000, 2000), memory=(32, 128, 256, 512),
                   strength=(10, 100, 1000, 10000), cycles=(1, 2, 3))
    for k, options in choices.items():
        if type(c[k]) is not int or c[k] not in options:
            raise ValueError(f"Choose {k} from {options}")
    if type(c["seed"]) is not int or not 0 <= c["seed"] < 2**31:
        raise ValueError("Use a nonnegative 31-bit seed")
    return c


def load_mnist(folder):
    folder.mkdir(exist_ok=True, parents=True)
    arrays = []
    for name, digest in FILES.items():
        path = folder/name
        if path.is_file():
            data = path.read_bytes()
        else:
            url = "https://ossci-datasets.s3.amazonaws.com/mnist/" + name
            with urllib.request.urlopen(url, timeout=60) as f:
                data = f.read(12000000)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("MNIST checksum mismatch for " + name)
        if not path.exists():
            path.write_bytes(data)
        pixels = "images" in name
        a = np.frombuffer(gzip.decompress(data), dtype=np.uint8, offset=16 if pixels else 8)
        arrays.append(a.reshape(-1, 784) if pixels else a)
    return arrays


class Stream:
    """Partition each digit before applying any task-specific transform."""
    def __init__(self, c, data):
        self.c = c
        self.x, self.y, self.xt, self.yt = data
        self.split = c["stream"] == STREAMS[0]
        rng = np.random.default_rng(c["seed"])
        self.ids = [rng.permutation(np.flatnonzero(self.y == d)) for d in range(10)]
        # Identical test images and permutations across training seeds.
        self.test = [np.flatnonzero(self.yt == d) for d in range(10)]
        self.perms = [np.arange(784) if self.split or i == 0 else
                      np.random.default_rng(3100+i).permutation(784) for i in range(TASKS)]

    def indices(self, task, part, cycle=0):
        digits = range(2*task, 2*task+2) if self.split else range(10)
        n = {"train": self.c["samples"], "test": TEST, "val": VAL}[part]//len(digits)
        # Reserve disjoint validation and training pools, also across permutations.
        offset = task if not self.split else 0
        if part == "train":
            start = VAL//2 + n*(cycle if self.split else cycle*TASKS + task)
        else:
            start = offset*n
        source = self.test if part == "test" else self.ids
        ids = np.concatenate([source[d][start:start+n] for d in digits])
        if len(ids) != n*len(digits):
            raise ValueError("Insufficient disjoint examples")
        return ids

    def get(self, task, part, cycle=0):
        idx = self.indices(task, part, cycle)
        x, y = (self.xt, self.yt) if part == "test" else (self.x, self.y)
        return (torch.from_numpy(x[idx][:, self.perms[task]].copy()),
                torch.tensor(y[idx], dtype=torch.long))


def pixels(x):
    return x.float()/255.


class Column(nn.Module):
    def __init__(self, previous=0):
        super().__init__()
        self.first = nn.Linear(784, WIDTH)
        self.second = nn.Linear(WIDTH, WIDTH)
        self.head = nn.Linear(WIDTH, 10)
        self.lateral = nn.ModuleList(nn.Linear(WIDTH, WIDTH, bias=False) for _ in range(previous))

    def forward(self, x):
        return self.head(F.relu(self.second(F.relu(self.first(x)))))


class Learner(nn.Module):
    def __init__(self, method):
        super().__init__()
        self.method = method
        self.visits = 0
        self.columns = nn.ModuleList([Column()])
        self.extra = nn.ModuleList()
        self.buffer = torch.empty(0, 784, dtype=torch.uint8)
        self.labels = torch.empty(0, dtype=torch.long)
        self.precision, self.anchor = {}, {}

    def head(self, task):
        return self.extra[task-1] if task else self.columns[0].head

    def prepare(self, task):
        self.requires_grad_(False)
        if self.method == "Progressive":
            if task == len(self.columns):
                self.columns.append(Column(task))
            elif task > 0 or self.visits:
                # Only update the readout on revisits. Later columns use frozen features.
                self.columns[task].head.requires_grad_(True)
            else:
                self.columns[0].requires_grad_(True)
        elif self.method == "Multi-head":
            if task > len(self.extra):
                self.extra.append(nn.Linear(WIDTH, 10))
            self.columns[0].first.requires_grad_(True)
            self.columns[0].second.requires_grad_(True)
            self.head(task).requires_grad_(True)
        else:
            self.requires_grad_(True)

    def forward(self, x, task):
        if self.method == "Progressive":
            col = self.columns[task]
            z = col.second(F.relu(col.first(x)))
            for i, adapter in enumerate(col.lateral):
                z = z + adapter(F.relu(self.columns[i].first(x)))
            return col.head(F.relu(z))
        col = self.columns[0]
        if self.method == "Multi-head":
            return self.head(task)(F.relu(col.second(F.relu(col.first(x)))))
        return col(x)

    def remember(self, x, y, capacity, seen, rng):
        # Reservoir sampling over unique training examples, once per stage.
        room = min(capacity-len(self.labels), len(y))
        self.buffer = torch.cat((self.buffer, x[:room]))
        self.labels = torch.cat((self.labels, y[:room]))
        for i in range(room, len(y)):
            j = int(rng.integers(seen+i+1))
            if j < capacity:
                self.buffer[j], self.labels[j] = x[i], y[i]

    def consolidate(self, x, y):
        # Empirical diagonal Fisher from separate true-label gradients.
        net = self.columns[0]
        params = dict(net.named_parameters())

        def loss(p, image, label):
            logits = torch.func.functional_call(net, p, (image.unsqueeze(0),))
            return F.cross_entropy(logits, label.unsqueeze(0))

        grad = torch.func.vmap(torch.func.grad(loss), in_dims=(None, 0, 0))
        fisher = {k: torch.zeros_like(p) for k, p in params.items()}
        for xb, yb in zip(x.split(16), y.split(16)):
            for k, g in grad(params, pixels(xb), yb).items():
                fisher[k] += g.detach().square().sum(0)/len(y)
        # A precision-weighted center retains the sum of all previous penalties.
        for k, p in params.items():
            f = fisher[k]
            old = self.precision.get(k, torch.zeros_like(f))
            center = self.anchor.get(k, torch.zeros_like(p))
            self.precision[k] = old + f
            self.anchor[k] = (old*center + f*p.detach())/(old+f).clamp_min(1e-30)

    def penalty(self):
        return sum((self.precision[k]*(p-self.anchor[k]).square()).sum()
                   for k, p in self.columns[0].named_parameters())


def learn(model, stream, task, stage):
    c = stream.c
    base = c["seed"] + 10000*stage
    torch.manual_seed(base+1)
    model.prepare(task)
    x, y = stream.get(task, "train", stage//TASKS)
    order = torch.Generator().manual_seed(base+2)
    sample = torch.Generator().manual_seed(base+3)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=.002)
    model.train()
    for _ in range(c["epochs"]):
        for idx in torch.randperm(len(x), generator=order).split(50):
            xb, yb = x[idx], y[idx]
            if len(model.labels):
                j = torch.randint(len(model.labels), (len(idx),), generator=sample)
                xb = torch.cat((xb, model.buffer[j]))
                yb = torch.cat((yb, model.labels[j]))
            loss = F.cross_entropy(model(pixels(xb), task), yb)
            if model.precision:
                loss = loss + .5*c["strength"]*model.penalty()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 5., error_if_nonfinite=True)
            optimizer.step()
    if model.method == "Replay":
        model.remember(x, y, c["memory"], stage*len(y), np.random.default_rng(base+4))
    if model.method == "EWC":
        idx = torch.randperm(len(y), generator=sample)[:128]
        model.consolidate(x[idx], y[idx])
    model.visits += 1
    return sum(p.numel() for p in trainable)

@torch.no_grad()
def evaluate(model, stream, part):
    model.eval()
    predictions, counts = [], []
    for t in range(min(model.visits, TASKS)):
        x, y = stream.get(t, part)
        pred = model(pixels(x), t).argmax(1)
        predictions.append("".join(map(str, pred.tolist())))
        counts.append(int((pred == y).sum()))
    return predictions, counts


def choose(history, schedule):
    stage = len(history)
    if stage < TASKS or schedule == "Cyclic":
        return stage % TASKS
    used = {h["task"] for h in history[stage//TASKS*TASKS:]}
    return min((i for i in range(TASKS) if i not in used),
               key=lambda i: (history[-1]["validation"][i], i))


def scores(history):
    final = history[-1]["correct"]
    prior = range(min(len(history)-1, TASKS))
    drops = [max(0, max(h["correct"][t] for h in history[t:-1])-final[t]) for t in prior]
    backward = [final[t]-history[t]["correct"][t] for t in prior]
    return dict(accuracy=sum(final)/(len(final)*TEST),
                forgetting=sum(drops)/(max(1, len(drops))*TEST),
                backward=sum(backward)/(max(1, len(backward))*TEST))


def save(model, path):
    state = {"net."+k: v for k, v in model.state_dict().items()}
    for group in ("anchor", "precision"):
        state.update({group+"."+k: v for k, v in getattr(model, group).items()})
    state.update(buffer=model.buffer, labels=model.labels)
    np.savez_compressed(path, **{k: v.numpy() for k, v in state.items()})


def restore(model, path, history, c):
    for i, row in enumerate(history):
        if row["task"] != choose(history[:i], c["schedule"]):
            raise ValueError("Invalid checkpoint schedule")
        model.prepare(row["task"])
        model.visits += 1
    with np.load(path, allow_pickle=False) as archive:
        state = {k: torch.from_numpy(v) for k, v in archive.items()}
    if not all(torch.isfinite(p).all() for p in state.values()):
        raise ValueError("Nonfinite checkpoint")
    model.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("net.")})
    model.buffer, model.labels = state["buffer"], state["labels"]
    size = min(c["memory"], model.visits*c["samples"]) if model.method == "Replay" else 0
    if (model.buffer.shape != (size, 784) or model.buffer.dtype != torch.uint8 or
            model.labels.shape != (size,) or model.labels.dtype != torch.long or
            not ((model.labels >= 0) & (model.labels < 10)).all()):
        raise ValueError("Invalid reservoir")
    if model.method == "EWC":
        for group in ("anchor", "precision"):
            for k, p in model.columns[0].named_parameters():
                v = state[group+"."+k]
                if v.shape != p.shape or group == "precision" and (v < 0).any():
                    raise ValueError("Invalid EWC statistics")
                getattr(model, group)[k] = v


def run(c, out, data, resume=None, stop_after=None, verify=False):
    validate(c)
    torch.set_num_threads(1)
    stream = Stream(c, data)
    limit = c["cycles"]*TASKS if stop_after is None else stop_after
    if not 1 <= limit <= c["cycles"]*TASKS or (verify and (not resume or stop_after)):
        raise ValueError("Invalid stage limit or replay arguments")
    prior = None
    if resume:
        prior = json.loads((resume/"continual-result.json").read_bytes())
        old = validate(prior["config"])
        if prior["schema"] != 31 or {**old, "cycles": c["cycles"]} != c or prior["stages"] > limit:
            raise ValueError("Checkpoint configuration mismatch")
        if not verify and prior["stages"] == limit:
            raise ValueError("Increase cycles or the stage limit to continue")
    methods = METHODS if c["method"] == "Compare all" else (c["method"],)
    runs = {}
    for method in methods:
        torch.manual_seed(c["seed"])
        model = Learner(method)
        history = []
        name = method+".npz"
        if prior:
            history = prior["runs"][method]["history"]
            if len(history) != prior["stages"] or not history:
                raise ValueError("Checkpoint stage mismatch")
            restore(model, resume/name, history, c)
            if (evaluate(model, stream, "test") != (history[-1]["predictions"], history[-1]["correct"])
                    or evaluate(model, stream, "val")[1] != history[-1]["validation"]):
                raise ValueError("Checkpoint predictions differ from the report")
        if verify:
            continue
        for stage in range(len(history), limit):
            task = choose(history, c["schedule"])
            trainable = learn(model, stream, task, stage)
            _, validation = evaluate(model, stream, "val")
            preds, correct = evaluate(model, stream, "test")
            history.append(dict(task=task, predictions=preds, correct=correct, validation=validation,
                                parameters=sum(p.numel() for p in model.parameters()), trainable=trainable,
                                stored=len(model.labels), fisher=sum(p.numel() for p in model.precision.values())))
        save(model, out/name)
        runs[method] = dict(history=history, scores=scores(history))
    if verify:
        print("Final predictions verified for", ", ".join(methods))
        return
    report = dict(schema=31, config=c, stages=limit, runs=runs,
                  runtime={p: version(p) for p in ("torch", "numpy")})
    (out/"continual-job.json").write_text(json.dumps(c, indent=2))
    (out/"continual-result.json").write_text(json.dumps(report, allow_nan=False, separators=(",", ":")))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if JOB is None:
        parser.add_argument("job", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data", type=Path, default=Path(".mnist"))
    parser.add_argument("--stop-after", type=int, help="Save after this many total stages")
    parser.add_argument("--cycles", type=int, help="Override total passes through the tasks")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path, help="Continue a saved stage")
    group.add_argument("--replay", type=Path, help="Verify final checkpoint predictions")
    args = parser.parse_args()
    c = validate(JOB if JOB is not None else json.loads(args.job.read_text(encoding="utf-8-sig")))
    if args.cycles is not None:
        c = validate({**c, "cycles": args.cycles})
    out = None
    if not args.replay:
        if args.output:
            out = args.output.resolve()
            out.mkdir(parents=True, exist_ok=False)
        else:
            out = Path(tempfile.mkdtemp(prefix="replica31-", dir=".")).resolve()
    report = run(c, out, load_mnist(args.data), args.resume or args.replay,
                 args.stop_after, bool(args.replay))
    if report:
        for name, result in report["runs"].items():
            print(name, result["scores"])
        print(out)


if __name__ == "__main__":
    main()
