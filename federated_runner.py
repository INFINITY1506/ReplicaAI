"""ReplicaAI Phase 32. Federated and peer-to-peer learning on public image benchmarks."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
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
DEFAULT = dict(dataset="MNIST", partition="Non-IID", method="Compare all", clients=100,
               rounds=12, epochs=3, seed=42, mu=0.5, encoding="FP32", privacy="Off",
               clip=1., noise=3.)
METHODS = ("FedAvg", "FedProx", "Ring")
FEATURES, CLASSES, BATCH, DELTA = 197, 10, 25, 1e-5
PARAMETERS = FEATURES*CLASSES


def validate(c):
    if type(c) is not dict or set(c) != set(DEFAULT):
        raise ValueError("Invalid federation job")
    choices = dict(dataset=tuple(SOURCES), partition=("IID", "Non-IID"),
                   method=(*METHODS, "Compare all"), encoding=("FP32", "INT8"),
                   privacy=("Off", "Clip only", "Gaussian DP"), clients=(20, 50, 100),
                   epochs=(1, 3, 5), rounds=(2, 5, 10, 12, 20), mu=(.1, .5, 1.),
                   clip=(.25, .5, 1., 2.), noise=(1., 2., 3., 5.))
    for k, values in choices.items():
        if type(c[k]) is bool or c[k] not in values:
            raise ValueError(f"Choose {k} from {values}")
    if any(type(c[k]) is not int for k in ("clients", "epochs", "rounds", "seed")) or not 0 <= c["seed"] < 2**31:
        raise ValueError("Use integer settings and a nonnegative 31-bit seed")
    if c["privacy"] != "Off" and c["method"] in ("Ring", "Compare all"):
        raise ValueError("Clipping and Gaussian DP require one trusted-server method")
    if c["method"] == "Compare all" and c["encoding"] != "FP32":
        raise ValueError("Compare all already includes both encodings")
    return c


def profiles(c):
    if c["method"] != "Compare all":
        return [(c["method"], c["encoding"], c["privacy"])]
    return [(m, e, "Off") for m in METHODS for e in ("FP32", "INT8")] + [
        ("FedAvg", "FP32", "Clip only"), ("FedAvg", "FP32", "Gaussian DP")]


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


def partition(y, c):
    """Public layout, 1,000 disjoint training items per label across the fleet."""
    n = c["clients"]
    rng = np.random.default_rng(c["seed"])
    indices = [rng.permutation(np.flatnonzero(y == i))[:1000] for i in range(CLASSES)]
    if min(map(len, indices)) != 1000:
        raise ValueError("Insufficient examples")
    if c["partition"] == "IID":
        ids = np.concatenate([p.reshape(n, -1) for p in indices], axis=1)
    else:
        # Each label appears in n/5 shards. Pair different labels without replacement.
        shards = np.stack(indices).reshape(CLASSES, n//5, -1)
        pairs = []
        for i in range(n//10):
            a = rng.permutation(CLASSES)
            b = np.roll(a, int(rng.integers(1, CLASSES)))
            pairs.extend(np.concatenate((shards[a, 2*i], shards[b, 2*i+1]), axis=1))
        ids = np.asarray(pairs)[rng.permutation(n)]
    return ids


def features(raw):
    images = torch.as_tensor(raw.copy(), dtype=torch.float32)
    flat = F.avg_pool2d(images.view(-1, 1, 28, 28), 2).flatten(1)/255.
    return F.pad(flat, (0, 1), value=1.)


def prepare(data, c):
    x, y, xt, yt = data
    ids = partition(y, c)
    test = np.concatenate([np.flatnonzero(yt == digit)[:100] for digit in range(CLASSES)])
    if len(test) != 1000:
        raise ValueError("Need 100 test images per class")
    local_x = features(x[ids]).reshape(*ids.shape, FEATURES)
    local_y = torch.tensor(y[ids], dtype=torch.long)
    hist = F.one_hot(local_y, CLASSES).sum(1).tolist()
    return local_x, local_y, features(xt[test]), hist


def transmit(weights, encoding):
    """Round-trip the actual data payload, one scale per sender for INT8."""
    a = weights.detach().numpy().reshape(len(weights), -1)
    if encoding == "FP32":
        wire = a.astype("<f4", copy=False).tobytes()
        decoded = np.frombuffer(wire, "<f4").copy()
    elif encoding == "INT8":
        scale = np.max(np.abs(a), axis=1, keepdims=True)/127.
        scale[scale == 0] = 1.
        q = np.rint(a/scale).clip(-127, 127).astype(np.int8)
        header = scale.astype("<f4", copy=False).tobytes()
        wire = header + q.tobytes()
        decoded = (np.frombuffer(wire, np.int8, offset=len(header)).reshape(a.shape) *
                   np.frombuffer(wire, "<f4", count=len(a))[:, None])
    else:
        raise ValueError("Unknown wire format")
    return torch.from_numpy(decoded.reshape(weights.shape)), len(wire)


def local_steps(x, y, initial, epochs, mu, seed):
    """Each batch dimension is an isolated local SGD run. No cross-client reductions."""
    n, size = y.shape
    generator = torch.Generator().manual_seed(seed)
    w = initial.clone()
    for _ in range(epochs):
        order = torch.rand(n, size, generator=generator).argsort(1)
        for idx in order.split(BATCH, 1):
            xb = x.gather(1, idx.unsqueeze(-1).expand(-1, -1, FEATURES))
            labels = y.gather(1, idx)
            error = torch.bmm(xb, w).softmax(-1)
            error.scatter_add_(2, labels.unsqueeze(-1), -torch.ones_like(error[:, :, :1]))
            grad = torch.bmm(xb.transpose(1, 2), error)/idx.shape[1]
            if mu:
                grad.add_(w-initial, alpha=mu)
            w.add_(grad, alpha=-.18)
    return w


def gossip(local, encoding):
    # Simultaneous exchange with two neighbors. Local copies stay full precision.
    decoded, sent = transmit(local, encoding)
    mixed = (local + decoded.roll(1, 0) + decoded.roll(-1, 0))/3.
    return mixed, 2*sent


def clipped(updates, bound):
    norms = updates.flatten(1).norm(dim=1).view(-1, 1, 1)
    return updates * (bound/norms.clamp_min(bound))


def privacy_cost(rounds, multiplier):
    # Full participation, replace one fixed client. No sampling amplification.
    rho = rounds/(2*multiplier**2)
    return rho + 2*math.sqrt(rho*math.log(1/DELTA))


def aggregate(updates, privacy, c):
    if privacy != "Off":
        updates = clipped(updates.double(), c["clip"])
    average = updates.mean(0, keepdim=True)
    if privacy == "Gaussian DP":
        # Fresh OS randomness independent of the public training seed. Never logged.
        std = 2*c["clip"]*c["noise"]/len(updates)
        rng = random.SystemRandom()
        draws = np.fromiter((rng.normalvariate(0., std) for _ in range(average.numel())), np.float64)
        average += torch.from_numpy(draws).view_as(average)
    return average.float()

def evaluate(w, test):
    # Public held-out set grouped by true class, 100 examples per class.
    pred = torch.matmul(test, w).argmax(-1).reshape(len(w), CLASSES, 100)
    hits = (pred == torch.arange(CLASSES)[None, :, None]).sum(-1)
    return dict(perClass=hits.sum(0).tolist(), perModel=hits.sum(1).tolist(),
                accuracy=int(hits.sum())/(1000*len(w)))


def train(c, profile, prepared):
    method, encoding, privacy = profile
    x, y, test, _ = prepared
    n = len(x)
    ring = method == "Ring"
    w = torch.zeros(n if ring else 1, FEATURES, CLASSES)
    records, releases = [], []
    for i in range(1, c["rounds"]+1):
        if ring:
            initial, down = w, 0
        else:
            incoming, size = transmit(w, encoding)
            initial, down = incoming.expand(n, -1, -1), size*n
        local = local_steps(x, y, initial, c["epochs"],
                            c["mu"] if method == "FedProx" else 0., c["seed"]+i)
        if ring:
            w, peer = gossip(local, encoding)
            up = 0
        else:
            updates, up = transmit(local-initial, encoding)
            w = w + aggregate(updates, privacy, c)
            peer = 0
            releases.append(w.numpy())
        if not torch.isfinite(w).all():
            raise ValueError("Nonfinite model")
        records.append(dict(round=i, down=down, up=up, peer=peer,
                            epsilon=privacy_cost(i, c["noise"]) if privacy == "Gaussian DP" else None,
                            **evaluate(w, test)))
    # Central checkpoints hold post-aggregation releases only. No raw client updates.
    saved = w.numpy() if ring else np.stack(releases)
    return dict(method=method, encoding=encoding, privacy=privacy, history=records), saved


def check_checkpoint(c, profile, record, weights, prepared):
    method, encoding, privacy = profile
    if (record["method"], record["encoding"], record["privacy"]) != profile:
        raise ValueError("Unexpected profile")
    ring = method == "Ring"
    expected = (c["clients"], FEATURES, CLASSES) if ring else (c["rounds"], 1, FEATURES, CLASSES)
    if weights.shape != expected or weights.dtype != np.float32 or not np.isfinite(weights).all():
        raise ValueError("Invalid model array")
    if len(record["history"]) != c["rounds"]:
        raise ValueError("Incomplete history")
    size = (PARAMETERS*4 if encoding == "FP32" else PARAMETERS+4)*c["clients"]
    for i, r in enumerate(record["history"], 1):
        traffic = (0, 0, 2*size) if ring else (size, size, 0)
        eps = privacy_cost(i, c["noise"]) if privacy == "Gaussian DP" else None
        if r["round"] != i or (r["up"], r["down"], r["peer"]) != traffic or r["epsilon"] != eps:
            raise ValueError("Incorrect communication or accounting")
        if not ring or i == c["rounds"]:
            models = weights if ring else weights[i-1]
            measured = evaluate(torch.from_numpy(models), prepared[2])
            if any(r[k] != v for k, v in measured.items()):
                raise ValueError("Checkpoint accuracy mismatch")
    if ring:
        repeated, final = train(c, profile, prepared)
        if repeated != record or not np.array_equal(final, weights):
            raise ValueError("Peer trajectory mismatch")


def run(c, data, out=None, replay=None):
    validate(c)
    torch.set_num_threads(1)
    prepared = prepare(data, c)
    if replay:
        report = json.loads((replay/"federated-result.json").read_bytes())
        if (report["schema"] != 32 or report["config"] != c or report["layout"] != prepared[3]
                or len(report["runs"]) != len(profiles(c)) or report["delta"] != DELTA):
            raise ValueError("Federation configuration mismatch")
        with np.load(replay/"models.npz", allow_pickle=False) as models:
            for i, profile in enumerate(profiles(c)):
                check_checkpoint(c, profile, report["runs"][i], models[f"run{i}"], prepared)
        return report
    runs, models = [], {}
    for i, profile in enumerate(profiles(c)):
        record, weights = train(c, profile, prepared)
        runs.append(record)
        models[f"run{i}"] = weights
    report = dict(schema=32, config=c, layout=prepared[3], runs=runs, delta=DELTA,
                  runtime=dict(torch=str(torch.__version__), numpy=np.__version__))
    np.savez_compressed(out/"models.npz", **models)
    (out/"federated-job.json").write_text(json.dumps(c, indent=2))
    (out/"federated-result.json").write_text(json.dumps(report, allow_nan=False, separators=(",", ":")))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if JOB is None:
        parser.add_argument("job", type=Path)
    parser.add_argument("--data", type=Path, default=Path(".federated-data"))
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--output", type=Path)
    destination.add_argument("--replay", type=Path, help="Verify stored releases and recompute ring training")
    args = parser.parse_args()
    c = validate(JOB if JOB is not None else json.loads(args.job.read_text(encoding="utf-8-sig")))
    data = load_images(args.data, c["dataset"])
    out = None
    if not args.replay:
        if args.output:
            out = args.output.resolve()
            out.mkdir(parents=True, exist_ok=False)
        else:
            out = Path(tempfile.mkdtemp(prefix="replica32-", dir=".")).resolve()
    report = run(c, data, out, args.replay)
    for record in report["runs"]:
        last = record["history"][-1]
        sent = sum(r["up"]+r["down"]+r["peer"] for r in record["history"])
        print(record["method"], record["encoding"], record["privacy"], last["accuracy"],
              sent, "bytes", "epsilon", last["epsilon"])
    print("Verified" if args.replay else "Saved", args.replay or out)


if __name__ == "__main__":
    main()
