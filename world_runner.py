"""ReplicaAI Phase 29. CPU DreamerV3 experiments with learned video and planning."""
import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import numpy as np

JOB = None
REVISION = "e01491fad6434b2245a3b8ca201dd7faedcc458c"
TASKS = ("Catch", "Bounce")
POLICIES = ("Random", "Actor", "Planner")
SIZE = 8
STEPS = 7
BATCH = 16
CONTEXT = 2
PARTICLES = 8


def validate(c):
    if not isinstance(c, dict) or set(c) != {"task", "updates", "seed", "horizon"}:
        raise ValueError("Invalid world model job")
    if c["task"] not in TASKS or any(type(c[k]) is not int for k in ("seed", "updates", "horizon")):
        raise ValueError("Choose Catch or Bounce and integer settings")
    if c["updates"] not in (50, 1000, 3000, 6000) or not 0 <= c["seed"] < 2**31 or c["horizon"] not in (1, 2, 3):
        raise ValueError("Use 50, 1000, 3000 or 6000 updates, a nonnegative 31-bit seed and a 1–3 step horizon")
    return c


def split(task):
    """Hold out two start configurations per column across all training seeds."""
    rng = np.random.default_rng(2901)
    train, test = [], []
    for x in range(SIZE):
        speeds = [0] if task == "Catch" else [v for v in (-1, 1) if 0 <= x + v < SIZE]
        starts = [(x, p, v) for p in range(SIZE) for v in speeds]
        rng.shuffle(starts)
        test.extend(starts[:2])
        train.extend(starts[2:])
    return np.asarray(train, np.int32), np.asarray(test, np.int32)


def frame(state, t):
    """Native 8 x 8 RGB. Gold ball and blue paddle combine at interception."""
    x, paddle, _ = state.T
    image = np.zeros((len(x), SIZE, SIZE, 3), np.uint8)
    image[np.arange(len(x)), t, x, :2] = [255, 190]
    image[np.arange(len(x)), STEPS, paddle, 2] = 255
    return image


def advance(state, actions, t):
    x, p, v = state.T
    v = np.where((x + v < 0) | (x + v >= SIZE), -v, v)
    x = x + v
    p = np.clip(p + actions - 1, 0, SIZE - 1)
    reward = -np.abs(x - p) / STEPS
    if t == STEPS:
        reward += np.where(x == p, 1, -1)
    return np.stack([x, p, v], -1).astype(np.int32), reward.astype(np.float32)


def simulate(starts, actions):
    """Create complete aligned episodes. Action t leads to observation and reward t+1."""
    n = len(starts)
    if actions.shape != (n, STEPS) or actions.dtype.kind not in "iu" or np.any((actions < 0) | (actions > 2)):
        raise ValueError("Supply seven left, stay or right actions per scene")
    images = [frame(starts, 0)]
    rewards = [np.zeros(n, np.float32)]
    state = starts
    for t in range(1, STEPS + 1):
        state, reward = advance(state, actions[:, t-1], t)
        rewards.append(reward)
        images.append(frame(state, t))
    first = np.zeros((n, STEPS+1), bool)
    first[:, 0] = True
    last = first[:, ::-1].copy()
    return dict(image=np.stack(images, 1), action=np.pad(actions.astype(np.int32), ((0, 0), (0, 1))),
                reward=np.stack(rewards, 1), is_first=first, is_last=last, is_terminal=last,
                stepid=np.zeros((n, STEPS+1, 20), np.uint8))


def core(root):
    """Instantiate the upstream model core, skipping its distributed device launcher."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path.insert(0, str(root))
    import elements
    import embodied.jax.nets as nets
    from dreamerv3.agent import Agent
    import jax.numpy as jnp
    from ruamel.yaml import YAML
    nets.COMPUTE_DTYPE = jnp.float32
    cfg = YAML(typ="safe").load((Path(root) / "dreamerv3/configs.yaml").read_text(encoding="utf8"))["defaults"]["agent"]
    cfg.update(replay_context=0, imag_length=5, horizon=32)
    cfg["loss_scales"]["rec"] = 4.0
    cfg["dyn"]["rssm"].update(deter=128, hidden=64, stoch=12, classes=8, blocks=4)
    for k in ("enc", "dec"):
        cfg[k]["simple"].update(depth=16, mults=[1], kernel=3, units=64, strided=True)
    for k in ("policy", "value", "rewhead", "conhead"):
        cfg[k].update(units=64, layers=2)
    cfg["value"]["bins"] = cfg["rewhead"]["bins"] = 101
    cfg["opt"].update(lr=.0008, warmup=100)
    obs = {k: elements.Space(bool, (), 0, 2) for k in ("is_first", "is_last", "is_terminal")}
    obs.update(image=elements.Space(np.uint8, (SIZE, SIZE, 3)), reward=elements.Space(np.float32))
    agent = object.__new__(Agent)
    agent.__init__(obs, {"action": elements.Space(np.int32, (), 0, 3)}, elements.Config(cfg))
    return agent


def trainer(agent):
    import ninjax as nj
    import jax
    def train(data):
        _, _, metrics = agent.train(agent.init_train(BATCH), data)
        return {k: v for k, v in metrics.items() if k.startswith("loss/")}
    return nj.init(train), jax.jit(nj.pure(train))


SOURCE_HASH = "475f948d41e81f7d39c1b930dac76874ae6f70f053f540194fa678f36d366a94"


def prepare_source(root, archive=None):
    """Load a fixed upstream snapshot. Verify the code before any import."""
    import io
    import re
    import urllib.request
    import zipfile
    if archive:
        data = Path(archive).read_bytes()
    else:
        url = "https://codeload.github.com/danijar/dreamerv3/zip/" + REVISION
        with urllib.request.urlopen(url, timeout=90) as response:
            data = response.read(16_000_000)
    files = {}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for f in z.infolist():
            name = f.filename.partition("/")[2]
            if re.fullmatch(r"dreamerv3/(agent\.py|rssm\.py|__init__\.py|configs\.yaml)|embodied/(?:core/|jax/|run/|__init__)[a-z0-9_]*\.py|LICENSE", name):
                if f.file_size > 500000 or name in files or len(files) >= 31:
                    raise ValueError("Unexpected Dreamer archive contents")
                files[name] = z.read(f)
    digest = hashlib.sha256(b"".join(k.encode() + b"\0" + hashlib.sha256(files[k]).digest()
                                      for k in sorted(files))).hexdigest()
    if digest != SOURCE_HASH:
        raise ValueError("Upstream code does not match pinned DreamerV3 revision")
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(content)
    (root / "embodied/envs").mkdir()
    return root


def inference(agent):
    import jax
    import ninjax as nj

    def observe(state, image, previous, first):
        _, _, tokens = agent.enc({}, {"image": image}, first, training=False, single=True)
        state, _, feat = agent.dyn.observe(state, tokens, {"action": previous}, first, training=False, single=True)
        policy = agent.pol(agent.feat2tensor(feat), 1)["action"]
        return state, policy.pred(), policy.logits

    def pure(fn):
        wrapped = nj.pure(fn)
        return jax.jit(lambda params, key, *args: wrapped(params, *args, seed=key, modify=False)[1])
    return pure(observe)


def empty(n):
    return dict(deter=np.zeros((n, 128), np.float32), stoch=np.zeros((n, 12, 8), np.float32))


def parameters(state):
    return {k: v for k, v in state.items() if k.split("/")[0] in ("dyn", "dec", "enc", "pol", "rew", "con", "val")}


def collect(params, observe, starts, rng, key):
    import jax
    n = len(starts)
    state, world = empty(n), starts.copy()
    prev = np.zeros(n, np.int32)
    actions = []
    for t in range(STEPS):
        state, _, logits = observe(params, jax.random.fold_in(key, t), state, frame(world, t), prev, np.full(n, t == 0))
        # Gumbel-max policy samples with a small uniform exploration component.
        action = np.argmax(np.asarray(logits) + rng.gumbel(size=(n, 3)), -1)
        prev = np.where(rng.random(n) < .15, rng.integers(3, size=n), action).astype(np.int32)
        actions.append(prev)
        world, _ = advance(world, prev, t+1)
    return np.stack(actions, 1)


def fit(agent, c, out):
    import jax
    train, _ = split(c["task"])
    rng = np.random.default_rng(c["seed"])
    key = jax.random.PRNGKey(c["seed"])
    starts = train[rng.integers(len(train), size=512)]
    actions = rng.integers(3, size=(512, STEPS), dtype=np.int32)
    replay = simulate(starts, actions)
    def sample():
        ix = rng.integers(len(starts), size=BATCH)
        return {k: v[ix] for k, v in replay.items()}
    init, update = trainer(agent)
    observe = inference(agent)
    state = init({}, sample(), seed=key)
    history = []
    for i in range(1, c["updates"] + 1):
        state, losses = update(state, sample(), seed=jax.random.fold_in(key, i))
        if i == 1 or i % 100 == 0 or i == c["updates"]:
            point = {k.split("/")[-1]: float(v) for k, v in losses.items()}
            if not all(map(math.isfinite, point.values())):
                raise ValueError("Nonfinite training losses")
            history.append(dict(update=i, **point))
            print(c["task"], c["seed"], i, "image", round(point["image"], 4),
                  "reward", round(point["rew"], 4), flush=True)
        if i % 100 == 0 and i < c["updates"]:
            batch = train[rng.integers(len(train), size=64)]
            act = collect(parameters(state), observe, batch, rng, jax.random.fold_in(key, 10000+i))
            starts = np.concatenate([starts, batch])
            actions = np.concatenate([actions, act])
            more = simulate(batch, act)
            replay = {k: np.concatenate([v, more[k]]) for k, v in replay.items()}
    np.savez_compressed(out / "experience.npz", starts=starts, actions=actions)
    params = {k: np.asarray(v) for k, v in parameters(state).items()}
    np.savez_compressed(out / "dreamer.npz", **params)
    (out / "losses.json").write_text(json.dumps(history, allow_nan=False))
    return params, history


def imagine(agent):
    """The prior receives actions and a latent state, never future observations."""
    import jax
    import jax.numpy as jnp
    import ninjax as nj

    def predict(state, actions):
        n, length = actions.shape
        features = []
        for t in range(length):
            state, (step, _) = agent.dyn.imagine(state, {"action": actions[:, t]}, 1, training=False, single=True)
            features.append(step)
        feat = jax.tree.map(lambda *xs: jnp.stack(xs, 1), *features)
        x = agent.feat2tensor(feat)
        reward = agent.rew(x, 2).pred()
        survival = agent.con(x, 2).prob(1)
        values = agent.val(x, 2).pred()
        return feat, reward, survival, values

    def plan(state, actions):
        _, r, cont, val = predict(state, actions)
        # Continuation already includes the Dreamer discount. Bootstrap once.
        total = val[:, -1]
        for t in reversed(range(actions.shape[1])):
            total = r[:, t] + cont[:, t] * total
        return total

    def video(state, actions):
        feat, r, _, _ = predict(state, actions)
        _, _, pred = agent.dec({}, feat, jnp.zeros(actions.shape, bool), training=False)
        return pred["image"].pred(), r, feat["stoch"].argmax(-1)

    def compile_fn(fn):
        pure = nj.pure(fn)
        return jax.jit(lambda p, key, s, a: pure(p, s, a, seed=key, modify=False)[1])
    return compile_fn(plan), compile_fn(video)


def choose(plan, params, state, length, key):
    candidates = np.asarray(list(itertools.product(range(3), repeat=length)), np.int32)
    n, paths = len(state["deter"]), len(candidates)
    starts = {k: np.repeat(np.asarray(v), paths * PARTICLES, axis=0) for k, v in state.items()}
    actions = np.tile(np.repeat(candidates, PARTICLES, axis=0), (n, 1))
    samples = np.asarray(plan(params, key, starts, actions)).reshape(n, paths, PARTICLES)
    scores = samples.mean(-1)
    return candidates[scores.argmax(1), 0], scores


def rollout(agent, params, c, test, name, observe, plan):
    import jax
    key = jax.random.PRNGKey(c["seed"] + 100000)
    if name == "Random":
        return np.random.default_rng(c["seed"] + 100000).integers(3, size=(len(test), STEPS), dtype=np.int32), []
    n = len(test)
    latent, world, prev = empty(n), test.copy(), np.zeros(n, np.int32)
    actions, scores = [], []
    for t in range(STEPS):
        latent, actor, _ = observe(params, jax.random.fold_in(key, t), latent, frame(world, t),
                                   prev, np.full(n, t == 0))
        if name == "Actor":
            prev = np.asarray(actor, np.int32)
        else:
            length = min(c["horizon"], STEPS - t)
            prev, estimates = choose(plan, params, latent, length, jax.random.fold_in(key, 100+t))
            scores.append(estimates)
        actions.append(prev)
        world, _ = advance(world, prev, t+1)
    return np.stack(actions, axis=1), scores


def forecast(params, observe, video, prefix, actions, key):
    """Condition on frames 0 and 1. Roll out six more frames without feedback."""
    import jax
    assert prefix.shape == (len(actions), CONTEXT, SIZE, SIZE, 3)
    n = len(prefix)
    count = n * PARTICLES
    latent, prev = empty(count), np.zeros(count, np.int32)
    for t in range(CONTEXT):
        current = np.repeat(prefix[:, t], PARTICLES, axis=0)
        latent, _, _ = observe(params, jax.random.fold_in(key, t), latent, current, prev, np.full(count, t == 0))
        prev = np.repeat(actions[:, t], PARTICLES, axis=0)
    future = np.repeat(actions[:, CONTEXT-1:], PARTICLES, axis=0)
    images, rewards, codes = video(params, jax.random.fold_in(key, 10), latent, future)
    average = lambda x: np.asarray(x).reshape(n, PARTICLES, *x.shape[1:]).mean(1)
    rgb = np.rint(average(images) * 255).clip(0, 255).astype(np.uint8)
    return rgb, average(rewards), np.asarray(codes)[::PARTICLES]


def pack(frame):
    import base64
    return base64.b64encode(frame.tobytes()).decode("ascii")


def unpack(encoded):
    import base64
    return np.frombuffer(base64.b64decode(encoded, validate=True), np.uint8).reshape(SIZE, SIZE, 3)


def metrics(rows):
    result = {}
    for name in POLICIES:
        trials = [row["runs"][name] for row in rows]
        result[name] = dict(catches=sum(x["rewards"][-1] > 0 for x in trials),
                            mean=float(np.mean([sum(x["rewards"]) for x in trials])))
    grouped = [trial for row in rows for trial in row["forecasts"]]
    actual = np.array([[unpack(f) for f in trial["frames"]] for trial in grouped], float)
    pred = np.array([[unpack(f) for f in trial["predicted"]] for trial in grouped], float)
    future = actual[:, CONTEXT:]
    mse = lambda x: (((x - future) / 255)**2).mean(axis=(0, 2, 3, 4)).tolist()
    result["video"] = dict(mse=mse(pred), frozen=mse(actual[:, CONTEXT-1:CONTEXT]),
                           rewardMAE=float(np.mean([abs(r-p) for trial in grouped
                               for r, p in zip(trial["rewards"][CONTEXT-1:], trial["predictedRewards"])])))
    return result


def evaluate(agent, params, c):
    import jax
    _, test = split(c["task"])
    observe = inference(agent)
    plan, video = imagine(agent)
    rows = [dict(start=s.tolist(), runs={}, forecasts=[]) for s in test]
    for name in POLICIES:
        actions, scores = rollout(agent, params, c, test, name, observe, plan)
        replay = simulate(test, actions)
        for i, row in enumerate(rows):
            row["runs"][name] = dict(actions=actions[i].tolist(), rewards=replay["reward"][i, 1:].tolist(),
                                     scores=[x[i].tolist() for x in scores])
    # Identical two-frame context and random numbers for all branches.
    branches = [np.random.default_rng(c["seed"] + 200000).integers(3, size=(len(test), STEPS), dtype=np.int32)]
    for action in range(3):
        sequence = np.full_like(branches[0], action)
        sequence[:, 0] = branches[0][:, 0]
        branches.append(sequence)
    key = jax.random.PRNGKey(c["seed"] + 300000)
    for sequence in branches:
        replay = simulate(test, sequence)
        images, rewards, codes = forecast(params, observe, video, replay["image"][:, :CONTEXT], sequence, key)
        for i, row in enumerate(rows):
            row["forecasts"].append(dict(actions=sequence[i].tolist(), frames=list(map(pack, replay["image"][i])),
                predicted=list(map(pack, images[i])), predictedRewards=rewards[i].tolist(),
                rewards=replay["reward"][i, 1:].tolist(), codes=codes[i].tolist()))
    return rows


def report(agent, params, c, history, out):
    from importlib.metadata import version
    rows = evaluate(agent, params, c)
    scores = metrics(rows)
    result = dict(schema=29, revision=REVISION, config=c, rows=rows, scores=scores, history=history,
                  runtime={p: version(p) for p in ("jax", "jaxlib", "numpy", "ninjax", "elements", "optax")},
                  parameters=sum(v.size for v in params.values()))
    (out / "world-result.json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":")))
    print(c, scores, flush=True)
    return result


def load_model(folder, c):
    if c != json.loads((folder / "world-job.json").read_bytes()):
        raise ValueError("Checkpoint configuration mismatch")
    with np.load(folder / "dreamer.npz", allow_pickle=False) as archive:
        params = dict(archive)
    if len(params) != 72 or any(not np.isfinite(p).all() for p in params.values()):
        raise ValueError("Invalid model weights")
    return params, json.loads((folder / "losses.json").read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if JOB is None:
        parser.add_argument("job", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source", type=Path, help="Pinned upstream GitHub ZIP for offline use")
    parser.add_argument("--replay", type=Path, help="Re-evaluate a trained run without updating weights")
    args = parser.parse_args()
    c = validate(JOB if JOB is not None else json.loads(args.job.read_text(encoding="utf-8-sig")))
    if args.output:
        out = args.output.resolve()
        out.mkdir(parents=True, exist_ok=False)
    else:
        out = Path(tempfile.mkdtemp(prefix="replica29-", dir=".")).resolve()
    (out / "world-job.json").write_text(json.dumps(c, indent=2))
    with tempfile.TemporaryDirectory(prefix="world29-") as tmp:
        agent = core(prepare_source(Path(tmp), args.source))
        params, losses = load_model(args.replay, c) if args.replay else fit(agent, c, out)
        report(agent, params, c, losses, out)
    print(out)


if __name__ == "__main__":
    main()
