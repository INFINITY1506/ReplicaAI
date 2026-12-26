"""ReplicaAI Phase 30. CPU MAPPO and QMIX experiments in PettingZoo."""
import argparse
import copy
from importlib.metadata import version
import itertools
import json
import math
import os
from pathlib import Path
import tempfile

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np
from gymnasium.spaces import Box, Discrete
from pettingzoo import ParallelEnv
from pettingzoo.classic import rps_v2
import torch
from torch import nn
from torch.distributions import Categorical

JOB = None
STEPS, BATCH, GAMMA = 12, 32, 0.96
TASKS = ("Twin Beacons", "rps_v2")
OPPONENTS = ("Repeat", "Cycle", "Mirror", "Self-play", "Reverse", "Random")
TEST = [(0, 1), (3, 0), (1, 5), (6, 2), (3, 4), (5, 4),
        (8, 9), (12, 8), (9, 11), (13, 10), (11, 14), (14, 13),
        (0, 14), (12, 1), (2, 10), (11, 3), (4, 8), (9, 5),
        (6, 8), (10, 6), (1, 7), (7, 5), (7, 11), (14, 7)]
TRAIN = [p for p in itertools.permutations(range(15), 2)
         if p not in TEST and p[::-1] not in TEST]


def validate(c):
    if type(c) is not dict or set(c) != {"task", "algorithm", "episodes", "seed"}:
        raise ValueError("Invalid multi-agent job")
    if c["task"] not in TASKS or c["algorithm"] not in ("MAPPO", "QMIX"):
        raise ValueError("Choose a supported task and algorithm")
    if c["task"] == "rps_v2" and c["algorithm"] != "MAPPO":
        raise ValueError("QMIX requires a shared team reward. Choose MAPPO for rps_v2.")
    if type(c["episodes"]) is not int or c["episodes"] not in (32, 1024, 4096, 8192):
        raise ValueError("Choose 32, 1024, 4096 or 8192 episodes")
    if type(c["seed"]) is not int or not 0 <= c["seed"] < 2**31:
        raise ValueError("Choose a nonnegative 31-bit seed")
    return c


class TwinBeacons(ParallelEnv):
    """Two interchangeable agents. Neither has an assigned beacon or agent ID."""
    metadata = {"name": "twin_beacons_v0", "render_modes": [], "is_parallelizable": True}
    possible_agents = ["blue", "gold"]
    render_mode = None

    def __init__(self):
        self.agents = []
        self.rng = np.random.default_rng()
        self.obs = {k: Box(-1, 1, (5,), np.float32) for k in self.possible_agents}
        self.acts = {k: Discrete(3) for k in self.possible_agents}
        self.state_space = Box(-1, 1, (3,), np.float32)

    def observation_space(self, agent):
        return self.obs[agent]

    def action_space(self, agent):
        return self.acts[agent]

    def state(self):
        return np.array([(x-7)/7 for x in self.pos] + [self.t/STEPS], np.float32)

    def observe(self):
        return {k: np.array([(x-7)/7, abs(x-2)/12, abs(x-12)/12,
                             (self.pos[1-i]-x)/14, self.t/STEPS], np.float32)
                for i, (k, x) in enumerate(zip(self.agents, self.pos))}

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.agents = self.possible_agents.copy()
        self.pos = tuple((options or {}).get("start", TRAIN[self.rng.integers(len(TRAIN))]))
        if self.pos not in TRAIN and self.pos not in TEST:
            raise ValueError("Unknown start")
        self.t = 0
        return self.observe(), {k: {} for k in self.agents}

    def step(self, actions):
        if not self.agents or set(actions) != set(self.agents):
            raise ValueError("Supply both actions for a live episode")
        if not all(self.acts[k].contains(a) for k, a in actions.items()):
            raise ValueError("Invalid action")
        self.pos = tuple(min(14, max(0, x+int(actions[k])-1))
                         for k, x in zip(self.agents, self.pos))
        self.t += 1
        left, right = sorted(self.pos)
        distance = abs(left-2) + abs(right-12)
        reward = (2 in self.pos) * .5 + (12 in self.pos) * .5 - distance / 10
        reward += (distance == 0) - .5 * (left == right)
        done = self.t == STEPS
        ids = self.agents
        obs = self.observe()
        if done:
            self.agents = []
        return (obs, dict.fromkeys(ids, reward), dict.fromkeys(ids, done),
                dict.fromkeys(ids, False), {k: {} for k in ids})

    def close(self):
        self.agents = []


def tensor(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32)


def network(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 64), nn.Tanh(), nn.Linear(64, 64),
                         nn.Tanh(), nn.Linear(64, outputs))


class Mixer(nn.Module):
    """Nonnegative weights guarantee a monotone joint action value."""
    def __init__(self):
        super().__init__()
        self.w = nn.Linear(3, 2*32)
        self.bias = nn.Linear(3, 32)
        self.final = nn.Linear(3, 32)
        self.value = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, q, state):
        weights = self.w(state).abs().view(-1, 2, 32)
        h = nn.functional.elu((q.unsqueeze(-1)*weights).sum(1) + self.bias(state))
        return (h*self.final(state).abs()).sum(1) + self.value(state).squeeze(-1)


def opponent(kind, t, first, previous, sampled, rng):
    if kind == "Self-play":
        return sampled
    if kind == "Random":
        return int(rng.integers(3))
    if kind == "Mirror":
        return first if t == 0 else previous
    return (first + t * {"Repeat": 0, "Cycle": 1, "Reverse": -1}[kind]) % 3


class Games:
    """Batch simultaneous PettingZoo episodes with a fixed 12-round objective."""
    def __init__(self, duel, n):
        self.duel = duel
        self.envs = [rps_v2.parallel_env(max_cycles=STEPS) if duel else TwinBeacons()
                     for _ in range(n)]
        self.ids = self.envs[0].possible_agents
        self.eye = np.eye(4, dtype=np.float32)

    def reset(self, starts, kinds):
        self.kinds = kinds
        self.starts = starts
        self.last = np.full((len(starts), 2), 3, dtype=int)
        self.prev = self.last.copy()
        self.observations = [env.reset(options=None if self.duel else {"start": p})[0]
                             for env, p in zip(self.envs, starts)]
        self.t = 0
        return self.features()

    def features(self):
        if not self.duel:
            obs = tensor([[o[k] for k in self.ids] for o in self.observations])
            return obs, tensor([e.state() for e in self.envs])
        # Two most recent opponent observations and the player's own last move.
        local = np.concatenate((self.eye[self.last[:, ::-1]], self.eye[self.prev[:, ::-1]],
                                self.eye[self.last]), axis=-1)
        # Only the centralized critic sees both histories and the opponent type.
        context = np.eye(6, dtype=np.float32)[[OPPONENTS.index(k) for k in self.kinds]]
        states = np.concatenate((local, local[:, ::-1], np.repeat(context[:, None], 2, 1),
                                 np.full((*local.shape[:2], 1), self.t/STEPS)), axis=-1)
        return tensor(local), tensor(states)

    def step(self, acts, rng):
        a = acts.numpy().copy()
        rewards = []
        for i, env in enumerate(self.envs):
            if self.duel:
                a[i, 1] = opponent(self.kinds[i], self.t, self.starts[i],
                                   self.last[i, 0], a[i, 1], rng)
            o, r, term, trunc, _ = env.step(dict(zip(self.ids, a[i].tolist())))
            if not all((term[k] or trunc[k]) == (self.t+1 == STEPS) for k in self.ids):
                raise RuntimeError("Unexpected episode boundary")
            self.observations[i] = o
            rewards.append([r[k] for k in self.ids])
        if self.duel:
            self.prev = self.last
            self.last = np.array([[int(o[k]) for k in self.ids[::-1]] for o in self.observations])
            if not np.array_equal(a, self.last):
                raise RuntimeError("Unexpected RPS observation")
        self.t += 1
        return *self.features(), tensor(rewards), a.tolist()

    def close(self):
        for env in self.envs:
            env.close()


def mappo(policy, critic, optimizer, batch, duel, mask):
    obs, states, actions, old, rewards, values = map(torch.stack, zip(*batch))
    adv = torch.zeros_like(values)
    gae, nxt = 0., 0.
    for t in reversed(range(STEPS)):
        delta = rewards[t] + GAMMA*nxt - values[t]
        gae = delta + GAMMA*.95*gae
        adv[t], nxt = gae, values[t]
    target = values + adv
    # Only policy-controlled moves enter the update. Scripts provide no labels.
    valid = mask.unsqueeze(0).expand_as(adv)
    obs, actions, old, adv = (x[valid] for x in (obs, actions, old, adv))
    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
    if duel:
        states, target = states[valid], target[valid]
    else:
        target = target[..., 0]
    for _ in range(5):
        dist = Categorical(logits=policy(obs))
        ratio = (dist.log_prob(actions) - old).exp()
        loss = -torch.minimum(ratio*adv, ratio.clamp(.8, 1.2)*adv).mean()
        loss += .5 * (critic(states).squeeze(-1)-target).square().mean()
        loss -= .015 * dist.entropy().mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_([*policy.parameters(), *critic.parameters()], .5)
        optimizer.step()
    return loss.item()


def qmix(policy, mixer, targets, optimizer, buffer):
    # Double-Q action selection with frozen target utilities and mixer.
    for _ in range(24):
        idx = torch.randint(len(buffer[0]), (128,))
        obs, state, a, r, nobs, nstate, alive = (x[idx] for x in buffer)
        q = policy(obs).gather(-1, a.unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            best = policy(nobs).argmax(-1, keepdim=True)
            future = targets[0](nobs).gather(-1, best).squeeze(-1)
            y = r + GAMMA*alive*targets[1](future, nstate)
        loss = nn.functional.smooth_l1_loss(mixer(q, state), y)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_([*policy.parameters(), *mixer.parameters()], 10.)
        optimizer.step()
    return loss.item()

def train(c, policy):
    duel = c["task"] == "rps_v2"
    ppo = c["algorithm"] == "MAPPO"
    rng = np.random.default_rng(c["seed"])
    auxiliary = network(31 if duel else 3, 1) if ppo else Mixer()
    optimizer = torch.optim.Adam([*policy.parameters(), *auxiliary.parameters()],
                                 lr=.003 if ppo else .001)
    if not ppo:
        targets = [copy.deepcopy(policy), copy.deepcopy(auxiliary)]
    games = Games(duel, BATCH)
    buffer, history = None, []
    try:
        for i in range(c["episodes"]//BATCH):
            starts = rng.integers(3, size=BATCH).tolist() if duel else [
                TRAIN[j] for j in rng.integers(len(TRAIN), size=BATCH)]
            kinds = [OPPONENTS[j%4] for j in range(BATCH)] if duel else ["Team"]*BATCH
            mask = torch.tensor([[True, k in ("Self-play", "Team")] for k in kinds])
            obs, state = games.reset(starts, kinds)
            batch, returns = [], torch.zeros(BATCH)
            eps = max(.05, 1 - i*BATCH/(.65*c["episodes"]))
            with torch.no_grad():
                for t in range(STEPS):
                    logits = policy(obs)
                    if ppo:
                        dist = Categorical(logits=logits)
                        a = dist.sample()
                        v = auxiliary(state).squeeze(-1)
                        if not duel:
                            v = v[:, None].expand(-1, 2)
                    else:
                        a = torch.where(torch.rand(BATCH, 2) < eps,
                                        torch.randint(3, (BATCH, 2)), logits.argmax(-1))
                    no, ns, reward, _ = games.step(a, rng)
                    returns += reward[:, 0]
                    if ppo:
                        batch.append((obs, state, a, dist.log_prob(a), reward, v))
                    else:
                        batch.append((obs, state, a, reward[:, 0], no, ns,
                                      torch.full((BATCH,), float(t+1 < STEPS))))
                    obs, state = no, ns
            if ppo:
                loss = mappo(policy, auxiliary, optimizer, batch, duel, mask)
            else:
                fresh = [torch.cat(xs) for xs in zip(*batch)]
                buffer = fresh if buffer is None else [
                    torch.cat((old, new))[-16384:] for old, new in zip(buffer, fresh)]
                loss = qmix(policy, auxiliary, targets, optimizer, buffer)
                if (i+1)%4 == 0:
                    for target, live in zip(targets, (policy, auxiliary)):
                        target.load_state_dict(live.state_dict())
            if not math.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            history.append(dict(episodes=(i+1)*BATCH, loss=loss, mean=returns.mean().item()))
    finally:
        games.close()
    return history, auxiliary


def summarize(rows):
    groups = {}
    for row in rows:
        group = groups.setdefault(row["kind"], dict(count=0, total=0, wins=0, losses=0,
                                                     contacts=0, ordered=0, sameSide=0))
        group["count"] += 1
        group["total"] += sum(row["rewards"])
        if "positions" in row:
            group["contacts"] += sum(x == y for x, y in row["positions"][1:])
            x, y = row["positions"][-1]
            a, b = row["start"]
            if sorted((x, y)) == [2, 12]:
                group["wins"] += 1
                group["ordered"] += int((a-b)*(x-y) > 0)
                group["sameSide"] += int((a-7)*(b-7) > 0)
        else:
            group["wins"] += row["rewards"].count(1)
            group["losses"] += row["rewards"].count(-1)
    for g in groups.values():
        g["total"] = round(g["total"], 5)
    return groups


@torch.no_grad()
def evaluate(c, policy):
    duel = c["task"] == "rps_v2"
    rows = []
    games = Games(duel, len(TEST))
    try:
        for kind in OPPONENTS if duel else ("Team", "Hidden", "Random"):
            rng = np.random.default_rng(c["seed"]+300000)
            torch.manual_seed(c["seed"]+400000)
            starts = [i%3 for i in range(len(TEST))] if duel else TEST
            obs, _ = games.reset(starts, [kind]*len(starts))
            trials = [dict(kind=kind, start=s, actions=[], rewards=[]) for s in starts]
            if not duel:
                for trial in trials:
                    trial["positions"] = [trial["start"]]
            for _ in range(STEPS):
                if duel:
                    a = Categorical(logits=policy(obs)).sample()
                elif kind == "Random":
                    a = torch.randint(3, (len(TEST), 2))
                else:
                    if kind == "Hidden":
                        obs[:, :, 3] = 0
                    a = policy(obs).argmax(-1)
                obs, _, r, actions = games.step(a, rng)
                for i, trial in enumerate(trials):
                    trial["actions"].append(actions[i])
                    trial["rewards"].append(round(r[i, 0].item(), 5))
                    if not duel:
                        trial["positions"].append(games.envs[i].pos)
            rows.extend(trials)
    finally:
        games.close()
    return rows


def run(c, out, replay=None):
    validate(c)
    torch.set_num_threads(1)
    torch.manual_seed(c["seed"])
    policy = network(12 if c["task"] == "rps_v2" else 5, 3)
    if replay:
        if c != json.loads((replay/"marl-job.json").read_bytes()):
            raise ValueError("Checkpoint configuration mismatch")
        with np.load(replay/"policy.npz", allow_pickle=False) as weights:
            policy.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
        if not all(torch.isfinite(p).all() for p in policy.parameters()):
            raise ValueError("Invalid weights")
        history = json.loads((replay/"history.json").read_bytes())
    else:
        history, auxiliary = train(c, policy)
        for name, model in [("policy", policy), ("central", auxiliary)]:
            np.savez_compressed(out/(name+".npz"), **{k: v.numpy() for k, v in model.state_dict().items()})
        (out/"history.json").write_text(json.dumps(history, allow_nan=False))
    rows = evaluate(c, policy.eval())
    result = dict(schema=30, config=c, rows=rows, scores=summarize(rows), history=history,
                  runtime={p: version(p) for p in ("torch", "numpy", "pettingzoo", "gymnasium")})
    (out/"marl-job.json").write_text(json.dumps(c, indent=2))
    (out/"marl-result.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if JOB is None:
        parser.add_argument("job", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    c = validate(JOB if JOB is not None else json.loads(args.job.read_text(encoding="utf-8-sig")))
    if args.output:
        out = args.output.resolve()
        out.mkdir(parents=True, exist_ok=False)
    else:
        out = Path(tempfile.mkdtemp(prefix="replica30-", dir=".")).resolve()
    result = run(c, out, args.replay)
    print(c, result["scores"], out)


if __name__ == "__main__":
    main()
