"""ReplicaAI Phase 20: train or replay classic-control policies on CPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics as stats
import tempfile

JOB = None
DISCRETE = ('CartPole-v1', 'Acrobot-v1', 'MountainCar-v0')
CONTINUOUS = ('Pendulum-v1', 'MountainCarContinuous-v0')
ENVS = {'PPO': DISCRETE + CONTINUOUS, 'DQN': DISCRETE, 'SAC': CONTINUOUS}
EVAL_START = 1_000_000


def validate(c):
    fields = {'algorithm','env','steps','seed','runs','episodes','gamma','lr','target'}
    if not isinstance(c, dict) or set(c) != fields:
        raise ValueError('Invalid job fields')
    if not isinstance(c['algorithm'], str) or c['env'] not in ENVS.get(c['algorithm'], ()):
        raise ValueError('Incompatible algorithm and action space')
    for k, lo, hi in [('steps', 1000, 500000), ('seed', 0, 999990), ('runs', 1, 5), ('episodes', 5, 50)]:
        if type(c[k]) is not int or not lo <= c[k] <= hi:
            raise ValueError('Invalid '+k)
    for k, lo, hi in [('lr', 1e-6, .01), ('gamma', .8, 1.), ('target', -1e6, 1e6)]:
        v = c[k]
        if k == 'target' and v is None:
            continue
        if type(v) not in (int, float) or not lo <= v <= hi:
            raise ValueError('Invalid '+k)
    return c


def options(algo):
    if algo == 'PPO':
        return dict(n_steps=256, batch_size=64, n_epochs=10)
    return dict(buffer_size=50000, learning_starts=500, batch_size=128, gradient_steps=1,
                **(dict(train_freq=4, target_update_interval=500, exploration_fraction=.25)
                   if algo == 'DQN' else dict(train_freq=1, policy_kwargs=dict(net_arch=[128,128]))))


def evaluate(env, policy, episodes, trace=None):
    rows = []
    for seed in range(EVAL_START, EVAL_START+episodes):
        state, _ = env.reset(seed=seed)
        record = trace is not None and seed == EVAL_START
        if record:
            trace.append(state.tolist())
        env.action_space.seed(seed+EVAL_START)
        total = 0.
        for t in range(1, env.spec.max_episode_steps+1):
            action = env.action_space.sample() if policy is None else policy.predict(state, deterministic=True)[0]
            state, reward, terminated, truncated, _ = env.step(action)
            if record:
                trace.append(state.tolist())
            total += float(reward)
            if terminated or truncated:
                break
        if not math.isfinite(total):
            raise ValueError('Nonfinite episode return')
        rows.append(dict(seed=seed, length=t, reward=total, terminated=bool(terminated), truncated=bool(truncated)))
    return dict(mean=stats.mean(r['reward'] for r in rows), episodes=rows)


def summarize(c, trials, baseline):
    means = [x['evaluation']['mean'] for x in trials]
    mean = stats.mean(means)
    return dict(mean=mean, seedStd=stats.stdev(means) if len(means)>1 else None,
                improvement=mean-baseline['mean'],
                gap=None if c['target'] is None else mean-c['target'])


def run(c, output, replay=None):
    validate(c)
    import torch
    import gymnasium as gym
    import stable_baselines3 as sb
    from safetensors.torch import save_file, load_file
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Use an empty output directory')
    algo = c['algorithm']
    kwargs = options(algo)
    if replay:
        saved = json.loads((replay/'rl-result.json').read_text(encoding='utf8'))
        if c != saved['config'] or saved['schema'] != 20:
            raise ValueError('Checkpoint configuration mismatch')
    test = gym.make(c['env'])
    trials = []
    trace = []
    try:
        baseline = evaluate(test, None, c['episodes'])
        for i in range(c['runs']):
            seed = c['seed'] + i
            name = f'policy-{seed}.safetensors'
            env = gym.make(c['env'])
            try:
                model = getattr(sb, algo)('MlpPolicy', env, device='cpu', seed=seed,
                                          learning_rate=c['lr'], gamma=c['gamma'], **kwargs)
                if replay:
                    data = (replay/name).read_bytes()
                    original = saved['trials'][i]
                    steps = original['steps']
                    if hashlib.sha256(data).hexdigest() != original['sha256']:
                        raise ValueError('Checkpoint hash mismatch')
                    (output/name).write_bytes(data)
                else:
                    model.learn(total_timesteps=c['steps'])
                    steps = model.num_timesteps
                    save_file({k:v.detach().cpu().contiguous().clone() for k,v in model.policy.state_dict().items()}, str(output/name))
                model.policy.load_state_dict(load_file(str(output/name)), strict=True)
                result = evaluate(test, model, c['episodes'], trace if i == 0 else None)
                trials.append(dict(seed=seed, steps=steps, file=name,
                                   sha256=hashlib.sha256((output/name).read_bytes()).hexdigest(), evaluation=result))
                print(algo, c['env'], seed, steps, result['mean'], flush=True)
            finally:
                env.close()
    finally:
        test.close()
    report = dict(schema=20, mode='replay' if replay else 'train', config=c, options=kwargs,
                  runtime=dict(torch=torch.__version__, gymnasium=gym.__version__, sb3=sb.__version__, device='cpu'),
                  baseline=baseline, trials=trials, trace=trace, summary=summarize(c, trials, baseline))
    (output/'rl-result.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
    print(output, report['summary'], flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('job', nargs='?', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--replay', type=Path, help='Directory containing rl-result.json and policy files')
    args = parser.parse_args()
    if args.job and args.replay:
        parser.error('Replay reads the original report. Omit the job file.')
    config = JOB
    if args.replay:
        config = json.loads((args.replay/'rl-result.json').read_text(encoding='utf8'))['config']
    elif args.job:
        config = json.loads(args.job.read_text(encoding='utf8'))
    run(validate(config), args.output or Path(tempfile.mkdtemp(prefix='replica20-', dir='.')), args.replay)
