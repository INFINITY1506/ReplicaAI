import hashlib
import json
from pathlib import Path
import unittest
import rl_runner as rl


class PolicyTests(unittest.TestCase):
    def test_archive(self):
        for algo in rl.ENVS:
            root = Path(__file__).parent/'rl_pilots'/algo
            r = json.loads((root/'rl-result.json').read_bytes())
            c = rl.validate(r['config'])
            self.assertEqual(rl.summarize(c, r['trials'], r['baseline']), r['summary'])
            for i,t in enumerate(r['trials']):
                data = (root/f'policy-{c["seed"]+i}.safetensors').read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), t['sha256'])

    def test_bounds(self):
        c = dict(algorithm='PPO',env='CartPole-v1',steps=2048,episodes=5,runs=1,seed=42,lr=.0003,gamma=.99,target=None)
        for patch in [dict(steps=True),dict(algorithm='SAC'),dict(runs=10),dict(seed=1000000),
                      dict(gamma=float('nan')),dict(env='plugin:Unknown'),dict(extra='arbitrary')]:
            with self.assertRaises(ValueError):
                rl.validate(dict(c, **patch))
        for algo, envs in rl.ENVS.items():
            for env in envs:
                rl.validate(dict(c, algorithm=algo, env=env))

    def test_seed_sd_and_target(self):
        trial = dict(evaluation=dict(mean=-100))
        report = rl.summarize(dict(target=-90), [trial], dict(mean=-200))
        self.assertEqual(report, dict(mean=-100, seedStd=None, improvement=100, gap=-10))
