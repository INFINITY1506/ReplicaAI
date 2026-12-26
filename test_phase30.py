import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

if importlib.util.find_spec("pettingzoo") and importlib.util.find_spec("torch"):
    import marl_runner as m
    import torch
    from pettingzoo.test import parallel_api_test
else:
    m = None

PRESETS = [("MAPPO", "Twin Beacons"), ("QMIX", "Twin Beacons"), ("MAPPO", "rps_v2")]


@unittest.skipUnless(m, "Use the dedicated PettingZoo CPU environment")
class MultiAgent(unittest.TestCase):
    def test_job(self):
        c = dict(task="Twin Beacons", algorithm="QMIX", episodes=32, seed=0)
        self.assertEqual(m.validate(c), c)
        for change in [dict(task="rps_v2"), dict(algorithm="PPO"), dict(task="custom"),
                       dict(seed=True), dict(episodes=30), dict(seed=-1), dict(host="external")]:
            self.assertRaises(ValueError, m.validate, {**c, **change})

    def test_parallel_and_holdout(self):
        env = m.TwinBeacons()
        parallel_api_test(env, num_cycles=36)
        self.assertEqual(len(set(tuple(sorted(x)) for x in m.TEST)), 24)
        for a, b in m.TEST:
            self.assertNotIn((a, b), m.TRAIN)
            self.assertNotIn((b, a), m.TRAIN)
        obs, _ = env.reset(options={"start": (1, 13)})
        self.assertTrue(all(env.observation_space(k).contains(v) for k, v in obs.items()))
        _, rewards, _, _, _ = env.step({"blue": 2, "gold": 0})
        self.assertEqual(rewards, {"blue": 2, "gold": 2})

    def test_mixer(self):
        mixer = m.Mixer()
        state = torch.randn(32, 3)
        q = torch.randn(32, 2, requires_grad=True)
        mixer(q, state).sum().backward()
        self.assertTrue(torch.all(q.grad >= 0))
        self.assertTrue(torch.all(q.grad.sum(0) > 0))

    def test_train_and_replay(self):
        for alg, task in PRESETS:
            with self.subTest(alg=alg, task=task), tempfile.TemporaryDirectory() as d:
                folder = Path(d)
                c = dict(algorithm=alg, task=task, seed=42, episodes=32)
                r = m.run(c, folder)
                self.assertEqual(len(r["rows"]), 144 if task == "rps_v2" else 72)
                self.assertTrue((folder/"central.npz").is_file())
                check = folder/"check"
                check.mkdir()
                replay = m.run(c, check, folder)
                self.assertEqual(r["rows"], replay["rows"])
                self.assertEqual(r["scores"], replay["scores"])
                self.assertRaises(ValueError, m.run, {**c, "seed": 4}, check, folder)

    def test_pilots(self):
        files = list(Path(__file__).with_name("marl_pilots").glob("*.json"))
        self.assertEqual(len(files), 9)
        for path in files:
            report = json.loads(path.read_bytes())
            cfg = m.validate(report["config"])
            self.assertEqual(report["scores"], m.summarize(report["rows"]))
            duel = cfg["task"] == "rps_v2"
            env = m.rps_v2.parallel_env(max_cycles=12) if duel else m.TwinBeacons()
            for i, row in enumerate(report["rows"]):
                env.reset(options=None if duel else {"start": m.TEST[i%24]})
                for t, pair in enumerate(row["actions"]):
                    _, r, _, _, _ = env.step(dict(zip(env.possible_agents, pair)))
                    a, b = [r[k] for k in env.possible_agents]
                    self.assertAlmostEqual(row["rewards"][t], a)
                    self.assertEqual(a, -b if duel else b)
                    if not duel:
                        self.assertEqual(row["positions"][t+1], list(env.pos))
                self.assertFalse(env.agents)
            env.close()
