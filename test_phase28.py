import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

import vla_runner as v

ROOT = Path(__file__).parent / "vla_pilots"
SMALL = dict(policy=v.DIFF, demos=32, scenes=4, seed=87)
SPATIAL = dict(policy=v.OPEN, episodes=5, task=0, seed=42)


class VisionLanguageAction(unittest.TestCase):
    def test_contract(self):
        for job in [SMALL, SPATIAL]:
            self.assertEqual(v.validate(job), job)
            for patch in ({"seed": True}, {"seed": -1}, {"path": "custom"}, {"policy": "real"}):
                self.assertRaises(ValueError, v.validate, {**job, **patch})
        for job in [dict(SMALL, demos=33), dict(SMALL, scenes=10), dict(SPATIAL, episodes=3),
                    dict(SPATIAL, task=10), dict(SPATIAL, task=False), dict(SPATIAL, task=-1)]:
            self.assertRaises(ValueError, v.validate, job)
        self.assertEqual(v.language("Move the cube onto the blue pad"), [0, 1])
        self.assertEqual(v.language(v.COMMANDS[0]), [1, 0])
        for text in ("place it", "put the block on the red and blue pad", "move the robot"):
            self.assertRaises(ValueError, v.language, text)

    def test_decode(self):
        stats = {"mask": [True]*6 + [False], "q01": [-1]*7, "q99": [1]*7}
        self.assertAlmostEqual(v.decode([31999]*7, stats)[0], -254/255)
        self.assertEqual(v.decode([31999]*7, stats)[-1], 1)
        self.assertEqual(v.decode([31744]*7, stats)[-1], -1)
        for ids in [[31999]*6, [32000]*7, [2]*7, [31999.0]*7]:
            self.assertRaises(ValueError, v.decode, ids, stats)

    def test_success_requires_pick_release_and_distance(self):
        target = [0, 0, .425]
        end = [*target, .1, .2, .3, .04, .04]
        start = [0, 0, .52]
        self.assertTrue(v.score([start, end], target)[1])
        self.assertFalse(v.score([end], target)[1])
        self.assertFalse(v.score([start, end[:-1] + [.01]], target)[1])
        self.assertFalse(v.score([start, [.05] + end[1:]], target)[1])

    def test_paired_pilots(self):
        seen = set()
        for seed in [42, 5042, 10042]:
            report = json.loads((ROOT / f"vla-fetch-{seed}.json").read_bytes())
            c = v.validate(report["config"])
            self.assertEqual(c, dict(policy=v.DIFF, seed=seed, scenes=16, demos=192))
            self.assertEqual(report["metrics"], v.summarize(report["rows"]))
            train = set(range(seed, seed + c["demos"]//2))
            test = {row["seed"] for row in report["rows"]}
            self.assertEqual(test, set(range(seed+3000, seed+3016)))
            self.assertFalse(train & test or (train | test) & seen)
            seen.update(train | test)
            for row in report["rows"]:
                start = row["guided"][0]["trace"][0][:3]
                np.testing.assert_allclose(v.pads(row["seed"], start), row["targets"], atol=1e-8)
                np.testing.assert_allclose(row["centers"], np.array([start, *row["targets"]])[:, :2], atol=.005)
                self.assertEqual(row["noText"][0]["trace"], row["noText"][1]["trace"])

    def test_openvla_pilot(self):
        report = json.loads((ROOT / "vla-spatial.json").read_bytes())
        self.assertEqual(v.validate(report["config"]), SPATIAL)
        self.assertEqual((report["model"], report["revision"]), (v.MODEL, v.REVISION))
        self.assertEqual(report["success"], sum(x["success"] for x in report["rows"])/5)
        self.assertEqual([x["state"] for x in report["rows"]], list(range(5)))
        for row in report["rows"]:
            self.assertEqual(len(row["shots"]), 1 + (len(row["actions"])+4)//5)
            self.assertTrue(row["success"] or len(row["actions"]) == 220)

    @unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch", "gymnasium_robotics", "safetensors")),
                         "Run in the VLA simulation environment")
    def test_diffusion_simulation(self):
        import torch
        torch.set_num_threads(2)
        torch.manual_seed(SMALL["seed"])
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            report = v.run_diffusion(SMALL, out)
            with np.load(out / "demonstrations.npz", allow_pickle=False) as data:
                self.assertEqual(data["chunks"].shape, (1600, 8, 4))
                self.assertTrue(np.array_equal(data["rgb"][0], data["rgb"][1]))
                self.assertTrue(np.array_equal(data["chunks"][49, 0], data["chunks"][49, -1]))
            replay = v.run_diffusion(SMALL, out, out / "diffusion.safetensors")
            for a, b in zip(report["rows"], replay["rows"]):
                for k in ("guided", "noRGB", "noText"):
                    for i in range(2):
                        self.assertEqual(a[k][i]["actions"], b[k][i]["actions"])
                        self.assertEqual(a[k][i]["trace"], b[k][i]["trace"])
