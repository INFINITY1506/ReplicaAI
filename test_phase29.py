import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import world_runner as w

SMALL = dict(task="Bounce", updates=50, seed=29, horizon=2)
ROOT = Path(__file__).parent / "world_pilots"


class World(unittest.TestCase):
    def test_config(self):
        self.assertEqual(w.validate(SMALL), SMALL)
        for change in [dict(task="Atari"), dict(horizon=0), dict(seed=True), dict(updates=49),
                       dict(seed=-1), dict(horizon=4), dict(source="external")]:
            self.assertRaises(ValueError, w.validate, {**SMALL, **change})

    def test_split_and_reflection(self):
        for task in w.TASKS:
            train, test = w.split(task)
            self.assertFalse(set(map(tuple, train)) & set(map(tuple, test)))
            self.assertEqual(len(set(map(tuple, test))), 16)
        state, r = w.advance(np.array([[7, 7, 1], [0, 0, -1]]), np.array([2, 0]), 1)
        np.testing.assert_equal(state, [[6, 7, -1], [1, 0, 1]])
        np.testing.assert_allclose(r, [-1/7, -1/7])
        start = np.array([[2, 2, 0]])
        actions = np.ones((1, 7), np.int32)
        trial = w.simulate(start, actions)
        self.assertEqual(trial["reward"][0, -1], 1)
        self.assertRaises(ValueError, w.simulate, start, actions + 2)

    def test_modified_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "bad.zip"
            with zipfile.ZipFile(out, "w") as z:
                z.writestr("repo/dreamerv3/agent.py", "raise RuntimeError()")
            self.assertRaises(ValueError, w.prepare_source, Path(root), out)
            self.assertFalse((Path(root) / "dreamerv3").exists())

    def test_recorded(self):
        for task in w.TASKS:
            _, held = w.split(task)
            for seed in (42, 5042, 10042):
                r = json.loads((ROOT / f"world-{task}-{seed}.json").read_bytes())
                self.assertEqual(w.validate(r["config"]), dict(task=task, updates=3000, horizon=3, seed=seed))
                self.assertEqual(r["revision"], w.REVISION)
                self.assertEqual(r["scores"], w.metrics(r["rows"]))
                self.assertEqual([row["start"] for row in r["rows"]], held.tolist())
                for row in r["rows"]:
                    for run in list(row["runs"].values()) + row["forecasts"]:
                        sim = w.simulate(np.array([row["start"]]), np.array([run["actions"]]))
                        self.assertEqual(sim["reward"][0, 1:].tolist(), run["rewards"])
                        if "frames" in run:
                            self.assertEqual(list(map(w.pack, sim["image"][0])), run["frames"])
                            self.assertEqual(len(run["predicted"]), 6)
                    self.assertTrue(all(x["frames"][:2] == row["forecasts"][0]["frames"][:2]
                                        for x in row["forecasts"]))

    @unittest.skipUnless(importlib.util.find_spec("ninjax"), "Use the CPU world model environment")
    def test_training(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            agent = w.core(w.prepare_source(out))
            (out / "world-job.json").write_text(json.dumps(SMALL))
            params, history = w.fit(agent, SMALL, out)
            self.assertEqual(history[-1]["update"], 50)
            saved, _ = w.load_model(out, SMALL)
            for k in params:
                np.testing.assert_array_equal(params[k], saved[k])
            with np.load(out / "experience.npz", allow_pickle=False) as replay:
                self.assertFalse(set(map(tuple, replay["starts"])) & set(map(tuple, w.split("Bounce")[1])))
            rows = w.evaluate(agent, saved, SMALL)
            self.assertEqual(len(rows), 16)
            self.assertTrue(np.isfinite(w.metrics(rows)["video"]["mse"]).all())
            for row in rows:
                run = row["runs"]["Planner"]
                for i, scores in enumerate(run["scores"]):
                    self.assertEqual(len(scores), 3**min(2, 7-i))
                    self.assertEqual(run["actions"][i], np.argmax(scores) // (len(scores)//3))
