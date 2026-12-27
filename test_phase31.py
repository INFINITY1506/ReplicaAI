import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

if importlib.util.find_spec("torch"):
    import torch
    import continual_runner as cl
else:
    cl = None


class Recorded(unittest.TestCase):
    def test_reports(self):
        root = Path(__file__).with_name("continual_pilots")
        self.assertEqual(len(list(root.glob("*.json"))), 12)
        for dataset in ("Split", "Permuted"):
            for seed in (42, 5042, 10042):
                reports = [json.loads((root/f"continual-{dataset}{mode}-{seed}.json").read_bytes())
                           for mode in ("", "-Cyclic")]
                for method in reports[0]["runs"]:
                    a, b = [r["runs"][method]["history"] for r in reports]
                    self.assertEqual(a[:5], b[:5])
                    self.assertEqual([h["task"] for h in b], list(range(5))*2)
                    self.assertEqual(sorted(h["task"] for h in a[5:]), list(range(5)))
                    if method == "Progressive":
                        for i in range(4):
                            self.assertEqual(a[i]["predictions"][i], a[4]["predictions"][i])


@unittest.skipUnless(cl, "Use the continual learning CPU environment")
class Continual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A tiny offline fixture for testing control flow, never a benchmark.
        y = np.repeat(np.arange(10), 450).astype(np.uint8)
        x = np.random.default_rng(33).integers(0, 40, size=(len(y), 784), dtype=np.uint8)
        x[np.arange(len(y)), y] = 255
        cls.data = (x, y, x.copy(), y.copy())
        cls.job = dict(cl.DEFAULT, samples=200, epochs=1, memory=32)

    def test_config(self):
        for change in [dict(stream="Other"), dict(method="Online"), dict(memory=0), dict(epochs=True),
                       dict(extra=5), dict(cycles=0), dict(schedule="test"), dict(seed=-1)]:
            self.assertRaises(ValueError, cl.validate, {**self.job, **change})

    def test_disjoint_ids(self):
        for stream in cl.STREAMS:
            s = cl.Stream(dict(self.job, stream=stream), self.data)
            indices = [s.indices(i, "train", cycle) for i in range(5) for cycle in range(3)]
            ids = np.concatenate(indices+[s.indices(i, "val") for i in range(5)])
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(len(set(np.concatenate([s.indices(i, "test") for i in range(5)]))), 1000)

    def test_metrics_and_selection(self):
        history = [dict(task=0, correct=[180]), dict(task=1, correct=[190, 120]),
                   dict(task=2, correct=[130, 160, 190])]
        scores = cl.scores(history)
        self.assertAlmostEqual(scores["forgetting"], .15)
        self.assertAlmostEqual(scores["backward"], -.025)
        self.assertAlmostEqual(scores["accuracy"], .8)
        h = [dict(task=i, validation=[30, 25, 25, 30, 80]) for i in range(5)]
        self.assertEqual(cl.choose(h, "Weakest first"), 1)
        h.append(dict(task=1, validation=[50, 10, 30, 80, 55]))
        self.assertEqual(cl.choose(h, "Weakest first"), 2)
        self.assertEqual(cl.choose(h, "Cyclic"), 1)

    def test_fisher(self):
        torch.set_num_threads(1)
        model = cl.Learner("EWC")
        x, y = cl.Stream(self.job, self.data).get(0, "train")
        model.consolidate(x[:4], y[:4])
        self.assertTrue(all(torch.all(v >= 0) for v in model.precision.values()))
        self.assertAlmostEqual(model.penalty().item(), 0., places=6)
        with torch.no_grad():
            model.columns[0].head.bias.add_(1.)
        self.assertGreater(model.penalty().item(), 0.)

    def test_resume_and_replay(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            part, full = root/"partial", root/"full"
            part.mkdir()
            full.mkdir()
            cl.run(self.job, part, self.data, stop_after=3)
            ref = cl.run(self.job, full, self.data)
            resumed = cl.run(self.job, root, self.data, resume=part)
            self.assertEqual(ref, resumed)
            cl.run(self.job, None, self.data, resume=root, verify=True)
            with np.load(root/"Replay.npz", allow_pickle=False) as saved:
                self.assertEqual(saved["buffer"].shape, (32, 784))
            self.assertRaises(ValueError, cl.run, dict(self.job, seed=4), root, self.data, part)
            with np.load(root/"Sequential.npz", allow_pickle=False) as saved:
                changed = dict(saved)
            changed["net.columns.0.head.bias"][0] = np.nan
            np.savez(root/"Sequential.npz", **changed)
            self.assertRaises(ValueError, cl.run, self.job, None, self.data, root, verify=True)
