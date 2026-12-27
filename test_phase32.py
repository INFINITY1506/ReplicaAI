import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

if importlib.util.find_spec("torch"):
    import torch
    import federated_runner as f
else:
    f = None


class Recorded(unittest.TestCase):
    def test_pilots(self):
        root = Path(__file__).with_name("federated_pilots")
        self.assertEqual(len(list(root.glob("*.json"))), 12)
        for path in root.glob("*.json"):
            r = json.loads(path.read_bytes())
            self.assertEqual(len(r["runs"]), 8)
            self.assertEqual(np.sum(r["layout"], axis=0).tolist(), [1000]*10)
            for run in r["runs"]:
                self.assertEqual(len(run["history"]), 12)
                for i, row in enumerate(run["history"], 1):
                    self.assertEqual(row["round"], i)
                    self.assertEqual(sum(row["perClass"]), sum(row["perModel"]))
                    self.assertEqual(row["accuracy"], sum(row["perModel"])/(len(row["perModel"])*1000))
                    self.assertEqual(row["up"]+row["down"]+row["peer"],
                                     (7880 if run["encoding"] == "FP32" else 1974)*200)
                    if run["privacy"] == "Gaussian DP":
                        self.assertAlmostEqual(row["epsilon"], i/18+2*math.sqrt(i/18*math.log(1e5)))
                    else:
                        self.assertIsNone(row["epsilon"])


@unittest.skipUnless(f, "Use the federated CPU environment")
class Federation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.c = dict(f.DEFAULT, rounds=2, epochs=1, clients=20)
        y = np.repeat(np.arange(10), 1000).astype(np.uint8)
        x = np.random.default_rng(123).integers(0, 255, size=(len(y), 28, 28), dtype=np.uint8)
        cls.data = x, y, x[::10], y[::10]

    def test_config(self):
        for change in [dict(seed=True), dict(clients=0), dict(noise=0), dict(mu=math.inf),
                       dict(privacy="Gaussian DP"), dict(method="Ring", privacy="Gaussian DP"),
                       dict(partition="unknown"), dict(extra=0)]:
            self.assertRaises(ValueError, f.validate, {**self.c, **change})

    def test_matched_partitions(self):
        y = np.repeat(np.arange(10), 1200)
        for n in (20, 50, 100):
            c = dict(self.c, clients=n)
            skew = f.partition(y, c)
            balanced = f.partition(y, dict(c, partition="IID"))
            self.assertEqual(len(np.unique(skew)), 10000)
            np.testing.assert_array_equal(np.sort(skew.ravel()), np.sort(balanced.ravel()))
            for block, span in [(skew, 2), (balanced, 10)]:
                for row in block:
                    _, counts = np.unique(y[row], return_counts=True)
                    self.assertEqual(counts.tolist(), [10000//n//span]*span)

    def test_local_independence_and_proximal_penalty(self):
        x, y, _, _ = f.prepare(self.data, self.c)
        w = torch.zeros(len(x), f.FEATURES, f.CLASSES)
        ref = f.local_steps(x, y, w, 1, 0., 33)
        prox = f.local_steps(x, y, w, 1, .5, 33)
        self.assertFalse(torch.equal(ref, prox))
        x[0].zero_()
        changed = f.local_steps(x, y, w, 1, 0., 33)
        self.assertTrue(torch.equal(ref[1:], changed[1:]))
        self.assertFalse(torch.equal(ref[0], changed[0]))
        self.assertEqual(w.abs().sum(), 0)

    def test_transport_and_neighbors(self):
        x = torch.zeros(6, f.FEATURES, f.CLASSES)
        x[0].fill_(.9)
        y, sent = f.gossip(x, "FP32")
        self.assertEqual(sent, 6*2*7880)
        torch.testing.assert_close(y[:, 0, 0], torch.tensor([.3, .3, 0., 0., 0., .3]))
        torch.testing.assert_close(y.mean(0), x.mean(0))
        x[0, 0, 0] = .101
        z, size = f.transmit(x, "INT8")
        self.assertEqual(size, 6*1974)
        self.assertLessEqual((z-x).abs().max().item(), .9/254+1e-6)
        self.assertFalse(torch.equal(x, z))

    def test_clipping_privacy_and_averaging(self):
        updates = torch.zeros(20, 1, 2)
        updates[0, 0] = torch.tensor([3., 4.])
        torch.testing.assert_close(f.aggregate(updates, "Off", self.c), updates.mean(0, keepdim=True))
        c = f.aggregate(updates, "Clip only", self.c)
        torch.testing.assert_close(c[0, 0], torch.tensor([.03, .04]))
        self.assertAlmostEqual((c-f.aggregate(-updates, "Clip only", self.c)).norm().item(), 2/20)
        torch.manual_seed(0)
        a = f.aggregate(updates, "Gaussian DP", self.c)
        torch.manual_seed(0)
        b = f.aggregate(updates, "Gaussian DP", self.c)
        self.assertFalse(torch.equal(a, b))
        self.assertAlmostEqual(f.privacy_cost(12, 3), 6.2075271208970335)
        self.assertLess(f.privacy_cost(12, 5), f.privacy_cost(12, 3))

    def test_release_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            r = f.run(self.c, self.data, root)
            self.assertEqual(r, f.run(self.c, self.data, replay=root))
            self.assertRaises(ValueError, f.run, dict(self.c, seed=7), self.data, replay=root)
            r["runs"][-1]["history"][0]["accuracy"] = -1
            (root/"federated-result.json").write_text(json.dumps(r))
            self.assertRaises(ValueError, f.run, self.c, self.data, replay=root)
