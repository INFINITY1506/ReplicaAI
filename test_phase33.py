import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

if importlib.util.find_spec("torch"):
    import torch
    import meta_runner as m
else:
    m = None


class Recorded(unittest.TestCase):
    def test_reports(self):
        pilots = list(Path(__file__).with_name("meta_pilots").glob("*.json"))
        self.assertEqual(len(pilots), 12)
        for path in pilots:
            r = json.loads(path.read_bytes())
            self.assertEqual(r["schema"], 33)
            self.assertEqual(len(r["domains"]), 2)
            for d in r["domains"]:
                self.assertEqual(sorted(d["classes"]), list(range(5, 10)))
                self.assertEqual(len(d["runs"]), 5)
                for name, rows in d["runs"].items():
                    self.assertEqual(len(rows), 1 if name.endswith("ProtoNet") else 6)
                    for v in rows:
                        self.assertEqual(len(v["hits"]), 100)
                        self.assertEqual(sum(v["hits"])/5000, v["accuracy"])
                        self.assertEqual(sum(i//10 == p for i,p in enumerate(v["first"])), v["hits"][0])


@unittest.skipUnless(m, "Use the meta-learning environment")
class FewShot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        rng = np.random.default_rng(8)
        x = rng.integers(0, 256, (200, 28, 28), dtype=np.uint8)
        y = np.repeat(np.arange(10), 20)
        cls.train = m.pool(x, y, 0)
        cls.tests = {d: m.pool(x, y, 1) for d in m.SOURCES}
        cls.cfg = dict(m.DEFAULT, ways=3, shots=1, episodes=20, updates=20)

    def test_sampling(self):
        self.assertFalse(set(self.train[1]).intersection(self.tests["MNIST"][1]))
        def draw(k):
            return m.sample(self.train[1], np.random.default_rng(9), 3, k, 20)
        classes, s, q = draw(5)
        self.assertGreater(len(set(map(tuple, classes))), 1)
        self.assertTrue(np.array_equal(classes, s[:, :, 0]//20))
        self.assertTrue(np.array_equal(classes, q[:, :, 0]//20))
        self.assertTrue(np.array_equal(draw(1)[1], s[:, :, :1]))
        self.assertTrue(np.array_equal(draw(1)[2], q))
        for support, query in zip(s,q):
            self.assertEqual(len(set(support.flat).union(query.flat)), 45)

    def test_exact_maml_gradient(self):
        support, query, _ = m.tasks(self.train, self.cfg, np.random.default_rng(6), 2)
        w = [p.double().requires_grad_() for p in m.initialize(3, 8)]
        def objective():
            inner = m.step(m.expand(w, 2), support.double(), higher=True)
            return m.loss(m.logits(query.double(), inner)).mean()
        grad = torch.autograd.grad(objective(), w)[2][0, 0].item()
        eps = .00001
        with torch.no_grad():
            w[2][0, 0] += eps
        plus = objective().item()
        with torch.no_grad():
            w[2][0, 0] -= 2*eps
        minus = objective().item()
        self.assertAlmostEqual(grad, (plus-minus)/(2*eps), places=7)

    def test_prototypes(self):
        x = torch.tensor([[[1.,0.],[0.,1.]]])
        w = [torch.eye(2).unsqueeze(0), torch.zeros(1,1,2)]
        # Use the runner's embedding width.
        w[0] = torch.nn.functional.pad(w[0], (0,m.WIDTH-2))
        w[1] = torch.zeros(1,1,m.WIDTH)
        scores = m.prototypes(w, x.repeat_interleave(5, dim=1), x.flip(1), 2)
        self.assertEqual(scores.argmax(-1).tolist(), [[1,0]])

    def test_reptile_moves_toward_adapted_parameters(self):
        c = dict(self.cfg, updates=1)
        p = m.initialize(3, c["seed"])
        w = m.expand([x.requires_grad_() for x in p], 4)
        support, _, _ = m.tasks(self.train, c, np.random.default_rng([c["seed"],0]), 4)
        for _ in range(c["steps"]):
            w = m.step(w, support)
        for actual, start, final in zip(m.train("Reptile", c, self.train),p,w):
            torch.testing.assert_close(actual, .75*start+.25*final.mean(0))

    def test_training_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)/"run"
            r = m.run(self.cfg, self.train, self.tests, out=d)
            self.assertEqual(r, m.run(self.cfg, None, self.tests, replay=d))
            self.assertEqual(r, m.run(self.cfg, self.train, self.tests, out=d.parent/"second"))
            for name in m.METHODS:
                self.assertNotEqual(r["weights"][name][0], r["weights"]["Random SGD"][0])
            r["domains"][1]["runs"]["MAML"][3]["hits"][1] += 1
            (d/"meta-result.json").write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError, "Replay mismatch"):
                m.run(self.cfg, None, self.tests, replay=d)

    def test_single_method(self):
        with tempfile.TemporaryDirectory() as tmp:
            for method in m.METHODS:
                c = dict(self.cfg, method=method, ways=2, shots=5)
                r = m.run(c, self.train, self.tests, out=Path(tmp)/method)
                self.assertEqual(len(r["weights"]), 2)
                self.assertEqual(r["domains"][0]["runs"], r["domains"][1]["runs"])

    def test_reject_invalid(self):
        for k, v in [("ways", 6), ("shots", True), ("episodes", 5000), ("seed", -1),
                     ("method", "other"), ("source","custom"), ("extra", 1), ("steps", 1.0)]:
            with self.assertRaises(ValueError):
                m.validate(dict(self.cfg, **{k:v}))
