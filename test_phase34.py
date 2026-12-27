import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

if importlib.util.find_spec("torch"):
    import torch
    import ssl_runner as m
else:
    m = None


class Recorded(unittest.TestCase):
    def test_pilots(self):
        files = list(Path(__file__).with_name("ssl_pilots").glob("*.json"))
        self.assertEqual(len(files),12)
        for path in files:
            r = json.loads(path.read_bytes())
            self.assertEqual(r["schema"],34)
            self.assertEqual(set(r["runs"]),{"Random","BYOL","MoCo","SimCLR"})
            for name,row in r["runs"].items():
                self.assertEqual(len(row["loss"]),0 if name=="Random" else 8)
                self.assertEqual([p["budget"] for p in row["probes"]],[10,100])
                for p in row["probes"]:
                    self.assertEqual(len(p["gallery"]),120)
                    self.assertEqual(np.trace(p["confusion"]),p["correct"])
                    self.assertEqual(np.sum(p["confusion"],axis=1).tolist(),[100]*10)


@unittest.skipUnless(m, "Use the SSL training environment")
class Learning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.c = dict(m.DEFAULT,epochs=1,batch=64,queue=256)
        rng = np.random.default_rng(7)
        cls.y = np.arange(2000)%10
        cls.yt = np.arange(1000)%10
        x,xt = [rng.integers(0,256,(n,28,28),dtype=np.uint8) for n in (2000,1000)]
        cls.data = m.prepare((x,cls.y,xt,cls.yt),42,320)

    def test_labels_do_not_select_pretraining_examples(self):
        pre, probe, test = m.split(self.y,self.yt,42,320)
        self.assertEqual(len(set(pre).intersection(probe.flat)),0)
        self.assertEqual(len(np.unique(probe)),1000)
        np.testing.assert_array_equal(self.y[probe], self.yt[test])
        np.testing.assert_array_equal(m.split((self.y+1)%10,self.yt,42,320)[0],pre)

    def test_views(self):
        x = self.data[0]
        gen = torch.Generator().manual_seed(8)
        a,b = [m.augment(x,"Strong",gen) for _ in range(2)]
        self.assertFalse(torch.equal(a,b))
        self.assertTrue(torch.equal(a,m.augment(x,"Strong",torch.Generator().manual_seed(8))))
        self.assertTrue(torch.all((a>=0)&(a<=1)))

    def test_simclr_excludes_self_and_pairs_both_directions(self):
        z = torch.eye(2).repeat(2,1)
        self.assertAlmostEqual(float(m.ntxent(z,.5)),math.log(1+2*math.exp(-2)),places=6)
        self.assertGreater(m.ntxent(z[[0,1,3,2]],.5),m.ntxent(z,.5))

    def test_moco_queue_and_target(self):
        q = torch.eye(2,requires_grad=True)
        k, queue = q.detach().clone().requires_grad_(), torch.zeros_like(q,requires_grad=True)
        loss = m.contrast(q,k,queue,.5)
        self.assertAlmostEqual(float(loss.detach()),math.log(1+2*math.exp(-2)),places=6)
        loss.backward()
        self.assertIsNotNone(q.grad)
        self.assertIsNone(k.grad)
        self.assertIsNone(queue.grad)
        a,b = torch.nn.Linear(2,2),torch.nn.Linear(2,2)
        before = a.weight.detach().clone()
        m.update_target(a,b,.9)
        torch.testing.assert_close(a.weight,.9*before+.1*b.weight)
        first,_ = m.pretrain("MoCo", self.data[0], self.c)
        second,_ = m.pretrain("MoCo", self.data[0], dict(self.c,queue=1024))
        self.assertFalse(torch.equal(first[1].weight,second[1].weight))

    def test_byol_stop_gradient_and_symmetry(self):
        target = torch.eye(4,requires_grad=True)
        pred = torch.eye(4,requires_grad=True)
        self.assertEqual(m.byol_loss(pred.roll(2,0),target).item(),0.)
        loss = m.byol_loss(pred,target)
        self.assertEqual(loss.item(),2.)
        loss.backward()
        self.assertIsNone(target.grad)
        self.assertGreater(float(pred.grad.abs().sum()),0)

    def test_frozen_and_nested(self):
        encoder,_ = m.pretrain("SimCLR",self.data[0],self.c)
        before = {k:v.clone() for k,v in encoder.state_dict().items()}
        w = m.freeze(encoder)
        features = m.encode(self.data[1],w)
        torch.testing.assert_close(features,encoder(self.data[1]),atol=1e-5,rtol=1e-5)
        self.assertFalse(features.requires_grad)
        low = m.fit(features,10)
        changed = features.clone()
        changed.view(10,100,-1)[:,10:] = 0
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(low,m.fit(changed,10))))
        for key,value in encoder.state_dict().items():
            self.assertTrue(torch.equal(value,before[key]))

    def test_retrain_replay_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"original"
            r = m.run(self.c,self.data,out)
            self.assertEqual(r,m.run(self.c,self.data,replay=out))
            self.assertEqual(r,m.run(self.c,self.data,Path(tmp)/"repeat"))
            for name in m.METHODS:
                self.assertNotEqual(r["runs"][name]["encoder"],r["runs"]["Random"]["encoder"])
            r["runs"]["BYOL"]["probes"][0]["correct"] += 1
            (out/"ssl-result.json").write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError,"mismatch"):
                m.run(self.c,self.data,replay=out)

    def test_validation(self):
        for k,v in [("batch",0),("epochs",True),("seed",-1),("queue",17),("extra",1),
                    ("temperature",0),("momentum",1),("method","DINO")]:
            with self.assertRaises(ValueError):
                m.validate(dict(self.c,**{k:v}))
