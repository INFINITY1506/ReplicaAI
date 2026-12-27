import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

if importlib.util.find_spec("torch"):
    import torch
    import semi_runner as m
else:
    m = None


class Recorded(unittest.TestCase):
    def test_records(self):
        files = list(Path(__file__).with_name("semi_pilots").glob("*.json"))
        self.assertEqual(len(files),18)
        for path in files:
            r = json.loads(path.read_bytes())
            self.assertEqual(r["schema"],35)
            self.assertEqual(len(r["runs"]),5)
            for name,item in r["runs"].items():
                self.assertEqual(len(item["history"]),8)
                self.assertEqual(np.trace(item["confusion"]),item["history"][-1]["correct"])
                self.assertEqual(np.sum(item["confusion"],axis=1).tolist(),[100]*10)
                for h in item["history"]:
                    self.assertEqual(len(h["cuts"]),6 if name in ("FixMatch","Pseudo-label") else 0)
                    prev = 4096
                    for used,correct in h["cuts"]:
                        self.assertTrue(0<=correct<=used<=prev)
                        prev = used


@unittest.skipUnless(m, "Use the semi-supervised training environment")
class Learning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.c = dict(m.DEFAULT, epochs=1)
        rng = np.random.default_rng(7)
        cls.data = (rng.integers(0,256,(7000,28,28),dtype=np.uint8),np.arange(7000)%10,
                    rng.integers(0,256,(1000,28,28),dtype=np.uint8),np.arange(1000)%10)
        cls.training,cls.audit = m.prepare(cls.data,cls.c)

    def test_nested_and_disjoint(self):
        previous = set()
        for budget in (1,10,100):
            y,yt = self.data[1::2]
            lab,pool,test = m.split(y,yt,dict(self.c,labels=budget))
            self.assertFalse(set(pool)&set(lab))
            self.assertTrue(previous.issubset(set(lab)))
            self.assertEqual(len(set(pool)),4096)
            self.assertEqual(np.bincount(y[lab]).tolist(),[budget]*10)
            self.assertEqual(np.bincount(yt[test]).tolist(),[100]*10)
            previous = set(lab)

    def test_hidden_truth_cannot_change_learning(self):
        x,y,xt,yt = self.data
        lab,pool,_ = m.split(y,yt,self.c)
        changed = y.copy()
        changed[pool] = (changed[pool]+3)%10
        training,audit = m.prepare((x,changed,xt,yt),self.c)
        for a,b in zip(training,self.training):
            self.assertTrue(torch.equal(a,b))
        self.assertFalse(torch.equal(audit[0],self.audit[0]))
        for name in m.METHODS:
            a = m.train(name,self.c,*training)[0]
            b = m.train(name,self.c,*self.training)[0]
            self.assertTrue(torch.equal(a[1],b[1]))
            for p,q in zip(a[0].parameters(),b[0].parameters()):
                self.assertTrue(torch.equal(p,q))

    def test_threshold_and_detachment(self):
        scores = torch.tensor([[.95,.05],[.2,.8]],requires_grad=True)
        logits = torch.zeros(2,2,requires_grad=True)
        loss = m.hard_loss(scores,logits,.95)
        self.assertAlmostEqual(loss.item(),np.log(2)/2,places=6)
        loss.backward()
        self.assertIsNone(scores.grad)
        self.assertEqual(logits.grad.tolist(),[[-.25,.25],[0.,0.]])
        self.assertEqual(m.hard_loss(scores,logits,.99).item(),0)
        self.assertEqual(m.audit_targets(scores,torch.tensor([1,1])),
                         [[2,1],[2,1],[2,1],[1,0],[1,0],[0,0]])

    def test_mean_teacher(self):
        teacher,student = m.network(),m.network()
        old = [x.detach().clone() for x in teacher.parameters()]
        m.ema(teacher,student,.99)
        for a,b,p in zip(old,student.parameters(),teacher.parameters()):
            torch.testing.assert_close(.99*a+.01*b,p)
        loss,probs = m.unlabeled_loss("Mean Teacher",student,teacher,self.training[2][:64],torch.Generator(),.95)
        loss.backward()
        self.assertFalse(probs.requires_grad)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertGreater(float(student[1].weight.grad.abs().sum()),0)

    def test_consistency_both_views(self):
        a,b = torch.eye(2,requires_grad=True),torch.zeros(2,2,requires_grad=True)
        self.assertEqual(m.consistency(a,a).item(),0)
        m.consistency(a,b).backward()
        self.assertTrue(torch.equal(a.grad,-b.grad))
        self.assertGreater(a.grad.abs().sum(),0)

    def test_matched_updates(self):
        baseline = m.train("Supervised",self.c,*self.training)[0]
        for name in ("FixMatch","Consistency","Pseudo-label"):
            no_extra = m.train(name,dict(self.c,weight=0),*self.training)[0]
            for a,b in zip(baseline[0].parameters(),no_extra[0].parameters()):
                torch.testing.assert_close(a,b)

    def test_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"check"
            arrays = self.training,self.audit
            result = m.run(self.c,arrays,out)
            self.assertEqual(result,m.run(self.c,arrays,replay=out))
            result["runs"]["FixMatch"]["history"][0]["cuts"][0][0]+=1
            (out/"semi-result.json").write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError,"Retraining mismatch"):
                m.run(self.c,arrays,replay=out)

    def test_reject_invalid(self):
        for k,v in [("labels",True),("labels",2),("epochs",1.0),("extra",1),("decay",1),
                    ("seed",-1),("weight",0),("threshold",1.1),("method","unlisted")]:
            with self.assertRaises(ValueError):
                m.validate(dict(self.c,**{k:v}))
