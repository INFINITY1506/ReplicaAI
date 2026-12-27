import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

if importlib.util.find_spec("torch"):
    import torch
    import active_runner as m
else:
    m = None


class Pilots(unittest.TestCase):
    def test_budgets(self):
        root = Path(__file__).with_name("active_pilots")
        self.assertEqual(len(list(root.glob("*.json"))),12)
        for ds in ("MNIST","Fashion-MNIST"):
            for seed in (42,5042,10042):
                controls = []
                for batch in (25,50):
                    r = json.loads((root/f"active-{ds}-{batch}-{seed}.json").read_bytes())
                    self.assertEqual(len(r["runs"]),7)
                    self.assertEqual(r["schema"],36)
                    for name,item in r["runs"].items():
                        h = item["history"]
                        self.assertEqual([v["labels"] for v in h],list(range(50,301,batch)))
                        ids = [q["id"] for row in h for q in row["queries"]]
                        self.assertEqual(len(set(ids)),250)
                        self.assertEqual(len(ids),250)
                        self.assertTrue(all(50<=i<2048 for i in ids))
                        self.assertEqual(h[0]["correct"],r["runs"]["Random"]["history"][0]["correct"])
                        if name=="Random":
                            controls.append((ids,[v["correct"] for v in h if v["labels"]%50==0]))
                self.assertEqual(*controls)


@unittest.skipUnless(m,"Use the active learning environment")
class Selection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.c = dict(m.DEFAULT,initial=25,batch=10,rounds=2,seed=7)
        g = torch.Generator().manual_seed(7)
        cls.x = torch.rand(m.POOL,196,generator=g)
        cls.test = torch.rand(1000,196,generator=g)
        cls.y = torch.arange(1000)%10

    def test_oracle(self):
        calls = []
        oracle = m.Oracle(lambda ids:calls.append(ids.tolist()),3)
        oracle.ask(torch.tensor([1,2]))
        for ids in ([1],[3,3],[-1],[2048],[3,4]):
            with self.assertRaises(ValueError):
                oracle.ask(torch.tensor(ids))
        oracle.ask(torch.tensor([0]))
        self.assertEqual(calls,[[1,2],[0]])

    def test_acquisition_before_reveal(self):
        for method in ("Entropy","Committee","Diversity","Hybrid"):
            logs = []
            for offset in (0,4):
                calls = []
                def reveal(ids):
                    calls.append(ids.tolist())
                    return (ids+(offset if len(calls)>1 else 0))%10
                h,_ = m.trajectory(method,self.c,self.x,reveal)
                self.assertEqual(list(map(len,calls)),[25,10,10])
                self.assertEqual(calls[1],[q["id"] for q in h[0]["queries"]])
                self.assertTrue(set(calls[1]).isdisjoint(calls[2]))
                logs.append(calls[1])
            self.assertEqual(*logs)

    def test_uncertainty(self):
        p = torch.tensor([[[.9,.1,0],[.51,.49,0],[.4,.3,.3]]])
        self.assertEqual(int(m.score("Entropy",p).argmax()),2)
        self.assertEqual(int(m.score("Least confidence",p).argmax()),2)
        self.assertEqual(int(m.score("Margin",p).argmax()),1)

    def test_committee_disagreement(self):
        p = torch.tensor([[[.5,.5],[1.,0]],[[.5,.5],[0,1.]]])
        torch.testing.assert_close(m.score("Committee",p),torch.tensor([1.,2.]).log())

    def test_diversity_updates_centers(self):
        features = torch.tensor([[1.,0.],[-1.,0.],[-1.,.01],[0.,1.]])
        ids,gaps = m.farthest(features,torch.tensor([0]),torch.tensor([1,2,3]),2)
        self.assertEqual(ids.tolist(),[1,3])
        self.assertGreater(gaps[0],gaps[1])
        tied,_ = m.farthest(torch.zeros_like(features),torch.tensor([0]),torch.tensor([1,2,3]),3)
        self.assertEqual(len(set(tied.tolist())),3)

    def test_hybrid_shortlist(self):
        features = torch.tensor([[1.,0.],[1.,0.],[1.,.1],[1.,.2],[1.,.3],[-1.,0.]])
        p = torch.tensor([[[.5,.5]]*5+[[.99,.01]]])
        ids,_ = m.acquire("Hybrid",torch.tensor([0]),torch.arange(1,6),p,features,1,None)
        self.assertEqual(ids.tolist(),[4])

    def test_area_and_validation(self):
        h = [dict(labels=10,correct=400),dict(labels=20,correct=800),dict(labels=40,correct=500)]
        self.assertAlmostEqual(m.area(h),19/30)
        for k,v in [("initial",True),("rounds",0),("seed",-1),("batch",30),("committee",4),("extra",1)]:
            with self.assertRaises(ValueError):
                m.validate(dict(self.c,**{k:v}))

    def test_retrain_and_reject_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"run"
            data = self.x,lambda ids:ids%10,self.test,self.y
            r = m.run(self.c,data,out)
            self.assertEqual(m.run(self.c,data,replay=out),r)
            r["runs"]["Committee"]["history"][0]["queries"][0]["score"] += .1
            (out/"active-result.json").write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError,"replay mismatch"):
                m.run(self.c,data,replay=out)
