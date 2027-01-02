import base64
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if importlib.util.find_spec("torch"):
    import numpy as np
    import torch
    import xai_runner as m
else:
    m = None


class Pilots(unittest.TestCase):
    def test_explanation_reports(self):
        root = Path(__file__).with_name("xai_pilots")
        self.assertEqual(len(list(root.glob("*.json"))),6)
        for dataset in ("MNIST","Fashion-MNIST"):
            panel = None
            for seed in (42,5042,10042):
                r = json.loads((root/f"xai-{dataset}-{seed}.json").read_bytes())
                self.assertEqual(r["schema"],38)
                self.assertEqual(r["config"],dict(dataset=dataset,method="Compare all",baseline="Black",
                                                  epochs=6,steps=64,seed=seed))
                self.assertEqual(base64.b64decode(r["baseline"],validate=True),bytes(324))
                pred = base64.b64decode(r["predictions"],validate=True)
                self.assertEqual(len(pred),1000)
                self.assertLess(max(pred),10)
                self.assertEqual(r["correct"],sum(p==i//100 for i,p in enumerate(pred)))
                self.assertEqual(len(r["cases"]),50)
                self.assertEqual(len({case["id"] for case in r["cases"]}),50)
                images = [(case["id"],case["image"]) for case in r["cases"]]
                if panel is None:
                    panel = images
                self.assertEqual(images,panel)
                for i,case in enumerate(r["cases"]):
                    self.assertEqual(case["truth"],i//5)
                    self.assertEqual(len(base64.b64decode(case["image"],validate=True)),324)
                    scores = case["logits"]
                    self.assertEqual(len(scores),10)
                    self.assertEqual(scores.index(max(scores)),pred[(i//5)*100+i%5])
                    gap = max(scores)-case["reference"]
                    self.assertEqual(set(case["methods"]),{"SHAP","LIME","Grad-CAM","Integrated Gradients"})
                    for row in [*case["methods"].values(),dict(drops=case["randomDrops"])]:
                        self.assertEqual(len(row["drops"]),10)
                        self.assertTrue(all(map(math.isfinite,row["drops"])))
                        self.assertEqual(row["drops"][0],0)
                        self.assertAlmostEqual(row["drops"][-1],gap)
                    for name,row in case["methods"].items():
                        self.assertEqual(len(row["values"]),9)
                        self.assertTrue(all(map(math.isfinite,row["values"])))
                        if name in ("SHAP","Integrated Gradients"):
                            self.assertAlmostEqual(sum(row["values"])-gap,row["residual"])
                        if name=="SHAP":
                            self.assertAlmostEqual(row["residual"],0)
                        if name=="Grad-CAM":
                            self.assertGreaterEqual(min(row["map"]),0)
                        if name in ("Grad-CAM","Integrated Gradients"):
                            n = 9 if name=="Grad-CAM" else 18
                            self.assertEqual(len(row["map"]),n*n)
                            parts = [0.]*9
                            for p,value in enumerate(row["map"]):
                                parts[(p//n//(n//3))*3+(p%n//(n//3))] += value
                            for total,v in zip(parts,row["values"]):
                                self.assertAlmostEqual(total,v)


@unittest.skipUnless(m,"Use the explanation environment")
class Explanations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        rng = np.random.default_rng(38)
        cls.data = (rng.integers(256,size=(64,28,28),dtype=np.uint8),np.arange(64)%10,
                    rng.integers(256,size=(30,28,28),dtype=np.uint8),np.arange(30)%10)
        cls.c = dict(m.DEFAULT,baseline="Mean",epochs=3,steps=16,seed=70)

    def test_shap_splits_interactions(self):
        # A three-way interaction credits each participant equally.
        y = torch.tensor([7+3*(i&1)-2*((i>>1)&1)+12*((i&13)==13) for i in range(512)],
                         dtype=torch.double)
        np.testing.assert_allclose(m.shap(y),[7,-2,4,4,0,0,0,0,0],atol=1e-12)
        self.assertEqual(m.shap(y*0+1),[0.]*9)

    def test_tied_deletion(self):
        y = torch.arange(512,dtype=torch.double)
        np.testing.assert_allclose(m.deletion(y,[0.]*9),np.arange(10)*511/9)
        # Hiding either of two equally ranked features is equally probable.
        self.assertEqual(m.deletion(y,[1.,1.]+[0.]*7)[:3],[0.,1.5,3.])

    def test_lime_local_fit(self):
        # Solve the same weighted ridge problem as augmented least squares.
        a = np.array([[1]+[(i>>k)&1 for k in range(9)] for i in range(512)],dtype=float)
        y = 1+a[:,1]*a[:,5]-2*a[:,8]
        w = np.exp(-.5*((1-np.sqrt(a[:,1:].mean(1)))/.25)**2)
        matrix = np.vstack([a*np.sqrt(w[:,None]),np.sqrt(.1)*np.eye(10)[1:]])
        beta = np.linalg.lstsq(matrix,np.r_[y*np.sqrt(w),np.zeros(9)],rcond=None)[0]
        fit = m.lime(torch.from_numpy(y))
        np.testing.assert_allclose([fit["intercept"],*fit["values"]],beta,atol=1e-12)
        r2 = 1-np.average((a@beta-y)**2,weights=w)/np.average((y-np.average(y,weights=w))**2,weights=w)
        self.assertAlmostEqual(fit["r2"],r2)
        self.assertIsNone(m.lime(torch.ones(512))["r2"])

    def test_integrated_gradients_and_deletion(self):
        # Target 0 is additive. A competing logit wins once enough regions disappear.
        head = torch.nn.Linear(324,2,dtype=torch.double).requires_grad_(False)
        head.weight.zero_()
        head.weight[0].fill_(1/36)
        head.bias.copy_(torch.tensor([0.,4.25]))
        model = torch.nn.Sequential(torch.nn.Flatten(),head)
        base = torch.full((1,18,18),.4,dtype=torch.double)
        x = torch.arange(1,10,dtype=torch.double)[m.REGION].reshape(1,1,18,18)/10
        r = m.explain(model,x,base,0,16,["SHAP","Integrated Gradients"])
        self.assertAlmostEqual(r["reference"],3.6)
        np.testing.assert_allclose(r["randomDrops"],np.arange(10)/10,atol=1e-12)
        gains = np.arange(1,10)/10-.4
        for result in r["methods"].values():
            np.testing.assert_allclose(result["values"],gains,atol=1e-12)
            np.testing.assert_allclose(result["drops"],np.r_[0,np.cumsum(gains[::-1])],atol=1e-12)
            self.assertAlmostEqual(result["residual"],0)

    def test_gradcam_class_weights_and_relu(self):
        model = m.network(38).double().requires_grad_(False)
        for param in model.parameters():
            param.zero_()
        model[0].weight[0,0,1,1] = model[3].weight[0,0,1,1] = 1
        model[7].weight[2,0] = 81
        model[7].weight[3,0] = -81
        x = torch.arange(324,dtype=torch.double).reshape(1,1,18,18)/324
        expected = x[0,0].reshape(9,2,9,2).mean((1,3))
        torch.testing.assert_close(m.gradcam(model,x,2),expected)
        torch.testing.assert_close(m.gradcam(model,x,3),torch.zeros_like(expected))

    def test_holdout_leakage_and_mean_reference(self):
        self.enterContext(patch.multiple(m,N=48,TEST_PER_CLASS=2,EXPLAIN_PER_CLASS=1))
        x,y,xt,yt = self.data
        original = m.run(self.c,self.data)
        changed = m.run(self.c,(x,y,255-xt,(yt+3)%10))
        self.assertEqual(original["weights"],changed["weights"])
        self.assertNotEqual(original["cases"][0]["image"],changed["cases"][0]["image"])
        expected = m.pack(m.prepare(self.data,self.c["seed"])[0].float().mean(0).round().byte())
        self.assertEqual(original["baseline"],expected)
        self.assertEqual(changed["baseline"],expected)

    def test_replay_and_tampering(self):
        self.enterContext(patch.multiple(m,N=48,TEST_PER_CLASS=2,EXPLAIN_PER_CLASS=1))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"run"
            c = dict(self.c,method="SHAP")
            report = m.run(c,self.data,out=path)
            self.assertEqual(set(report["cases"][0]["methods"]),{"SHAP"})
            self.assertEqual(m.run(c,self.data,replay=path),report)
            report["cases"][0]["methods"]["SHAP"]["values"][0] += 1
            (path/"xai-result.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError,"replay mismatch"):
                m.run(c,self.data,replay=path)

    def test_validation_and_cache_integrity(self):
        for kwargs in (dict(seed=True),dict(seed=-1),dict(seed=2**31),dict(method="Other"),
                       dict(epochs=7),dict(steps=1),dict(baseline="Test"),dict(dataset="../"),
                       dict(extra=1)):
            with self.assertRaises(ValueError):
                m.validate(dict(self.c,**kwargs))
        with self.assertRaisesRegex(ValueError,"Insufficient"):
            m.prepare(self.data,38)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"MNIST"
            path.mkdir()
            (path/next(iter(m.FILES))).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError,"integrity"):
                m.load_images(Path(folder),"MNIST")
