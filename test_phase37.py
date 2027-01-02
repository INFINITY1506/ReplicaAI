import base64
import importlib.util
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if importlib.util.find_spec("torch"):
    import torch
    import domain_runner as m
else:
    m = None


class Pilots(unittest.TestCase):
    def test_directions_and_matched_controls(self):
        root = Path(__file__).with_name("domain_pilots")
        self.assertEqual(len(list(root.glob("*.json"))),18)
        domains = ("MNIST","USPS","Optdigits")
        controls, images = {}, {}
        for src,tgt,held in itertools.permutations(domains):
            for seed in (42,5042,10042):
                r = json.loads((root/f"domain-{src}-{tgt}-{seed}.json").read_bytes())
                self.assertEqual(r["schema"],37)
                self.assertEqual(r["config"],dict(source=src,target=tgt,seed=seed,
                                                  method="Compare all",epochs=12,labels=50))
                self.assertEqual(r["unseen"],held)
                self.assertEqual(len(r["target_counts"]),10)
                self.assertEqual(sum(r["target_counts"]),50)
                runs = r["runs"]
                self.assertEqual(set(runs),{"Source only","DANN","CORAL","Target only","Frozen","Fine-tune"})
                for name,ds in (("Source only",src),("Target only",tgt)):
                    weights = runs[name]["weights"]
                    self.assertEqual(controls.setdefault((name,ds,seed),weights),weights)
                for role,ds in (("source",src),("target",tgt),("unseen",held)):
                    pixels = base64.b64decode(r["images"][role],validate=True)
                    self.assertEqual(len(pixels),500*256)
                    self.assertEqual(images.setdefault(ds,pixels),pixels)
                    for run in runs.values():
                        metric = run["metrics"][role]
                        pred = base64.b64decode(metric["predictions"],validate=True)
                        self.assertEqual(len(pred),500)
                        self.assertLess(max(pred),10)
                        self.assertEqual(metric["correct"],sum(p==i//50 for i,p in enumerate(pred)))


@unittest.skipUnless(m,"Use the domain adaptation environment")
class Adaptation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.c = dict(m.DEFAULT,labels=20,epochs=6,seed=17)
        g = torch.Generator().manual_seed(7)
        prototypes = torch.randint(0,200,(10,256),generator=g)

        def split(size,shift):
            y = torch.arange(size)%10
            x = prototypes[y].roll(shift,1)+torch.randint(0,40,(size,256),generator=g)
            return x.byte(),y

        cls.data = {ds:(split(m.N+100,i),split(600,i)) for i,ds in enumerate(m.DOMAINS)}
        cls.report = m.run(cls.c,cls.data)

    def test_gradient_reversal(self):
        x = torch.tensor([[2.,-4.]],requires_grad=True)
        w = torch.tensor([[3.,5.]],requires_grad=True)
        z = m.Reverse.apply(x,.25)
        torch.testing.assert_close(z,x)
        (w*z).sum().backward()
        torch.testing.assert_close(x.grad,-.25*w)
        torch.testing.assert_close(w.grad,x)

    def test_coral(self):
        a = torch.tensor([[0.,0.],[2.,4.]],requires_grad=True)
        b = torch.tensor([[0.,1.],[0.,2.],[0.,3.]],requires_grad=True)
        torch.testing.assert_close(m.covariance(a),torch.tensor([[2.,4.],[4.,8.]]))
        loss = m.coral(a,b)
        self.assertAlmostEqual(loss.item(),(4+16+16+49)/(4*2**2))
        self.assertEqual(m.coral(a,a.detach()+3).item(),0)
        loss.backward()
        for grad in (a.grad,b.grad):
            self.assertGreater(grad.norm().item(),0)

    def test_unsupervised_paths_without_target_labels(self):
        (x,_),test = self.data["USPS"]
        data = dict(self.data,USPS=((x,None),test))
        c = dict(self.c,labels=0)
        runs = m.run(c,data)["runs"]
        self.assertEqual(set(runs),{"Source only","DANN","CORAL"})
        # Perturb only the unlabeled training images.
        changed = m.run(c,dict(data,USPS=((255-x,None),test)))["runs"]
        self.assertEqual(changed["Source only"],runs["Source only"])
        for name in runs:
            self.assertEqual(self.report["runs"][name],runs[name])
        for name in m.UNLABELED:
            self.assertNotEqual(changed[name]["weights"],runs[name]["weights"])

    def test_label_budget_and_frozen_features(self):
        (x,y),test = self.data["USPS"]
        _,ids = m.sample(x,self.c["seed"])
        hidden = (y+1)%10
        selected = ids[:self.c["labels"]]
        self.assertEqual(torch.bincount(y[selected],minlength=10).tolist(),self.report["target_counts"])
        hidden[selected] = y[selected]
        self.assertEqual(m.run(self.c,dict(self.data,USPS=((x,hidden),test))),self.report)
        runs = self.report["runs"]
        source = runs["Source only"]["weights"]
        self.assertEqual(runs["Frozen"]["weights"][:2],source[:2])
        self.assertNotEqual(runs["Frozen"]["weights"][2:],source[2:])
        self.assertNotEqual(runs["Fine-tune"]["weights"][:2],source[:2])

    def test_test_splits_never_train_models(self):
        # The unseen domain has no available training split.
        data = {ds:(None if ds=="Optdigits" else train,(255-x,(y+2)%10))
                for ds,(train,(x,y)) in self.data.items()}
        changed = m.run(self.c,data)
        self.assertEqual(changed["unseen"],"Optdigits")
        for role in ("source","target","unseen"):
            self.assertNotEqual(changed["images"][role],self.report["images"][role])
        for name,run in changed["runs"].items():
            self.assertEqual(run["weights"],self.report["runs"][name]["weights"])

    def test_validation(self):
        for args in (dict(source="USPS"),dict(target="other"),dict(method="unrecognized"),
                     dict(labels=True),dict(labels=0,method="Frozen"),dict(epochs=0),
                     dict(seed=-1),dict(seed=2**31),dict(extra=True)):
            with self.assertRaises(ValueError):
                m.validate(dict(self.c,**args))
        with self.assertRaises(ValueError):
            m.test_set((torch.zeros(500,256),torch.zeros(500)))

    def test_download_retry_and_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            name = "usps.bz2"
            path = Path(folder)/name
            with patch.object(m.urllib.request,"urlopen",side_effect=TimeoutError), \
                    patch.object(m.subprocess,"check_output",return_value=b"invalid") as retry:
                with self.assertRaisesRegex(ValueError,"Integrity"):
                    m.fetch(Path(folder),name)
                self.assertEqual(retry.call_args.args[0][-1],m.SOURCES[name][0])
                self.assertFalse(path.exists())
            path.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError,"Integrity"):
                m.fetch(Path(folder),name)

    def test_retrain_and_reject_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"run"
            c = dict(self.c,method="Fine-tune")
            r = m.run(c,self.data,out)
            self.assertEqual(set(r["runs"]),{"Source only","Target only","Fine-tune"})
            self.assertEqual(m.run(c,self.data,replay=out),r)
            r["runs"]["Fine-tune"]["metrics"]["unseen"]["correct"] += 1
            (out/"domain-result.json").write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError,"replay mismatch"):
                m.run(c,self.data,replay=out)
