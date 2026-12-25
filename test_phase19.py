import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
import diffusion_runner as d


class DiffusionTests(unittest.TestCase):
    def test_archive(self):
        root = Path(__file__).parent/'diffusion_pilot'
        r = json.loads((root/'diffusion-result.json').read_text())
        self.assertEqual(d.validate(r['config'])['count'], len(r['rows']))
        for i, row in enumerate(r['rows']):
            self.assertEqual(row['id'], d.IDS[i])
            self.assertEqual(hashlib.sha256((root/f'image-{i:03d}.png').read_bytes()).hexdigest(), row['sha256'])
        with np.load(root/'features.npz', allow_pickle=False) as data:
            a, b = data['real'].astype(float), data['fake'].astype(float)
        self.assertEqual(a.shape, (8, 2048))
        self.assertAlmostEqual(d.fid(a, b), r['metrics']['fid'])
        # Independent covariance square root on the span of both batches.
        basis = np.linalg.qr(np.vstack([a,b]).T)[0]
        x, y = a@basis, b@basis
        c, e = np.cov(x.T), np.cov(y.T)
        vals, vecs = np.linalg.eigh(c)
        root_c = (vecs*np.sqrt(vals.clip(min=0)))@vecs.T
        cross = np.sqrt(np.linalg.eigvalsh(root_c@e@root_c).clip(min=0)).sum()
        direct = np.linalg.norm(x.mean(0)-y.mean(0))**2 + np.trace(c+e) - 2*cross
        self.assertAlmostEqual(direct, r['metrics']['fid'], places=4)

    def test_fid(self):
        a = np.array([[0,1],[1,0],[1,1]])
        self.assertAlmostEqual(d.fid(a, a), 0)
        self.assertAlmostEqual(d.fid(a, a+2), 8)
        with self.assertRaises(ValueError):
            d.fid(a[:1], a[:1])

    def test_limits(self):
        c = dict(steps=25, seed=42, guidance=7.5, count=8, prompt='')
        d.validate(dict(c, count=1, prompt='A red canoe'))
        for patch in [dict(model='file'),dict(prompt='a'),dict(steps=True),dict(guidance=float('nan')),
                      dict(count=1),dict(seed=-1),dict(steps=61)]:
            with self.assertRaises(ValueError):
                d.validate(dict(c, **patch))
