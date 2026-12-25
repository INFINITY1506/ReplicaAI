import json
from pathlib import Path
import tempfile
import unittest
import spatial_runner as s


class Spatial(unittest.TestCase):
    def test_jobs(self):
        c=dict(model='NeRF',budget=200,seed=42)
        for change in (dict(model='other'),dict(budget=4),dict(seed=True),dict(seed=-1),dict(data='remote')):
            self.assertRaises(ValueError,s.validate,{**c,**change})

    def test_scores(self):
        self.assertEqual(s.classification([[0,0,1,2,3,4],[1,0,1,2,3,4]]),dict(top1=.5,top5=1))
        a=dict(pixels=3,squared=4,relative=.4,hits=1)
        b=dict(pixels=1,squared=0,relative=0,hits=1)
        self.assertEqual(s.depth_stats([a,b]),dict(rmse=1,absRel=.1,delta1=.5))
        m=s.reconstruction([dict(mse=.01)],[0,.1],[.05])
        self.assertAlmostEqual(m['chamfer'],.05)
        self.assertAlmostEqual(m['psnr'],20)
        self.assertAlmostEqual(m['fscore'],2/3)
        self.assertRaises(ValueError,s.reconstruction,[],[],[])

    def test_ply(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'test.ply'
            s.save_cloud(p,[[0,1,2]])
            self.assertIn('element vertex 1',p.read_text())
            self.assertEqual(p.read_text().splitlines()[-1],'0 1 2')

    def test_pilots(self):
        root=Path(__file__).parent/'spatial_pilots'
        points=[]
        for model in s.MODELS:
            name=model.replace(' ','').replace('++','PlusPlus')
            r=json.loads((root/(name+'.json')).read_bytes())
            self.assertEqual(s.validate(r['config'])['model'],model)
            rows=r['rows']
            if model.startswith('PointNet'):
                self.assertEqual(len(rows),2468)
                self.assertEqual(tuple(r['source']),s.POINT)
                points.append(([x[0] for x in rows],r['examples']))
                m=s.classification(rows)
            elif model=='NeRF':
                self.assertEqual([x['id'] for x in rows],list(range(1,48,6)))
                m=s.reconstruction(rows,r['forward'],r['backward'])
            else:
                self.assertEqual(len(rows),32)
                self.assertEqual(tuple(r['checkpoint']),s.MODEL)
                m=s.depth_stats(rows)
            for k,v in m.items():
                self.assertAlmostEqual(v,r['metrics'][k])
        self.assertEqual(points[0],points[1])
