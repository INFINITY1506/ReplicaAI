import json
from pathlib import Path
import unittest
import video_runner as v


class Video(unittest.TestCase):
    def test_variable_frame_rate(self):
        self.assertEqual(v.schedule([0,.1,.6,.7],1,2,2),[[1,1],[2,3]])
        self.assertEqual(v.schedule([0,.5],1,1,1),[[1]])
        for times in [[],[0,.3,.2],[0,0],[0,1],[0,float('nan')]]:
            self.assertRaises(ValueError,v.schedule,times,1,3,8)

    def test_temporal_metrics(self):
        row=dict(reference='a',probabilities=[[.45,.55],[.99,.01],[.4,.6]])
        self.assertEqual(v.score([row],['a','b']),dict(top1=1,top5=1,windowAccuracy=[0,1,0],switchRate=1))
        row['probabilities']=row['probabilities'][:1]
        self.assertIsNone(v.score([row],['a','b'])['switchRate'])
        self.assertEqual(v.rank([1,1,1,1,1,1]),[0,1,2,3,4])

    def test_configs(self):
        c=dict(model='VideoMAE',windows=3,count=40)
        for change in [dict(windows=True),dict(model='fake'),dict(count=39),dict(url='x')]:
            self.assertRaises(ValueError,v.validate,{**c,**change})

    def test_pilots(self):
        seen=[]
        for name,(checkpoint,revision,frames) in v.MODELS.items():
            r=json.loads((Path(__file__).parent/'video_pilots'/(name+'.json')).read_bytes())
            self.assertEqual(v.validate(r['config']),dict(model=name,windows=3,count=40))
            self.assertEqual((r['checkpoint'],r['revision']),(checkpoint,revision))
            self.assertEqual(tuple(r['source']),v.DATA)
            self.assertEqual(len(r['rows']),40)
            self.assertEqual(len(set(r['labels'])),400)
            self.assertEqual(v.score(r['rows'],r['labels']),r['metrics'])
            seen.append([(x['id'],x['reference'],x['duration']) for x in r['rows']])
            for x in r['rows']:
                self.assertEqual(list(map(len,x['timestamps'])),[frames]*3)
                for p in x['probabilities']:
                    self.assertEqual(len(p),400)
                    self.assertAlmostEqual(sum(p),1,places=5)
        self.assertEqual(seen[0],seen[1])
